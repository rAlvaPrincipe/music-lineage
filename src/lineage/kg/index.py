"""Carica in Neo4j il corpus e l'output dell'IE, e crea gli indici per il RAG.

    docker compose up -d
    python -m lineage.kg.index                    (dopo python -m lineage.ie.pipeline)
    python -m lineage.kg.index --no-embeddings    (senza embedding: molto più veloce)

Ogni volta il grafo viene cancellato e ricostruito dai file in data/: Neo4j è una copia dei file.

    (:Artist {page_id, name, shortdesc, country})      shortdesc e country solo per le pagine scaricate
    (:Genre {name})                                    dall'infobox, es. "Art rock"
    (:Chunk {id, title, section, text, embedding})     un paragrafo di Wikipedia
    (:Artist)-[:HAS_GENRE]->(:Genre)
    (:Chunk)-[:FROM]->(:Artist)                        il paragrafo è nella pagina dell'artista
    (:Chunk)-[:MENTIONS]->(:Artist)                    il paragrafo nomina l'artista
    (:Artist)-[:INFLUENCED_BY {evidence, chunks}]->(:Artist)
                                                       evidence[i] è una frase del paragrafo chunks[i]
"""
import argparse

from .. import jsonl
from ..config import EMBED_MODEL, EXTRACTED
from ..ie.corpus import Corpus
from .db import run, write

# A blocchi di 10000 nodi: cancellare tutto in una sola transazione può esaurire la memoria
CLEAR = "MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS"

SCHEMA = [
    # Vincoli di unicità: fanno anche da indice per trovare un nodo dal suo id
    "CREATE CONSTRAINT artist_id IF NOT EXISTS FOR (a:Artist) REQUIRE a.page_id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT genre_name IF NOT EXISTS FOR (g:Genre) REQUIRE g.name IS UNIQUE",
    # Full-text (Lucene, BM25): ricerca per parole nei paragrafi e nei nomi
    "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (c:Chunk) ON EACH [c.title, c.section, c.text]",
    "CREATE FULLTEXT INDEX artist_name IF NOT EXISTS FOR (a:Artist) ON EACH [a.name]",
    # Vettoriale (similarità coseno) sugli embedding dei paragrafi
    "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS FOR (c:Chunk) ON c.embedding",
]

ARTISTS = """UNWIND $rows AS r
CREATE (:Artist {page_id: r.page_id, name: r.name})"""

# Delle pagine scaricate sappiamo di più: short description e dati dell'infobox
PAGES = """UNWIND $rows AS r
MATCH (a:Artist {page_id: r.page_id})
SET a.shortdesc = r.shortdesc, a.country = r.country"""

# Lo stesso genere è di molti artisti: MERGE crea il nodo la prima volta, poi lo ritrova
GENRES = """UNWIND $rows AS r
MATCH (a:Artist {page_id: r.page_id})
MERGE (g:Genre {name: r.genre})
CREATE (a)-[:HAS_GENRE]->(g)"""

CHUNKS = """UNWIND $rows AS r
MATCH (a:Artist {page_id: r.page_id})
CREATE (:Chunk {id: r.passage_id, title: r.title, section: r.section, text: r.text})-[:FROM]->(a)"""

MENTIONS = """UNWIND $rows AS r
MATCH (c:Chunk {id: r.chunk}), (a:Artist {page_id: r.artist})
CREATE (c)-[:MENTIONS]->(a)"""

# Più triple sulla stessa coppia diventano un solo arco: MERGE lo crea la prima volta, poi aggiunge le prove
INFLUENCES = """UNWIND $rows AS r
MATCH (influenced:Artist {page_id: r.head}), (influencer:Artist {page_id: r.tail})
MERGE (influenced)-[e:INFLUENCED_BY]->(influencer)
ON CREATE SET e.evidence = [], e.chunks = []
SET e.evidence = e.evidence + r.evidence, e.chunks = e.chunks + r.chunk"""

EMBEDDINGS = """UNWIND $rows AS r
MATCH (c:Chunk {id: r.id})
SET c.embedding = r.embedding"""

COUNTS = """MATCH (n) RETURN labels(n)[0] AS what, count(*) AS n
UNION ALL
MATCH ()-[e]->() RETURN type(e) AS what, count(*) AS n"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-embeddings", action="store_true", help="senza embedding (molto più veloce)")
    args = parser.parse_args()

    corpus = Corpus()
    extracted = list(jsonl.read(EXTRACTED))  # per ogni paragrafo: gli artisti citati e le triple

    run(CLEAR)
    for query in SCHEMA:
        run(query)

    write(ARTISTS, [{"page_id": i, "name": corpus.names[i]} for i in corpus.artists])
    write(PAGES, [p.model_dump() for p in corpus.pages.values()])
    write(GENRES, [{"page_id": p.page_id, "genre": g} for p in corpus.pages.values() for g in p.genres])
    write(CHUNKS, [p.model_dump(exclude={"links"}) for p in corpus.passages])
    write(MENTIONS, [{"chunk": row["passage_id"], "artist": i} for row in extracted for i in row["artists"]])
    write(INFLUENCES, [{**t, "chunk": row["passage_id"]} for row in extracted for t in row["triples"]])

    if not args.no_embeddings:
        from sentence_transformers import SentenceTransformer  # serve solo qui: con --no-embeddings non va installato
        model = SentenceTransformer(EMBED_MODEL)
        # Titolo e sezione fanno da intestazione: "Their albums..." da solo non dice di chi si parla
        texts = [f"{p.title} — {p.section}\n{p.text}" for p in corpus.passages]
        vectors = model.encode(texts, show_progress_bar=True)
        write(EMBEDDINGS, [{"id": p.passage_id, "embedding": v} for p, v in zip(corpus.passages, vectors)])

    for row in run(COUNTS):
        print(f"{row['what']}: {row['n']}")


if __name__ == "__main__":
    main()
