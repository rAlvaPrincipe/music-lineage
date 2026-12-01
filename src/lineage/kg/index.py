"""Loads the corpus and the IE output into Neo4j, and creates the indexes for RAG.

    docker compose up -d
    python -m lineage.kg.index                    (after python -m lineage.ie.pipeline)
    python -m lineage.kg.index --no-embeddings    (without embeddings: much faster)
    python -m lineage.kg.index --only-embeddings  (adds the embeddings to the graph already built, for L2)

Every time the graph is deleted and rebuilt from the files in data/: Neo4j is a copy of the files.

    (:Artist {page_id, name, shortdesc, country})      shortdesc and country only for the downloaded pages
    (:Genre {name})                                    from the infobox, e.g. "Art rock"
    (:Chunk {id, title, section, text, embedding})     a Wikipedia paragraph
    (:Artist)-[:HAS_GENRE]->(:Genre)
    (:Chunk)-[:FROM]->(:Artist)                        the paragraph is in the artist's page
    (:Chunk)-[:MENTIONS]->(:Artist)                    the paragraph mentions the artist
    (:Artist)-[:INFLUENCED_BY {evidence, chunks}]->(:Artist)
                                                       evidence[i] is a sentence of paragraph chunks[i]
"""
import argparse
from functools import cache

from tqdm import tqdm

from .. import jsonl
from ..config import EMBED_MODEL, EXTRACTED
from ..ie.corpus import Corpus
from .db import run, write

# In blocks of 10000 nodes: deleting everything in a single transaction can run out of memory
CLEAR = "MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS"

SCHEMA = [
    # Uniqueness constraints: they also act as an index to find a node by its id
    "CREATE CONSTRAINT artist_id IF NOT EXISTS FOR (a:Artist) REQUIRE a.page_id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT genre_name IF NOT EXISTS FOR (g:Genre) REQUIRE g.name IS UNIQUE",
    # Full-text (Lucene, BM25): keyword search in the paragraphs and in the names
    "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (c:Chunk) ON EACH [c.title, c.section, c.text]",
    "CREATE FULLTEXT INDEX artist_name IF NOT EXISTS FOR (a:Artist) ON EACH [a.name]",
    # Vector (cosine similarity) on the paragraph embeddings
    "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS FOR (c:Chunk) ON c.embedding",
]

ARTISTS = """UNWIND $rows AS r
CREATE (:Artist {page_id: r.page_id, name: r.name})"""

# We know more about the downloaded pages: short description and infobox data
PAGES = """UNWIND $rows AS r
MATCH (a:Artist {page_id: r.page_id})
SET a.shortdesc = r.shortdesc, a.country = r.country"""

# The same genre belongs to many artists: MERGE creates the node the first time, then finds it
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

# Several triples on the same pair become a single edge: MERGE creates it the first time, then adds the evidence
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


def build(corpus: Corpus, extracted: list[dict], embeddings: bool = True) -> None:
    """Deletes the graph and rebuilds it: indexes, nodes, edges and (if requested) embeddings."""
    run(CLEAR)
    for query in SCHEMA:
        run(query)

    write(ARTISTS, [{"page_id": i, "name": corpus.names[i]} for i in corpus.artists])
    write(PAGES, [p.model_dump() for p in corpus.pages.values()])
    write(GENRES, [{"page_id": p.page_id, "genre": g} for p in corpus.pages.values() for g in p.genres])
    write(CHUNKS, [p.model_dump(exclude={"links"}) for p in corpus.passages])
    write(MENTIONS, [{"chunk": row["passage_id"], "artist": i} for row in extracted for i in row["artists"]])
    write(INFLUENCES, [{**t, "chunk": row["passage_id"]} for row in extracted for t in row["triples"]])

    if embeddings:
        embed(corpus)


@cache
def embedder():
    """The embedding model (EMBED_MODEL in .env), loaded once: the same for the paragraphs and for the questions."""
    from sentence_transformers import SentenceTransformer  # only needed here: with --no-embeddings it need not be installed
    return SentenceTransformer(EMBED_MODEL)


def chunk_text(title: str, section: str, text: str) -> str:
    """Title and section act as a header: "Their albums..." alone does not say who it is about."""
    return f"{title} — {section}\n{text}"


def embed(corpus: Corpus, block: int = 1000) -> None:
    """Adds the vectors to the paragraphs already in the graph, 1000 at a time; the vector index fills by itself."""
    passages = corpus.passages
    for i in tqdm(range(0, len(passages), block), desc=f"embeddings ({EMBED_MODEL})"):
        texts = [chunk_text(p.title, p.section, p.text) for p in passages[i:i + block]]
        vectors = embedder().encode_document(texts, batch_size=32)  # documents: without the instruction of the queries
        write(EMBEDDINGS, [{"id": p.passage_id, "embedding": v.tolist()} for p, v in zip(passages[i:i + block], vectors)])
    run("CALL db.awaitIndexes(600)")  # Neo4j fills the vector index in the background: wait until it is done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-embeddings", action="store_true", help="without embeddings (much faster)")
    parser.add_argument("--only-embeddings", action="store_true", help="adds the embeddings to the graph already built")
    args = parser.parse_args()

    corpus = Corpus()
    if args.only_embeddings:
        embed(corpus)
    else:
        extracted = list(jsonl.read(EXTRACTED))  # for every paragraph: the artists mentioned and the triples
        build(corpus, extracted, embeddings=not args.no_embeddings)
    for row in run(COUNTS):
        print(f"{row['what']}: {row['n']}")


if __name__ == "__main__":
    main()
