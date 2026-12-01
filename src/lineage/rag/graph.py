"""GraphRAG, local search: the artists of the question -> their neighbourhood in the graph built in L1.

The context is made of short facts, not paragraphs, so the whole neighbourhood fits: who each artist is
(short description and infobox), then its INFLUENCED_BY edges. First the edges of the artists linked to more than
one artist of the question (the bridges of a path between them), then those where the question's artist is the
influenced one, then the others. The evidence stays in the graph; Hit.chunk is the paragraph the edge comes from.
It knows only what the IE extracted: it can answer "who influenced X", not "how does X sound".
"""
from ..kg.db import run
from ..schema import Hit
from .entities import EntityLinker

ARTISTS = """MATCH (a:Artist) WHERE a.page_id IN $artists
OPTIONAL MATCH (a)-[:HAS_GENRE]->(g:Genre)
RETURN a.name AS name, a.shortdesc AS shortdesc, a.country AS country, collect(g.name) AS genres"""

EDGES = """MATCH (a:Artist)-[:INFLUENCED_BY]-(b:Artist) WHERE a.page_id IN $artists
WITH b, count(DISTINCT a) AS links
MATCH (a:Artist)-[e:INFLUENCED_BY]-(b) WHERE a.page_id IN $artists
WITH e, max(links) AS links, startNode(e).page_id IN $artists AS outgoing
RETURN startNode(e).name AS influenced, startNode(e).country AS influenced_country,
       endNode(e).name AS influencer, endNode(e).country AS influencer_country, e.chunks[0] AS chunk
ORDER BY links DESC, outgoing DESC, size(e.chunks) DESC
LIMIT $k"""


def with_country(name: str, country: str | None) -> str:
    return f"{name} ({country})" if country else name


class GraphRAG:
    def __init__(self, corpus):
        self.linker = EntityLinker(corpus)

    def retrieve(self, question: str, k: int = 10) -> list[Hit]:
        artists = self.linker.find(question)
        cards = [Hit(text=f"{r['name']}: {r['shortdesc'] or 'artist'}. Country: {r['country'] or 'unknown'}. "
                          f"Genres: {', '.join(r['genres']) or 'unknown'}.")
                 for r in run(ARTISTS, artists=artists)]
        facts = [Hit(text=f"{with_country(r['influenced'], r['influenced_country'])} was influenced by "
                          f"{with_country(r['influencer'], r['influencer_country'])}.", chunk=r["chunk"])
                 for r in run(EDGES, artists=artists, k=k)]
        return cards + facts
