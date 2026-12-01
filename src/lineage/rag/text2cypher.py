"""Text2Cypher: the LLM translates the question into a Cypher query, and the rows of the result are the context.

It can filter, count and follow paths, which a search on paragraphs cannot do, but it sees only the graph:
no text, and a wrong query gives a wrong or empty context. The query runs read-only and with a time limit,
because a model wrote it. The artists of the question are linked first (entities.py) and given with their page_id.
"""
import json

from neo4j.exceptions import Neo4jError

from ..kg.db import run_read
from ..llm import LLM
from ..schema import Hit
from .entities import EntityLinker

PROMPT = """You translate questions about musical artists into Cypher queries for Neo4j. The graph:

(:Artist {page_id, name, shortdesc, country})    name is the Wikipedia title, e.g. "Nirvana (band)"; country e.g. "United Kingdom"
(:Genre {name})
(:Artist)-[:HAS_GENRE]->(:Genre)
(:Artist)-[:INFLUENCED_BY {evidence}]->(:Artist)  (a)-[:INFLUENCED_BY]->(b) means: a was influenced by b

The artists of the question are given with their page_id: find them by page_id, not by name.
Return names and values, not whole nodes, with clear column names, at most 50 rows. Reply with the query only.

Example. Question: Who influenced Radiohead? Artists: Radiohead (page_id 38252)
MATCH (:Artist {page_id: 38252})-[:INFLUENCED_BY]->(b:Artist) RETURN b.name AS influencer LIMIT 50"""


class Text2Cypher:
    def __init__(self, corpus, model: str | None = None):
        self.corpus = corpus
        self.linker = EntityLinker(corpus)
        self.llm = LLM(model)

    def cypher(self, question: str) -> str:
        artists = ", ".join(f"{self.corpus.names[i]} (page_id {i})" for i in self.linker.find(question))
        user = f"Question: {question} Artists: {artists or 'none found'}"
        return self.llm.text([{"role": "system", "content": PROMPT}, {"role": "user", "content": user}])

    def retrieve(self, question: str, k: int = 10) -> list[Hit]:
        try:
            rows = run_read(self.cypher(question))
        except Neo4jError:  # a wrong query: no context
            return []
        return [Hit(text=json.dumps(row, ensure_ascii=False, default=str)) for row in rows[:k]]
