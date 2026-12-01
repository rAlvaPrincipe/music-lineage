"""Sparse retrieval (BM25): the paragraphs with the words of the question. A word counts more the rarer it is
in the corpus (IDF) and the more often it is in the paragraph, up to a limit (TF saturation).

It is the full-text index of Neo4j, the same Lucene engine as Elasticsearch, on title, section and text.
"""
import re

from ..kg.db import run
from ..schema import Hit
from . import to_hits

QUERY = """CALL db.index.fulltext.queryNodes('chunk_text', $words, {limit: $k}) YIELD node, score
RETURN node.id AS id, node.title AS title, node.section AS section, node.text AS text, score"""


def words(question: str) -> str:
    """Only letters, digits and lowercase: ? : " ( ) and AND, OR, NOT are operators of the Lucene query language."""
    return re.sub(r"[^\w\s]", " ", question).lower()


class BM25:
    def retrieve(self, question: str, k: int = 10) -> list[Hit]:
        return to_hits(run(QUERY, words=words(question), k=k))
