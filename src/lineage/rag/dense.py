"""Dense retrieval: the question and the paragraphs become vectors (EMBED_MODEL); the closest paragraphs win.

The vectors of the paragraphs are in Neo4j (python -m lineage.kg.index --only-embeddings), with a vector index
(HNSW): it finds the nearest ones without comparing the question with all the paragraphs.
The model is asymmetric: the question is encoded with an instruction (model.prompts["query"]), the paragraphs without.

Two variants:
    HyDE          the LLM writes a hypothetical answer, which is searched in place of the question (Gao et al., 2023)
    EntityFilter  only among the paragraphs that mention the artists of the question (FROM and MENTIONS edges)
"""
from ..kg.db import run
from ..kg.index import embedder
from ..llm import LLM
from ..schema import Hit
from . import to_hits
from .entities import EntityLinker

QUERY = """CALL db.index.vector.queryNodes('chunk_embedding', $k, $vector) YIELD node, score
RETURN node.id AS id, node.title AS title, node.section AS section, node.text AS text, score"""

# First the paragraphs of the artists, then the cosine with each of them: exact, without the vector index
FILTERED = """MATCH (a:Artist)<-[:FROM|MENTIONS]-(c:Chunk) WHERE a.page_id IN $artists
WITH DISTINCT c
WITH c, vector.similarity.cosine(c.embedding, $vector) AS score
ORDER BY score DESC LIMIT $k
RETURN c.id AS id, c.title AS title, c.section AS section, c.text AS text, score"""

HYDE_PROMPT = ("Write a short paragraph, in the style of Wikipedia, that answers the question. "
               "If you are not sure of the facts, write a plausible answer anyway.")


class Dense:
    def __init__(self):
        self.model = embedder()  # loaded once, shared by all the dense retrievers

    def vector(self, question: str) -> list[float]:
        return self.model.encode_query(question).tolist()  # with the instruction of the queries

    def retrieve(self, question: str, k: int = 10) -> list[Hit]:
        return to_hits(run(QUERY, k=k, vector=self.vector(question)))


class HyDE(Dense):
    def __init__(self, model: str | None = None):
        super().__init__()
        self.llm = LLM(model)

    def hypothetical(self, question: str) -> str:
        return self.llm.text([{"role": "system", "content": HYDE_PROMPT}, {"role": "user", "content": question}])

    def vector(self, question: str) -> list[float]:
        return self.model.encode_document(self.hypothetical(question)).tolist()  # a paragraph: encoded as the paragraphs


class EntityFilter(Dense):
    def __init__(self, corpus):
        super().__init__()
        self.linker = EntityLinker(corpus)

    def retrieve(self, question: str, k: int = 10) -> list[Hit]:
        artists = self.linker.find(question)
        if not artists:  # no artist found in the question: no filter
            return super().retrieve(question, k)
        return to_hits(run(FILTERED, artists=artists, k=k, vector=self.vector(question)))
