"""RAG: a retriever finds the context of a question, then the LLM answers with it (generate.py).

Every retriever has retrieve(question, k) -> list[Hit]: the k best pieces of context, best first.
    bm25            the words of the question: full-text index of Neo4j (Lucene, BM25)
    dense           the meaning of the question: vector index of Neo4j (EMBED_MODEL)
    dense-hyde      dense, searching with a hypothetical answer written by the LLM (HyDE)
    dense-filter    dense, only among the paragraphs that mention the artists of the question
    hybrid          bm25 + dense, merged with Reciprocal Rank Fusion (fusion.py)
    hybrid-rerank   hybrid, then a cross-encoder reorders the first 50
    graph           GraphRAG: the artists of the question -> their edges in the graph of L1, with the evidence
    text2cypher     the LLM writes a Cypher query on the graph
    dense-graph     dense + graph, merged with RRF: one ranking of paragraphs (for the graph, the sources of its edges)
    graph+dense     the facts of the graph, then the paragraphs of dense: two contexts, one after the other
Questions: gold.py · evaluation: evaluate.py.
"""
from ..kg.index import chunk_text
from ..schema import Hit

RETRIEVERS = ["bm25", "dense", "dense-hyde", "dense-filter", "hybrid", "hybrid-rerank", "graph", "text2cypher",
              "dense-graph", "graph+dense"]


def to_hits(rows: list[dict]) -> list[Hit]:
    """The rows of a query on the Chunk nodes (id, title, section, text, score) -> Hits."""
    return [Hit(text=chunk_text(r["title"], r["section"], r["text"]), chunk=r["id"], score=r["score"]) for r in rows]


def load_retriever(name: str, corpus, llm: str | None = None):
    if name == "bm25":
        from .sparse import BM25
        return BM25()
    if name == "dense":
        from .dense import Dense
        return Dense()
    if name == "dense-hyde":
        from .dense import HyDE
        return HyDE(llm)
    if name == "dense-filter":
        from .dense import EntityFilter
        return EntityFilter(corpus)
    if name == "hybrid":
        from .hybrid import Hybrid
        return Hybrid(corpus)
    if name == "hybrid-rerank":
        from .hybrid import Hybrid
        from .rerank import Rerank
        return Rerank(Hybrid(corpus))
    if name == "graph":
        from .graph import GraphRAG
        return GraphRAG(corpus)
    if name == "text2cypher":
        from .text2cypher import Text2Cypher
        return Text2Cypher(corpus, llm)
    if name == "dense-graph":
        from .dense import Dense
        from .fusion import RankFusion
        from .graph import GraphRAG
        return RankFusion(corpus, [Dense(), GraphRAG(corpus)])
    if name == "graph+dense":
        from .dense import Dense
        from .fusion import ContextFusion
        from .graph import GraphRAG
        return ContextFusion(GraphRAG(corpus), Dense())
    raise ValueError(f"unknown retriever: {name}")
