"""Fusion: two retrievers together, in two ways.

    RankFusion      one ranking of paragraphs, merged with Reciprocal Rank Fusion (Cormack et al., 2009): a paragraph
                    gets weight / (60 + position) from every list it is in. Only the positions count, because the
                    scores (BM25, cosine, none for the graph) are on different scales.
                    hybrid = bm25 + dense; dense-graph = dense + graph, whose paragraphs are the sources of its edges.
                    The LLM reads only paragraphs.
    ContextFusion   the context of one retriever, then that of the other. graph+dense: the facts of the graph
                    (short: FACTS of them are about a quarter of the context), then the paragraphs of dense.
                    The LLM reads both: it keeps what only the graph says, like the country or the direction of an edge.

Fusion helps only if each retriever finds relevant paragraphs that the other misses: evaluate.complementarity().
"""
from ..kg.index import chunk_text
from ..schema import Hit

RRF_K = 60   # dampens the difference between the first positions
DEPTH = 50   # how many hits of each retriever are merged
FACTS = 30   # edges of the graph in the context of graph+dense: about 1500 of the 6000 characters


def rrf(rankings: list[list[str]], weights: list[float] | None = None) -> dict[str, float]:
    """Lists of paragraphs, best first -> {paragraph: score}, best first. weights: one per list, 1 if not given."""
    scores = {}
    for ranking, weight in zip(rankings, weights or [1] * len(rankings)):
        for position, chunk in enumerate(ranking, 1):
            scores[chunk] = scores.get(chunk, 0) + weight / (RRF_K + position)
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))


def paragraphs(hits: list[Hit]) -> list[str]:
    """The paragraphs of the hits, best first and without repetitions (for the graph: the sources of its edges)."""
    return list(dict.fromkeys(hit.chunk for hit in hits if hit.chunk))


class RankFusion:
    def __init__(self, corpus, retrievers: list, weights: list[float] | None = None):
        self.corpus, self.retrievers, self.weights = corpus, retrievers, weights

    def retrieve(self, question: str, k: int = 10) -> list[Hit]:
        scores = rrf([paragraphs(r.retrieve(question, DEPTH)) for r in self.retrievers], self.weights)
        hits = []
        for chunk, score in list(scores.items())[:k]:
            p = self.corpus.by_id[chunk]  # the text of the paragraph: a hit of the graph is a fact, not its paragraph
            hits.append(Hit(text=chunk_text(p.title, p.section, p.text), chunk=chunk, score=score))
        return hits


class ContextFusion:
    def __init__(self, first, second, first_k: int = FACTS):
        self.first, self.second, self.first_k = first, second, first_k

    def retrieve(self, question: str, k: int = 10) -> list[Hit]:
        return self.first.retrieve(question, self.first_k) + self.second.retrieve(question, k)
