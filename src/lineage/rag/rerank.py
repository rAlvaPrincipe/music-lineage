"""Reranking: a cross-encoder reads the question and a paragraph together and gives their relevance.

More accurate than comparing two vectors (the attention sees both texts at once), but it needs one pass per
paragraph: so it only reorders the first 50 hits of another retriever.
The model: MiniLM trained on MS MARCO (questions of the Bing search engine and the passages that answer them).
"""
from sentence_transformers import CrossEncoder

from ..schema import Hit

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEPTH = 50  # how many hits of the first retriever are reordered


class Rerank:
    def __init__(self, base):
        self.base = base
        self.model = CrossEncoder(MODEL)

    def retrieve(self, question: str, k: int = 10) -> list[Hit]:
        hits = self.base.retrieve(question, DEPTH)
        if not hits:
            return []
        scores = self.model.predict([(question, hit.text) for hit in hits])
        ranked = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)[:k]
        return [hit.model_copy(update={"score": float(score)}) for hit, score in ranked]
