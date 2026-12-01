"""The answer: the LLM reads the context found by a retriever and answers the question.

The context is cut at the same length for every retriever (BUDGET characters): about 10 paragraphs, or many more
facts of the graph, which are short. The answer has a text and the list of the artists it names: the list is
compared with the right artists of the GT (P/R/F1), the text with the reference answer (judge.py).
With hits=None the LLM answers alone, from what it learned in training (closed book).
"""
from pydantic import BaseModel, Field

from ..llm import LLM
from ..schema import Hit

BUDGET = 6000  # characters of context, about 1500 tokens

PROMPT = """Answer the question using only the numbered context.
If the context does not contain the answer, say that you do not know: do not use your own knowledge.
Write the whole answer in one or two sentences, names included, then list the artists that answer the question."""

CLOSED_BOOK = """Answer the question from your own knowledge.
Write the whole answer in one or two sentences, names included, then list the artists that answer the question."""


class Answer(BaseModel):
    answer: str = Field(description="the whole answer in one or two sentences, names included")
    artists: list[str] = Field(description="the artists that answer the question, as named in the answer; "
                                           "empty if the question does not ask for artists or the answer is unknown")


def context(hits: list[Hit], budget: int = BUDGET) -> list[Hit]:
    """The first hits, as long as they fit in the budget (the first one always)."""
    chosen, size = [], 0
    for hit in hits:
        if chosen and size + len(hit.text) > budget:
            break
        chosen.append(hit)
        size += len(hit.text)
    return chosen


class Generator:
    def __init__(self, model: str | None = None):
        self.llm = LLM(model)

    def answer(self, question: str, hits: list[Hit] | None) -> Answer:
        if hits is None:
            messages = [{"role": "system", "content": CLOSED_BOOK}, {"role": "user", "content": question}]
        else:
            numbered = "\n\n".join(f"[{i}] {hit.text}" for i, hit in enumerate(context(hits), 1))
            messages = [{"role": "system", "content": PROMPT},
                        {"role": "user", "content": f"Context:\n{numbered or '(empty)'}\n\nQuestion: {question}"}]
        return self.llm.structured(messages, Answer)
