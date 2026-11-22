"""Linking with an LLM: for every mention the dictionary proposes up to 5 candidate pages, the LLM chooses.
If the dictionary has no candidates the mention stays without a page: the recall of the LLM depends on it."""
from pydantic import BaseModel, Field, ValidationError

from ...llm import LLM
from ..corpus import Corpus
from .dictionary import Dictionary

PROMPT = ("Link the mention in [[double brackets]] to the Wikipedia page it refers to. "
          "Answer with the id of one candidate page, or null if none of them is right.")


class Choice(BaseModel):
    page_id: int | None = Field(description="id of the right candidate page, or null")


class LLMLinker:
    def __init__(self, corpus: Corpus, model: str | None = None):
        self.corpus = corpus
        self.dictionary = Dictionary(corpus)
        self.llm = LLM(model)

    def link(self, passage, mentions) -> list[int | None]:
        return [self.link_one(passage.text, m) for m in mentions]

    def link_one(self, text: str, mention) -> int | None:
        candidates = self.dictionary.candidates(mention.text, k=5)
        if not candidates:
            return None
        context = f"{text[:mention.start]}[[{mention.text}]]{text[mention.end:]}"
        options = "\n".join(f"- {i}: {self.corpus.names[i]}. {self.corpus.leads.get(i, '')[:200]}" for i in candidates)
        messages = [{"role": "system", "content": PROMPT},
                    {"role": "user", "content": f"Text: {context}\n\nCandidate pages:\n{options}"}]
        try:
            choice = self.llm.structured(messages, Choice).page_id
        except ValidationError:  # invalid JSON: it happens with small models
            return None
        return choice if choice in candidates else None
