"""Linking con un LLM: per ogni menzione il dizionario propone fino a 5 pagine candidate, l'LLM sceglie.
Se il dizionario non ha candidati la menzione resta senza pagina: la recall dell'LLM dipende da lì."""
from pydantic import BaseModel, Field, ValidationError

from ...llm import LLM
from ..corpus import Corpus
from .dictionary import DictionaryLinker

PROMPT = ("Link the mention in [[double brackets]] to the Wikipedia page it refers to. "
          "Answer with the id of one candidate page, or null if none of them is right.")


class Choice(BaseModel):
    page_id: int | None = Field(description="id of the right candidate page, or null")


class LLMLinker:
    def __init__(self, corpus: Corpus, model: str | None = None):
        self.corpus = corpus
        self.dictionary = DictionaryLinker(corpus)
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
        except ValidationError:  # JSON non valido: capita con i modelli piccoli
            return None
        return choice if choice in candidates else None
