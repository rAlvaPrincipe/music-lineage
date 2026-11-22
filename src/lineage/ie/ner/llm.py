"""NER with an LLM: the model lists the artist names, then we search them in the text to get their positions."""
from pydantic import BaseModel, Field, ValidationError

from ...llm import LLM
from ...schema import Mention
from . import find_all, non_overlapping

PROMPT = ("List every musical artist (band, musician, singer, rapper, composer, DJ, ...) mentioned in the text, "
          "copying each name exactly as written. Do not list albums, songs, labels or genres.")


class Artists(BaseModel):
    names: list[str] = Field(description="artist names exactly as written in the text")


class LLMNER:
    def __init__(self, model: str | None = None):
        self.llm = LLM(model)

    def find(self, passage) -> list[Mention]:
        messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": passage.text}]
        try:
            names = self.llm.structured(messages, Artists).names
        except ValidationError:  # invalid JSON: it happens with small models
            return []
        spans = [(m.start(), m.end(), None) for name in set(names) if name.strip()
                 for m in find_all(name, passage.text)]
        return non_overlapping(spans, passage.text)
