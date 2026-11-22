"""Relations with an LLM, in two styles on the same model (only the format changes):
  plain   natural-language guidelines, JSON answer constrained by a Pydantic schema
  gollie  guidelines and schema as a Python class, answer as code (GoLLIE style, Sainz et al. 2024)
The model chooses among the given entities (ids): it cannot invent new ones.
"""
import re

from pydantic import BaseModel, ValidationError

from ...llm import LLM
from ...schema import Triple
from ..corpus import Corpus
from . import unique

GUIDELINES = """\
Relation: INFLUENCED_BY(influenced, influencer).
Annotate it when the text states, or reports someone stating, that the music, style or career of one
artist (influenced) was shaped by another artist (influencer).
Positive cues: "X was influenced/inspired by Y", "X cited Y as an influence", "Y's influence on X",
"X's influences include Y", "Y was an inspiration for X", "X grew up idolising Y".
Do NOT annotate:
- comparisons or similarity: "X sounds like Y", "X has been compared to Y";
- covers, samples or tributes without an explicit influence claim: "X covered a song by Y";
- collaborations, tours, shared members, producers or labels: "X toured with Y";
- influence of or on genres, scenes, films, books or people who are not musical artists;
- negated or hypothetical claims: "X denied being influenced by Y".
Direction matters: `influenced` receives the influence, `influencer` gives it.
Pronouns and phrases like "the band" refer to the page subject unless the text says otherwise.
Use only the listed entities, by id. One relation per (influenced, influencer) pair."""

EXAMPLE = """\
Example. Page subject: Radiohead. Entities: 1 Radiohead, 2 R.E.M., 3 Pink Floyd, 4 Muse.
Text: "Radiohead cited R.E.M. as an early influence. They have often been compared to Pink Floyd.
Muse were inspired by Radiohead's early albums."
Relations: (influenced=1, influencer=2), (influenced=4, influencer=1). Not Pink Floyd: it is a comparison."""


class Relation(BaseModel):
    influenced: int
    influencer: int
    evidence: str  # the sentence that states it


class Relations(BaseModel):
    relations: list[Relation]


GOLLIE_TEMPLATE = '''# The following lines describe the task definition
from dataclasses import dataclass


@dataclass
class InfluencedBy:
    """{guidelines}"""

    influenced: int  # id of the artist who received the influence
    influencer: int  # id of the artist who gave the influence


# This is the text to analyze
subject = {subject}
entities = {entities}
text = {text}

# The annotation instances that take place in the text above are listed here
result = [
'''


class LLMRE:
    def __init__(self, corpus: Corpus, model: str | None = None, style: str = "plain", prefix: str = "LLM"):
        self.corpus = corpus
        self.style = style
        self.llm = LLM(model, prefix)

    def extract(self, passage, mentions) -> list[Triple]:
        entities = {m.page_id: self.corpus.names[m.page_id] for m in mentions}
        entities[passage.page_id] = self.corpus.names[passage.page_id]  # the subject is always there
        if len(entities) < 2:
            return []  # no pair is possible: no call
        try:
            found = self.ask_plain(passage, entities) if self.style == "plain" else self.ask_gollie(passage, entities)
        except ValidationError:  # invalid JSON: it happens with small models
            return []
        return unique([Triple(head=h, tail=t, evidence=e) for h, t, e in found if h in entities and t in entities])

    def ask_plain(self, passage, entities: dict[int, str]) -> list[tuple[int, int, str]]:
        listing = "\n".join(f"- {i}: {name}" for i, name in entities.items())
        user = f"Page subject: {entities[passage.page_id]}\nEntities (id: name):\n{listing}\n\nText:\n{passage.text}"
        messages = [{"role": "system", "content": f"{GUIDELINES}\n\n{EXAMPLE}"}, {"role": "user", "content": user}]
        return [(r.influenced, r.influencer, r.evidence) for r in self.llm.structured(messages, Relations).relations]

    def ask_gollie(self, passage, entities: dict[int, str]) -> list[tuple[int, int, str]]:
        code = GOLLIE_TEMPLATE.format(guidelines=GUIDELINES, subject=repr(entities[passage.page_id]),
                                      entities=repr(entities), text=repr(passage.text))
        messages = [{"role": "system", "content": "Complete the Python code: write the result list, one InfluencedBy "
                                                  "instance per relation, then close the list. Output only code."},
                    {"role": "user", "content": code}]
        answer = self.llm.text(messages)
        found = []
        for call in answer.split("InfluencedBy(")[1:]:  # we read the code without running it
            influenced = re.search(r"influenced\s*=\s*(\d+)", call)
            influencer = re.search(r"influencer\s*=\s*(\d+)", call)
            if influenced and influencer:
                found.append((int(influenced.group(1)), int(influencer.group(1)), ""))
        return found
