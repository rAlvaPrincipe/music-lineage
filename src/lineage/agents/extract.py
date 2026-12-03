"""Relations extracted by an agent, with and without the skill influence-extraction: does the know-how help?

The agent reads a paragraph and records the influences it finds with add_relations. With the skill, the system prompt
has only the catalog of the skills: the agent decides to read the guidelines (load_skill) and to check its relations
with the script of the skill (run_script). Without, it has only its own idea of "influence".
Evaluated as the extractors of L1, on the relations GT, only on the paragraphs with a word of influence (as the
pipeline of L1) -> data/relations/pred_agent.jsonl and pred_agent-skill.jsonl, in the table of relations.evaluate.

    python -m lineage.agents.extract
"""
import time
from concurrent.futures import ThreadPoolExecutor

from langgraph.errors import GraphRecursionError
from openai import APITimeoutError, BadRequestError
from tqdm import tqdm

from .. import jsonl
from ..ie.corpus import Corpus, short_title
from ..ie.ner.gold import LinksNER
from ..ie.pipeline import CUE
from ..ie.relations import unique
from ..ie.relations import evaluate as relations_eval
from ..ie.relations.gold import FILES, OUT
from ..schema import Triple
from ..tools.kg import Influence
from ..tools.skills import catalog, load_skill, run_script
from . import build_agent, tokens

PROMPT = """You extract the influences between musical artists stated in a paragraph of Wikipedia.
Record all the relations "influenced was influenced by influencer" with one call to add_relations, with the names
of the artists exactly as listed; then reply "done"."""

SKILLS = "\n\nSkills: load the one that matches the task with load_skill.\n" + catalog()


def add_relations(relations: list[Influence]) -> str:
    """Records the relations stated in the paragraph: in each one, influenced was influenced by influencer."""
    return "Recorded."


def key(name: str) -> str:
    """"Nirvana (band)" and "nirvana" are the same artist."""
    return short_title(name).lower()


class AgentRE:
    """An extractor of L1, extract(passage, mentions) -> list[Triple], made with an agent."""

    def __init__(self, corpus: Corpus, skills: bool):
        self.corpus = corpus
        tools = [add_relations, load_skill, run_script] if skills else [add_relations]
        self.agent = build_agent(tools, PROMPT + (SKILLS if skills else ""))
        self.tokens = 0

    def run(self, passage, mentions) -> tuple[list[Triple], list]:
        """The triples found and the messages of the agent."""
        entities = {m.page_id: self.corpus.names[m.page_id] for m in mentions}
        entities[passage.page_id] = self.corpus.names[passage.page_id]  # the subject is always there
        if len(entities) < 2:
            return [], []  # no pair is possible: no call
        user = (f"Subject of the page: {entities[passage.page_id]}\nArtists: {'; '.join(entities.values())}\n\n"
                f"Paragraph:\n{passage.text}")
        try:
            messages = self.agent.invoke({"messages": [("user", user)]}, {"recursion_limit": 50})["messages"]
        except (BadRequestError, GraphRecursionError, APITimeoutError):  # Azure's content filter, an agent that does
            # not stop, or no answer from Azure in time: the paragraph stays without relations
            return [], []
        self.tokens += tokens(messages)
        ids = {key(name): i for i, name in entities.items()}
        recorded = {m.tool_call_id for m in messages if m.type == "tool" and m.text == "Recorded."}  # valid calls only
        found = [(ids.get(key(r["influenced"])), ids.get(key(r["influencer"])), r["evidence"])
                 for m in messages if m.type == "ai" for c in m.tool_calls if c["id"] in recorded
                 for r in c["args"]["relations"]]
        return unique([Triple(head=h, tail=t, evidence=e) for h, t, e in found if h and t]), messages

    def extract(self, passage, mentions) -> list[Triple]:
        return self.run(passage, mentions)[0]


def evaluate(corpus: Corpus, skills: bool, workers: int = 16) -> None:
    """Like relations.evaluate.run, but in parallel -> data/relations/pred_agent[-skill].jsonl."""
    model, ner = AgentRE(corpus, skills), LinksNER(corpus)

    def one(row: dict) -> dict:
        passage = corpus.by_id[row["passage_id"]]
        start, triples, messages = time.perf_counter(), [], []
        if CUE.search(passage.text):  # without a word of influence, no call (as the pipeline of L1)
            triples, messages = model.run(passage, ner.find(passage))
        return {"passage_id": row["passage_id"], "triples": [t.model_dump() for t in triples],
                "seconds": time.perf_counter() - start, "tokens": tokens(messages),
                "tools": [c["name"] for m in messages if m.type == "ai" for c in m.tool_calls]}

    gold = list(jsonl.read(FILES["test"]))
    with ThreadPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(one, gold), total=len(gold)))
    jsonl.write(OUT / f"pred_agent{'-skill' if skills else ''}.jsonl", rows)


def skill_usage() -> None:
    """How often the agent with the skill decided to load it and to run its script."""
    rows = [r for r in jsonl.read(OUT / "pred_agent-skill.jsonl") if r["tools"]]
    loaded = sum("load_skill" in r["tools"] for r in rows)
    validated = sum("run_script" in r["tools"] for r in rows)
    print(f"{len(rows)} paragraphs given to the agent: it loaded the skill in {loaded}, "
          f"it ran validate.py in {validated}")


def main():
    corpus = Corpus()
    for skills in (False, True):
        evaluate(corpus, skills)
    relations_eval.report(list(jsonl.read(FILES["test"])))
    skill_usage()


if __name__ == "__main__":
    main()
