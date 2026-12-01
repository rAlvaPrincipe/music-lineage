"""The questions to evaluate RAG -> data/rag/questions.jsonl.

    python -m lineage.rag.gold

Five types, 40 questions each. The first four come from the relations GT of L1 (the strong LLM on the test
paragraphs), not from the graph: the graph is built by the classifier, and it would be evaluated on itself.
    single-hop   Who influenced X?
    inverse      Which artists did X influence?
    multi-hop    Which artist was influenced by Z and in turn influenced X?   (two triples of the GT)
    aggregation  Which artists from the United Kingdom influenced X?         (GT + country of the infobox)
    text         written by the strong LLM from a paragraph, about facts that are not in the graph

Every question has the right artists (answers, empty for text), a reference answer in words (reference) and the
paragraphs that contain the answer (chunks), i.e. the relevant ones for the retrieval metrics.
The GT is incomplete: a paragraph outside the 500 of the relations GT can contain a true answer, and counts as wrong.
"""
import random
from collections import defaultdict

from openai import BadRequestError
from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from .. import jsonl
from ..config import DATA
from ..ie.corpus import Corpus, short_title, split_of
from ..ie.pipeline import CUE
from ..ie.relations.gold import FILES
from ..llm import LLM

OUT = DATA / "rag"
QUESTIONS = OUT / "questions.jsonl"
TYPES = ["single-hop", "inverse", "multi-hop", "aggregation", "text"]
N = 40  # questions per type

TEMPLATES = {
    "single-hop": ["Who influenced {x}?", "Which artists influenced {x}?", "Who were the musical influences of {x}?"],
    "inverse": ["Which artists did {x} influence?", "Who was influenced by {x}?", "Which musicians were inspired by {x}?"],
    "multi-hop": ["Which artist was influenced by {z} and in turn influenced {x}?",
                  "Through which artist did the influence of {z} reach {x}?"],
    "aggregation": ["Which artists from {c} influenced {x}?", "Which of the influences of {x} come from {c}?"],
}

TEXT_PROMPT = """You write test questions for a question-answering system on the Wikipedia pages of musical artists.
Given a paragraph of the page of an artist, write one question that the paragraph answers, and its answer.
- The question names the artist (never "they" or "the band"): it must be clear without the paragraph.
- It asks about a fact that is not an influence between artists: sound, members, history, records, events, quotes.
- The answer is short, one sentence, and is stated in the paragraph."""


class TextQuestion(BaseModel):
    question: str
    answer: str


def influences() -> dict[tuple[int, int], set[str]]:
    """(influenced, influencer) -> the test paragraphs where the strong LLM found that relation."""
    pairs = defaultdict(set)
    for row in jsonl.read(FILES["test"]):
        for t in row["triples"]:
            pairs[(t["head"], t["tail"])].add(row["passage_id"])
    return pairs


def names(corpus: Corpus, ids) -> str:
    """'A, B and C'."""
    found = sorted(short_title(corpus.names[i]) for i in ids)
    return ", ".join(found[:-1]) + " and " + found[-1] if len(found) > 1 else found[0]


def from_relations(corpus: Corpus, rng: random.Random) -> list[dict]:
    """The questions of the first four types."""
    pairs = influences()
    influencers, influenced = defaultdict(set), defaultdict(set)
    for x, y in pairs:
        influencers[x].add(y)
        influenced[y].add(x)
    name = lambda i: short_title(corpus.names[i])
    count = lambda kind: sum(q["type"] == kind for q in questions)
    questions = []

    def add(kind, entities, answers, reference, links, **slots):
        """links: the (influenced, influencer) pairs of the answer; their paragraphs are the relevant ones."""
        questions.append({"id": f"{kind}-{count(kind)}", "type": kind,
                          "question": rng.choice(TEMPLATES[kind]).format(**slots), "entities": entities,
                          "answers": sorted(answers), "reference": reference,
                          "chunks": sorted(set().union(*(pairs[link] for link in links)))})

    # single-hop and inverse: the artists with the most relations in the GT, at least 2
    for x in sorted((x for x in influencers if len(influencers[x]) >= 2), key=lambda x: -len(influencers[x]))[:N]:
        ys = influencers[x]
        add("single-hop", [x], ys, f"{name(x)} was influenced by {names(corpus, ys)}.", [(x, y) for y in ys], x=name(x))
    for x in sorted((x for x in influenced if len(influenced[x]) >= 2), key=lambda x: -len(influenced[x]))[:N]:
        ys = influenced[x]
        add("inverse", [x], ys, f"{name(x)} influenced {names(corpus, ys)}.", [(y, x) for y in ys], x=name(x))

    # multi-hop: x INFLUENCED_BY y INFLUENCED_BY z, the answer is y; a different x and z in every question.
    # Not if z also influenced x directly: "through which artist?" would have no clear answer
    bridges = defaultdict(set)
    for x in influencers:
        for y in influencers[x]:
            for z in influencers.get(y, ()):
                if z != x and z not in influencers[x]:
                    bridges[(x, z)].add(y)
    used = set()
    for x, z in rng.sample(sorted(bridges), len(bridges)):  # in random order
        if x not in used and z not in used and count("multi-hop") < N:
            used |= {x, z}
            ys = bridges[(x, z)]
            add("multi-hop", [x, z], ys, f"{names(corpus, ys)}: influenced by {name(z)}, in turn influenced {name(x)}.",
                [link for y in ys for link in [(x, y), (y, z)]], x=name(x), z=name(z))

    # aggregation: the influences of x from one country, only if they are not all of them (a real filter)
    options = []
    for x, ys in influencers.items():
        for country in {corpus.pages[y].country for y in ys if y in corpus.pages and corpus.pages[y].country}:
            chosen = {y for y in ys if y in corpus.pages and corpus.pages[y].country == country}
            if len(chosen) < len(ys):
                options.append((x, country, chosen))
    used = set()
    for x, country, ys in rng.sample(sorted(options, key=lambda o: o[:2]), len(options)):  # in random order
        if x not in used and count("aggregation") < N:
            used.add(x)
            place = f"the {country}" if country.startswith("United") else country
            add("aggregation", [x], ys, f"{names(corpus, ys)}, from {place}, influenced {name(x)}.",
                [(x, y) for y in ys], x=name(x), c=place)
    return questions


def from_text(corpus: Corpus, rng: random.Random) -> list[dict]:
    """The "text" questions: the strong LLM writes them from paragraphs of the test pages without influences."""
    pool = [p for p in corpus.passages if p.page_id in corpus.pages and split_of(p.page_id) == "test"
            and 300 <= len(p.text) <= 1200 and not CUE.search(p.text)]
    one_per_page = list({p.page_id: p for p in rng.sample(pool, len(pool))}.values())
    llm, questions = LLM(prefix="GT"), []
    for p in tqdm(one_per_page[:N], desc=f"text questions with {llm.model}"):
        messages = [{"role": "system", "content": TEXT_PROMPT},
                    {"role": "user", "content": f"Artist: {p.title}\nSection: {p.section}\nParagraph: {p.text}"}]
        try:
            q = llm.structured(messages, TextQuestion)
        except (BadRequestError, ValidationError):  # Azure's content filter, or an invalid answer: skip the paragraph
            continue
        questions.append({"id": f"text-{len(questions)}", "type": "text", "question": q.question,
                          "entities": [p.page_id], "answers": [], "reference": q.answer, "chunks": [p.passage_id]})
    return questions


def build(corpus: Corpus, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    return from_relations(corpus, rng) + from_text(corpus, rng)


def main():
    questions = build(Corpus())
    jsonl.write(QUESTIONS, questions)
    print(f"{len(questions)} questions -> {QUESTIONS}")


if __name__ == "__main__":
    main()
