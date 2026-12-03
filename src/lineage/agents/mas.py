"""A multi-agent system (MAS) that adds to the graph the artist you are listening to, and the playlist "Roots of X".

    song ─► linker ─► known? ── yes ───────────────────────────────────────────────────┐
                        │ no                                                            ▼
                      reader ─┬─► classifier ─┬─► verifier ─► review ─► writer ─────► roots
                              └─► agent ──────┘

    linker      an LLM: which Wikipedia page is the artist of the song? (the track and the album disambiguate)
    reader      code: the paragraphs of the page with a word of influence, with their links (as in L1)
    classifier  the fine-tuned encoder of L1   } in parallel, on the same paragraphs
    agent       the extraction agent with the skill (extract.py)
    verifier    an LLM with its own context: it sees one claim and its sentence, not who found it or why
    review      a person approves the verified relations (interrupt); without review they all pass
    writer      the only node that writes to the graph
    roots       the playlist: the artists who influenced X, each after two of its own influences

Why several agents: separate contexts (the verifier does not confirm its own work), parallel work (two extractors),
different permissions (only the writer writes). single_agent() does the whole job alone, with tools: compare()
measures the two on the same songs, against the strong LLM (GT_* in .env, as for the relations of L1).

    python -m lineage.agents.mas "Kraftwerk" "The Model"     one song, without review
    python -m lineage.agents.mas --compare                   MAS vs single agent on SONGS
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from openai import APITimeoutError, BadRequestError
from pydantic import BaseModel, Field
from tqdm import tqdm

from .. import jsonl
from ..config import DATA
from ..ie.corpus import Corpus
from ..ie.relations import unique
from ..ie.relations.classifier import ClassifierRE
from ..ie.relations.llm import GUIDELINES, LLMRE
from ..ingestion import wikipedia
from ..kg.db import run
from ..llm import LLM
from ..metrics import counts, micro
from ..schema import Mention, NowPlaying, Passage, Triple
from ..tools.kg import propose_relations
from ..tools.skills import catalog, load_skill, run_script
from ..tools.text import page_passages, read_wikipedia, search_wikipedia
from . import build_agent, tokens
from .extract import AgentRE

COMPARE = DATA / "agents" / "compare.jsonl"
llm = LLM()  # LLM_* in .env, for the linker and the verifier


class State(TypedDict, total=False):
    song: NowPlaying
    page: dict                                     # the Wikipedia page of the artist: title, page_id, shortdesc
    known: bool                                    # the graph already has the influences of the artist
    passages: list[Passage]
    by_classifier: list[Triple]                    # the two extractors, each in its own list
    by_agent: list[Triple]
    verified: list[Triple]
    approved: list[Triple]
    roots: list[str]


@cache
def corpus() -> Corpus:
    return Corpus()


@cache
def extractors() -> tuple[ClassifierRE, AgentRE]:
    return ClassifierRE(corpus()), AgentRE(corpus(), skills=True)


def mentions(passage: Passage) -> list[Mention]:
    """The artists linked in the paragraph: the NER from the links of L1."""
    return [Mention(start=l.start, end=l.end, text=l.anchor, page_id=l.target_id) for l in passage.links if l.is_artist]


def read(title: str) -> list[Passage]:
    """The paragraphs of the page with a word of influence. The names of the linked artists are added to those of the
    corpus: the extractors of L1 find the names there."""
    passages = page_passages(title)
    corpus().names.update({p.page_id: p.title for p in passages})
    corpus().names.update({l.target_id: l.target for p in passages for l in p.links if l.is_artist})
    return passages


# The nodes: each one reads the state and returns what it changes

LINKER = """You link a song to the Wikipedia page of its artist. Choose the page of the artist (a musician or a band)
among the results of a search on Wikipedia: the track and the album tell apart artists with the same name."""

KNOWN = "OPTIONAL MATCH (a:Artist {page_id: $page_id}) RETURN a.shortdesc IS NOT NULL AS known"


class Choice(BaseModel):
    title: str = Field(description="the exact title of the page, as in the list, without its description")


def linker(state: State) -> dict:
    """Which Wikipedia page is the artist of the song? An LLM chooses among the results of a search."""
    song = state["song"]
    user = f"Song: {song.track!r} by {song.artist}, album {song.album!r}\n\n{search_wikipedia(song.artist)}"
    title = llm.structured([{"role": "system", "content": LINKER}, {"role": "user", "content": user}], Choice).title
    page = wikipedia.resolve([title])[title]
    return {"page": page, "known": run(KNOWN, page_id=page["page_id"])[0]["known"]}  # known: its page was read


def reader(state: State) -> dict:
    return {"passages": read(state["page"]["title"])}


def classifier(state: State) -> dict:
    model = extractors()[0]
    return {"by_classifier": [t for p in state["passages"] for t in model.extract(p, mentions(p))]}


def agent(state: State) -> dict:
    model = extractors()[1]
    with ThreadPoolExecutor(8) as pool:  # one agent per paragraph, 8 at a time
        found = list(pool.map(lambda p: model.extract(p, mentions(p)), state["passages"]))
    return {"by_agent": [t for triples in found for t in triples]}


VERIFIER = f"""You check one relation extracted from Wikipedia by another system: does the sentence state that the first
artist was influenced by the second? It is correct only if it does, following these guidelines.

{GUIDELINES}"""


class Verdict(BaseModel):
    reason: str
    correct: bool


def verifier(state: State) -> dict:
    """Checks every relation alone, with its own context: the sentence and the claim, not who found it or why."""
    names, subject = corpus().names, state["page"]["title"]

    def check(t: Triple) -> bool:
        user = f"Page of: {subject}\nSentence: {t.evidence}\nClaim: {names[t.head]} was influenced by {names[t.tail]}."
        return llm.structured([{"role": "system", "content": VERIFIER}, {"role": "user", "content": user}],
                              Verdict).correct

    found = unique(state["by_classifier"] + state["by_agent"])  # the same pair from both extractors: once
    with ThreadPoolExecutor(8) as pool:
        correct = list(pool.map(check, found))
    return {"verified": [t for t, ok in zip(found, correct) if ok]}


def review(state: State) -> dict:
    """A person approves the verified relations. The graph stops here (interrupt) and shows them; it goes on when it is
    resumed with the numbers of the approved ones: mas.invoke(Command(resume=[0, 2]), config)."""
    names = corpus().names
    approved = interrupt([f"{i}. {names[t.head]} was influenced by {names[t.tail]}: {t.evidence}"
                          for i, t in enumerate(state["verified"])])
    return {"approved": [state["verified"][i] for i in approved]}


def approve_all(state: State) -> dict:
    """Without review: everything the verifier accepted."""
    return {"approved": state["verified"]}


# Only new edges: an edge already in the graph keeps its evidence. chunks = []: no paragraph of the corpus
WRITE = """UNWIND $rows AS r
MERGE (a:Artist {page_id: r.head}) ON CREATE SET a.name = r.influenced
MERGE (b:Artist {page_id: r.tail}) ON CREATE SET b.name = r.influencer
MERGE (a)-[e:INFLUENCED_BY]->(b) ON CREATE SET e.evidence = [r.evidence], e.chunks = []"""


def writer(state: State) -> dict:
    """The only node that writes to the graph: the approved relations, then the page of the artist (now it is known)."""
    names = corpus().names
    run(WRITE, rows=[{"head": t.head, "tail": t.tail, "influenced": names[t.head], "influencer": names[t.tail],
                      "evidence": t.evidence} for t in state["approved"]])
    run("MERGE (a:Artist {page_id: $page_id}) SET a.name = $title, a.shortdesc = $shortdesc", **state["page"])
    return {}


FORGET = """MATCH (a:Artist {page_id: $page_id}) REMOVE a.shortdesc
WITH a MATCH (a)-[e:INFLUENCED_BY]-() WHERE size(e.chunks) = 0 DELETE e"""


def forget(title: str) -> None:
    """Removes what the writer added for an artist (its edges without a paragraph of the corpus, and its page):
    the artist is new again, to repeat the demo. Only for an artist whose page is not in the corpus."""
    run(FORGET, page_id=wikipedia.resolve([title])[title]["page_id"])


# The 8 most attested influences of x (more sentences = fewer IE errors), each with its 2 most attested influences
ROOTS = """MATCH (x:Artist {page_id: $page_id})-[e:INFLUENCED_BY]->(b:Artist)
WITH x, b, size(e.evidence) AS n ORDER BY n DESC LIMIT 8
RETURN b.name AS name, n, COLLECT {
    MATCH (b)-[f:INFLUENCED_BY]->(c:Artist) WHERE c <> x
    RETURN c.name ORDER BY size(f.evidence) DESC LIMIT 2
} AS older ORDER BY n DESC"""


def roots(state: State) -> dict:
    """The playlist "Roots of X": the artists who influenced X, each after two of its own influences
    (from the oldest to the newest)."""
    rows = run(ROOTS, page_id=state["page"]["page_id"])
    return {"roots": list(dict.fromkeys(name for r in rows for name in [*r["older"], r["name"]]))}


# The state is saved at every step (checkpointer) to resume after the interrupt: only our classes can be read back
SERDE = JsonPlusSerializer(allowed_msgpack_modules=[("lineage.schema", name)
                                                    for name in ("NowPlaying", "Passage", "Link", "Triple")])


def build_mas(review_by_human: bool = True):
    extractors()  # the models are loaded now, not by the two nodes that run in parallel
    graph = StateGraph(State)
    for node in [linker, reader, classifier, agent, verifier, writer, roots]:
        graph.add_node(node)
    graph.add_node("review", review if review_by_human else approve_all)
    graph.add_edge(START, "linker")
    graph.add_conditional_edges("linker", lambda state: "roots" if state["known"] else "reader", ["roots", "reader"])
    graph.add_edge("reader", "classifier")
    graph.add_edge("reader", "agent")
    graph.add_edge(["classifier", "agent"], "verifier")  # it waits for both
    graph.add_edge("verifier", "review")
    graph.add_edge("review", "writer")
    graph.add_edge("writer", "roots")
    graph.add_edge("roots", END)
    return graph.compile(checkpointer=InMemorySaver(serde=SERDE) if review_by_human else None)


# The same job with a single agent

SINGLE = f"""You add to a graph the influences of the artist of a song. Find the Wikipedia page of the artist
(search_wikipedia), read its paragraphs about influences (read_wikipedia), and propose all the influences they state
with one call to propose_relations: who influenced the artist and whom the artist influenced.
Use the exact Wikipedia titles. Then reply "done".

Skills: load the one that matches the task with load_skill.
{catalog()}"""


def single_agent():
    """One agent with tools, in one context: it finds the page, extracts the relations and checks its own work."""
    return build_agent([search_wikipedia, read_wikipedia, propose_relations, load_skill, run_script], SINGLE)


# The comparison: the same songs, the relations proposed for review against those of the strong LLM

SONGS = [  # (artist, track, the right page): artists linked in the corpus, without their page, so not "known"
    ("Little Richard", "Tutti Frutti", "Little Richard"), ("Aretha Franklin", "Respect", "Aretha Franklin"),
    ("Frank Zappa", "Peaches en Regalia", "Frank Zappa"), ("Johnny Cash", "Ring of Fire", "Johnny Cash"),
    ("Slayer", "Raining Blood", "Slayer"), ("Korn", "Freak on a Leash", "Korn"),
    ("Miles Davis", "So What", "Miles Davis"), ("Rush", "Tom Sawyer", "Rush (band)"), ("Jay-Z", "99 Problems", "Jay-Z"),
    ("Willie Nelson", "On the Road Again", "Willie Nelson"), ("Leonard Cohen", "Hallelujah", "Leonard Cohen"),
    ("Lady Gaga", "Bad Romance", "Lady Gaga"), ("Pantera", "Walk", "Pantera"),
    ("Taylor Swift", "Shake It Off", "Taylor Swift"), ("Paul Simon", "Graceland", "Paul Simon"),
    ("Dream Theater", "Pull Me Under", "Dream Theater"), ("Megadeth", "Symphony of Destruction", "Megadeth"),
    ("Journey", "Don't Stop Believin'", "Journey (band)"), ("Tom Waits", "Downtown Train", "Tom Waits"),
    ("Anthrax", "Madhouse", "Anthrax (American band)"),
]


def mas_tokens() -> int:
    return llm.tokens + extractors()[1].tokens


def compare(songs: list[tuple] = SONGS) -> None:
    """MAS and single agent on the same songs, one after the other (to count the tokens of each), up to the review:
    nothing is written to the graph. The GT: the strong LLM with the guidelines of L1 on the right page.
    -> data/agents/compare.jsonl, one row per song and system."""
    mas, single, gt = build_mas(), single_agent(), LLMRE(corpus(), prefix="GT")

    def one(artist: str, track: str, title: str) -> list[dict]:
        with ThreadPoolExecutor(8) as pool:
            found = pool.map(lambda p: gt.extract(p, mentions(p)), read(title))
            gold = [[t.head, t.tail] for triples in found for t in triples]
        song = NowPlaying(artist=artist, track=track)

        start, used = time.perf_counter(), mas_tokens()
        state = mas.invoke({"song": song}, {"configurable": {"thread_id": artist}})  # it stops at the review
        rows = [{"system": "MAS", "artist": artist, "right": state["page"]["title"] == title, "gold": gold,
                 "pairs": [[t.head, t.tail] for t in state["verified"]],
                 "tokens": mas_tokens() - used, "seconds": time.perf_counter() - start}]

        start = time.perf_counter()
        messages = single.invoke({"messages": [("user", f"Song: {track!r} by {artist}")]},
                                 {"recursion_limit": 100})["messages"]
        calls = [c for m in messages if m.type == "ai" for c in m.tool_calls]
        proposed = [r for c in calls if c["name"] == "propose_relations" for r in c["args"]["relations"]]
        pages = wikipedia.resolve(list({c[k] for c in proposed for k in ("influenced", "influencer")}))
        rows.append({"system": "single agent", "artist": artist, "gold": gold,
                     "right": any(c["args"]["title"] == title for c in calls if c["name"] == "read_wikipedia"),
                     "pairs": [[pages[c["influenced"]]["page_id"], pages[c["influencer"]]["page_id"]]
                               for c in proposed if c["influenced"] in pages and c["influencer"] in pages],
                     "tokens": tokens(messages), "seconds": time.perf_counter() - start})
        return rows

    rows = []
    for artist, track, title in tqdm(songs):
        try:
            rows += one(artist, track, title)
        except (BadRequestError, GraphRecursionError, APITimeoutError) as e:  # content filter, no stop, no answer
            print(f"{artist}: skipped ({type(e).__name__})")
    jsonl.write(COMPARE, rows)


def compare_report() -> None:
    rows = list(jsonl.read(COMPARE))
    print(f"{'':<14}{'right page':>11}{'P':>6}{'R':>6}{'F1':>6}{'relations':>11}{'tokens':>9}{'seconds':>9}"
          "   (per song)")
    for system in ("MAS", "single agent"):
        mine = [r for r in rows if r["system"] == system]
        m = micro([counts({tuple(p) for p in r["pairs"]}, {tuple(p) for p in r["gold"]}) for r in mine])
        n, right = len(mine), f"{sum(r['right'] for r in mine)}/{len(mine)}"
        print(f"{system:<14}{right:>11}{m['p']:6.2f}{m['r']:6.2f}{m['f1']:6.2f}"
              f"{sum(len(r['pairs']) for r in mine) / n:11.1f}{sum(r['tokens'] for r in mine) / n:9.0f}"
              f"{sum(r['seconds'] for r in mine) / n:9.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("artist", nargs="?")
    parser.add_argument("track", nargs="?", default="")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        compare()
        compare_report()
    else:
        state = build_mas(review_by_human=False).invoke({"song": NowPlaying(artist=args.artist, track=args.track)})
        print(f"{state['page']['title']}: {len(state.get('approved', []))} new relations\nRoots: {state['roots']}")


if __name__ == "__main__":
    main()
