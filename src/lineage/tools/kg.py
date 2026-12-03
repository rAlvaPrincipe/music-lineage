"""The graph of L1 as tools. They return short text, ready to read: the agent sees only what they return.

The artists are named by their exact name in the graph, the Wikipedia title ("Nirvana (band)"): search_artist finds it.
propose_relations does not write to the graph: it adds the proposals to a queue, which someone reviews.
"""
import textwrap

from pydantic import BaseModel, Field

from .. import jsonl
from ..config import DATA
from ..ingestion import wikipedia
from ..kg.db import run
from ..rag.sparse import words

PROPOSALS = DATA / "agents" / "proposals.jsonl"  # the queue of the influences proposed by the agents

SEARCH = """CALL db.index.fulltext.queryNodes('artist_name', $words, {limit: 5}) YIELD node
RETURN node.name AS name, node.shortdesc AS shortdesc, node.country AS country"""

# Both directions: startNode(e) = a means that a is the influenced one
INFLUENCES = """MATCH (a:Artist {name: $name})-[e:INFLUENCED_BY]-(b:Artist)
RETURN startNode(e) = a AS influenced, b.name AS name, b.country AS country, e.evidence[0] AS evidence
ORDER BY size(e.evidence) DESC"""

PATH = """MATCH (a:Artist {name: $influenced}), (b:Artist {name: $influencer}),
      p = shortestPath((a)-[:INFLUENCED_BY*..6]->(b))
RETURN [n IN nodes(p) | n.name] AS names, [e IN relationships(p) | e.evidence[0]] AS evidence"""


def short(text: str, width: int = 200) -> str:
    return textwrap.shorten(text, width, placeholder=" ...")


def search_artist(name: str) -> str:
    """Finds artists in the graph by name: up to 5 exact names, with description and country.
    The other tools want the exact name."""
    rows = run(SEARCH, words=words(name))
    return "\n".join(f"{r['name']}: {r['shortdesc'] or 'artist'} ({r['country'] or 'country unknown'})"
                     for r in rows) or f"No artist named like {name!r} in the graph."


def get_influences(artist: str, limit: int = 20) -> str:
    """The influences of an artist in the graph, each with the Wikipedia sentence that states it: the artists who
    influenced it and the artists it influenced, the first `limit` of each (the most attested first)."""
    rows = run(INFLUENCES, name=artist)
    if not rows:
        return f"{artist!r} has no influences in the graph, or it is not an exact name (see search_artist)."
    lines = []
    for influenced, title in [(True, f"{artist} was influenced by"), (False, f"{artist} influenced")]:
        found = [r for r in rows if r["influenced"] == influenced]
        lines.append(f"{title} ({len(found)} artists):")
        lines += [f"- {r['name']} ({r['country'] or '?'}): {short(r['evidence'])}" for r in found[:limit]]
    return "\n".join(lines)


def influence_path(influenced: str, influencer: str) -> str:
    """The shortest chain of influences from influencer to influenced: influenced was influenced by A, A was
    influenced by B, ..., by influencer. Each step with its Wikipedia sentence."""
    rows = run(PATH, influenced=influenced, influencer=influencer)
    if not rows:
        return f"No chain of influences from {influencer} to {influenced} in the graph."
    names, evidence = rows[0]["names"], rows[0]["evidence"]
    return "\n".join(f"{a} was influenced by {b}: {short(e)}" for a, b, e in zip(names, names[1:], evidence))


class Influence(BaseModel):
    influenced: str
    influencer: str
    evidence: str = Field(description="the sentence that states it, copied from the text")


def propose_relations(relations: list[Influence]) -> str:
    """Proposes new influences for the graph, all in one call: in each one, influenced was influenced by influencer,
    as the evidence states. The artists are Wikipedia titles. It does not write to the graph: the proposals wait
    for a review."""
    pages = wikipedia.resolve([name for r in relations for name in (r.influenced, r.influencer)])  # -> page ids
    for r in relations:
        if r.influenced in pages and r.influencer in pages:
            jsonl.append(PROPOSALS, {"head": pages[r.influenced]["page_id"], "tail": pages[r.influencer]["page_id"],
                                     **r.model_dump()})
    missing = {name for r in relations for name in (r.influenced, r.influencer)} - set(pages)
    skipped = f" Not Wikipedia titles, skipped: {sorted(missing)}" if missing else ""
    return "Proposed: they wait for a review." + skipped
