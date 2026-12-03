"""Text as tools: the paragraphs of the corpus (search_paragraphs) and the pages of Wikipedia (search_wikipedia,
read_wikipedia). page_passages is the code behind read_wikipedia, also used by the reader of the MAS."""
from functools import cache

from ..ie.pipeline import CUE
from ..ingestion import wikipedia
from ..ingestion.crawl import resolve_links
from ..ingestion.parse import passages
from ..schema import Passage


@cache
def retriever():
    """dense + the cross-encoder of L2, loaded the first time it is needed."""
    from ..rag.dense import Dense
    from ..rag.rerank import Rerank
    return Rerank(Dense())


def search_paragraphs(query: str) -> str:
    """Searches the Wikipedia paragraphs of the corpus by meaning, for facts that are not influences between
    artists: sound, members, history, records, events. Returns the 5 best paragraphs."""
    return "\n\n".join(hit.text for hit in retriever().retrieve(query, 5))


def search_wikipedia(query: str) -> str:
    """Searches Wikipedia: the titles of the first 8 pages, each with its short description."""
    found = wikipedia.call(action="query", list="search", srsearch=query, srlimit=8)["query"]["search"]
    pages = wikipedia.resolve([r["title"] for r in found])
    return "\n".join(f"{p['title']}: {p['shortdesc'] or 'no description'}" for p in pages.values())


def page_passages(title: str) -> list[Passage]:
    """The paragraphs of a Wikipedia page with a word of influence (the CUE of L1), with their links resolved."""
    page = wikipedia.resolve([title])[title]
    found = [p for p in passages(wikipedia.download(page["page_id"])["text"], page["page_id"], page["title"])
             if CUE.search(p.text)]
    resolve_links(found, {})  # every link gets its page_id and is_artist, as in the crawl of L1
    return found


def read_wikipedia(title: str) -> str:
    """The paragraphs of a Wikipedia page that talk about influences, each followed by the exact Wikipedia titles of
    the artists it links. `title` is the exact title of the page."""
    return "\n\n".join(f"{p.text}\nArtists linked: {'; '.join(sorted({l.target for l in p.links if l.is_artist}))}"
                       for p in page_passages(title)) or "No paragraph about influences."
