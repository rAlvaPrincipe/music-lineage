"""The data passed between the steps."""
from pydantic import BaseModel, Field


class Link(BaseModel):
    start: int                     # position in the paragraph text
    end: int
    anchor: str
    target: str                    # title of the linked page (canonical, after redirects)
    target_id: int | None = None   # page_id of the linked page
    is_artist: bool = False


class Page(BaseModel):
    page_id: int
    title: str
    url: str
    shortdesc: str = ""
    depth: int = 0                 # distance from the seeds in the crawl
    country: str = ""              # from the infobox, e.g. "United Kingdom"
    genres: list[str] = Field(default_factory=list)  # from the infobox: titles of the genre pages


class Passage(BaseModel):
    """A prose paragraph: the unit IE and RAG work on."""
    passage_id: str                # "<page_id>:<n>"
    page_id: int                   # the artist the page is about
    title: str
    section: str                   # e.g. "History > Formation"
    text: str
    links: list[Link] = Field(default_factory=list)


class Mention(BaseModel):
    """An artist mentioned in the text. Linking fills page_id (None = not linked yet)."""
    start: int
    end: int
    text: str
    page_id: int | None = None


class Triple(BaseModel):
    """head INFLUENCED_BY tail."""
    head: int                      # page_id of the influenced artist
    tail: int                      # page_id of the influencing artist
    relation: str = "influenced_by"
    evidence: str = ""             # the sentence that states it


class Hit(BaseModel):
    """A piece of context found by a retriever: a paragraph, a fact of the graph or a row of a query."""
    text: str
    chunk: str | None = None       # the paragraph it comes from (passage_id): the retrieval metrics count these
    score: float = 0.0             # the retriever's score: higher is better (scales differ between retrievers)


class NowPlaying(BaseModel):
    """The song being played: the event that starts the agents of L3 (from Spotify, or written by hand)."""
    artist: str
    track: str = ""
    album: str = ""
