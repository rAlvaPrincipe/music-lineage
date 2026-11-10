"""I contratti condivisi da tutte le fasi."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Link(BaseModel):
    start: int                     # offset nel testo del paragrafo
    end: int
    anchor: str
    target: str                    # titolo della pagina linkata (canonico, dopo i redirect)
    target_id: int | None = None   # page_id della pagina linkata
    is_artist: bool = False


class Page(BaseModel):
    page_id: int
    title: str
    url: str
    shortdesc: str = ""
    depth: int = 0                 # distanza dai seed nel crawl


class Passage(BaseModel):
    """Un paragrafo di prosa: unità di estrazione, di indicizzazione e di evidenza."""
    passage_id: str                # "<page_id>:<n>"
    page_id: int                   # l'artista di cui parla la pagina (soggetto)
    title: str
    section: str                   # es. "History > Formation"
    text: str
    links: list[Link] = Field(default_factory=list)


class Mention(BaseModel):
    start: int
    end: int
    text: str
    page_id: int
    source: str                    # link | propagated | subject | gliner


class Triple(BaseModel):
    """head INFLUENCED_BY tail."""
    head: int                      # page_id dell'artista influenzato
    tail: int                      # page_id dell'artista che influenza
    relation: str = "influenced_by"
    evidence: str = ""
    confidence: float | None = None


class Run(BaseModel):
    """Output di un estrattore su un paragrafo, con i costi."""
    passage_id: str
    method: str
    triples: list[Triple] = Field(default_factory=list)
    entities: list[int] | None = None   # artisti trovati (per valutare la NER)
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    extra: dict = Field(default_factory=dict)  # es. entità inventate, errori
