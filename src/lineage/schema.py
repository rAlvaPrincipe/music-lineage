"""I dati che passano tra le fasi."""
from pydantic import BaseModel, Field


class Link(BaseModel):
    start: int                     # posizione nel testo del paragrafo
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
    country: str = ""              # dall'infobox, es. "United Kingdom"
    genres: list[str] = Field(default_factory=list)  # dall'infobox: titoli delle pagine dei generi


class Passage(BaseModel):
    """Un paragrafo di prosa: l'unità su cui lavorano IE e RAG."""
    passage_id: str                # "<page_id>:<n>"
    page_id: int                   # l'artista di cui parla la pagina
    title: str
    section: str                   # es. "History > Formation"
    text: str
    links: list[Link] = Field(default_factory=list)


class Mention(BaseModel):
    """Un artista citato nel testo. page_id lo riempie il linking (None = non ancora collegato)."""
    start: int
    end: int
    text: str
    page_id: int | None = None


class Triple(BaseModel):
    """head INFLUENCED_BY tail."""
    head: int                      # page_id dell'artista influenzato
    tail: int                      # page_id dell'artista che influenza
    relation: str = "influenced_by"
    evidence: str = ""             # la frase che lo dice
