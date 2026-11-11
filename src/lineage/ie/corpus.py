"""Il corpus prodotto dall'ingestion: pagine, paragrafi, nomi degli artisti, split train/test."""
import random
import re

from .. import jsonl
from ..config import PAGES, PASSAGES
from ..schema import Page, Passage

# Parole che segnalano una possibile relazione di influenza: servono solo a costruire il campione
TRIGGER = re.compile(r"\b(influen\w*|inspir\w*|cited|idol\w*|heroes|admir\w*|grew up listening)\b", re.IGNORECASE)


def short_title(title: str) -> str:
    """'Nirvana (band)' -> 'Nirvana'."""
    return re.sub(r"\s*\(.*\)$", "", title)


def split_of(page_id: int) -> str:
    """Una pagina è di test se page_id % 10 < 3 (circa il 30%). Lo split non cambia se il corpus cresce."""
    return "test" if page_id % 10 < 3 else "train"


class Corpus:
    def __init__(self):
        self.pages = {p.page_id: p for p in jsonl.load(PAGES, Page)}
        self.passages = jsonl.load(PASSAGES, Passage)
        self.by_id = {p.passage_id: p for p in self.passages}

        # Artisti noti: le pagine scaricate e le pagine linkate che sono artisti
        self.names = {}    # page_id -> titolo
        self.leads = {}    # page_id -> primo paragrafo (la descrizione dell'artista)
        for p in self.passages:
            self.leads.setdefault(p.page_id, p.text)
            for link in p.links:
                if link.is_artist:
                    self.names[link.target_id] = link.target
        for page in self.pages.values():
            self.names[page.page_id] = page.title
        self.artists = set(self.names)

    def passages_in(self, split: str) -> list[Passage]:
        return [p for p in self.passages if split_of(p.page_id) == split]

    def sample(self, split: str, n: int, seed: int = 0) -> list[Passage]:
        """n paragrafi che linkano almeno un artista. Metà contiene parole come "influenced" o "inspired":
        a caso, le relazioni di influenza sarebbero troppo rare per valutare."""
        pool = [p for p in self.passages_in(split) if any(link.is_artist for link in p.links)]
        with_trigger = [p for p in pool if TRIGGER.search(p.text)]
        without = [p for p in pool if not TRIGGER.search(p.text)]
        k = min(len(with_trigger), n // 2)
        rng = random.Random(seed)
        return rng.sample(with_trigger, k) + rng.sample(without, min(len(without), n - k))
