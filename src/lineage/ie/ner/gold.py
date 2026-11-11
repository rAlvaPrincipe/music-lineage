"""GT della NER: le menzioni di artisti ricavate dai link di Wikipedia.

Wikipedia linka di solito solo la prima menzione di un artista, quindi la GT contiene:
  1. i link verso artisti;
  2. le stesse ancore ripetute più avanti nella pagina;
  3. il nome dell'artista di cui parla la pagina ("Radiohead", oppure "Yorke" nella pagina di Thom Yorke).
Limite: un artista che nella pagina non è mai linkato non è nella GT.

    python -m lineage.ie.ner.gold      -> data/ner/gold.jsonl
"""
import argparse
import re
from collections import defaultdict

from ... import jsonl
from ...config import DATA
from ..corpus import Corpus, short_title
from . import find_all, non_overlapping

OUT = DATA / "ner"
GROUP = re.compile(r"\b(band|group|duo|trio|orchestra)\b", re.IGNORECASE)


class LinksNER:
    """Le menzioni ricavate dai link, già con il page_id. È la GT della NER e l'input "perfetto"
    per valutare linking e relazioni senza gli errori della NER."""

    def __init__(self, corpus: Corpus):
        self.aliases = defaultdict(dict)  # page_id -> {nome nel testo: page_id dell'artista}
        for p in corpus.passages:
            for link in p.links:
                if link.is_artist and link.target_id != p.page_id:
                    self.aliases[p.page_id].setdefault(link.anchor, link.target_id)
        for page in corpus.pages.values():  # il soggetto della pagina
            name = short_title(page.title)
            names = {name, name.removeprefix("The ")}
            if " " in name and not GROUP.search(page.shortdesc):
                names.add(name.split()[-1])  # il cognome: "Yorke" per Thom Yorke
            for n in names:
                self.aliases[page.page_id][n] = page.page_id

    def find(self, passage):
        spans = [(link.start, link.end, link.target_id) for link in passage.links if link.is_artist]
        for name, page_id in self.aliases[passage.page_id].items():
            spans += [(m.start(), m.end(), page_id) for m in find_all(name, passage.text)]
        return non_overlapping(spans, passage.text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=300, help="numero di paragrafi di test")
    args = parser.parse_args()

    corpus = Corpus()
    ner = LinksNER(corpus)
    rows = [{"passage_id": p.passage_id, "mentions": [m.model_dump() for m in ner.find(p)]}
            for p in corpus.sample("test", args.n)]
    jsonl.write(OUT / "gold.jsonl", rows)
    print(f"{len(rows)} paragrafi -> {OUT / 'gold.jsonl'}")


if __name__ == "__main__":
    main()
