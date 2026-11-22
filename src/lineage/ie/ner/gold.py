"""NER GT: the artist mentions obtained from the Wikipedia links.

Wikipedia usually links only the first mention of an artist, so the GT contains:
  1. the links to artists;
  2. the same anchors repeated later in the page;
  3. the name of the artist the page is about ("Radiohead", or "Yorke" in the page of Thom Yorke).
Limit: an artist that is never linked in the page is not in the GT.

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
    """The mentions obtained from the links, already with their page_id. It is the NER GT and the "perfect" input
    to evaluate linking and relations without the NER errors."""

    def __init__(self, corpus: Corpus):
        self.aliases = defaultdict(dict)  # page_id -> {name in the text: page_id of the artist}
        for p in corpus.passages:
            for link in p.links:
                if link.is_artist and link.target_id != p.page_id:
                    self.aliases[p.page_id].setdefault(link.anchor, link.target_id)
        for page in corpus.pages.values():  # the subject of the page
            name = short_title(page.title)
            names = {name, name.removeprefix("The ")}
            if " " in name and not GROUP.search(page.shortdesc):
                names.add(name.split()[-1])  # the surname: "Yorke" for Thom Yorke
            for n in names:
                self.aliases[page.page_id][n] = page.page_id

    def find(self, passage):
        spans = [(link.start, link.end, link.target_id) for link in passage.links if link.is_artist]
        for name, page_id in self.aliases[passage.page_id].items():
            spans += [(m.start(), m.end(), page_id) for m in find_all(name, passage.text)]
        return non_overlapping(spans, passage.text)


def build(corpus: Corpus, n: int) -> list[dict]:
    """The GT of n test paragraphs: one row {passage_id, mentions} per paragraph."""
    ner = LinksNER(corpus)
    return [{"passage_id": p.passage_id, "mentions": [m.model_dump() for m in ner.find(p)]}
            for p in corpus.sample("test", n)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=300, help="number of test paragraphs")
    args = parser.parse_args()

    rows = build(Corpus(), args.n)
    jsonl.write(OUT / "gold.jsonl", rows)
    print(f"{len(rows)} paragraphs -> {OUT / 'gold.jsonl'}")


if __name__ == "__main__":
    main()
