"""Linking GT: the mentions linked to artists that are in the knowledge base, with the right page.
During the evaluation the models receive the paragraph without links.

ambiguous: in the corpus the same anchor points to different pages (e.g. "Nirvana"). These are the hard cases.

    python -m lineage.ie.linking.gold      -> data/linking/gold.jsonl
"""
import argparse
from collections import defaultdict

from ... import jsonl
from ...config import DATA
from ..corpus import Corpus

OUT = DATA / "linking"


def build(corpus: Corpus, n: int) -> list[dict]:
    """The GT of n test paragraphs: one row {passage_id, mentions} per paragraph with at least one mention."""
    targets = defaultdict(set)  # anchor (lowercase) -> pages it points to in the corpus
    for p in corpus.passages:
        for link in p.links:
            if link.target_id is not None:
                targets[link.anchor.lower()].add(link.target_id)

    rows = []
    for p in corpus.sample("test", n):
        mentions = [{"start": link.start, "end": link.end, "text": link.anchor, "page_id": link.target_id,
                     "ambiguous": len(targets[link.anchor.lower()]) > 1}
                    for link in p.links if link.is_artist and link.target_id in corpus.pages]
        if mentions:
            rows.append({"passage_id": p.passage_id, "mentions": mentions})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=500, help="number of test paragraphs")
    args = parser.parse_args()

    rows = build(Corpus(), args.n)
    jsonl.write(OUT / "gold.jsonl", rows)
    print(f"{sum(len(r['mentions']) for r in rows)} mentions in {len(rows)} paragraphs -> {OUT / 'gold.jsonl'}")


if __name__ == "__main__":
    main()
