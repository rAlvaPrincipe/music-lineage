"""GT del linking: le menzioni linkate ad artisti che sono nel knowledge base, con la pagina giusta.
Durante la valutazione i modelli ricevono il paragrafo senza link.

ambiguous: nel corpus la stessa ancora punta a pagine diverse (es. "Nirvana"). Sono i casi difficili.

    python -m lineage.ie.linking.gold      -> data/linking/gold.jsonl
"""
import argparse
from collections import defaultdict

from ... import jsonl
from ...config import DATA
from ..corpus import Corpus

OUT = DATA / "linking"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=300, help="numero di paragrafi di test")
    args = parser.parse_args()

    corpus = Corpus()
    targets = defaultdict(set)  # ancora (minuscolo) -> pagine a cui punta nel corpus
    for p in corpus.passages:
        for link in p.links:
            if link.target_id is not None:
                targets[link.anchor.lower()].add(link.target_id)

    rows = []
    for p in corpus.sample("test", args.n):
        mentions = [{"start": link.start, "end": link.end, "text": link.anchor, "page_id": link.target_id,
                     "ambiguous": len(targets[link.anchor.lower()]) > 1}
                    for link in p.links if link.is_artist and link.target_id in corpus.pages]
        if mentions:
            rows.append({"passage_id": p.passage_id, "mentions": mentions})
    jsonl.write(OUT / "gold.jsonl", rows)
    print(f"{sum(len(r['mentions']) for r in rows)} menzioni in {len(rows)} paragrafi -> {OUT / 'gold.jsonl'}")


if __name__ == "__main__":
    main()
