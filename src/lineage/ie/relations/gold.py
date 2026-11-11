"""GT delle relazioni: un LLM forte (GT_MODEL in .env) con le stesse linee guida dei modelli valutati.
Le entità sono quelle della GT della NER (link di Wikipedia).

    python -m lineage.ie.relations.gold test     -> data/relations/gold.jsonl  (paragrafi di test)
    python -m lineage.ie.relations.gold train    -> data/relations/train.jsonl (per addestrare classifier.py)
    python -m lineage.ie.relations.gold audit    -> data/relations/audit.csv   (50 paragrafi da verificare a mano)

Si può interrompere e rilanciare: i paragrafi già annotati vengono saltati.
"""
import argparse
import csv
import random

from tqdm import tqdm

from ... import jsonl
from ...config import DATA
from ..corpus import Corpus
from ..ner.gold import LinksNER
from .llm import LLMRE

OUT = DATA / "relations"
FILES = {"test": OUT / "gold.jsonl", "train": OUT / "train.jsonl"}
SIZES = {"test": 300, "train": 1000}


def annotate(corpus: Corpus, split: str) -> None:
    path = FILES[split]
    done = {r["passage_id"] for r in jsonl.read(path)} if path.exists() else set()
    ner, gt = LinksNER(corpus), LLMRE(corpus, prefix="GT")
    for passage in tqdm(corpus.sample(split, SIZES[split]), desc=f"GT con {gt.llm.model}"):
        if passage.passage_id not in done:
            triples = gt.extract(passage, ner.find(passage))
            jsonl.append(path, {"passage_id": passage.passage_id, "triples": [t.model_dump() for t in triples]})
    print(f"-> {path} (spesi ${gt.llm.cost:.2f})")


def audit(corpus: Corpus) -> None:
    """Un campione della GT da controllare a mano: per ogni tripla, ok = y/n.
    Le righe con influenced vuoto sono paragrafi senza relazioni: annota quelle mancanti."""
    rows = list(jsonl.read(FILES["test"]))
    with open(OUT / "audit.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["passage_id", "text", "influenced", "influencer", "evidence", "ok"])
        for row in random.Random(0).sample(rows, min(50, len(rows))):
            text = corpus.by_id[row["passage_id"]].text
            for t in row["triples"] or [{"head": None, "tail": None, "evidence": ""}]:
                writer.writerow([row["passage_id"], text, corpus.names.get(t["head"], ""),
                                 corpus.names.get(t["tail"], ""), t["evidence"], ""])
    print(f"-> {OUT / 'audit.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["test", "train", "audit"])
    args = parser.parse_args()
    corpus = Corpus()
    if args.command == "audit":
        audit(corpus)
    else:
        annotate(corpus, args.command)


if __name__ == "__main__":
    main()
