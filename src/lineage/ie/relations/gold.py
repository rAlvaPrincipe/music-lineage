"""Relations GT: a strong LLM (GT_MODEL in .env) with the same guidelines as the evaluated models.
The entities are those of the NER GT (Wikipedia links).

    python -m lineage.ie.relations.gold test     -> data/relations/gold.jsonl  (test paragraphs)
    python -m lineage.ie.relations.gold train    -> data/relations/train.jsonl (to train classifier.py)
    python -m lineage.ie.relations.gold audit    -> data/relations/audit.csv   (50 paragraphs to check by hand)

It can be stopped and run again: the paragraphs already annotated are skipped.
"""
import argparse
import csv
import random

from openai import BadRequestError
from tqdm import tqdm

from ... import jsonl
from ...config import DATA
from ..corpus import Corpus
from ..ner.gold import LinksNER
from .llm import LLMRE

OUT = DATA / "relations"
FILES = {"test": OUT / "gold.jsonl", "train": OUT / "train.jsonl"}
SIZES = {"test": 500, "train": 2000}


def annotate(corpus: Corpus, split: str) -> None:
    path = FILES[split]
    done = {r["passage_id"] for r in jsonl.read(path)} if path.exists() else set()
    ner, gt = LinksNER(corpus), LLMRE(corpus, prefix="GT")
    for passage in tqdm(corpus.sample(split, SIZES[split]), desc=f"GT with {gt.llm.model}"):
        if passage.passage_id not in done:
            try:
                triples = gt.extract(passage, ner.find(passage))
            except BadRequestError as e:  # Azure's content filter blocks some paragraphs (e.g. nudity): skip them
                if e.code != "content_filter":
                    raise
                print(f"skipped {passage.passage_id}: blocked by the content filter")
                continue
            jsonl.append(path, {"passage_id": passage.passage_id, "triples": [t.model_dump() for t in triples]})
    print(f"-> {path} ({gt.llm.tokens} tokens)")


def audit(corpus: Corpus) -> None:
    """A sample of the GT to check by hand: for every triple, ok = y/n.
    The rows with an empty influenced are paragraphs without relations: add the missing ones."""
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
