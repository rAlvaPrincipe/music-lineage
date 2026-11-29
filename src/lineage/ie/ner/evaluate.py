"""Evaluates an NER model on the GT and prints the comparison with all the models evaluated so far.

    python -m lineage.ie.ner.evaluate --model rules       (or gliner, bert, llm)
    python -m lineage.ie.ner.evaluate --model llm --llm <model-name>

A mention is correct if it starts and ends exactly as in the GT.
"""
import argparse
import time

from openai import BadRequestError
from tqdm import tqdm

from ... import jsonl
from ...llm import tokens_used
from ...metrics import counts, micro
from ..corpus import Corpus
from . import MODELS, load_model
from .gold import OUT


def spans(mentions: list[dict]) -> set[tuple[int, int]]:
    return {(m["start"], m["end"]) for m in mentions}


def run(model, gold: list[dict], corpus: Corpus) -> list[dict]:
    rows = []
    for row in tqdm(gold):
        start, used = time.perf_counter(), tokens_used(model)
        try:
            mentions = model.find(corpus.by_id[row["passage_id"]])
        except BadRequestError as e:  # Azure's content filter blocks some paragraphs: no answer, it counts as an error
            if e.code != "content_filter":
                raise
            mentions = []
        rows.append({"passage_id": row["passage_id"], "mentions": [m.model_dump() for m in mentions],
                     "seconds": time.perf_counter() - start, "tokens": tokens_used(model) - used})
    return rows


def report(gold: list[dict]) -> None:
    true = {r["passage_id"]: spans(r["mentions"]) for r in gold}
    print(f"\n{'model':<24}{'P':>6}{'R':>6}{'F1':>6}{'s/paragraph':>13}{'tokens/paragraph':>17}")
    for path in sorted(OUT.glob("pred_*.jsonl")):
        pred = [r for r in jsonl.read(path) if r["passage_id"] in true]
        m = micro([counts(spans(r["mentions"]), true[r["passage_id"]]) for r in pred])
        seconds = sum(r["seconds"] for r in pred) / len(pred)
        tokens = sum(r["tokens"] for r in pred) / len(pred)
        print(f"{path.stem.removeprefix('pred_'):<24}{m['p']:6.2f}{m['r']:6.2f}{m['f1']:6.2f}{seconds:13.2f}{tokens:17.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--llm", help="LLM model (default: LLM_MODEL in .env)")
    args = parser.parse_args()

    corpus = Corpus()
    gold = list(jsonl.read(OUT / "gold.jsonl"))
    name = args.model + (f"__{args.llm.replace('/', '-')}" if args.llm else "")
    jsonl.write(OUT / f"pred_{name}.jsonl", run(load_model(args.model, corpus, args.llm), gold, corpus))
    report(gold)


if __name__ == "__main__":
    main()
