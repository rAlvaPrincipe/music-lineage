"""Evaluates a linking model on the GT and prints the comparison with all the models evaluated so far.

    python -m lineage.ie.linking.evaluate --model biencoder-zero-shot    (blink, biencoder, llm)

The models receive the paragraph without links and the GT mentions: they must find the right page.
Metric: accuracy, i.e. the share of mentions linked to the right page, on all of them and on the ambiguous ones.
"""
import argparse
import time

from openai import BadRequestError
from tqdm import tqdm

from ... import jsonl
from ...llm import tokens_used
from ...schema import Mention
from ..corpus import Corpus
from . import MODELS, load_model
from .gold import OUT


def run(model, gold: list[dict], corpus: Corpus) -> list[dict]:
    rows = []
    for row in tqdm(gold):
        passage = corpus.by_id[row["passage_id"]].model_copy(update={"links": []})  # the links would be the answer
        mentions = [Mention(start=m["start"], end=m["end"], text=m["text"]) for m in row["mentions"]]
        start, used = time.perf_counter(), tokens_used(model)
        try:
            predicted = model.link(passage, mentions)
        except BadRequestError as e:  # Azure's content filter blocks some paragraphs: no answer, it counts as an error
            if e.code != "content_filter":
                raise
            predicted = [None] * len(mentions)
        rows.append({"passage_id": row["passage_id"], "predicted": predicted,
                     "seconds": time.perf_counter() - start, "tokens": tokens_used(model) - used})
    return rows


def report(gold: list[dict]) -> None:
    true = {r["passage_id"]: r["mentions"] for r in gold}
    print(f"\n{'model':<24}{'accuracy':>10}{'ambiguous':>10}{'s/paragraph':>13}{'tokens/paragraph':>17}")
    for path in sorted(OUT.glob("pred_*.jsonl")):
        pred = [r for r in jsonl.read(path) if r["passage_id"] in true]
        results = [(page_id == m["page_id"], m["ambiguous"])
                   for r in pred for m, page_id in zip(true[r["passage_id"]], r["predicted"])]
        accuracy = sum(ok for ok, _ in results) / len(results)
        ambiguous = [ok for ok, amb in results if amb]
        accuracy_ambiguous = sum(ambiguous) / len(ambiguous) if ambiguous else 0.0
        seconds = sum(r["seconds"] for r in pred) / len(pred)
        tokens = sum(r["tokens"] for r in pred) / len(pred)
        print(f"{path.stem.removeprefix('pred_'):<24}{accuracy:10.2f}{accuracy_ambiguous:10.2f}{seconds:13.2f}{tokens:17.0f}")
    print(f"ambiguous mentions: {sum(m['ambiguous'] for ms in true.values() for m in ms)} of "
          f"{sum(len(ms) for ms in true.values())}")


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
