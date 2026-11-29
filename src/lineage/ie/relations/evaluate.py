"""Evaluates a relations model on the GT of the strong LLM and prints the comparison with the models evaluated so far.

    python -m lineage.ie.relations.evaluate --model rules      (classifier, llm, gollie, end2end)
    python -m lineage.ie.relations.evaluate --model llm --llm <model-name>

The models receive the mentions of the NER GT, except end2end, which finds the entities by itself.
A triple is correct if influenced and influencer match the GT, direction included.
"F1 undirected" ignores the direction: the difference tells how many errors are only about the direction.
The confidence interval (bootstrap) tells how far the differences between models can be trusted.
"""
import argparse
import time

from openai import BadRequestError
from tqdm import tqdm

from ... import jsonl
from ...llm import tokens_used
from ...metrics import bootstrap_f1, counts, micro
from ..corpus import Corpus
from ..ner.gold import LinksNER
from . import MODELS, load_model
from .gold import FILES, OUT


def run(model, gold: list[dict], corpus: Corpus) -> list[dict]:
    ner = LinksNER(corpus)
    rows = []
    for row in tqdm(gold):
        passage = corpus.by_id[row["passage_id"]]
        mentions = ner.find(passage)
        start, used = time.perf_counter(), tokens_used(model)
        try:
            triples = model.extract(passage, mentions)
        except BadRequestError as e:  # Azure's content filter blocks some paragraphs: no answer, it counts as an error
            if e.code != "content_filter":
                raise
            triples = []
        rows.append({"passage_id": row["passage_id"], "triples": [t.model_dump() for t in triples],
                     "seconds": time.perf_counter() - start, "tokens": tokens_used(model) - used})
    return rows


def pairs(triples: list[dict]) -> set[tuple[int, int]]:
    return {(t["head"], t["tail"]) for t in triples}


def report(gold: list[dict]) -> None:
    true = {r["passage_id"]: pairs(r["triples"]) for r in gold}
    print(f"\n{'model':<24}{'P':>6}{'R':>6}{'F1':>6}{'95% CI':>13}{'F1 undirected':>15}"
          f"{'s/paragraph':>13}{'tokens/paragraph':>17}")
    for path in sorted(OUT.glob("pred_*.jsonl")):
        pred = [r for r in jsonl.read(path) if r["passage_id"] in true]
        items = [counts(pairs(r["triples"]), true[r["passage_id"]]) for r in pred]
        undirected = [counts({frozenset(p) for p in pairs(r["triples"])}, {frozenset(p) for p in true[r["passage_id"]]})
                      for r in pred]
        m, (low, high) = micro(items), bootstrap_f1(items)
        seconds = sum(r["seconds"] for r in pred) / len(pred)
        tokens = sum(r["tokens"] for r in pred) / len(pred)
        print(f"{path.stem.removeprefix('pred_'):<24}{m['p']:6.2f}{m['r']:6.2f}{m['f1']:6.2f}"
              f"{f'{low:.2f}-{high:.2f}':>13}{micro(undirected)['f1']:15.2f}{seconds:13.2f}{tokens:17.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--llm", help="LLM model (default: LLM_MODEL in .env)")
    args = parser.parse_args()

    corpus = Corpus()
    gold = list(jsonl.read(FILES["test"]))
    name = args.model + (f"__{args.llm.replace('/', '-')}" if args.llm else "")
    jsonl.write(OUT / f"pred_{name}.jsonl", run(load_model(args.model, corpus, args.llm), gold, corpus))
    report(gold)


if __name__ == "__main__":
    main()
