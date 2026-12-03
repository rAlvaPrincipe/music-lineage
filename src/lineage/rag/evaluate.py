"""Evaluates the retrievers on the questions of gold.py and prints the comparison.

    python -m lineage.rag.evaluate retrieve --retriever bm25   -> data/rag/retrieved_bm25.jsonl (the context of every question)
    python -m lineage.rag.evaluate answer --retriever bm25     -> data/rag/answers_bm25.jsonl   (LLM answer + judge)
    python -m lineage.rag.evaluate answer --retriever none     the LLM alone, without context
    python -m lineage.rag.evaluate report                      the tables of the evaluations already run

Retrieval, on the first K paragraphs (the relevant ones are those of the GT): Hit, P, R, MRR, nDCG.
Answer: P/R/F1 on the artists it names (not for the "text" questions), ROUGE-L, BERTScore and the judge (1-5).
Fusion, on the rankings already saved: complementarity, the weight of RRF, significance (fusion_report).
"""
import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor

from openai import BadRequestError
from pydantic import ValidationError
from tqdm import tqdm

from .. import jsonl
from ..ie.corpus import Corpus
from ..ie.linking.dictionary import Dictionary
from ..llm import tokens_used
from ..metrics import (counts, hit_at_k, ndcg_at_k, precision_at_k, prf, randomization_test, recall_at_k,
                       reciprocal_rank)
from ..schema import Hit
from . import RETRIEVERS, load_retriever
from .fusion import rrf
from .generate import Answer, Generator, context
from .gold import OUT, QUESTIONS, TYPES
from .judge import Judge, bertscore, rouge_l

K = 10       # the retrieval metrics look at the first K paragraphs
POOL = 50    # hits saved for every question: the answer uses the ones that fit in the context (generate.BUDGET)
WORKERS = 32  # questions answered at the same time (the LLM calls mostly wait for the network); fewer if error 429
NO_RANKING = ["text2cypher", "graph+dense"]  # their hits are not one ranking of paragraphs: no retrieval metrics


def retrieve(retriever, questions: list[dict]) -> list[dict]:
    rows = []
    for q in tqdm(questions):
        start, used = time.perf_counter(), tokens_used(retriever)
        try:
            hits = retriever.retrieve(q["question"], POOL)
        except BadRequestError as e:  # Azure's content filter (dense-hyde, text2cypher): no context
            if e.code != "content_filter":
                raise
            hits = []
        rows.append({"id": q["id"], "hits": [h.model_dump() for h in hits],
                     "seconds": time.perf_counter() - start, "tokens": tokens_used(retriever) - used})
    return rows


def pages(dictionary: Dictionary, names: list[str]) -> list[int]:
    """The artists named in an answer -> their pages: for each name, the page it points to most often."""
    found = [dictionary.candidates(name, k=1) for name in names]
    return sorted({p[0] for p in found if p})


def answer(rows: list[dict] | None, questions: list[dict], corpus: Corpus, generator: Generator,
           judge: Judge) -> list[dict]:
    """rows: the output of retrieve(); None for the LLM alone."""
    hits = {r["id"]: [Hit(**h) for h in r["hits"]] for r in rows or []}
    dictionary = Dictionary(corpus, kb=corpus.artists)  # all the known artists

    def one(q: dict) -> dict:
        found = None if rows is None else hits[q["id"]]
        start = time.perf_counter()
        try:
            a = generator.answer(q["question"], found)
        except (BadRequestError, ValidationError) as e:  # Azure's content filter or an invalid answer: no answer
            if isinstance(e, BadRequestError) and e.code != "content_filter":
                raise
            a = Answer(answer="", artists=[])
        seconds = time.perf_counter() - start
        shown = "" if found is None else "\n\n".join(h.text for h in context(found))  # what the generator read
        try:
            j = judge.judge(q["question"], q["reference"], shown, a.answer).model_dump()
        except (BadRequestError, ValidationError) as e:
            if isinstance(e, BadRequestError) and e.code != "content_filter":
                raise
            j = {"correctness": None, "faithfulness": None, "relevance": None, "reason": "not judged"}
        return {"id": q["id"], "answer": a.answer, "artists": pages(dictionary, a.artists), **j,
                "faithfulness": None if found is None else j["faithfulness"], "seconds": seconds}

    used = generator.llm.tokens
    with ThreadPoolExecutor(WORKERS) as pool:
        out = list(tqdm(pool.map(one, questions), total=len(questions)))
    tokens = (generator.llm.tokens - used) / len(questions)  # with parallel calls only the average is exact
    references = [q["reference"] for q in questions]
    for row, reference, f1 in zip(out, references, bertscore([r["answer"] for r in out], references)):
        row.update(rouge_l=rouge_l(row["answer"], reference), bertscore=f1, tokens=tokens)
    return out


def run_retrieval(name: str, retriever, questions: list[dict]) -> None:
    jsonl.write(OUT / f"retrieved_{name}.jsonl", retrieve(retriever, questions))


def run_answers(name: str, questions: list[dict], corpus: Corpus, generator: Generator, judge: Judge) -> None:
    rows = None if name == "none" else list(jsonl.read(OUT / f"retrieved_{name}.jsonl"))
    jsonl.write(OUT / f"answers_{name}.jsonl", answer(rows, questions, corpus, generator, judge))


# The scores of every question, then their means

def ranked(row: dict) -> list[str]:
    """The paragraphs of the hits, in order and without repetitions (one paragraph can give several facts)."""
    return list(dict.fromkeys(h["chunk"] for h in row["hits"] if h["chunk"]))


def ranking_scores(found: list[str], q: dict) -> dict:
    relevant = set(q["chunks"])
    return {f"Hit@{K}": hit_at_k(found, relevant, K), f"P@{K}": precision_at_k(found, relevant, K),
            f"R@{K}": recall_at_k(found, relevant, K), "MRR": reciprocal_rank(found, relevant),
            f"nDCG@{K}": ndcg_at_k(found, relevant, K)}


def retrieval_scores(row: dict, q: dict) -> dict:
    return ranking_scores(ranked(row), q)


def answer_scores(row: dict, q: dict) -> dict:
    p, r, f1 = prf(*counts(set(row["artists"]), set(q["answers"]))) if q["answers"] else (None, None, None)
    return {"P": p, "R": r, "F1": f1, "ROUGE-L": row["rouge_l"], "BERTScore": row["bertscore"],
            "correct": row["correctness"], "faithful": row["faithfulness"], "relevant": row["relevance"]}


def scores(questions: list[dict], kind: str) -> dict[str, list[dict]]:
    """retriever -> the scores of each question, from the files already written (kind: retrieved or answers)."""
    by_id = {q["id"]: q for q in questions}
    score = retrieval_scores if kind == "retrieved" else answer_scores
    results = {}
    for name in ["none", *RETRIEVERS, "agent"]:  # agent: the agentic RAG of L3 (agents/rag.py)
        path = OUT / f"{kind}_{name}.jsonl"
        if path.exists():
            rows = [r for r in jsonl.read(path) if r["id"] in by_id]
            no_ranking = kind == "retrieved" and name in NO_RANKING
            results[name] = [{**{m: None if no_ranking else v for m, v in score(r, by_id[r["id"]]).items()},
                              "s/question": r["seconds"], "tokens/question": r["tokens"],
                              "type": by_id[r["id"]]["type"]} for r in rows]
    return results


def mean(values) -> float:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def cell(value: float, width: int = 10, digits: int = 2) -> str:
    return f"{'—':>{width}}" if value != value else f"{value:{width}.{digits}f}"  # value != value: NaN


def report(questions: list[dict], kind: str = "retrieved", by: str = f"R@{K}") -> None:
    """The table of the evaluations already run (kind: retrieved or answers), then the `by` column by question type."""
    results = scores(questions, kind)
    if not results:
        print(f"no {kind} evaluation yet")
        return
    metrics = [m for m in next(iter(results.values()))[0] if m != "type"]
    print(f"\n{'retriever':<15}" + "".join(f"{m:>{max(10, len(m) + 2)}}" for m in metrics))
    for name, rows in results.items():
        print(f"{name:<15}" + "".join(cell(mean(r[m] for r in rows), max(10, len(m) + 2), 0 if m == "tokens/question" else 2)
                                      for m in metrics))
    print(f"\n{by} by type of question\n{'retriever':<15}" + "".join(f"{t:>13}" for t in TYPES))
    for name, rows in results.items():
        print(f"{name:<15}" + "".join(cell(mean(r[by] for r in rows if r["type"] == t), 13) for t in TYPES))


def heatmap(questions: list[dict], kind: str = "answers", by: str = "correct") -> None:
    """The `by` column for every retriever and question type, as a picture: green is better."""
    import matplotlib.pyplot as plt
    results = scores(questions, kind)
    if not results:
        print(f"no {kind} evaluation yet")
        return
    grid = [[mean(r[by] for r in rows if r["type"] == t) for t in TYPES] for rows in results.values()]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(grid) + 1.2))
    ax.imshow(grid, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(TYPES)), TYPES)
    ax.set_yticks(range(len(grid)), list(results))
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            ax.text(j, i, "—" if value != value else f"{value:.2f}", ha="center", va="center")
    ax.set_title(f"{by} ({kind})")
    plt.show()


# Fusion, on the rankings already saved: is it worth merging two retrievers, and with which weight?

WEIGHTS = [w / 10 for w in range(11)]  # the weight of the second retriever: 0 = the first alone, 1 = the second alone


def rankings(name: str) -> dict[str, list[str]]:
    """The saved ranking of a retriever: question id -> its paragraphs, best first."""
    return {r["id"]: ranked(r) for r in jsonl.read(OUT / f"retrieved_{name}.jsonl")}


def fuse(a: dict, b: dict, weight: float) -> dict[str, list[str]]:
    """Two saved rankings merged with RRF: b weighs `weight`, a weighs 1 - weight."""
    return {i: list(rrf([a[i], b[i]], [1 - weight, weight])) for i in a}


def mean_score(questions: list[dict], ranking: dict, metric: str = f"nDCG@{K}") -> float:
    return mean(ranking_scores(ranking[q["id"]], q)[metric] for q in questions)


def complementarity(questions: list[dict], a: str, b: str) -> tuple[int, int, int]:
    """The relevant paragraphs in the first K: found only by a, by both, only by b. Fusion can add only the last."""
    ra, rb = rankings(a), rankings(b)
    only_a = both = only_b = 0
    for q in questions:
        relevant = set(q["chunks"])
        x, y = set(ra[q["id"]][:K]) & relevant, set(rb[q["id"]][:K]) & relevant
        only_a, both, only_b = only_a + len(x - y), both + len(x & y), only_b + len(y - x)
    return only_a, both, only_b


def cross_validate(questions: list[dict], a: dict, b: dict, parts: int = 5) -> tuple[dict, list[float]]:
    """For each part of the questions, the weight of b that is best on the other parts: chosen and measured on the
    same questions, a weight looks better than it is. -> (the fused ranking of every question, the weights chosen)."""
    rng = random.Random(0)
    shuffled = sorted(questions, key=lambda q: (q["type"], rng.random()))  # every part gets all the types
    fused, weights = {}, []
    for part in range(parts):
        train = [q for i, q in enumerate(shuffled) if i % parts != part]
        test = {q["id"] for i, q in enumerate(shuffled) if i % parts == part}
        weight = max(WEIGHTS, key=lambda w: mean_score(train, fuse(a, b, w)))
        weights.append(weight)
        fused.update({i: r for i, r in fuse(a, b, weight).items() if i in test})
    return fused, weights


def fusion_plot(questions: list[dict], a: str, others: list[str], metric: str = f"nDCG@{K}") -> None:
    """The metric of a merged with each of the others, as the weight of the other goes from 0 to 1."""
    import matplotlib.pyplot as plt
    ra = rankings(a)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for b in others:
        rb = rankings(b)
        ax.plot(WEIGHTS, [mean_score(questions, fuse(ra, rb, w), metric) for w in WEIGHTS], marker="o", label=f"{a} + {b}")
    ax.set_xlabel(f"weight of the other retriever (0: {a} alone, 1: the other alone)")
    ax.set_ylabel(metric)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.show()


def fusion_report(questions: list[dict], a: str, b: str) -> None:
    """a and b merged with RRF, 1:1 and with the weight chosen by cross-validation, compared with a question by
    question: how many questions get better or worse (R@K), and the p of a paired randomization test."""
    ra, rb = rankings(a), rankings(b)
    only_a, both, only_b = complementarity(questions, a, b)
    print(f"relevant paragraphs in the first {K}: only {a} {only_a} · both {both} · only {b} {only_b}")
    tuned, weights = cross_validate(questions, ra, rb)
    print(f"weight of {b} chosen on each part of the questions: {weights}")
    systems = {a: ra, b: rb, f"{a}+{b} 1:1": fuse(ra, rb, 0.5), f"{a}+{b} chosen": tuned}
    columns = [f"R@{K}", f"nDCG@{K}", "MRR"]
    base = [ranking_scores(ra[q["id"]], q)[f"R@{K}"] for q in questions]
    print(f"\n{'':<20}" + "".join(f"{c:>9}" for c in columns) + f"   vs {a} (R@{K}): better / worse, p")
    for name, ranking in systems.items():
        s = [ranking_scores(ranking[q["id"]], q) for q in questions]
        line = f"{name:<20}" + "".join(f"{mean(x[c] for x in s):9.3f}" for c in columns)
        if name != a:
            r = [x[f"R@{K}"] for x in s]
            p = randomization_test(r, base)
            line += (f"   +{sum(x > y for x, y in zip(r, base))} / -{sum(x < y for x, y in zip(r, base))}, "
                     + (f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"))
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["retrieve", "answer", "report"])
    parser.add_argument("--retriever", choices=["none", *RETRIEVERS])
    parser.add_argument("--llm", help="LLM model (default: LLM_MODEL in .env)")
    args = parser.parse_args()

    questions = list(jsonl.read(QUESTIONS))
    if args.step == "retrieve":
        run_retrieval(args.retriever, load_retriever(args.retriever, Corpus(), args.llm), questions)
    elif args.step == "answer":
        run_answers(args.retriever, questions, Corpus(), Generator(args.llm), Judge())
    report(questions, "retrieved")
    report(questions, "answers", "correct")


if __name__ == "__main__":
    main()
