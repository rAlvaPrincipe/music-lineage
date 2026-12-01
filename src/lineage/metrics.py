"""Shared metrics: P/R/F1 on sets, bootstrap intervals, percentiles, ranking metrics of retrieval, a significance test."""
from __future__ import annotations

import math
import random
from collections.abc import Hashable, Sequence


def counts(pred: set[Hashable], gold: set[Hashable]) -> tuple[int, int, int]:
    """(tp, fp, fn) for a single item (e.g. a paragraph)."""
    tp = len(pred & gold)
    return tp, len(pred) - tp, len(gold) - tp


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def micro(items: Sequence[tuple[int, int, int]]) -> dict:
    tp, fp, fn = (sum(x[i] for x in items) for i in range(3))
    p, r, f = prf(tp, fp, fn)
    return {"p": p, "r": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def bootstrap_f1(items: Sequence[tuple[int, int, int]], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the micro-F1, resampling the items (paragraphs) with replacement."""
    if not items:
        return 0.0, 0.0
    rng = random.Random(seed)
    scores = sorted(micro([rng.choice(items) for _ in items])["f1"] for _ in range(n))
    return scores[int(0.025 * n)], scores[int(0.975 * n) - 1]


def percentile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))]


# Ranking metrics: ranked = what the retriever found, best first; relevant = what the GT says is right

def hit_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """1 if at least one relevant item is in the first k, otherwise 0."""
    return float(any(x in relevant for x in ranked[:k]))


def precision_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """The share of the first k that are relevant."""
    return sum(x in relevant for x in ranked[:k]) / k


def recall_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """The share of the relevant items that are in the first k."""
    return sum(x in relevant for x in ranked[:k]) / len(relevant)


def reciprocal_rank(ranked: Sequence, relevant: set) -> float:
    """1 / position of the first relevant item (0 if there is none). MRR is its mean on the questions."""
    return next((1 / i for i, x in enumerate(ranked, 1) if x in relevant), 0.0)


def ndcg_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """Like recall, but the lower a relevant item is, the less it counts (1 / log2(position + 1)).
    Divided by the best possible order: 1 = all the relevant items, at the top."""
    dcg = sum(1 / math.log2(i + 1) for i, x in enumerate(ranked[:k], 1) if x in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal


def randomization_test(x: Sequence[float], y: Sequence[float], n: int = 10000, seed: int = 0) -> float:
    """p-value of a paired randomization test: x and y are the scores of two systems on the same questions.
    If the systems were equivalent, swapping their two scores on a question would change nothing: how often do random
    swaps give a difference at least as large as the real one? Small p (< 0.05): the difference is not chance."""
    rng = random.Random(seed)
    diffs = [a - b for a, b in zip(x, y)]
    real = abs(sum(diffs))
    larger = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= real - 1e-9 for _ in range(n))
    return (larger + 1) / (n + 1)
