"""Metriche condivise: P/R/F1 su insiemi, intervalli bootstrap, percentili."""
from __future__ import annotations

import random
from collections.abc import Hashable, Sequence


def counts(pred: set[Hashable], gold: set[Hashable]) -> tuple[int, int, int]:
    """(tp, fp, fn) per un singolo item (es. un paragrafo)."""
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
    """IC 95% del micro-F1, ricampionando gli item (paragrafi) con reinserimento."""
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
