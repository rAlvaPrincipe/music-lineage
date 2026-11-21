"""NER: trovare nel testo le menzioni di artisti.

Ogni modello ha il metodo find(passage) -> list[Mention]. Il page_id resta None: lo riempie il linking.
GT: i link di Wikipedia (gold.py). Modelli: rules.py, gliner.py, bert.py, llm.py.
"""
import re

from ...schema import Mention

MODELS = ["rules", "gliner", "bert", "llm"]


def load_model(name: str, corpus, llm: str | None = None):
    if name == "links":                      # la GT stessa, usata dalla pipeline
        from .gold import LinksNER
        return LinksNER(corpus)
    if name == "rules":
        from .rules import GazetteerNER
        return GazetteerNER(corpus)
    if name == "gliner":
        from .gliner import GlinerNER
        return GlinerNER()
    if name == "bert":
        from .bert import BertNER
        return BertNER()
    if name == "llm":
        from .llm import LLMNER
        return LLMNER(llm)


def find_all(name: str, text: str):
    """Le occorrenze di name nel testo come parola intera."""
    return re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text)


def non_overlapping(spans: list[tuple[int, int, int | None]], text: str) -> list[Mention]:
    """(inizio, fine, page_id) -> menzioni senza sovrapposizioni: vince lo span più lungo."""
    kept = []
    for start, end, page_id in sorted(spans, key=lambda s: (s[0] - s[1], s[0])):
        if all(end <= s or start >= e for s, e, _ in kept):
            kept.append((start, end, page_id))
    return [Mention(start=s, end=e, text=text[s:e], page_id=p) for s, e, p in sorted(kept)]
