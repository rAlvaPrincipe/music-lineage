"""NER: find the mentions of artists in the text.

Every model has the method find(passage) -> list[Mention]. The page_id stays None: linking fills it.
GT: the Wikipedia links (gold.py). Models: rules.py, gliner.py, bert.py, llm.py.
"""
import re

from ...schema import Mention

MODELS = ["rules", "gliner", "bert", "llm"]


def load_model(name: str, corpus, llm: str | None = None):
    if name == "links":                      # the GT itself, used by the pipeline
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
    """The occurrences of name in the text as a whole word."""
    return re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text)


def non_overlapping(spans: list[tuple[int, int, int | None]], text: str) -> list[Mention]:
    """(start, end, page_id) -> mentions without overlaps: the longest span wins."""
    kept = []
    for start, end, page_id in sorted(spans, key=lambda s: (s[0] - s[1], s[0])):
        if all(end <= s or start >= e for s, e, _ in kept):
            kept.append((start, end, page_id))
    return [Mention(start=s, end=e, text=text[s:e], page_id=p) for s, e, p in sorted(kept)]
