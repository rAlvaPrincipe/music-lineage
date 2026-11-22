"""Relations: from the linked mentions to the INFLUENCED_BY triples.

Every model has the method extract(passage, mentions) -> list[Triple]; the mentions already have their page_id.
GT: a strong LLM (gold.py). Models: rules.py, classifier.py, llm.py.
../end2end.py is evaluated here too: it does NER, linking and relations in one step.
"""
from ...schema import Triple

MODELS = ["rules", "classifier", "llm", "gollie", "end2end"]


def load_model(name: str, corpus, llm: str | None = None):
    if name == "rules":
        from .rules import RulesRE
        return RulesRE()
    if name == "classifier":
        from .classifier import ClassifierRE
        return ClassifierRE(corpus)
    if name in ("llm", "gollie"):
        from .llm import LLMRE
        return LLMRE(corpus, llm, style="plain" if name == "llm" else "gollie")
    if name == "end2end":
        from ..end2end import End2End
        return End2End(corpus, llm)


def unique(triples: list[Triple]) -> list[Triple]:
    """Without duplicates (same pair) and without loops (an artist that influences itself)."""
    result = {}
    for t in triples:
        if t.head != t.tail:
            result.setdefault((t.head, t.tail), t)
    return list(result.values())
