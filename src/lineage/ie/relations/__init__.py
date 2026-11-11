"""Relazioni: dalle menzioni collegate alle triple INFLUENCED_BY.

Ogni modello ha il metodo extract(passage, mentions) -> list[Triple]; le menzioni hanno già il page_id.
GT: un LLM forte (gold.py). Modelli: rules.py, classifier.py, llm.py.
Si valuta qui anche ../end2end.py, che fa NER, linking e relazioni in un passo.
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
    raise SystemExit(f"modello sconosciuto: {name}")


def unique(triples: list[Triple]) -> list[Triple]:
    """Senza doppioni (stessa coppia) e senza cappi (un artista che influenza sé stesso)."""
    result = {}
    for t in triples:
        if t.head != t.tail:
            result.setdefault((t.head, t.tail), t)
    return list(result.values())
