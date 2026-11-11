"""Linking: collegare ogni menzione alla pagina Wikipedia dell'artista (page_id), oppure None.

Ogni modello ha il metodo link(passage, mentions) -> list[page_id | None].
Il knowledge base sono le pagine scaricate: titolo + primo paragrafo.
GT: i link di Wikipedia, tolti dal testo (gold.py). Modelli: dictionary.py, blink.py, biencoder.py, llm.py.
clustering.py invece raggruppa le menzioni senza usare il knowledge base.
"""

MODELS = ["dictionary", "blink", "biencoder", "biencoder-zero-shot", "llm"]


def load_model(name: str, corpus, llm: str | None = None):
    if name == "dictionary":
        from .dictionary import DictionaryLinker
        return DictionaryLinker(corpus)
    if name == "blink":
        from .blink import BlinkLinker
        return BlinkLinker(corpus)
    if name == "biencoder":
        from .biencoder import TRAINED, BiEncoderLinker
        return BiEncoderLinker(corpus, TRAINED)
    if name == "biencoder-zero-shot":  # lo stesso modello prima dell'addestramento
        from .biencoder import BASE, BiEncoderLinker
        return BiEncoderLinker(corpus, BASE)
    if name == "llm":
        from .llm import LLMLinker
        return LLMLinker(corpus, llm)
    raise SystemExit(f"modello sconosciuto: {name}")
