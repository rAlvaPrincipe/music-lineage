"""Linking: connect every mention to the Wikipedia page of its artist (page_id), or None.

Every model has the method link(passage, mentions) -> list[page_id | None].
The knowledge base is the downloaded pages: title + first paragraph.
GT: the Wikipedia links, removed from the text (gold.py). Models: blink.py, biencoder.py, llm.py.
dictionary.py is not a model to compare: it proposes the candidate pages to the LLM.
"""

MODELS = ["blink", "biencoder", "biencoder-zero-shot", "llm"]


def load_model(name: str, corpus, llm: str | None = None):
    if name == "blink":
        from .blink import BlinkLinker
        return BlinkLinker(corpus)
    if name == "biencoder":
        from .biencoder import TRAINED, BiEncoderLinker
        return BiEncoderLinker(corpus, TRAINED)
    if name == "biencoder-zero-shot":  # the same model before training
        from .biencoder import BASE, BiEncoderLinker
        return BiEncoderLinker(corpus, BASE)
    if name == "llm":
        from .llm import LLMLinker
        return LLMLinker(corpus, llm)
