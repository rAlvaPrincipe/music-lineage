"""The artists named in a question, with their page: the NER and the linking of L1, applied to the question.

GLiNER finds the names ("Foo Fighters"), the dictionary of the links gives the page each name points to most often.
"""
from types import SimpleNamespace

from ..ie.linking.dictionary import Dictionary
from ..ie.ner.gliner import GlinerNER


class EntityLinker:
    def __init__(self, corpus):
        self.ner = GlinerNER()
        self.dictionary = Dictionary(corpus, kb=corpus.artists)  # all the known artists, not only the downloaded pages

    def find(self, question: str) -> list[int]:
        mentions = self.ner.find(SimpleNamespace(text=question))  # find() only reads the text of the paragraph
        pages = [self.dictionary.candidates(m.text, k=1) for m in mentions]
        return list(dict.fromkeys(p[0] for p in pages if p))  # in order, without repetitions
