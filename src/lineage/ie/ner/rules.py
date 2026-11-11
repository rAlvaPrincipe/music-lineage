"""NER a regole: un gazetteer, cioè la lista dei nomi degli artisti che conosciamo, cercata nel testo.

Funziona bene sui nomi esatti. Perde le varianti ("the Stones", "Lennon") e prende per artisti
le parole comuni che sono anche nomi di band ("Yes", "Can", "Cream" a inizio frase).
"""
import spacy
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

from ...schema import Mention
from ..corpus import Corpus, short_title


class GazetteerNER:
    def __init__(self, corpus: Corpus):
        self.nlp = spacy.blank("en")  # serve solo il tokenizer
        names = {short_title(corpus.names[page_id]) for page_id in corpus.artists}
        names |= {name.removeprefix("The ") for name in names}
        self.matcher = PhraseMatcher(self.nlp.vocab)  # confronto esatto, maiuscole comprese
        self.matcher.add("ARTIST", list(self.nlp.tokenizer.pipe(names)))

    def find(self, passage) -> list[Mention]:
        doc = self.nlp(passage.text)
        spans = filter_spans([doc[start:end] for _, start, end in self.matcher(doc)])  # vince il più lungo
        return [Mention(start=s.start_char, end=s.end_char, text=s.text) for s in spans]
