"""Rule-based NER: a gazetteer, i.e. the list of the artist names we know, searched in the text.

It works well on exact names. It misses the variants ("the Stones", "Lennon") and takes as artists
the common words that are also band names ("Yes", "Can", "Cream" at the start of a sentence).
"""
import spacy
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

from ...schema import Mention
from ..corpus import Corpus, short_title


class GazetteerNER:
    def __init__(self, corpus: Corpus):
        self.nlp = spacy.blank("en")  # only the tokenizer is needed
        names = {short_title(corpus.names[page_id]) for page_id in corpus.artists}
        names |= {name.removeprefix("The ") for name in names}
        self.matcher = PhraseMatcher(self.nlp.vocab)  # exact match, case included
        self.matcher.add("ARTIST", list(self.nlp.tokenizer.pipe(names)))

    def find(self, passage) -> list[Mention]:
        doc = self.nlp(passage.text)
        spans = filter_spans([doc[start:end] for _, start, end in self.matcher(doc)])  # the longest wins
        return [Mention(start=s.start_char, end=s.end_char, text=s.text) for s in spans]
