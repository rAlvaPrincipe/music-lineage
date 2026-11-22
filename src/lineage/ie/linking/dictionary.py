"""Dictionary name -> pages, built from the links of the train pages.
The candidates of a name are the pages it points to most often (the "commonness" of TagMe and Wikifier).
Used by llm.py, to propose the candidates to the LLM, and by end2end.py, to turn names into page_ids."""
from collections import Counter, defaultdict

from ..corpus import Corpus, short_title


class Dictionary:
    def __init__(self, corpus: Corpus, kb: set[int] | None = None):
        self.kb = kb or set(corpus.pages)  # the pages to choose from
        self.counts = defaultdict(Counter)  # name (lowercase) -> {page_id: how many times}
        for p in corpus.passages_in("train"):
            for link in p.links:
                if link.target_id is not None:
                    self.counts[link.anchor.lower()][link.target_id] += 1
        for page_id in self.kb:  # the title is also a way to name a page
            title = short_title(corpus.names[page_id]).lower()
            self.counts[title][page_id] += 1
            self.counts[title.removeprefix("the ")][page_id] += 1

    def candidates(self, name: str, k: int = 5) -> list[int]:
        """The k pages of the knowledge base that name points to most often."""
        ranked = self.counts.get(name.lower(), Counter()).most_common()
        return [page_id for page_id, _ in ranked if page_id in self.kb][:k]
