"""Baseline del linking: un dizionario nome -> pagine, costruito dai link delle pagine di train.
Ogni menzione va alla pagina a cui quel nome punta più spesso (la "commonness" di TagMe e Wikifier)."""
from collections import Counter, defaultdict

from ..corpus import Corpus, short_title


class DictionaryLinker:
    def __init__(self, corpus: Corpus, kb: set[int] | None = None):
        self.kb = kb or set(corpus.pages)  # le pagine tra cui scegliere
        self.counts = defaultdict(Counter)  # nome (minuscolo) -> {page_id: quante volte}
        for p in corpus.passages_in("train"):
            for link in p.links:
                if link.target_id is not None:
                    self.counts[link.anchor.lower()][link.target_id] += 1
        for page_id in self.kb:  # anche il titolo è un modo di chiamare una pagina
            title = short_title(corpus.names[page_id]).lower()
            self.counts[title][page_id] += 1
            self.counts[title.removeprefix("the ")][page_id] += 1

    def candidates(self, name: str, k: int = 5) -> list[int]:
        """Le k pagine del knowledge base a cui name punta più spesso."""
        ranked = self.counts.get(name.lower(), Counter()).most_common()
        return [page_id for page_id, _ in ranked if page_id in self.kb][:k]

    def link(self, passage, mentions) -> list[int | None]:
        result = []
        for m in mentions:
            best = self.candidates(m.text, k=1)
            result.append(best[0] if best else None)
        return result
