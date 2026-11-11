"""NER con un encoder zero-shot (GLiNER): le etichette sono descrizioni in linguaggio naturale,
quindi non serve addestrarlo sul nostro tipo di entità."""
from gliner import GLiNER

from ...schema import Mention


class GlinerNER:
    def __init__(self, model: str = "urchade/gliner_medium-v2.1", labels=("band", "musician", "singer"),
                 threshold: float = 0.4):
        self.model = GLiNER.from_pretrained(model)
        self.labels = list(labels)
        self.threshold = threshold

    def find(self, passage) -> list[Mention]:
        entities = self.model.predict_entities(passage.text, self.labels, threshold=self.threshold)
        return [Mention(start=e["start"], end=e["end"], text=e["text"]) for e in entities]
