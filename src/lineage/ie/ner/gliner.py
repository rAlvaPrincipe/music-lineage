"""NER with a zero-shot encoder (GLiNER): the labels are natural-language descriptions,
so it does not need to be trained on our entity type."""
from gliner import GLiNER

from ...schema import Mention

MODEL = "urchade/gliner_medium-v2.1"
LABELS = ["band", "musician", "singer"]  # they can be changed without retraining
THRESHOLD = 0.4                          # minimum score to keep an entity


class GlinerNER:
    def __init__(self):
        self.model = GLiNER.from_pretrained(MODEL)

    def find(self, passage) -> list[Mention]:
        entities = self.model.predict_entities(passage.text, LABELS, threshold=THRESHOLD)
        return [Mention(start=e["start"], end=e["end"], text=e["text"]) for e in entities]
