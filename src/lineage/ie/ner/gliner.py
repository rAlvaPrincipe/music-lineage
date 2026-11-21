"""NER con un encoder zero-shot (GLiNER): le etichette sono descrizioni in linguaggio naturale,
quindi non serve addestrarlo sul nostro tipo di entità."""
from gliner import GLiNER

from ...schema import Mention

MODEL = "urchade/gliner_medium-v2.1"
LABELS = ["band", "musician", "singer"]  # si possono cambiare senza riaddestrare
THRESHOLD = 0.4                          # punteggio minimo per tenere un'entità


class GlinerNER:
    def __init__(self):
        self.model = GLiNER.from_pretrained(MODEL)

    def find(self, passage) -> list[Mention]:
        entities = self.model.predict_entities(passage.text, LABELS, threshold=THRESHOLD)
        return [Mention(start=e["start"], end=e["end"], text=e["text"]) for e in entities]
