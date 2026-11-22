"""NER con un encoder addestrato sui nostri dati: BERT etichetta ogni token del paragrafo.

Etichette BIO: B = inizio di un nome di artista, I = continuazione, O = fuori da un nome.
    Thom  Yorke  formed  Radio  ##head
    B     I      O       B      I
Esempi di addestramento: i paragrafi delle pagine di train, con le menzioni della GT (i link di Wikipedia),
quindi senza annotare nulla a mano. Il confronto da fare è con GLiNER: addestrato contro zero-shot.

    python -m lineage.ie.ner.bert      -> addestra e salva in data/models/ner/
"""
import argparse
import random

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from ...config import MODELS
from ...schema import Mention
from ..corpus import Corpus
from .gold import LinksNER

DEVICE = torch.accelerator.current_accelerator(check_available=True) or "cpu"  # la GPU (cuda, mps) se c'è
BASE = "bert-base-cased"  # cased: le maiuscole aiutano a riconoscere i nomi propri
TRAINED = str(MODELS / "ner")
O, B, I = 0, 1, 2
IGNORE = -100  # etichetta dei token speciali ([CLS], [SEP], padding): la loss li salta


def to_labels(offsets: list[tuple[int, int]], mentions) -> list[int]:
    """Da menzioni a etichette. offsets sono le posizioni (inizio, fine) di ogni token nel testo."""
    labels = []
    for start, end in offsets:
        if start == end:  # i token speciali hanno posizione (0, 0)
            labels.append(IGNORE)
        elif any(m.start == start for m in mentions):
            labels.append(B)
        elif any(m.start < start < m.end for m in mentions):
            labels.append(I)
        else:
            labels.append(O)
    return labels


def to_spans(offsets: list[tuple[int, int]], labels: list[int]) -> list[tuple[int, int]]:
    """Da etichette a menzioni: un nome inizia con B (o con una I dopo una O) e continua con le I."""
    spans, previous = [], O
    for (start, end), label in zip(offsets, labels):
        if start == end:
            continue
        if label == B or (label == I and previous == O):
            spans.append((start, end))
        elif label == I:
            spans[-1] = (spans[-1][0], end)
        previous = label
    return spans


class BertNER:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(TRAINED)
        self.model = AutoModelForTokenClassification.from_pretrained(TRAINED).to(DEVICE).eval()

    def find(self, passage) -> list[Mention]:
        batch = self.tokenizer(passage.text, truncation=True, return_offsets_mapping=True, return_tensors="pt")
        offsets = batch.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            labels = self.model(**batch.to(DEVICE)).logits[0].argmax(dim=-1).tolist()
        return [Mention(start=s, end=e, text=passage.text[s:e]) for s, e in to_spans(offsets, labels)]


def train(corpus: Corpus, n: int, epochs: int, batch_size: int = 16, lr: float = 3e-5) -> None:
    ner = LinksNER(corpus)
    data = [(p.text, ner.find(p)) for p in corpus.sample("train", n)]
    print(f"{len(data)} paragrafi di addestramento")

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForTokenClassification.from_pretrained(BASE, num_labels=3).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        random.Random(epoch).shuffle(data)
        for i in range(0, len(data), batch_size):
            texts, mentions = zip(*data[i:i + batch_size])
            batch = tokenizer(list(texts), padding=True, truncation=True, return_offsets_mapping=True,
                              return_tensors="pt")
            offsets = batch.pop("offset_mapping").tolist()
            labels = torch.tensor([to_labels(o, m) for o, m in zip(offsets, mentions)])
            loss = model(**batch.to(DEVICE), labels=labels.to(DEVICE)).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print(f"epoca {epoch + 1}: loss {loss.item():.3f}")
    model.save_pretrained(TRAINED)
    tokenizer.save_pretrained(TRAINED)
    print(f"-> {TRAINED}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=3000, help="numero di paragrafi di train")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    train(Corpus(), args.n, args.epochs)


if __name__ == "__main__":
    main()
