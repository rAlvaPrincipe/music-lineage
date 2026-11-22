"""NER with an encoder trained on our data: BERT labels every token of the paragraph.

BIO labels: B = beginning of an artist name, I = inside a name, O = outside a name.
    Thom  Yorke  formed  Radio  ##head
    B     I      O       B      I
Training examples: the paragraphs of the train pages, with the mentions of the GT (the Wikipedia links),
so nothing is annotated by hand. The comparison to make is with GLiNER: trained vs zero-shot.

    python -m lineage.ie.ner.bert      -> trains and saves to data/models/ner/
"""
import argparse
import random

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from ...config import MODELS
from ...schema import Mention
from ..corpus import Corpus
from .gold import LinksNER

DEVICE = torch.accelerator.current_accelerator(check_available=True) or "cpu"  # the GPU (cuda, mps) if there is one
BASE = "bert-base-cased"  # cased: capital letters help to recognize proper names
TRAINED = str(MODELS / "ner")
O, B, I = 0, 1, 2
IGNORE = -100  # label of the special tokens ([CLS], [SEP], padding): the loss skips them


def to_labels(offsets: list[tuple[int, int]], mentions) -> list[int]:
    """From mentions to labels. offsets are the positions (start, end) of every token in the text."""
    labels = []
    for start, end in offsets:
        if start == end:  # special tokens have position (0, 0)
            labels.append(IGNORE)
        elif any(m.start == start for m in mentions):
            labels.append(B)
        elif any(m.start < start < m.end for m in mentions):
            labels.append(I)
        else:
            labels.append(O)
    return labels


def to_spans(offsets: list[tuple[int, int]], labels: list[int]) -> list[tuple[int, int]]:
    """From labels to mentions: a name starts with B (or with an I after an O) and continues with the Is."""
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
    print(f"{len(data)} training paragraphs")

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
        print(f"epoch {epoch + 1}: loss {loss.item():.3f}")
    model.save_pretrained(TRAINED)
    tokenizer.save_pretrained(TRAINED)
    print(f"-> {TRAINED}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=3000, help="number of train paragraphs")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    train(Corpus(), args.n, args.epochs)


if __name__ == "__main__":
    main()
