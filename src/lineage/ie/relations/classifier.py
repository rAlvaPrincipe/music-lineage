"""Relations with a fine-tuned encoder: it classifies every pair of artists that appear in a sentence.

Input:  the sentence with the two artists marked, "@ A @ ... # B #" (A is the subject of the page, if present)
Output: 0 = no relation, 1 = A influenced_by B, 2 = B influenced_by A
The training labels are those of the strong LLM on the train paragraphs (data/relations/train.jsonl):
it is a distillation, a small and fast model learns from a large and expensive one.

    python -m lineage.ie.relations.classifier     -> trains and saves to data/models/classifier/
"""
import argparse
import random
import re
from typing import NamedTuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ... import jsonl
from ...config import MODELS
from ...schema import Triple
from ..corpus import Corpus, short_title
from ..ner.gold import LinksNER
from . import unique
from .gold import FILES

DEVICE = torch.accelerator.current_accelerator(check_available=True) or "cpu"  # the GPU (cuda, mps) if there is one
BASE = "answerdotai/ModernBERT-base"
TRAINED = str(MODELS / "classifier")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


class Pair(NamedTuple):
    a: int
    b: int
    text: str      # the sentence with the markers
    sentence: str  # the original sentence (it will be the evidence)


def sentences(text: str, mentions) -> list[tuple[int, int]]:
    """(start, end) of the sentences, without splitting inside a mention ("Dr. Dre")."""
    cuts = [m for m in SENTENCE_END.finditer(text) if not any(x.start < m.start() < x.end for x in mentions)]
    starts = [0] + [m.end() for m in cuts]
    ends = [m.start() for m in cuts] + [len(text)]
    return list(zip(starts, ends))


def mark(sentence: str, offset: int, a, b, a_name: str) -> str:
    """"@ ... @" around a and "# ... #" around b. If a is not in the sentence ("they"), the sentence starts with "@ a @ :"."""
    edits = [(b.start - offset, "# "), (b.end - offset, " #")]
    if a:
        edits += [(a.start - offset, "@ "), (a.end - offset, " @")]
    for position, tag in sorted(edits, reverse=True):  # from the end, so the earlier positions do not change
        sentence = sentence[:position] + tag + sentence[position:]
    return sentence if a else f"@ {short_title(a_name)} @ : {sentence}"


def pairs(corpus: Corpus, passage, mentions) -> list[Pair]:
    """The artist pairs of every sentence. The subject of the page is always in the pair, even when
    it appears in the sentence as "they" or "the band"."""
    result = []
    for start, end in sentences(passage.text, mentions):
        first = {}  # page_id -> first mention in the sentence
        for m in mentions:
            if start <= m.start and m.end <= end:
                first.setdefault(m.page_id, m)
        ids = [passage.page_id] + [i for i in first if i != passage.page_id]
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                a, b = ids[x], ids[y]
                sentence = passage.text[start:end]
                result.append(Pair(a, b, mark(sentence, start, first.get(a), first[b], corpus.names[a]), sentence))
    return result


class ClassifierRE:
    def __init__(self, corpus: Corpus, path: str = TRAINED):
        self.corpus = corpus
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE).eval()

    def extract(self, passage, mentions, batch_size: int = 32) -> list[Triple]:
        candidates = pairs(self.corpus, passage, mentions)
        labels = []
        for i in range(0, len(candidates), batch_size):  # in batches: a list of artists can give hundreds of pairs
            batch = self.tokenizer([p.text for p in candidates[i:i + batch_size]], padding=True, truncation=True,
                                   max_length=256, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                labels += self.model(**batch).logits.argmax(dim=1).tolist()
        triples = []
        for p, label in zip(candidates, labels):
            if label == 1:
                triples.append(Triple(head=p.a, tail=p.b, evidence=p.sentence))
            elif label == 2:
                triples.append(Triple(head=p.b, tail=p.a, evidence=p.sentence))
        return unique(triples)


def training_examples(corpus: Corpus) -> list[tuple[str, int]]:
    """(text with markers, label) for every pair in the paragraphs annotated by the strong LLM."""
    ner = LinksNER(corpus)
    positives, negatives = [], []
    for row in jsonl.read(FILES["train"]):
        passage = corpus.by_id[row["passage_id"]]
        relations = {(t["head"], t["tail"]) for t in row["triples"]}
        for p in pairs(corpus, passage, ner.find(passage)):
            label = 1 if (p.a, p.b) in relations else 2 if (p.b, p.a) in relations else 0
            (positives if label else negatives).append((p.text, label))
    # Almost all pairs are negative: we keep at most 3 for every positive one
    random.Random(0).shuffle(negatives)
    print(f"{len(positives)} positive pairs, {len(negatives)} negative")
    return positives + negatives[:3 * len(positives)]


def train(corpus: Corpus, epochs: int, batch_size: int = 16, lr: float = 3e-5) -> None:
    data = training_examples(corpus)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        random.Random(epoch).shuffle(data)
        for i in range(0, len(data), batch_size):
            texts, labels = zip(*data[i:i + batch_size])
            batch = tokenizer(list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt").to(DEVICE)
            loss = model(**batch, labels=torch.tensor(labels, device=DEVICE)).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print(f"epoch {epoch + 1}: loss {loss.item():.3f}")
    model.save_pretrained(TRAINED)
    tokenizer.save_pretrained(TRAINED)
    print(f"-> {TRAINED}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    train(Corpus(), args.epochs)


if __name__ == "__main__":
    main()
