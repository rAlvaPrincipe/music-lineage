"""Relazioni con un encoder fine-tuned: classifica ogni coppia di artisti che compare in una frase.

Input:  la frase con i due artisti marcati, "@ A @ ... # B #" (A è il soggetto della pagina, se c'è)
Output: 0 = nessuna relazione, 1 = A influenced_by B, 2 = B influenced_by A
Le etichette di addestramento sono quelle dell'LLM forte sui paragrafi di train (data/relations/train.jsonl):
è una distillazione, un modello piccolo e veloce impara da uno grande e costoso.

    python -m lineage.ie.relations.classifier     -> addestra e salva in data/models/classifier/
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

DEVICE = torch.accelerator.current_accelerator(check_available=True) or "cpu"  # la GPU (cuda, mps) se c'è
BASE = "answerdotai/ModernBERT-base"
TRAINED = str(MODELS / "classifier")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


class Pair(NamedTuple):
    a: int
    b: int
    text: str      # la frase con i marcatori
    sentence: str  # la frase originale (sarà l'evidenza)


def sentences(text: str, mentions) -> list[tuple[int, int]]:
    """(inizio, fine) delle frasi, senza spezzare dentro una menzione ("Dr. Dre")."""
    cuts = [m for m in SENTENCE_END.finditer(text) if not any(x.start < m.start() < x.end for x in mentions)]
    starts = [0] + [m.end() for m in cuts]
    ends = [m.start() for m in cuts] + [len(text)]
    return list(zip(starts, ends))


def mark(sentence: str, offset: int, a, b, a_name: str) -> str:
    """"@ ... @" attorno ad a e "# ... #" attorno a b. Se a non è nella frase ("they"), la frase inizia con "@ a @ :"."""
    edits = [(b.start - offset, "# "), (b.end - offset, " #")]
    if a:
        edits += [(a.start - offset, "@ "), (a.end - offset, " @")]
    for position, tag in sorted(edits, reverse=True):  # dal fondo, così le posizioni precedenti non cambiano
        sentence = sentence[:position] + tag + sentence[position:]
    return sentence if a else f"@ {short_title(a_name)} @ : {sentence}"


def pairs(corpus: Corpus, passage, mentions) -> list[Pair]:
    """Le coppie di artisti di ogni frase. Il soggetto della pagina è sempre nella coppia, anche quando
    nella frase compare come "they" o "the band"."""
    result = []
    for start, end in sentences(passage.text, mentions):
        first = {}  # page_id -> prima menzione nella frase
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

    def extract(self, passage, mentions) -> list[Triple]:
        candidates = pairs(self.corpus, passage, mentions)
        if not candidates:
            return []
        batch = self.tokenizer([p.text for p in candidates], padding=True, truncation=True, max_length=256,
                               return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            labels = self.model(**batch).logits.argmax(dim=1).tolist()
        triples = []
        for p, label in zip(candidates, labels):
            if label == 1:
                triples.append(Triple(head=p.a, tail=p.b, evidence=p.sentence))
            elif label == 2:
                triples.append(Triple(head=p.b, tail=p.a, evidence=p.sentence))
        return unique(triples)


def training_examples(corpus: Corpus) -> list[tuple[str, int]]:
    """(testo con marcatori, etichetta) per ogni coppia dei paragrafi annotati dall'LLM forte."""
    ner = LinksNER(corpus)
    positives, negatives = [], []
    for row in jsonl.read(FILES["train"]):
        passage = corpus.by_id[row["passage_id"]]
        relations = {(t["head"], t["tail"]) for t in row["triples"]}
        for p in pairs(corpus, passage, ner.find(passage)):
            label = 1 if (p.a, p.b) in relations else 2 if (p.b, p.a) in relations else 0
            (positives if label else negatives).append((p.text, label))
    # Quasi tutte le coppie sono negative: ne teniamo al massimo 3 per ogni positiva
    random.Random(0).shuffle(negatives)
    print(f"{len(positives)} coppie positive, {len(negatives)} negative")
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
        print(f"epoca {epoch + 1}: loss {loss.item():.3f}")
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
