"""Clustering delle menzioni: raggruppa le menzioni dello stesso artista senza usare il knowledge base.
Serve per gli artisti che non hanno una pagina: ogni gruppo diventa un nuovo nodo del grafo.

Due metodi sulle menzioni della GT del linking, dove il gruppo giusto è noto (stessa pagina):
  string     stesso nome, ignorando maiuscole e "the" iniziale
  embedding  vettori del bi-encoder + clustering agglomerativo con soglia sulla distanza coseno
Metrica: B³ (per ogni menzione, quanto il suo gruppo coincide con quello giusto).

    python -m lineage.ie.linking.clustering
"""
import argparse
from collections import defaultdict
from pathlib import Path

import torch
from sklearn.cluster import AgglomerativeClustering
from transformers import AutoModel, AutoTokenizer

from ... import jsonl
from ..corpus import Corpus
from .biencoder import BASE, TRAINED, embed, mention_text
from .gold import OUT


def by_string(names: list[str]) -> list[str]:
    return [name.lower().removeprefix("the ") for name in names]


def by_embedding(texts: list[str], threshold: float) -> list[int]:
    path = TRAINED if Path(TRAINED).exists() else BASE  # il bi-encoder addestrato, se c'è
    tokenizer, model = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).eval()
    with torch.no_grad():
        vectors = torch.cat([embed(model, tokenizer, texts[i:i + 64]) for i in range(0, len(texts), 64)])
    clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold, metric="cosine",
                                         linkage="average")
    return clustering.fit_predict(vectors.numpy()).tolist()


def b_cubed(predicted: list, gold: list) -> tuple[float, float, float]:
    """predicted[i] e gold[i] sono il gruppo della menzione i."""
    predicted_groups, gold_groups = defaultdict(set), defaultdict(set)
    for i, (p, g) in enumerate(zip(predicted, gold)):
        predicted_groups[p].add(i)
        gold_groups[g].add(i)
    precision = recall = 0.0
    for p, g in zip(predicted, gold):
        common = len(predicted_groups[p] & gold_groups[g])
        precision += common / len(predicted_groups[p])
        recall += common / len(gold_groups[g])
    precision, recall = precision / len(gold), recall / len(gold)
    return precision, recall, 2 * precision * recall / (precision + recall)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=0.3, help="distanza coseno massima dentro un gruppo")
    args = parser.parse_args()

    corpus = Corpus()
    names, texts, gold = [], [], []
    for row in jsonl.read(OUT / "gold.jsonl"):
        passage = corpus.by_id[row["passage_id"]]
        for m in row["mentions"]:
            names.append(m["text"])
            texts.append(mention_text(passage.text, m["start"], m["end"]))
            gold.append(m["page_id"])

    for method, predicted in [("string", by_string(names)), ("embedding", by_embedding(texts, args.threshold))]:
        p, r, f = b_cubed(predicted, gold)
        print(f"{method:<10} B³  P {p:.2f}  R {r:.2f}  F1 {f:.2f}  ({len(set(predicted))} gruppi, {len(set(gold))} giusti)")


if __name__ == "__main__":
    main()
