"""Small bi-encoder (MiniLM) for linking, trained on the links of the train pages.

Same idea as BLINK, but small and with a single encoder for both mentions and pages:
  mention in its context     -> vector
  title + first paragraph    -> vector
Training with "in-batch" negatives: in a batch of N pairs (mention, right page) the other
N-1 pages act as wrong answers. The loss is a cross-entropy on the similarity matrix.

    python -m lineage.ie.linking.biencoder      -> trains and saves to data/models/biencoder/
"""
import argparse
import random

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from ...config import MODELS
from ..corpus import Corpus

DEVICE = torch.accelerator.current_accelerator(check_available=True) or "cpu"  # the GPU (cuda, mps) if there is one
BASE = "sentence-transformers/all-MiniLM-L6-v2"
TRAINED = str(MODELS / "biencoder")


def mention_text(text: str, start: int, end: int) -> str:
    """The name, then the mention between [ ] with a little context. With too much context the vector describes
    the paragraph instead of the artist: in a page about Radiohead every mention would end up on Radiohead."""
    name = text[start:end]
    return f"{name} | {text[max(0, start - 50):start]}[{name}]{text[end:end + 50]}"


def entity_text(corpus: Corpus, page_id: int) -> str:
    return f"{corpus.names[page_id]}: {corpus.leads.get(page_id, '')[:400]}"


def embed(model, tokenizer, texts: list[str]) -> torch.Tensor:
    """Mean of the token vectors (mean pooling), normalized: the dot product becomes the cosine."""
    batch = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
    tokens = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    return F.normalize((tokens * mask).sum(dim=1) / mask.sum(dim=1), dim=-1)


class BiEncoderLinker:
    def __init__(self, corpus: Corpus, path: str = TRAINED):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).to(DEVICE).eval()
        self.page_ids = sorted(corpus.pages)
        texts = [entity_text(corpus, i) for i in self.page_ids]
        with torch.no_grad():
            self.entity_vectors = torch.cat([embed(self.model, self.tokenizer, texts[i:i + 64])
                                             for i in range(0, len(texts), 64)])

    def link(self, passage, mentions) -> list[int]:
        if not mentions:
            return []
        with torch.no_grad():
            vectors = embed(self.model, self.tokenizer, [mention_text(passage.text, m.start, m.end) for m in mentions])
        best = (vectors @ self.entity_vectors.T).argmax(dim=1)
        return [self.page_ids[i] for i in best.tolist()]


def train(corpus: Corpus, epochs: int, batch_size: int = 32, lr: float = 2e-5) -> None:
    # Pairs (mention in context, right page) from every link to an artist in the train pages
    pairs = [(mention_text(p.text, link.start, link.end), entity_text(corpus, link.target_id))
             for p in corpus.passages_in("train") for link in p.links
             if link.is_artist and link.target_id in corpus.pages]
    print(f"{len(pairs)} training pairs")

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModel.from_pretrained(BASE).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        random.Random(epoch).shuffle(pairs)
        for i in range(0, len(pairs), batch_size):
            mentions, entities = zip(*pairs[i:i + batch_size])
            scores = embed(model, tokenizer, list(mentions)) @ embed(model, tokenizer, list(entities)).T
            # the right page of mention j is the j-th one: the correct answers are on the diagonal.
            # x20 makes the softmax sharper (it is the inverse of the "temperature").
            loss = F.cross_entropy(scores * 20, torch.arange(len(mentions), device=DEVICE))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        print(f"epoch {epoch + 1}: loss {loss.item():.3f}")
    model.save_pretrained(TRAINED)
    tokenizer.save_pretrained(TRAINED)
    print(f"-> {TRAINED}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    train(Corpus(), args.epochs)


if __name__ == "__main__":
    main()
