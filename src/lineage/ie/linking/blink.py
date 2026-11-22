"""BLINK (Wu et al., 2020) as it is, without training.

It is a BERT-large bi-encoder trained by Facebook on the links of the whole of Wikipedia: one encoder for
the mention in its context, one for the entity (title + description). The chosen page is the one with
the highest dot product. The original code uses 2019 libraries: here we load its weights
into a transformers BertModel.

The first time it downloads the weights (~2.5 GB) to data/models/blink/ and computes the entity vectors.
"""
import urllib.request

import torch
from transformers import AutoTokenizer, BertConfig, BertModel

from ...config import MODELS
from ..corpus import Corpus

DEVICE = torch.accelerator.current_accelerator(check_available=True) or "cpu"  # the GPU (cuda, mps) if there is one
URL = "http://dl.fbaipublicfiles.com/BLINK/biencoder_wiki_large.bin"
BERT = "bert-large-uncased"
FOLDER = MODELS / "blink"
START, END, TITLE = "[unused0]", "[unused1]", "[unused2]"  # the BLINK markers
MENTION_LEN, ENTITY_LEN = 32, 128  # maximum lengths in tokens, as in the BLINK configuration


def load_encoder(weights: dict, prefix: str) -> BertModel:
    """One of the two BERTs in the weights file: the keys have the same names as in transformers."""
    model = BertModel(BertConfig.from_pretrained(BERT))
    model.load_state_dict({k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)})
    return model.to(DEVICE).eval()


class BlinkLinker:
    def __init__(self, corpus: Corpus):
        path = FOLDER / "biencoder_wiki_large.bin"
        if not path.exists():
            FOLDER.mkdir(parents=True, exist_ok=True)
            print("Downloading the BLINK weights (~2.5 GB)...")
            urllib.request.urlretrieve(URL, path)
        weights = torch.load(path, map_location="cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(BERT)
        self.mention_encoder = load_encoder(weights, "context_encoder.bert_model.")
        self.entity_encoder = load_encoder(weights, "cand_encoder.bert_model.")
        self.page_ids, self.entity_vectors = self.encode_entities(corpus)

    def encode(self, encoder: BertModel, token_lists: list[list[str]]) -> torch.Tensor:
        """The vector of the [CLS] token of every sequence."""
        vectors = []
        for i in range(0, len(token_lists), 16):
            ids = [self.tokenizer.convert_tokens_to_ids(["[CLS]", *tokens, "[SEP]"]) for tokens in token_lists[i:i + 16]]
            width = max(len(x) for x in ids)
            ids = torch.tensor([x + [0] * (width - len(x)) for x in ids], device=DEVICE)
            with torch.no_grad():
                output = encoder(input_ids=ids, attention_mask=(ids != 0).long())
            vectors.append(output.last_hidden_state[:, 0])
        return torch.cat(vectors)

    def encode_entities(self, corpus: Corpus) -> tuple[list[int], torch.Tensor]:
        """Page vectors: thousands of pages take minutes, so we save them to disk."""
        cache = FOLDER / "entities.pt"
        page_ids = sorted(corpus.pages)
        if cache.exists():
            saved = torch.load(cache, map_location=DEVICE)
            if saved["page_ids"] == page_ids:
                return page_ids, saved["vectors"]
        tokens = [(self.tokenizer.tokenize(corpus.names[i]) + [TITLE]
                   + self.tokenizer.tokenize(corpus.leads.get(i, "")))[:ENTITY_LEN - 2] for i in page_ids]
        vectors = self.encode(self.entity_encoder, tokens)
        torch.save({"page_ids": page_ids, "vectors": vectors.cpu()}, cache)
        return page_ids, vectors

    def mention_tokens(self, text: str, mention) -> list[str]:
        """Left context, [unused0] mention [unused1], right context: at most MENTION_LEN tokens."""
        left = self.tokenizer.tokenize(text[:mention.start])
        right = self.tokenizer.tokenize(text[mention.end:])
        middle = [START, *self.tokenizer.tokenize(mention.text), END]
        room = MENTION_LEN - 2 - len(middle)  # room for the context, without [CLS] and [SEP]
        n_left = min(len(left), max(room // 2, room - len(right)))  # if there is little on the right, more room on the left
        return left[len(left) - n_left:] + middle + right[:room - n_left]

    def link(self, passage, mentions) -> list[int]:
        if not mentions:
            return []
        vectors = self.encode(self.mention_encoder, [self.mention_tokens(passage.text, m) for m in mentions])
        best = (vectors @ self.entity_vectors.T).argmax(dim=1)
        return [self.page_ids[i] for i in best.tolist()]
