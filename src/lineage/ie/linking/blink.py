"""BLINK (Wu et al., 2020) così com'è, senza addestramento.

È un bi-encoder BERT-large addestrato da Facebook sui link di tutta Wikipedia: un encoder per la
menzione nel suo contesto, uno per l'entità (titolo + descrizione). La pagina scelta è quella con
il prodotto scalare più alto. Il codice originale usa librerie del 2019: qui carichiamo i suoi pesi
in un BertModel di transformers.

La prima volta scarica i pesi (~2.5 GB) in data/models/blink/ e calcola i vettori delle entità.
"""
import urllib.request

import torch
from transformers import AutoTokenizer, BertConfig, BertModel

from ...config import MODELS
from ..corpus import Corpus

URL = "http://dl.fbaipublicfiles.com/BLINK/biencoder_wiki_large.bin"
BERT = "bert-large-uncased"
FOLDER = MODELS / "blink"
START, END, TITLE = "[unused0]", "[unused1]", "[unused2]"  # i marcatori di BLINK
MENTION_LEN, ENTITY_LEN = 32, 128  # lunghezze massime in token, come nella configurazione di BLINK


def load_encoder(weights: dict, prefix: str) -> BertModel:
    """Uno dei due BERT contenuti nel file dei pesi (le chiavi hanno gli stessi nomi di transformers)."""
    model = BertModel(BertConfig.from_pretrained(BERT))
    result = model.load_state_dict({k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)},
                                   strict=False)
    assert all("position_ids" in k for k in result.missing_keys), result.missing_keys  # pesi caricati davvero
    return model.eval()


class BlinkLinker:
    def __init__(self, corpus: Corpus):
        path = FOLDER / "biencoder_wiki_large.bin"
        if not path.exists():
            FOLDER.mkdir(parents=True, exist_ok=True)
            print("Scarico i pesi di BLINK (~2.5 GB)...")
            urllib.request.urlretrieve(URL, path)
        weights = torch.load(path, map_location="cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(BERT)
        self.mention_encoder = load_encoder(weights, "context_encoder.bert_model.")
        self.entity_encoder = load_encoder(weights, "cand_encoder.bert_model.")
        self.page_ids, self.entity_vectors = self.encode_entities(corpus)

    def encode(self, encoder: BertModel, token_lists: list[list[str]]) -> torch.Tensor:
        """Il vettore del token [CLS] di ogni sequenza."""
        vectors = []
        for i in range(0, len(token_lists), 16):
            ids = [self.tokenizer.convert_tokens_to_ids(["[CLS]", *tokens, "[SEP]"]) for tokens in token_lists[i:i + 16]]
            width = max(len(x) for x in ids)
            ids = torch.tensor([x + [0] * (width - len(x)) for x in ids])
            with torch.no_grad():
                output = encoder(input_ids=ids, attention_mask=(ids != 0).long())
            vectors.append(output.last_hidden_state[:, 0])
        return torch.cat(vectors)

    def encode_entities(self, corpus: Corpus) -> tuple[list[int], torch.Tensor]:
        """Vettori delle pagine: per migliaia di pagine servono minuti, quindi li salviamo su disco."""
        cache = FOLDER / "entities.pt"
        page_ids = sorted(corpus.pages)
        if cache.exists():
            saved = torch.load(cache)
            if saved["page_ids"] == page_ids:
                return page_ids, saved["vectors"]
        tokens = [(self.tokenizer.tokenize(corpus.names[i]) + [TITLE]
                   + self.tokenizer.tokenize(corpus.leads.get(i, "")))[:ENTITY_LEN - 2] for i in page_ids]
        vectors = self.encode(self.entity_encoder, tokens)
        torch.save({"page_ids": page_ids, "vectors": vectors}, cache)
        return page_ids, vectors

    def mention_tokens(self, text: str, mention) -> list[str]:
        """Contesto sinistro, [unused0] menzione [unused1], contesto destro: al massimo MENTION_LEN token."""
        left = self.tokenizer.tokenize(text[:mention.start])
        right = self.tokenizer.tokenize(text[mention.end:])
        middle = [START, *self.tokenizer.tokenize(mention.text), END]
        room = MENTION_LEN - 2 - len(middle)  # posto per il contesto, tolti [CLS] e [SEP]
        n_left = min(len(left), max(room // 2, room - len(right)))  # se a destra c'è poco, più spazio a sinistra
        return left[len(left) - n_left:] + middle + right[:room - n_left]

    def link(self, passage, mentions) -> list[int]:
        if not mentions:
            return []
        vectors = self.encode(self.mention_encoder, [self.mention_tokens(passage.text, m) for m in mentions])
        best = (vectors @ self.entity_vectors.T).argmax(dim=1)
        return [self.page_ids[i] for i in best.tolist()]
