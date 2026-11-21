"""IE su tutto il corpus: NER -> linking -> relazioni. Scrive data/extracted.jsonl, l'input del KG.

    python -m lineage.ie.pipeline --ner gliner --linking biencoder --relations classifier
    python -m lineage.ie.pipeline --ner links --relations classifier

Con --ner links le entità sono quelle dei link di Wikipedia: hanno già la pagina, il linking non serve.
Con un modello di NER, il linking collega solo alle pagine scaricate (il knowledge base): le menzioni di
artisti senza pagina vengono scartate.
"""
import argparse
import json

from tqdm import tqdm

from ..config import EXTRACTED
from . import linking, ner, relations
from .corpus import Corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ner", default="links", choices=["links", *ner.MODELS])
    parser.add_argument("--linking", default="biencoder-zero-shot", choices=linking.MODELS)
    parser.add_argument("--relations", default="rules", choices=relations.MODELS)
    parser.add_argument("--llm", help="modello LLM (default: LLM_MODEL in .env)")
    parser.add_argument("--limit", type=int, help="solo i primi N paragrafi")
    args = parser.parse_args()

    corpus = Corpus()
    recognizer = ner.load_model(args.ner, corpus, args.llm)
    linker = None if args.ner == "links" else linking.load_model(args.linking, corpus, args.llm)
    extractor = relations.load_model(args.relations, corpus, args.llm)

    with open(EXTRACTED, "w", encoding="utf-8") as f:
        for passage in tqdm(corpus.passages[:args.limit]):
            mentions = recognizer.find(passage)
            if linker:  # le menzioni senza pagina vengono scartate
                page_ids = linker.link(passage, mentions)
                mentions = [m.model_copy(update={"page_id": i}) for m, i in zip(mentions, page_ids) if i is not None]
            triples = extractor.extract(passage, mentions)
            row = {"passage_id": passage.passage_id,
                   "artists": sorted({m.page_id for m in mentions}),  # gli artisti citati nel paragrafo
                   "triples": [t.model_dump() for t in triples]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"-> {EXTRACTED}")


if __name__ == "__main__":
    main()
