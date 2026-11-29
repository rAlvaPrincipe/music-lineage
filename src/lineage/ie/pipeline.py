"""IE on the whole corpus: NER -> linking -> relations. Writes data/extracted.jsonl, the input of the KG.

    python -m lineage.ie.pipeline --ner gliner --linking biencoder --relations classifier
    python -m lineage.ie.pipeline --ner links --relations classifier

With --ner links the entities are those of the Wikipedia links: they already have their page, linking is not needed.
With an NER model, linking links only to the downloaded pages (the knowledge base): the mentions of
artists without a page are dropped.
"""
import argparse
import re

from openai import BadRequestError
from tqdm import tqdm

from .. import jsonl
from ..config import EXTRACTED
from . import linking, ner, relations
from .corpus import Corpus

# The words that signal an influence. The paragraphs with one of them hold 97-99% of the relations of the GT
# and are about 1 in 5 of those with two artists: with an LLM, 5 times fewer calls.
CUE = re.compile(r"influenc|inspir|cited|idol|admir|hero|indebted|reminiscent|tribute|homage|in the style of"
                 r"|sound(ed|s)? like", re.IGNORECASE)


def extract(passage, recognizer, linker, extractor) -> dict:
    """NER -> linking -> relations on one paragraph: its row of extracted.jsonl."""
    mentions = recognizer.find(passage)
    if linker:  # the mentions without a page are dropped
        page_ids = linker.link(passage, mentions)
        mentions = [m.model_copy(update={"page_id": i}) for m, i in zip(mentions, page_ids) if i is not None]
    triples = []
    if CUE.search(passage.text):  # without a cue word there is (almost) never an influence: no call to the extractor
        try:
            triples = extractor.extract(passage, mentions)
        except BadRequestError as e:  # Azure's content filter blocks some paragraphs: skip them, do not stop
            if e.code != "content_filter":
                raise
    return {"passage_id": passage.passage_id,
            "artists": sorted({m.page_id for m in mentions}),  # the artists mentioned in the paragraph
            "triples": [t.model_dump() for t in triples]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ner", default="links", choices=["links", *ner.MODELS])
    parser.add_argument("--linking", default="biencoder-zero-shot", choices=linking.MODELS)
    parser.add_argument("--relations", default="classifier", choices=relations.MODELS)
    parser.add_argument("--llm", help="LLM model (default: LLM_MODEL in .env)")
    parser.add_argument("--limit", type=int, help="only the first N paragraphs")
    args = parser.parse_args()

    corpus = Corpus()
    recognizer = ner.load_model(args.ner, corpus, args.llm)
    linker = None if args.ner == "links" else linking.load_model(args.linking, corpus, args.llm)
    extractor = relations.load_model(args.relations, corpus, args.llm)

    jsonl.write(EXTRACTED, (extract(p, recognizer, linker, extractor) for p in tqdm(corpus.passages[:args.limit])))
    print(f"-> {EXTRACTED}")


if __name__ == "__main__":
    main()
