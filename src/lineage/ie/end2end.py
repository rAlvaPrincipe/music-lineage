"""Estrazione end-to-end con un LLM: dal testo direttamente al grafo, senza fasi separate.

Usa LLMGraphTransformer di LangChain, lo strumento più diffuso per costruire knowledge graph con un LLM:
gli si dice quali nodi e quali relazioni cercare, e restituisce un grafo. I nodi sono nomi
("Pink Floyd"): li colleghiamo alle pagine con il dizionario del linking.

Si valuta come un modello di relazioni:  python -m lineage.ie.relations.evaluate --model end2end
"""
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.documents import Document
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_openai import ChatOpenAI

from ..llm import LLM
from ..schema import Triple
from .corpus import Corpus
from .linking.dictionary import DictionaryLinker
from .relations import unique


class End2End:
    def __init__(self, corpus: Corpus, model: str | None = None):
        self.corpus = corpus
        self.llm = LLM(model)  # configurazione da .env e conto dei costi
        chat = ChatOpenAI(model=self.llm.model, base_url=str(self.llm.client.base_url),
                          api_key=self.llm.client.api_key, temperature=0)
        self.transformer = LLMGraphTransformer(llm=chat, allowed_nodes=["Artist"],
                                               allowed_relationships=[("Artist", "INFLUENCED_BY", "Artist")])
        self.dictionary = DictionaryLinker(corpus, kb=corpus.artists)

    def extract(self, passage, mentions=None) -> list[Triple]:
        """Le menzioni vengono ignorate: le entità le trova il modello."""
        text = f"Page subject: {self.corpus.names[passage.page_id]}.\n{passage.text}"
        with get_usage_metadata_callback() as callback:
            graph = self.transformer.convert_to_graph_documents([Document(page_content=text)])[0]
        for usage in callback.usage_metadata.values():
            self.llm.add_usage(usage["input_tokens"], usage["output_tokens"])
        triples = []
        for relation in graph.relationships:  # (source)-[:INFLUENCED_BY]->(target)
            head = self.dictionary.candidates(str(relation.source.id), k=1)
            tail = self.dictionary.candidates(str(relation.target.id), k=1)
            if head and tail:
                triples.append(Triple(head=head[0], tail=tail[0]))
        return unique(triples)
