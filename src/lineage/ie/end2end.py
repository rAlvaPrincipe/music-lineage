"""End-to-end extraction with an LLM: from the text straight to the graph, without separate steps.

It uses LangChain's LLMGraphTransformer, the most widespread tool to build knowledge graphs with an LLM:
you tell it which nodes and which relations to look for, and it returns a graph. The nodes are names
("Pink Floyd"): we link them to the pages with the linking dictionary.

It is evaluated as a relations model:  python -m lineage.ie.relations.evaluate --model end2end
"""
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.documents import Document
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_openai import ChatOpenAI

from ..llm import LLM
from ..schema import Triple
from .corpus import Corpus
from .linking.dictionary import Dictionary
from .relations import unique


class End2End:
    def __init__(self, corpus: Corpus, model: str | None = None):
        self.corpus = corpus
        self.llm = LLM(model)  # configuration from .env and token count
        chat = ChatOpenAI(model=self.llm.model, base_url=str(self.llm.client.base_url),
                          api_key=self.llm.client.api_key, temperature=self.llm.temperature)  # from .env
        self.transformer = LLMGraphTransformer(llm=chat, allowed_nodes=["Artist"],
                                               allowed_relationships=[("Artist", "INFLUENCED_BY", "Artist")])
        self.dictionary = Dictionary(corpus, kb=corpus.artists)

    def extract(self, passage, mentions=None) -> list[Triple]:
        """The mentions are ignored: the model finds the entities."""
        text = f"Page subject: {self.corpus.names[passage.page_id]}.\n{passage.text}"
        with get_usage_metadata_callback() as callback:
            graph = self.transformer.convert_to_graph_documents([Document(page_content=text)])[0]
        for usage in callback.usage_metadata.values():
            self.llm.tokens += usage["total_tokens"]
        triples = []
        for relation in graph.relationships:  # (source)-[:INFLUENCED_BY]->(target)
            head = self.dictionary.candidates(str(relation.source.id), k=1)
            tail = self.dictionary.candidates(str(relation.target.id), k=1)
            if head and tail:
                triples.append(Triple(head=head[0], tail=tail[0]))
        return unique(triples)
