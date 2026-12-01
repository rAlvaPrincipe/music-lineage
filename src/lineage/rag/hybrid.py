"""Hybrid retrieval: BM25 and dense together, merged with Reciprocal Rank Fusion (fusion.py).

A paragraph gets 1 / (60 + position) from every list it is in: only the positions count, because the scores of
BM25 and of the cosine are on different scales. A paragraph high in both lists wins.
"""
from .dense import Dense
from .fusion import RankFusion
from .sparse import BM25


class Hybrid(RankFusion):
    def __init__(self, corpus):
        super().__init__(corpus, [BM25(), Dense()])
