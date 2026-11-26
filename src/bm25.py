"""Own implementation of Okapi BM25 plus a code-aware tokenizer."""

import heapq
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple


class BM25:
    """Okapi BM25 over a list of tokenized documents (chunks).

    score(q, d) = sum over query terms t of
        idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

    with idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5)), always >= 0.
    """

    def __init__(
        self,
        corpus: list[list[str]],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        """Build the BM25 index over pre-tokenized documents.

        Args:
            corpus: List of tokenized chunks.
            k1: Term frequency saturation (usually 1.2 to 2.0).
            b: Length normalization (0 = none, 1 = full).
        """
        self.k1 = k1
        self.b = b
        self.num_docs = 0
        self.avgdl = 0.0
        self.doc_len: List[int] = []
        self.postings: Dict[str, List[Tuple[int, int]]] = {}
        self.idf: Dict[str, float] = {}
        self.term_frequencies: list[Dict[str, int]] = []
        self.document_frequencies: Dict[str, int] = {}
        
        self._calculate_doc_lengths(corpus)
        self._calculate_term_frequencies(corpus)
        self._calculate_idf()

    def _calculate_doc_lengths(self, corpus: list[list[str]]) -> None:
        """Calculate document lengths and average document length."""
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / len(corpus) if corpus else 0.0
        self.num_docs = len(corpus)

    def _calculate_term_frequencies(self, corpus: list[list[str]]) -> None:
        """Calculate term frequencies for each document."""
        for doc_id, chunk in enumerate(corpus):
            tf = Counter(chunk)
            self.term_frequencies.append(tf)
            for term, freq in tf.items():
                self.document_frequencies[term] = (
                    self.document_frequencies.get(term, 0) + 1
                )
                self.postings.setdefault(term, []).append((doc_id, freq))

    def _calculate_idf(self) -> dict[str, float]:
        """Calculate inverse document frequencies for each term."""
        for term, df in self.document_frequencies.items():
            non_df = self.num_docs - df
            self.idf[term] = math.log(1 + (non_df + 0.5) / (df + 0.5))
        return self.idf
    def get_scores(self, query_tokens: list[str]) -> list[float]:
        """Calculate BM25 scores for all documents."""
        list_scores: list[float] = [0.0] * self.num_docs
        if self.avgdl == 0:
            return list_scores
        for token in query_tokens:
            if token not in self.idf:
                continue
            score_per_t = self.idf[token]
            postings_t = self.postings[token]
            for doc_id, freq in postings_t:
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (
                    1 - self.b
                    + self.b * self.doc_len[doc_id] / self.avgdl
                )

                score = score_per_t * numerator / denominator

                list_scores[doc_id] += score

        return list_scores