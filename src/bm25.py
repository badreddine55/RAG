"""Implementation of Okapi BM25 with an inverted index."""

import math

from collections import Counter


class BM25:
    """Rank tokenized documents using Okapi BM25."""

    def __init__(
        self,
        corpus: list[list[str]],
        k1: float = 1.2,
        b: float = 1.0,
    ) -> None:
        """Build the BM25 index over pre-tokenized documents."""
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be positive and finite")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.k1 = k1
        self.b = b

        self.num_docs = 0
        self.avgdl = 0.0

        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.idf: dict[str, float] = {}

        self.document_frequencies: dict[str, int] = {}

        self._calculate_doc_lengths(corpus)
        self._calculate_term_frequencies(corpus)
        self._calculate_idf()

    def _calculate_doc_lengths(
        self,
        corpus: list[list[str]],
    ) -> None:
        """Calculate document lengths and their average."""
        self.num_docs = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]

        self.avgdl = (
            sum(self.doc_len) / self.num_docs
            if self.num_docs
            else 0.0
        )

    def _calculate_term_frequencies(
        self,
        corpus: list[list[str]],
    ) -> None:
        """Calculate document frequencies and build postings."""
        for doc_id, chunk in enumerate(corpus):
            tf = Counter(chunk)

            for term, freq in tf.items():
                self.document_frequencies[term] = (
                    self.document_frequencies.get(term, 0) + 1
                )

                self.postings.setdefault(
                    term, []
                ).append((doc_id, freq))

    def _calculate_idf(self) -> dict[str, float]:
        """Calculate inverse document frequencies."""
        for term, df in self.document_frequencies.items():
            non_df = self.num_docs - df

            self.idf[term] = math.log(
                1 + (non_df + 0.5) / (df + 0.5)
            )

        return self.idf

    def get_scores(
        self,
        query_tokens: list[str],
    ) -> list[float]:
        """Calculate BM25 relevance scores for all documents."""
        scores: list[float] = [0.0] * self.num_docs

        if self.avgdl == 0:
            return scores

        for token in query_tokens:
            if token not in self.idf:
                continue

            idf = self.idf[token]

            for doc_id, freq in self.postings[token]:
                numerator = freq * (self.k1 + 1)

                denominator = freq + self.k1 * (
                    1 - self.b
                    + self.b * self.doc_len[doc_id] / self.avgdl
                )

                score = idf * numerator / denominator

                scores[doc_id] += score

        return scores