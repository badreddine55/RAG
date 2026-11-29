"""Retrieve indexed chunks using BM25."""

import json

from pathlib import Path
from typing import Any

from tqdm import tqdm

from .bm25 import BM25
from .tokenizer import Tokenize
from .schemas import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)


class Retriever:
    """Rank indexed chunks and construct search results."""

    def __init__(self, index_path: str) -> None:
        """Initialize the retriever and its tokenizer."""
        self.index_path = index_path

        self.page_content: list[str] = []
        self.tokens: list[list[str]] = []
        self.metadata: list[dict[str, Any]] = []

        self.bm25: BM25 | None = None
        self.tokenizer = Tokenize()
        self.stop_words = {
            "what", "which", "how", "who",
            "where", "when", "why",
            "is", "are", "was", "were",
            "a", "an", "the",
            "does", "do", "did",
        }

    def load_chunks(self) -> None:
        """Load indexed content, tokens and metadata."""
        with Path(self.index_path).open(
            "r", encoding="utf-8"
        ) as file:
            index = json.load(file)

        self.bm25 = None

        self.tokens.clear()
        self.page_content.clear()
        self.metadata.clear()

        for file_data in index["files"].values():
            for chunk in file_data["chunks"]:
                self.page_content.append(
                    chunk["page_content"]
                )

                self.tokens.append(chunk["tokens"])
                self.metadata.append(chunk["metadata"])

    def build_bm25(
        self,
        k1: float = 1.2,
        b: float = 1.0,
    ) -> None:
        """Build BM25 using the indexed chunk tokens."""
        self.bm25 = BM25(
            self.tokens,
            k1=k1,
            b=b,
        )

    def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return the top-k relevant chunks."""
        if self.bm25 is None:
            raise RuntimeError(
                "BM25 has not been initialized"
            )

        if k <= 0:
            return []

        tokens = self.tokenizer.tokenize(query)

        filtered_tokens = [
            token for token in tokens
            if token not in self.stop_words
        ]

        if filtered_tokens:
            tokens = filtered_tokens
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        top_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )[:k]

        results: list[dict[str, Any]] = []

        for index in top_indices:
            score = scores[index]

            if score <= 0:
                continue

            results.append({
                "origine_content": self.page_content[index],
                "parccer_content": self.tokens[index],
                "metadata": self.metadata[index],
                "score": score,
            })

        return results

    def to_source(
        self,
        result: dict[str, Any],
    ) -> MinimalSource:
        """Convert a retrieved chunk into a source location."""
        start = result["metadata"]["start_index"]

        return MinimalSource(
            file_path=result["metadata"]["source"],
            first_character_index=start,
            last_character_index=(
                start + len(result["origine_content"])
            ),
        )

    def search_sources(
        self,
        query: str,
        k: int = 5,
    ) -> list[MinimalSource]:
        """Return the top-k source locations."""
        return [
            self.to_source(result)
            for result in self.search(query, k)
        ]

    def search_question(
        self,
        item: UnansweredQuestion,
        k: int,
    ) -> MinimalSearchResults:
        """Retrieve sources for one dataset question."""
        sources: list[MinimalSource] = []

        if item.question.strip():
            sources = self.search_sources(
                item.question,
                k,
            )

        return MinimalSearchResults(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=sources,
        )

    def search_all(
        self,
        dataset: RagDataset,
        k: int,
    ) -> StudentSearchResults:
        """Retrieve sources for every question in a dataset."""
        if k <= 0:
            raise ValueError("k must be a positive integer")

        retrieved = [
            self.search_question(question, k)
            for question in tqdm(
                dataset.rag_questions,
                desc="Searching dataset",
                unit="question",
            )
        ]

        return StudentSearchResults(
            search_results=retrieved,
            k=k,
        )

    def save(
        self,
        results: StudentSearchResults,
        dataset_path: str,
        save_directory: str,
    ) -> Path:
        """Save search results and return the output path."""
        try:
            output_dir = Path(save_directory)

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_path = output_dir / Path(dataset_path).name

            output_path.write_text(
                results.model_dump_json(indent=4),
                encoding="utf-8",
            )

        except OSError as err:
            raise ValueError(
                f"Cannot save search results: {err}"
            ) from err

        return output_path