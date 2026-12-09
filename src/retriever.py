"""Retrieve indexed chunks using Okapi BM25."""

import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .bm25 import BM25
from .schemas import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)
from .tokenizer import Tokenizer


class Retriever:
    """Rank indexed chunks and construct search results."""

    def __init__(self, index_path: str) -> None:
        """Initialize the retriever and its tokenizer."""
        self.index_path = Path(index_path)

        self.page_content: list[str] = []
        self.tokens: list[list[str]] = []
        self.metadata: list[dict[str, Any]] = []

        self.bm25: BM25 | None = None
        self.tokenizer = Tokenizer()

        self.stop_words = {
            "what", "which", "how", "who",
            "where", "when", "why",
            "is", "are", "was", "were",
            "a", "an", "the",
            "does", "do", "did",
        }

    def load_chunks(self) -> None:
        """Load indexed content, tokens and metadata."""
        try:
            with self.index_path.open(
                "r", encoding="utf-8"
            ) as file:
                index = json.load(file)

        except json.JSONDecodeError as err:
            raise ValueError(
                f"Invalid index JSON: {self.index_path}"
            ) from err

        if not isinstance(index, dict):
            raise ValueError("Invalid index structure")

        files = index.get("files")

        if not isinstance(files, dict):
            raise ValueError("Missing index files")

        self.bm25 = None
        self.tokens.clear()
        self.page_content.clear()
        self.metadata.clear()

        for path, file_data in files.items():
            if not isinstance(file_data, dict):
                raise ValueError(
                    f"Invalid file entry: {path}"
                )

            chunks = file_data.get("chunks")

            if not isinstance(chunks, list):
                raise ValueError(
                    f"Invalid chunks: {path}"
                )

            for chunk in chunks:
                self._load_chunk(chunk)

    def _load_chunk(self, chunk: Any) -> None:
        """Validate and load an individual indexed chunk."""
        if not isinstance(chunk, dict):
            raise ValueError("Invalid chunk structure")

        content = chunk.get("page_content")
        tokens = chunk.get("tokens")
        metadata = chunk.get("metadata")

        if not isinstance(content, str):
            raise ValueError("Invalid chunk content")

        if not 0 < len(content) <= 2000:
            raise ValueError("Invalid chunk length")

        if not isinstance(tokens, list):
            raise ValueError("Invalid chunk tokens")

        if not all(isinstance(token, str) for token in tokens):
            raise ValueError("Chunk tokens must be strings")

        if not isinstance(metadata, dict):
            raise ValueError("Invalid chunk metadata")

        if not isinstance(metadata.get("source"), str):
            raise ValueError("Missing chunk source")

        start = metadata.get("start_index")

        if type(start) is not int or start < 0:
            raise ValueError("Invalid chunk start index")

        self.page_content.append(content)
        self.tokens.append(tokens)
        self.metadata.append(metadata)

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
            raise ValueError("k must be a positive integer")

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
                "page_content": self.page_content[index],
                "tokens": self.tokens[index],
                "metadata": self.metadata[index],
                "score": score,
            })

        return results

    @staticmethod
    def to_source(
        result: dict[str, Any],
    ) -> MinimalSource:
        """Convert a retrieved chunk into a source location."""
        start = result["metadata"]["start_index"]

        return MinimalSource(
            file_path=result["metadata"]["source"],
            first_character_index=start,
            last_character_index=(
                start + len(result["page_content"])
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
        """Retrieve sources for every dataset question."""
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

    @staticmethod
    def save(
        results: StudentSearchResults,
        dataset_path: str,
        save_directory: str,
    ) -> Path:
        """Save search results and return the output path."""
        output_dir = Path(save_directory)

        output_path = output_dir / Path(dataset_path).name

        if output_path.resolve() == Path(dataset_path).resolve():
            raise ValueError(
                "Output must not overwrite the input dataset"
            )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            results.model_dump_json(indent=4),
            encoding="utf-8",
        )

        return output_path
