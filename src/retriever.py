"""BM25 retrieval over the indexed chunks, plus dataset-level search."""

import json
from pathlib import Path

from tqdm import tqdm
from .tokenizer import Tokenize
from .bm25 import BM25
from .schemas import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)


class Retriever:
    """Rank indexed chunks with BM25 and build search results."""

    def __init__(self, index_path: str) -> None:
        """Initialize the retriever."""
        self.index_path = index_path
        self.page_content: list[str] = []
        self.tokens: list[list[str]] = []
        self.metadata: list[dict] = []
        self.bm25: BM25 | None = None
        self.tokenizer = Tokenize()

    def load_chunks(self) -> None:
        """Load chunk texts and metadata from the index file."""
        with Path(self.index_path).open("r", encoding="utf-8") as file:
            index = json.load(file)

        self.tokens.clear()
        self.page_content.clear()
        self.metadata.clear()

        for file_data in index["files"].values():
            for chunk in file_data["chunks"]:
                self.page_content.append(chunk["page_content"])
                self.tokens.append(chunk["tokens"])
                self.metadata.append(chunk["metadata"])


    def build_bm25(self, k1: float = 1.2, b: float = 0.5) -> None:
        """Build the BM25 search model using indexed tokens."""
        self.bm25 = BM25(self.tokens, k1=k1, b=b)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Return the top K relevant chunks using BM25."""
        if self.bm25 is None:
            raise RuntimeError("BM25 has not been initialized.")

        if k <= 0:
            return []

        tokens = self.tokenizer.tokenize(query)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        top_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )[:k]

        results = []

        for index in top_indices:
            score = float(scores[index])

            if score <= 0:
                continue

            results.append({
                "origine_content": self.page_content[index],
                "parccer_content": self.tokens[index],
                "metadata": self.metadata[index],
                "score": score,
            })

        return results
    def to_source(self, result: dict) -> MinimalSource:
        """Convert one search result into a source location."""
        start = result["metadata"]["start_index"]
        return MinimalSource(
            file_path=result["metadata"]["source"],
            first_character_index=start,
            last_character_index=start + len(result["origine_content"]),
        )

    def search_sources(self, query: str, k: int = 5) -> list[MinimalSource]:
        """Return the top-k results as source locations."""
        return [self.to_source(r) for r in self.search(query, k)]

    def search_question(
        self,
        item: UnansweredQuestion,
        k: int,
    ) -> MinimalSearchResults:
        """Retrieve the top-k sources for one question.

        Args:
            item: The question (an AnsweredQuestion works too).
            k: Number of sources to retrieve.

        Returns:
            The results, with the same question_id as the input.
        """
        sources: list[MinimalSource] = []

        if item.question.strip():
            sources = self.search_sources(item.question, k)

        return MinimalSearchResults(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=sources,
        )

    def search_all(self, dataset: RagDataset, k: int) -> StudentSearchResults:
        """Search every question of a dataset."""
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

        return StudentSearchResults(search_results=retrieved, k=k)

    def save(
        self,
        results: StudentSearchResults,
        dataset_path: str,
        save_directory: str,
    ) -> Path:
        """Save search results to a JSON file and return its path."""
        try:
            output_dir = Path(save_directory)
            output_dir.mkdir(parents=True, exist_ok=True)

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