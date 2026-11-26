"""Coordinate indexing, search and evaluation workflows."""

from pathlib import Path
from tqdm import tqdm
import sys
from .dataset_loader import DatasetLoader
from .evaluator import Evaluator
from .indexer import Indexer
from .models import Chunk
from .parccer import Parccer
from .retriever import Retriever
from .errors import handle_errors

class RAG:
    """Manage the indexing and retrieval workflows."""

    def __init__(
        self,
        directory: str = "data/raw/vllm-0.10.1",
        index_path: str = "data/processed/index.json",
    ) -> None:
        """Store the corpus location, index location and chunk size."""
        self.directory = directory
        self.index_path = index_path

    @staticmethod
    def _non_empty(paths: list[str]) -> list[str]:
        """Keep only the files that are not empty."""
        return [p for p in paths if Path(p).stat().st_size > 0]

    @handle_errors
    def index(self, max_chunk_size: int = 2000) -> None:
        """Index new and modified files, and remove deleted files."""
        code_paths, doc_paths = Parccer().load_files(self.directory)
        code_paths = self._non_empty(code_paths)
        doc_paths = self._non_empty(doc_paths)
        all_paths = code_paths + doc_paths

        chunker = Chunk(
            directory=self.directory,
            max_chunk_size=max_chunk_size,
        )
        indexer = Indexer(self.index_path, max_chunk_size, 0, 0)
        changes = indexer.detect_changes(all_paths)

        if indexer.config_changed():
            print(
                "Configuration changed. Rebuilding index...",
                file=sys.stderr,
            )
            to_process = all_paths
            indexer.reset_index()
        else:
            to_process = changes["new"] + changes["modified"]

        chunks: dict[str, list] = {}
        for path in tqdm(to_process, desc="Chunking", unit="file"):
            file_chunks = chunker.chunk_file(path)
            if file_chunks:
                chunks[path] = file_chunks

        for path, file_chunks in tqdm(
            chunks.items(),
            desc="Indexing",
            unit="file",
        ):
            indexer.update_file(path, file_chunks)

        for path in changes["deleted"]:
            indexer.index["files"].pop(path, None)

        indexer.save_index()

        total = sum(
            len(info["chunks"])
            for info in indexer.index["files"].values()
        )
        print("New:", len(changes["new"]))
        print("Modified:", len(changes["modified"]))
        print("Deleted:", len(changes["deleted"]))
        print("Unchanged:", len(changes["unchanged"]))
        print(
            f"Ingestion complete! Indexed {total} chunks "
            "under data/processed/"
        )
    def _load_retriever(self) -> Retriever:
        """Build a ready-to-use retriever from the saved index."""
        retriever = Retriever(self.index_path)

        try:
            retriever.load_chunks()
        except FileNotFoundError as err:
            raise ValueError(
                f"Index not found: {self.index_path}. Run index first."
            ) from err

        retriever.build_bm25()
        return retriever

    @handle_errors
    def search(self, query: str, k: int = 5) -> None:
        """Print the top-k sources for one question."""
        query = str(query)
        if not query.strip():
            raise ValueError("The question must be not empty")

        if k <= 0:
            raise ValueError("k must be a positive integer")

        retriever = self._load_retriever()

        for source in retriever.search_sources(query, k):
            print(
                f"{source.file_path} "
                f"[{source.first_character_index}:"
                f"{source.last_character_index}]"
            )

    @handle_errors
    def search_dataset(self, dataset_path: str, k: int = 10, save_directory: str = "data/output/search_results") -> None:
        """Search every question of a dataset and save the results."""
        dataset = DatasetLoader.load_dataset(dataset_path)
        retriever = self._load_retriever()

        results = retriever.search_all(dataset, k)
        output = retriever.save(results, dataset_path, save_directory)

        print(f"Saved student_search_results to {output}")

    @handle_errors
    def evaluate(self, student_search_results_path: str, dataset_path: str) -> None:
        """Print recall@k of saved search results."""
        scores = Evaluator().evaluate_files(
            student_search_results_path,
            dataset_path,
        )

        for k, value in scores.items():
            print(f"Recall@{k}: {value:.3f}")