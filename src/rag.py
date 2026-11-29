"""Coordinate indexing, retrieval and evaluation workflows."""

import sys

from pathlib import Path

from langchain_core.documents import Document
from tqdm import tqdm

from .dataset_loader import DatasetLoader
from .evaluator import Evaluator
from .indexer import Indexer
from .models import Chunk
from .parccer import Parccer
from .retriever import Retriever
from .errors import handle_errors
from .context_builder import ContextBuilder
from .generator import Generator
from .schemas import MinimalAnswer, UnansweredQuestion, StudentSearchResults, StudentSearchResultsAndAnswer

class RAG:
    """Coordinate the RAG pipeline components."""

    def __init__(
        self,
        directory: str = "data/raw/vllm-0.10.1",
        index_path: str = "data/processed/index.json",
    ) -> None:
        """Store the corpus and index locations."""
        self.directory = directory
        self.index_path = index_path

    @staticmethod
    def _non_empty(paths: list[str]) -> list[str]:
        """Return paths of files that are not empty."""
        return [
            path for path in paths
            if Path(path).stat().st_size > 0
        ]

    @handle_errors
    def index(
        self,
        max_chunk_size: int = 2000,
    ) -> None:
        """Index new and modified files."""
        if not 0 < max_chunk_size <= 2000:
            raise ValueError(
                "max_chunk_size must be between 1 and 2000"
            )

        code_paths, doc_paths = Parccer().load_files(
            self.directory
        )

        code_paths = self._non_empty(code_paths)
        doc_paths = self._non_empty(doc_paths)

        all_paths = code_paths + doc_paths

        chunker = Chunk(
            directory=self.directory,
            max_chunk_size=max_chunk_size,
        )

        indexer = Indexer(
            index_path=self.index_path,
            max_chunk_size=max_chunk_size,
            code_overlap=0,
            doc_overlap=0,
        )

        changes = indexer.detect_changes(all_paths)

        if indexer.config_changed():
            print(
                "Configuration changed. Rebuilding index...",
                file=sys.stderr,
            )

            to_process = all_paths
            indexer.reset_index()

        else:
            to_process = (
                changes["new"] + changes["modified"]
            )

        chunks: dict[str, list[Document]] = {}

        for path in tqdm(
            to_process,
            desc="Chunking",
            unit="file",
        ):
            file_chunks = chunker.chunk_file(path)

            chunks[path] = file_chunks

        for path, file_chunks in tqdm(
            chunks.items(),
            desc="Indexing",
            unit="file",
        ):
            if file_chunks:
                indexer.update_file(path, file_chunks)

            else:
                indexer.index["files"].pop(path, None)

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
            f"under {Path(self.index_path).parent}/"
        )

    def _load_retriever(self) -> Retriever:
        """Load the saved index and initialize BM25."""
        retriever = Retriever(self.index_path)

        try:
            retriever.load_chunks()

        except FileNotFoundError as err:
            raise ValueError(
                f"Index not found: {self.index_path}. "
                "Run index first."
            ) from err

        retriever.build_bm25()

        return retriever

    @handle_errors
    def search(
        self,
        query: str,
        k: int = 5,
    ) -> None:
        """Print the top-k sources for one question."""
        query = str(query)

        if not query.strip():
            raise ValueError("The question must not be empty")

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
    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results",
    ) -> None:
        """Search a dataset and save its retrieval results."""
        dataset = DatasetLoader.load_dataset(dataset_path)

        retriever = self._load_retriever()

        results = retriever.search_all(dataset, k)

        output = retriever.save(
            results,
            dataset_path,
            save_directory,
        )

        print(f"Saved student_search_results to {output}")

    @handle_errors
    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Evaluate saved retrieval results."""
        scores = Evaluator().evaluate_files(
            student_search_results_path,
            dataset_path,
        )

        for k, value in scores.items():
            print(f"Recall@{k}: {value:.3f}")

    @handle_errors
    def answer(self, query: str, k: int = 5) -> None:
        """Generate an answer using the top-k retrieved sources."""
        if not query.strip():
            raise ValueError("Query must not be empty")

        if k <= 0:
            raise ValueError("k must be greater than zero")

        question = UnansweredQuestion(question=query)

        retriever = self._load_retriever()
        sources = retriever.search_sources(question.question, k=k)

        builder = ContextBuilder(self.directory)
        context = builder.build_context(sources)

        generator = Generator()
        answer = generator.generate(question.question, context)

        result = MinimalAnswer(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources,
            answer=answer,
        )

        print(result.model_dump_json(indent=4))
    @handle_errors
    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
    ) -> None:
        """Generate answers for a dataset of retrieved sources."""
        input_path = Path(student_search_results_path)

        if not input_path.is_file():
            raise FileNotFoundError(
                f"Search results not found: {input_path}"
            )

        search_results = StudentSearchResults.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )

        builder = ContextBuilder(self.directory)
        generator = Generator()

        answers: list[MinimalAnswer] = []

        for result in tqdm(
            search_results.search_results,
            desc="Generating answers",
            unit="question",
        ):
            context = builder.build_context(
                result.retrieved_sources
            )

            answer = generator.generate(
                result.question,
                context,
            )

            answers.append(
                MinimalAnswer(
                    question_id=result.question_id,
                    question=result.question,
                    retrieved_sources=result.retrieved_sources,
                    answer=answer,
                )
            )

        final_results = StudentSearchResultsAndAnswer(
            search_results=answers,
            k=search_results.k,
        )

        output_directory = Path(save_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        output_path = output_directory / input_path.name

        output_path.write_text(
            final_results.model_dump_json(indent=4),
            encoding="utf-8",
        )

        print(
            f"Saved student_search_results_and_answer "
            f"to {output_path}"
        )