"""Coordinate indexing, retrieval and generation workflows."""

import hashlib
import json
import sys
from pathlib import Path

from langchain_core.documents import Document
from tqdm import tqdm

from .cache import Cache
from .chunker import Chunker
from .context_builder import ContextBuilder
from .dataset_loader import DatasetLoader
from .errors import handle_errors
from .evaluator import Evaluator
from .indexer import Indexer
from .parser import Parser
from .retriever import Retriever
from .schemas import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)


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

    @staticmethod
    def _validate_k(k: int) -> None:
        """Validate the requested retrieval depth."""
        if type(k) is not int or k <= 0:
            raise ValueError(
                "k must be a positive integer"
            )

    @handle_errors
    def index(
        self,
        max_chunk_size: int = 2000,
    ) -> None:
        """Index new and modified corpus files."""
        if (
            type(max_chunk_size) is not int
            or not 0 < max_chunk_size <= 2000
        ):
            raise ValueError(
                "max_chunk_size must be between 1 and 2000"
            )

        code_paths, doc_paths = Parser().load_files(
            self.directory
        )

        code_paths = self._non_empty(code_paths)
        doc_paths = self._non_empty(doc_paths)

        all_paths = code_paths + doc_paths

        chunker = Chunker(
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
                "Configuration changed. Rebuilding entire index...",
                file=sys.stderr,
            )

            to_process = all_paths
            indexer.reset_index()

        else:
            to_process = changes["new"] + changes["modified"]

            if not to_process and not changes["deleted"]:
                print("Index is up to date.")

            else:
                print(
                    f"Incremental indexing: {len(to_process)} "
                    f"files to process, "
                    f"{len(changes['deleted'])} to remove."
                )

        chunks: dict[str, list[Document]] = {}

        if to_process:
            for path in tqdm(
                to_process,
                desc="Chunking",
                unit="file",
            ):
                chunks[path] = chunker.chunk_file(path)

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

        print("\nIndexing summary:")
        print(f"  New:          {len(changes['new'])}")
        print(f"  Modified:     {len(changes['modified'])}")
        print(f"  Deleted:      {len(changes['deleted'])}")
        print(f"  Unchanged:    {len(changes['unchanged'])}")
        print(f"  Processed:    {len(to_process)}")
        print(f"  Total files:  {len(indexer.index['files'])}")
        print(f"  Total chunks: {total}")

        print(f"\nIndex saved to {self.index_path}")

    def _load_retriever(self) -> Retriever:
        """Load the saved index and initialize BM25."""
        retriever = Retriever(self.index_path)

        try:
            retriever.load_chunks()

        except FileNotFoundError as err:
            raise FileNotFoundError(
                f"Index not found: {self.index_path}. "
                "Run index first."
            ) from err

        retriever.build_bm25()

        return retriever

    def _search_sources(
        self,
        query: str,
        k: int,
        cache: Cache,
    ) -> list[MinimalSource]:
        """Retrieve sources or reuse cached results."""
        sources = cache.get_query(query, k)

        if sources is None:
            retriever = self._load_retriever()
            sources = retriever.search_sources(query, k)
            cache.save_query(query, k, sources)

        return sources

    def search_data(
        self,
        query: str,
        k: int = 5,
    ) -> list[MinimalSource]:
        """Return the top-k sources for one question."""
        self._validate_k(k)

        query = str(query)

        if not query.strip():
            raise ValueError("Question must not be empty")

        cache = Cache(index_path=self.index_path)

        return self._search_sources(query, k, cache)

    @handle_errors
    def search(
        self,
        query: str,
        k: int = 5,
    ) -> None:
        """Print the top-k sources for one question."""
        sources = self.search_data(query, k)

        if not sources:
            print("No matching sources found.")
            return

        for source in sources:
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
        """Search a dataset using cached or retrieved sources."""
        self._validate_k(k)

        dataset = DatasetLoader.load_dataset(dataset_path)

        cache = Cache(index_path=self.index_path)
        retriever = None

        results: list[MinimalSearchResults] = []

        for question in tqdm(
            dataset.rag_questions,
            desc="Searching dataset",
            unit="question",
        ):
            sources = cache.get_query(question.question, k)

            if sources is None:
                if not question.question.strip():
                    sources = []

                else:
                    if retriever is None:
                        retriever = self._load_retriever()

                    sources = retriever.search_sources(
                        question.question,
                        k,
                    )

                cache.save_query(
                    question.question,
                    k,
                    sources,
                    write=False,
                )

            results.append(
                MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=sources,
                )
            )

        cache.save()

        final_results = StudentSearchResults(
            search_results=results,
            k=k,
        )

        output_directory = Path(save_directory)

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = output_directory / Path(dataset_path).name

        if output_path.resolve() == Path(dataset_path).resolve():
            raise ValueError("Output must not overwrite the input file")

        output_path.write_text(
            final_results.model_dump_json(indent=4),
            encoding="utf-8",
        )

        print(f"Saved student_search_results to {output_path}")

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

    def answer_data(
        self,
        query: str,
        k: int = 5,
    ) -> MinimalAnswer:
        """Return an answer using cached or retrieved sources."""
        self._validate_k(k)

        query = str(query)

        if not query.strip():
            raise ValueError("Question must not be empty")

        question = UnansweredQuestion(question=query)

        cache = Cache(index_path=self.index_path)
        sources = self._search_sources(query, k, cache)

        answer_config = "Qwen/Qwen3-0.6B|prompt_v1"
        answer = cache.get_answer(query, k, answer_config)

        if answer is None:
            if not sources:
                answer = (
                    "Insufficient context to answer the question."
                )

            else:
                from .generator import Generator

                builder = ContextBuilder(self.directory)
                context = builder.build_context(sources)

                generator = Generator()

                answer = generator.generate(
                    question.question,
                    context,
                )

            cache.save_answer(query, k, answer, answer_config)

        return MinimalAnswer(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources,
            answer=answer,
        )

    @handle_errors
    def answer(
        self,
        query: str,
        k: int = 5,
    ) -> None:
        """Generate and print an answer as JSON."""
        result = self.answer_data(query, k)
        print(result.model_dump_json(indent=4))

    @handle_errors
    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
    ) -> None:
        """Generate answers using provided sources and cached answers."""
        input_path = Path(student_search_results_path)

        search_results = StudentSearchResults.model_validate_json(
            input_path.read_text(encoding="utf-8")
        )

        output_directory = Path(save_directory)
        output_path = output_directory / input_path.name

        if output_path.resolve() == input_path.resolve():
            raise ValueError(
                "Output must not overwrite the input file"
            )

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        from .generator import Generator

        cache = Cache(index_path=self.index_path)

        builder = ContextBuilder(self.directory)
        generator: Generator | None = None

        answer_config = "Qwen/Qwen3-0.6B|prompt_v1"
        k = search_results.k

        answers: list[MinimalAnswer] = []

        for result in tqdm(
            search_results.search_results,
            desc="Generating answers",
            unit="question",
        ):
            answer: str | None
            query = result.question
            sources = result.retrieved_sources

            if not query.strip():
                answer = "The question is empty."

            elif not sources:
                answer = (
                    "Insufficient context to answer the question."
                )

            else:
                cache_query = query

                if cache.get_query(query, k) != sources:
                    source_data = json.dumps(
                        [source.model_dump() for source in sources],
                        sort_keys=True,
                    )

                    fingerprint = hashlib.sha256(
                        source_data.encode("utf-8")
                    ).hexdigest()

                    cache_query = f"dataset:{fingerprint}:{query}"

                answer = cache.get_answer(
                    cache_query,
                    k,
                    answer_config,
                )

                if answer is None:
                    context = builder.build_context(sources)

                    if generator is None:
                        generator = Generator()

                    answer = generator.generate(query, context)

                    cache.save_query(
                        cache_query,
                        k,
                        sources,
                        write=False,
                    )

                    cache.save_answer(
                        cache_query,
                        k,
                        answer,
                        answer_config,
                        write=False,
                    )

            answers.append(
                MinimalAnswer(
                    question_id=result.question_id,
                    question=result.question,
                    retrieved_sources=result.retrieved_sources,
                    answer=answer,
                )
            )

        cache.save()

        final_results = StudentSearchResultsAndAnswer(
            search_results=answers,
            k=search_results.k,
        )

        output_path.write_text(
            final_results.model_dump_json(indent=4),
            encoding="utf-8",
        )

        print(
            f"Saved student_search_results_and_answer "
            f"to {output_path}"
        )
