"""Split source files into indexed text and code chunks."""

from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import (
    Language,
    RecursiveCharacterTextSplitter,
)


class Chunk:
    """Create code and documentation chunks with source metadata."""

    def __init__(
        self,
        directory: str = "",
        max_chunk_size: int = 2000,
    ) -> None:
        """Initialize the code and documentation splitters."""
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be positive")

        self.directory = directory
        self._max_chunk_size = max_chunk_size

        self.splitter_md = RecursiveCharacterTextSplitter(
            chunk_size=self._max_chunk_size,
            chunk_overlap=0,
            separators=["\n# ", ".\n", "\n", " ", ""],
            add_start_index=True,
        )

        self.splitter_code = (
            RecursiveCharacterTextSplitter.from_language(
                language=Language.PYTHON,
                chunk_size=self._max_chunk_size,
                chunk_overlap=0,
                add_start_index=True,
            )
        )

    @staticmethod
    def safe_read(path: Path) -> str | None:
        """Read a UTF-8 file or return None on an I/O error."""
        try:
            return path.read_text(
                encoding="utf-8",
                errors="ignore",
            )
        except OSError:
            return None

    def load_documents(
        self,
        paths: list[str],
    ) -> list[Document]:
        """Load non-empty files with their source metadata."""
        documents: list[Document] = []

        for file_path in paths:
            path = Path(file_path)
            page_content = self.safe_read(path)

            if not page_content or not page_content.strip():
                continue

            documents.append(
                Document(
                    page_content=page_content,
                    metadata={
                        "source": path.as_posix(),
                        "file_name": path.name,
                        "suffix": path.suffix,
                    },
                )
            )

        return documents

    def chunk_code(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """Split Python documents into code chunks."""
        return self.splitter_code.split_documents(documents)

    def chunk_docs(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """Split Markdown and text documents into chunks."""
        return self.splitter_md.split_documents(documents)

    def chunk_all(
        self,
        code_paths: list[str],
        doc_paths: list[str],
    ) -> dict[str, list[Document]]:
        """Process and group all chunks by source file."""
        code_chunks = self.chunk_code(
            self.load_documents(code_paths)
        )

        doc_chunks = self.chunk_docs(
            self.load_documents(doc_paths)
        )

        grouped: dict[str, list[Document]] = defaultdict(list)

        for chunk in code_chunks + doc_chunks:
            grouped[chunk.metadata["source"]].append(chunk)

        return dict(grouped)

    def chunk_file(self, path: str) -> list[Document]:
        """Split a single file according to its extension."""
        documents = self.load_documents([path])

        if not documents:
            return []

        if Path(path).suffix.lower() == ".py":
            return self.chunk_code(documents)

        return self.chunk_docs(documents)

    def get_chunk_count(
        self,
        chunks: list[Document],
    ) -> int:
        """Return the total number of chunks."""
        return len(chunks)