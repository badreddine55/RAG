"""Split source files into indexed text and code chunks."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import (
    Language,
    RecursiveCharacterTextSplitter,
)


class Chunker:
    """Create code and documentation chunks."""

    def __init__(
        self,
        max_chunk_size: int = 2000,
    ) -> None:
        """Initialize the code and documentation splitters."""
        if not 0 < max_chunk_size <= 2000:
            raise ValueError(
                "max_chunk_size must be between 1 and 2000"
            )

        self.splitter_md = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=0,
            separators=["\n# ", ".\n", "\n", " ", ""],
            add_start_index=True,
        )

        self.splitter_code = (
            RecursiveCharacterTextSplitter.from_language(
                language=Language.PYTHON,
                chunk_size=max_chunk_size,
                chunk_overlap=0,
                add_start_index=True,
            )
        )

    @staticmethod
    def read_file(path: Path) -> str:
        """Read a UTF-8 source file."""
        return path.read_text(
            encoding="utf-8",
            errors="ignore",
        )

    def load_documents(
        self,
        paths: list[str],
    ) -> list[Document]:
        """Load non-empty files with source metadata."""
        documents: list[Document] = []

        for file_path in paths:
            path = Path(file_path)
            page_content = self.read_file(path)

            if not page_content.strip():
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
        """Split documentation into text chunks."""
        return self.splitter_md.split_documents(documents)

    def chunk_file(self, path: str) -> list[Document]:
        """Split one file according to its extension."""
        documents = self.load_documents([path])

        if not documents:
            return []

        if Path(path).suffix.lower() == ".py":
            return self.chunk_code(documents)

        return self.chunk_docs(documents)
