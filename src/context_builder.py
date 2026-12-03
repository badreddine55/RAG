"""Build generation context from retrieved sources."""

from pathlib import Path

from .schemas import MinimalSource


class ContextBuilder:
    """Extract and organize retrieved source content."""

    def __init__(self, corpus_root: str) -> None:
        """Initialize and validate the corpus directory."""
        self.corpus_root = Path(corpus_root).resolve()

        self.corpus_root.stat()

        if not self.corpus_root.is_dir():
            raise NotADirectoryError(
                f"Invalid corpus directory: {self.corpus_root}"
            )

    def _read_file(self, file_path: str) -> str:
        """Read a file located inside the corpus."""
        path = Path(file_path).resolve()

        if not path.is_relative_to(self.corpus_root):
            raise ValueError(
                f"File outside corpus: {file_path}"
            )

        path.stat()

        if not path.is_file():
            raise ValueError(
                f"Not a regular source file: {file_path}"
            )

        return path.read_text(
            encoding="utf-8",
            errors="ignore",
        )

    def _extract_source(self, source: MinimalSource) -> str:
        """Extract and validate a retrieved character range."""
        content = self._read_file(source.file_path)

        start = source.first_character_index
        end = source.last_character_index

        if not 0 <= start < end <= len(content):
            raise ValueError(
                f"Invalid character range in {source.file_path}: "
                f"[{start}:{end}]"
            )

        if end - start > 2000:
            raise ValueError(
                f"Source exceeds 2000 characters: {source.file_path}"
            )

        return content[start:end]

    def build_context(
        self,
        sources: list[MinimalSource],
    ) -> str:
        """Build a context string from retrieved sources."""
        context_parts: list[str] = []

        for i, source in enumerate(sources, start=1):
            content = self._extract_source(source)

            context_parts.append(
                f"[Source {i}]\n"
                f"File: {source.file_path}\n"
                f"Content:\n{content}"
            )

        return "\n\n".join(context_parts)