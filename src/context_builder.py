"""Build generation context from retrieved sources."""

from pathlib import Path

from .schemas import MinimalSource


class ContextBuilder:
    """Extract and organize retrieved source content."""

    def __init__(self, corpus_root: str) -> None:
        """Initialize and validate the corpus directory."""
        self.corpus_root = Path(corpus_root).resolve()

        if not self.corpus_root.is_dir():
            raise NotADirectoryError(
                f"Invalid corpus directory: {self.corpus_root}"
            )

        self._cache: dict[str, str] = {}

    def _read_file(self, file_path: str) -> str:
        """Read a file located inside the corpus (cached per path)."""
        path = Path(file_path).resolve()

        if not path.is_relative_to(self.corpus_root):
            raise ValueError(f"File outside corpus: {file_path}")

        key = str(path)

        if key not in self._cache:
            if not path.is_file():
                raise ValueError(
                    f"Not a regular source file: {file_path}"
                )

            self._cache[key] = path.read_text(
                encoding="utf-8",
                errors="ignore",
            )

        return self._cache[key]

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
        max_context_characters: int = 6000,
    ) -> str:
        """Build a context string within a character budget."""
        context_parts: list[str] = []
        total_characters = 0

        for source in sources:
            try:
                content = self._extract_source(source)
            except (ValueError, OSError):
                continue  # skip a bad source, keep the others

            part = (
                f"[Source {len(context_parts) + 1}]\n"
                f"File: {source.file_path}\n"
                f"Content:\n{content}"
            )

            separator_size = 2 if context_parts else 0
            remaining = (
                max_context_characters
                - total_characters
                - separator_size
            )

            if remaining <= 0:
                break

            part = part[:remaining]
            context_parts.append(part)
            total_characters += len(part) + separator_size

        return "\n\n".join(context_parts)
