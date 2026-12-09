"""Discover source files for the RAG indexing pipeline."""

import os
from pathlib import Path


class Parser:
    """Discover Python code and documentation files."""

    def __init__(self) -> None:
        """Initialize supported extensions and ignored directories."""
        self.code_ext = {".py"}
        self.doc_ext = {".md", ".txt", ".rst"}

        self.ignored_dirs = {
            "__pycache__",
            ".git",
            ".venv",
            "node_modules",
        }

    @staticmethod
    def _handle_walk_error(error: OSError) -> None:
        """Propagate errors encountered during directory traversal."""
        raise error

    def load_files(
        self,
        root: str | Path,
    ) -> tuple[list[str], list[str]]:
        """Return sorted code and documentation paths."""
        root_path = Path(root)

        root_path.stat()

        if not root_path.is_dir():
            raise NotADirectoryError(
                f"Not a directory: {root_path}"
            )

        code_files: list[str] = []
        doc_files: list[str] = []

        for directory, dirs, files in os.walk(
            root_path,
            onerror=self._handle_walk_error,
        ):
            dirs[:] = [
                name for name in dirs
                if name not in self.ignored_dirs
            ]

            for filename in files:
                path = Path(directory) / filename

                if not path.is_file():
                    continue

                suffix = path.suffix.lower()

                if suffix in self.code_ext:
                    code_files.append(path.as_posix())

                elif suffix in self.doc_ext:
                    doc_files.append(path.as_posix())

        return sorted(code_files), sorted(doc_files)
