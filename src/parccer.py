"""Discover source files for the RAG indexing pipeline."""

from pathlib import Path


class Parccer:
    """Discover Python code and documentation files."""

    def __init__(self) -> None:
        """Initialize supported extensions and ignored directories."""
        self.code_files: list[str] = []
        self.doc_files: list[str] = []

        self.code_ext = {".py"}
        self.doc_ext = {".md", ".txt", ".rst"}

        self.ignored_dirs = {
            "__pycache__",
            ".git",
            ".venv",
            "node_modules",
        }

    def load_files(
        self,
        root: str | Path,
    ) -> tuple[list[str], list[str]]:
        """Return sorted code and documentation paths."""
        root_path = Path(root)

        if not root_path.is_dir():
            raise FileNotFoundError(
                f"Not a directory: {root_path}"
            )

        self.code_files.clear()
        self.doc_files.clear()

        for path in sorted(root_path.rglob("*")):
            if not path.is_file():
                continue

            if self.ignored_dirs.intersection(path.parts):
                continue

            suffix = path.suffix.lower()

            if suffix in self.code_ext:
                self.code_files.append(path.as_posix())

            elif suffix in self.doc_ext:
                self.doc_files.append(path.as_posix())

        return self.code_files.copy(), self.doc_files.copy()