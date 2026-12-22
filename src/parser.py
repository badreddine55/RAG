"""Discover source files for the RAG indexing pipeline."""

from pathlib import Path


class Parser:
    """Discover Python code and documentation files."""

    def __init__(self) -> None:
        """Initialize supported extensions and ignored directories."""
        self.code_ext = {".py"}
        self.doc_ext = {".md", ".txt", ".rst"}
        self.ignored_dirs = {
            "__pycache__", ".git", ".venv", "node_modules",
        }

    def load_files(
        self,
        root: str | Path,
    ) -> tuple[list[str], list[str]]:
        """Return sorted code and documentation paths."""
        root_path = Path(root)

        if not root_path.exists():
            raise FileNotFoundError(f"Path not found: {root_path}")
        if not root_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {root_path}")

        code_files: list[str] = []
        doc_files: list[str] = []

        for path in root_path.rglob("*"):
            relative_dirs = path.relative_to(root_path).parts[:-1]
            if self.ignored_dirs.intersection(relative_dirs):
                continue
            if not path.is_file():
                continue

            suffix = path.suffix.lower()
            if suffix in self.code_ext:
                code_files.append(path.as_posix())
            elif suffix in self.doc_ext:
                doc_files.append(path.as_posix())

        return sorted(code_files), sorted(doc_files)
