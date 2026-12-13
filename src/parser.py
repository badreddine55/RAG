"""Discover source files for the RAG indexing pipeline."""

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

    def _is_ignored(self, path: Path, root: Path) -> bool:
        """Return True if the path is inside an ignored directory."""
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            return True
        return bool(self.ignored_dirs.intersection(parts[:-1]))

    def load_files(
        self,
        root: str | Path,
    ) -> tuple[list[str], list[str]]:
        """Return sorted code and documentation paths.

        Args:
            root: Directory containing the corpus.

        Returns:
            A tuple (code_files, doc_files) of POSIX-style paths.

        Raises:
            FileNotFoundError: If the root does not exist.
            NotADirectoryError: If the root is not a directory.
            PermissionError: If the root cannot be read.
        """
        try:
            root_path = Path(root)
        except TypeError as err:
            raise TypeError(f"Invalid path: {root!r}") from err

        if not root_path.exists():
            raise FileNotFoundError(f"Path not found: {root_path}")

        if not root_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {root_path}")

        code_files: list[str] = []
        doc_files: list[str] = []

        try:
            for path in root_path.rglob("*"):
                try:
                    if self._is_ignored(path, root_path):
                        continue

                    suffix = path.suffix.lower()

                    if suffix not in self.code_ext | self.doc_ext:
                        continue

                    if not path.is_file():
                        continue

                except OSError as err:
                    print(f"Skipping {path}: {err}")
                    continue

                if suffix in self.code_ext:
                    code_files.append(path.as_posix())
                else:
                    doc_files.append(path.as_posix())

        except PermissionError as err:
            raise PermissionError(
                f"Cannot read directory: {err}"
            ) from err

        return sorted(code_files), sorted(doc_files)