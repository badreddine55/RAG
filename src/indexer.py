
"""Manage the persistent index manifest for the RAG pipeline."""

import json
import os
import hashlib
import tempfile

from copy import deepcopy
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from .tokenizer import Tokenize
from src.embedder import Embedder
from src.process import Process

class Indexer:
    """Load, manage, and save the index dictionary."""

    def __init__(
        self,
        index_path: str = "data/index.json",
        max_chunk_size: int = 2000,
        code_overlap: int = 0,
        doc_overlap: int = 0,
    ) -> None:
        """Initialize the indexer and load the saved index."""
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be greater than zero")

        if not 0 <= code_overlap < max_chunk_size:
            raise ValueError("Invalid code_overlap")

        if not 0 <= doc_overlap < max_chunk_size:
            raise ValueError("Invalid doc_overlap")

        self.index_path = Path(index_path)

        self.current_config = {
            "max_chunk_size": max_chunk_size,
            "code_overlap": code_overlap,
            "doc_overlap": doc_overlap,
        }

        self._default_index = {
            "config": deepcopy(self.current_config),
            "files": {},
        }

        self.index = self.load_index()
        self.tokenizer = Tokenize()

    def load_index(self) -> dict[str, Any]:
        """Load a saved index or return a new default index."""
        if not self.index_path.is_file():
            if self.index_path.exists():
                raise ValueError(
                    f"Index path is not a file: {self.index_path}"
                )
            return deepcopy(self._default_index)

        try:
            with self.index_path.open(
                "r", encoding="utf-8"
            ) as file:
                data = json.load(file)

        except json.JSONDecodeError as err:
            raise ValueError(
                f"Invalid JSON in {self.index_path}: {err}"
            ) from err

        except UnicodeError as err:
            raise ValueError(
                f"Invalid encoding in {self.index_path}: {err}"
            ) from err

        except OSError as err:
            raise OSError(
                f"Cannot read index {self.index_path}: {err}"
            ) from err

        if not isinstance(data, dict):
            raise ValueError("Index must be a dictionary")

        if not isinstance(data.get("config"), dict):
            raise ValueError("Missing or invalid index config")

        if not isinstance(data.get("files"), dict):
            raise ValueError("Missing or invalid index files")

        required_config = (
            "max_chunk_size",
            "code_overlap",
            "doc_overlap",
        )

        for key in required_config:
            value = data["config"].get(key)

            if type(value) is not int:
                raise ValueError(
                    f"Invalid configuration value: {key}"
                )

        saved_config = data["config"]
        size = saved_config["max_chunk_size"]

        if size <= 0:
            raise ValueError("Saved max_chunk_size must be positive")

        for key in ("code_overlap", "doc_overlap"):
            value = saved_config[key]

            if not 0 <= value < size:
                raise ValueError(
                    f"Invalid saved configuration: {key}"
                )

        for path, info in data["files"].items():
            if not isinstance(path, str):
                raise ValueError("File keys must be strings")

            if not isinstance(info, dict):
                raise ValueError(
                    f"Invalid file information: {path}"
                )

        return data

    def save_index(self) -> None:
        """Save the current index dictionary to JSON."""
        try:
            self.index_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with self.index_path.open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(self.index, file, indent=4)

        except (OSError, TypeError, ValueError) as err:
            raise OSError(
                f"Cannot save index: {err}"
            ) from err

    def file_hash(self, path: str) -> str:
        """Calculate the SHA-256 hash of a file."""
        sha256 = hashlib.sha256()

        with Path(path).open("rb") as file:
            for block in iter(lambda: file.read(65536), b""):
                sha256.update(block)

        return sha256.hexdigest()

    def config_changed(self) -> bool:
        """Check whether chunking configuration has changed."""
        return self.index["config"] != self.current_config

    def reset_index(self) -> None:
        self.index["config"] = self.current_config
        self.index["files"] = {}

    def update_file(
        self,
        path: str,
        chunks: list[Document],
    ) -> None:
        """Save a file's timestamp, hash, and chunks."""
        file_path = Path(path)
        is_code = file_path.suffix == ".py"
        preprocess = (
            Process.preprocess_code if is_code else Process.preprocess_doc
        )

        file_chunks = []
        for chunk in chunks:
            file_chunks.append({
                "page_content": chunk.page_content,
                "tokens": self.tokenizer.tokenize(preprocess(chunk.page_content)),
                "metadata": chunk.metadata,
            })

        self.index["files"][path] = {
            "mtime_ns": file_path.stat().st_mtime_ns,
            "sha256": self.file_hash(path),
            "chunks": file_chunks,
        }

    def detect_changes(
        self,
        paths: list[str],
    ) -> dict[str, list[str]]:
        """Detect new, modified, deleted, and unchanged files."""
        new_files_paths = []
        modified_file_paths = []
        deleted_file_paths = []
        unchanged_file_paths = []

        indexed_files = self.index["files"]
        current_paths = set(paths)

        for path_file in current_paths:
            if path_file not in indexed_files:
                new_files_paths.append(path_file)
                continue

            try:
                current_mtime = Path(
                    path_file
                ).stat().st_mtime_ns

            except OSError as err:
                raise OSError(
                    f"Cannot check file {path_file}: {err}"
                ) from err

            old_data = indexed_files[path_file]
            saved_mtime = old_data["mtime_ns"]

            if current_mtime == saved_mtime:
                unchanged_file_paths.append(path_file)
                continue

            current_hash = self.file_hash(path_file)

            if current_hash == old_data.get("sha256"):
                old_data["mtime_ns"] = current_mtime
                unchanged_file_paths.append(path_file)
            else:
                modified_file_paths.append(path_file)

        for path_file in indexed_files:
            if path_file not in current_paths:
                deleted_file_paths.append(path_file)

        return {
            "new": sorted(new_files_paths),
            "modified": sorted(modified_file_paths),
            "deleted": sorted(deleted_file_paths),
            "unchanged": sorted(unchanged_file_paths),
        }
