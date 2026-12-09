"""Manage the persistent index for the RAG pipeline."""

import hashlib
import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from .tokenizer import Tokenizer


class Indexer:
    """Manage indexed files, configurations and persistence."""

    def __init__(
        self,
        index_path: str = "data/processed/index.json",
        max_chunk_size: int = 2000,
        code_overlap: int = 0,
        doc_overlap: int = 0,
    ) -> None:
        """Initialize the indexer and load the saved index."""
        if not 0 < max_chunk_size <= 2000:
            raise ValueError(
                "max_chunk_size must be between 1 and 2000"
            )

        if not 0 <= code_overlap < max_chunk_size:
            raise ValueError("Invalid code_overlap")

        if not 0 <= doc_overlap < max_chunk_size:
            raise ValueError("Invalid doc_overlap")

        self.index_path = Path(index_path)

        self.current_config = {
            "max_chunk_size": max_chunk_size,
            "code_overlap": code_overlap,
            "doc_overlap": doc_overlap,
            "tokenizer_version": 1,
            "filename_weight": 3,
        }

        self._default_index: dict[str, Any] = {
            "config": deepcopy(self.current_config),
            "files": {},
        }

        self.index = self.load_index()
        self.tokenizer = Tokenizer()

    def load_index(self) -> dict[str, Any]:
        """Load and validate the saved index."""
        try:
            with self.index_path.open(
                "r", encoding="utf-8"
            ) as file:
                data = json.load(file)

        except FileNotFoundError:
            return deepcopy(self._default_index)

        except json.JSONDecodeError as err:
            raise ValueError(
                f"Invalid index JSON: {self.index_path}"
            ) from err

        except UnicodeDecodeError as err:
            raise ValueError(
                f"Invalid index encoding: {self.index_path}"
            ) from err

        if not isinstance(data, dict):
            raise ValueError("Index must be a dictionary")

        self._validate_index(data)

        return data

    @staticmethod
    def _validate_index(data: dict[str, Any]) -> None:
        """Validate the index configuration and file entries."""
        config = data.get("config")
        files = data.get("files")

        if not isinstance(config, dict):
            raise ValueError("Missing or invalid index config")

        if not isinstance(files, dict):
            raise ValueError("Missing or invalid index files")

        required_config = (
            "max_chunk_size",
            "code_overlap",
            "doc_overlap",
        )

        for key in required_config:
            if type(config.get(key)) is not int:
                raise ValueError(
                    f"Invalid configuration value: {key}"
                )

        size = config["max_chunk_size"]

        if not 0 < size <= 2000:
            raise ValueError("Invalid saved max_chunk_size")

        for key in ("code_overlap", "doc_overlap"):
            if not 0 <= config[key] < size:
                raise ValueError(
                    f"Invalid saved configuration: {key}"
                )

        for path, info in files.items():
            if not isinstance(path, str):
                raise ValueError("Invalid index file path")

            if not isinstance(info, dict):
                raise ValueError(
                    f"Invalid file information: {path}"
                )

            if type(info.get("mtime_ns")) is not int:
                raise ValueError(
                    f"Invalid file timestamp: {path}"
                )

            if not isinstance(info.get("chunks"), list):
                raise ValueError(
                    f"Invalid file chunks: {path}"
                )

    def save_index(self) -> None:
        """Save the index atomically."""
        temp_path: Path | None = None

        try:
            self.index_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.index_path.parent,
                delete=False,
            ) as file:
                temp_path = Path(file.name)

                json.dump(self.index, file, indent=4)

            os.replace(temp_path, self.index_path)

        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    @staticmethod
    def file_hash(path: str) -> str:
        """Calculate the SHA-256 hash of a source file."""
        sha256 = hashlib.sha256()

        with Path(path).open("rb") as file:
            for block in iter(
                lambda: file.read(65536), b""
            ):
                sha256.update(block)

        return sha256.hexdigest()

    def config_changed(self) -> bool:
        """Check whether the indexing configuration changed."""
        return bool(self.index["config"] != self.current_config)

    def reset_index(self) -> None:
        """Reset the index using the current configuration."""
        self.index = deepcopy(self._default_index)

    def update_file(
        self,
        path: str,
        chunks: list[Document],
    ) -> None:
        """Store a file's timestamp, hash and tokenized chunks."""
        file_path = Path(path)

        filename_tokens = self.tokenizer.tokenize(
            file_path.stem
        )

        filename_weight = self.current_config["filename_weight"]

        file_chunks: list[dict[str, Any]] = []

        for chunk in chunks:
            content_tokens = self.tokenizer.tokenize(
                chunk.page_content
            )

            tokens = (
                content_tokens
                + filename_tokens * filename_weight
            )

            file_chunks.append({
                "page_content": chunk.page_content,
                "tokens": tokens,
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
        """Detect new, modified, deleted and unchanged files."""
        new_files: list[str] = []
        modified_files: list[str] = []
        deleted_files: list[str] = []
        unchanged_files: list[str] = []

        indexed_files = self.index["files"]
        current_paths = set(paths)

        for path in current_paths:
            if path not in indexed_files:
                new_files.append(path)
                continue

            current_mtime = Path(path).stat().st_mtime_ns

            old_data = indexed_files[path]
            saved_mtime = old_data["mtime_ns"]

            if current_mtime == saved_mtime:
                unchanged_files.append(path)
                continue

            current_hash = self.file_hash(path)

            if current_hash == old_data.get("sha256"):
                old_data["mtime_ns"] = current_mtime
                unchanged_files.append(path)

            else:
                modified_files.append(path)

        for path in indexed_files:
            if path not in current_paths:
                deleted_files.append(path)

        return {
            "new": sorted(new_files),
            "modified": sorted(modified_files),
            "deleted": sorted(deleted_files),
            "unchanged": sorted(unchanged_files),
        }
