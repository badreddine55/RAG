"""Persistent cache of search results, tied to the current index."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from .schemas import MinimalSource

CACHE_VERSION = 1
MAX_ENTRIES = 1000


class Cache:
    """Store retrieved sources on disk and reuse them for repeats."""

    def __init__(
        self,
        index_path: str = "data/processed/index.json",
        query_cache_path: str = "data/processed/cache/query_cache.json",
        k1: float = 1.2,
        b: float = 1.0,
    ) -> None:
        """Compute the cache identity and load any valid saved cache."""
        self.index_path = Path(index_path)
        self.query_cache_path = Path(query_cache_path)

        self.meta: dict[str, Any] = {
            "cache_version": CACHE_VERSION,
            "index_fingerprint": self._fingerprint(),
            "k1": k1,
            "b": b,
        }
        self.queries: dict[str, list[dict[str, Any]]] = {}

        self.load()

    def _fingerprint(self) -> str:
        """Return the SHA-256 of the index file, or '' if unreadable."""
        sha256 = hashlib.sha256()

        try:
            with self.index_path.open("rb") as file:
                while True:
                    block = file.read(64)
                    if not block:
                        break
                    sha256.update(block)
        except OSError:
            return ""

        return sha256.hexdigest()

    @staticmethod
    def _key(question: str, k: int) -> str:
        """Build the cache key from a normalized question and k."""
        return f"{' '.join(question.split()).lower()}|{k}"

    def load(self) -> None:
        """Load the saved cache; any problem simply means an empty cache."""
        self.queries = {}

        if not self.meta["index_fingerprint"]:
            return

        try:
            with self.query_cache_path.open(
                "r", encoding="utf-8"
            ) as file:
                data = json.load(file)
        except (OSError, ValueError):
            return

        if not isinstance(data, dict):
            return

        if data.get("meta") != self.meta:
            return

        queries = data.get("queries")

        if isinstance(queries, dict):
            self.queries = queries

    def save(self) -> None:
        """Save the cache atomically; a failure never stops the program."""
        temp_path: Path | None = None

        try:
            self.query_cache_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.query_cache_path.parent,
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                json.dump(
                    {"meta": self.meta, "queries": self.queries},
                    file,
                )

            os.replace(temp_path, self.query_cache_path)

        except (OSError, TypeError, ValueError) as err:
            print(f"Cache not saved: {err}", file=sys.stderr)

            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def get_query(
        self,
        question: str,
        k: int,
    ) -> list[MinimalSource] | None:
        """Return cached sources, or None on a miss."""
        cached = self.queries.get(self._key(question, k))

        if cached is None:
            return None

        try:
            return [MinimalSource.model_validate(s) for s in cached]
        except ValueError:
            return None

    def save_query(
        self,
        question: str,
        k: int,
        sources: list[MinimalSource],
    ) -> None:
        """Store the sources of a query (empty results are not cached)."""
        if not sources:
            return

        key = self._key(question, k)
        self.queries.pop(key, None)
        self.queries[key] = [s.model_dump() for s in sources]

        while len(self.queries) > MAX_ENTRIES:
            del self.queries[next(iter(self.queries))]

        self.save()

    def clear(self) -> None:
        """Delete the cache file and forget all cached queries."""
        self.queries = {}
        self.query_cache_path.unlink(missing_ok=True)