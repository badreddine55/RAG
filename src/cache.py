"""Persistent cache of search results and answers."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from .schemas import MinimalSource


MAX_ENTRIES = 1000


class Cache:
    """Store retrieved sources and answers for repeated queries."""

    def __init__(
        self,
        index_path: str = "data/processed/index.json",
        query_cache_path: str = "data/processed/cache/query_cache.json",
        k1: float = 1.2,
        b: float = 1.0,
    ) -> None:
        """Initialize and load the cache."""
        self.index_path = Path(index_path)
        self.query_cache_path = Path(query_cache_path)

        self.meta: dict[str, Any] = {
            "index_fingerprint": self._fingerprint(),
            "k1": k1,
            "b": b,
        }

        self.queries: dict[str, dict[str, Any]] = {}

        self.load()

    def _fingerprint(self) -> str:
        """Calculate the SHA-256 fingerprint of the index."""
        sha256 = hashlib.sha256()

        try:
            with self.index_path.open("rb") as file:
                while True:
                    block = file.read(64 * 1024)

                    if not block:
                        break

                    sha256.update(block)

        except OSError:
            return ""

        return sha256.hexdigest()

    @staticmethod
    def _key(question: str, k: int) -> str:
        """Build a cache key from the question and k."""
        return f"{question}|{k}"

    def load(self) -> None:
        """Load cached queries if the metadata matches."""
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
        """Save the cache to disk."""
        if not self.meta["index_fingerprint"]:
            return

        try:
            self.query_cache_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with self.query_cache_path.open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(
                    {
                        "meta": self.meta,
                        "queries": self.queries,
                    },
                    file,
                )

        except (OSError, TypeError, ValueError) as err:
            print(f"Cache not saved: {err}", file=sys.stderr)

    def get_query(
        self,
        question: str,
        k: int,
    ) -> list[MinimalSource] | None:
        """Return cached sources or None."""
        entry = self.queries.get(self._key(question, k))

        if not isinstance(entry, dict):
            return None

        sources = entry.get("retrieved_sources")

        if not isinstance(sources, list):
            return None

        try:
            return [
                MinimalSource.model_validate(source)
                for source in sources
            ]

        except ValueError:
            return None

    def save_query(
        self,
        question: str,
        k: int,
        sources: list[MinimalSource],
        write: bool = True,
    ) -> None:
        """Cache retrieved sources."""
        if not self.meta["index_fingerprint"]:
            return

        key = self._key(question, k)
        serialized = [source.model_dump() for source in sources]

        entry = self.queries.pop(key, None)

        if (
            isinstance(entry, dict)
            and entry.get("retrieved_sources") == serialized
        ):
            self.queries[key] = entry

        else:
            self.queries[key] = {
                "retrieved_sources": serialized,
                "answer": None,
                "answer_config": None,
            }

        while len(self.queries) > MAX_ENTRIES:
            del self.queries[next(iter(self.queries))]

        if write:
            self.save()

    def get_answer(
        self,
        question: str,
        k: int,
        answer_config: str,
    ) -> str | None:
        """Return a cached answer with matching configuration."""
        if self.get_query(question, k) is None:
            return None

        entry = self.queries.get(self._key(question, k))

        if not isinstance(entry, dict):
            return None

        if entry.get("answer_config") != answer_config:
            return None

        answer = entry.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            return None

        return answer

    def save_answer(
        self,
        question: str,
        k: int,
        answer: str,
        answer_config: str,
        write: bool = True,
    ) -> None:
        """Save an answer alongside its retrieved sources."""
        if not self.meta["index_fingerprint"]:
            return

        if self.get_query(question, k) is None:
            return

        entry = self.queries.get(self._key(question, k))

        if not isinstance(entry, dict) or not answer.strip():
            return

        entry["answer"] = answer
        entry["answer_config"] = answer_config

        if write:
            self.save()

    def clear(self) -> None:
        """Clear the cache from memory and disk."""
        self.queries = {}

        try:
            self.query_cache_path.unlink(missing_ok=True)

        except OSError as err:
            print(f"Cache not cleared: {err}", file=sys.stderr)
