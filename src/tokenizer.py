"""Provide a shared tokenizer for code and documentation."""

import re


class Tokenizer:
    """Normalize words and extract identifier components."""

    def __init__(self) -> None:
        """Compile word and identifier regular expressions."""
        self.word_pattern = re.compile(
            r"[A-Za-z0-9_]+"
        )

        self.camel_pattern = re.compile(
            r"[A-Z]+(?=[A-Z][a-z]|\d|$)"
            r"|[A-Z]?[a-z]+"
            r"|[A-Z]+"
            r"|\d+"
        )

    def tokenize(self, text: str) -> list[str]:
        """Return normalized words and identifier components."""
        tokens: list[str] = []

        for word in self.word_pattern.findall(text):
            normalized = word.lower().strip("_")

            if not normalized:
                continue

            tokens.append(normalized)

            parts: list[str] = []

            for part in word.split("_"):
                parts.extend(
                    self.camel_pattern.findall(part)
                )

            for part in parts:
                part = part.lower()

                if part != normalized:
                    tokens.append(part)

        return tokens
