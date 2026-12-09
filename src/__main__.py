"""Expose the RAG command-line interface."""

import fire

from .errors import handle_errors
from .rag import RAG


@handle_errors
def main() -> None:
    """Start the Python Fire command-line interface."""
    fire.Fire(RAG)


if __name__ == "__main__":
    main()
