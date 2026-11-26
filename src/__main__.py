"""Entry point: uv run python -m src <command> [options]."""

import fire

from .rag import RAG

if __name__ == "__main__":
    fire.Fire(RAG)