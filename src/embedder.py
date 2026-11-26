
"""Generate and save embedding vectors for indexed chunks."""

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    """Manage embedding generation and storage."""

    def __init__(
        self,
        index_path: str = "data/index.json",
        embeddings_path: str = "data/embeddings.npy",
        manifest_path: str = "data/embeddings_manifest.json",
    ) -> None:
        self.index_path = Path(index_path)
        self.embeddings_path = Path(embeddings_path)
        self.manifest_path = Path(manifest_path)

        self.model_name = "sentence-transformers/all-MiniLM-L6-v2"

        self.model = SentenceTransformer(self.model_name)

    def load_chunks(self) -> tuple[list[str], list[dict]]:
        """Load chunk texts and their source mapping."""
        with self.index_path.open("r", encoding="utf-8") as file:
            index = json.load(file)

        texts = []
        mapping = []

        for path, file_data in index["files"].items():
            for i, chunk in enumerate(file_data["chunks"]):
                texts.append(chunk["page_content"])

                mapping.append({
                    "file": path,
                    "chunk": i,
                })

        return texts, mapping

    def generate_embeddings(self, chunks: list[str]) -> np.ndarray:
        """Generate embedding vectors for chunk texts."""
        return self.model.encode(
            chunks,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

    def save_embeddings(self, vectors: np.ndarray) -> None:
        """Save vectors in NumPy format."""
        self.embeddings_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(self.embeddings_path, vectors)

    def save_manifest(self, mapping: list[dict]) -> None:
        """Save the mapping between vectors and chunks."""
        self.manifest_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        manifest = {
            "model": self.model_name,
            "vector_count": len(mapping),
            "dimensions": 384,
            "mapping": mapping,
        }

        with self.manifest_path.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=4)

    def build_vectors(self) -> None:
        """Generate and save all indexed chunk vectors."""
        texts, mapping = self.load_chunks()

        if not texts:
            print("No chunks available for embedding.")
            return

        print("Total chunks:", len(texts))

        vectors = self.generate_embeddings(texts)

        if vectors.shape != (len(mapping), 384):
            raise ValueError("Unexpected embedding dimensions")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain invalid values")

        self.save_embeddings(vectors)
        self.save_manifest(mapping)

        print("Vectors shape:", vectors.shape)
        print("Embeddings saved:", self.embeddings_path)
        print("Manifest saved:", self.manifest_path)
