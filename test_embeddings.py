from src.embedder import Embedder

embedder = Embedder()

chunks = embedder.load_chunks()

print("Total chunks:", len(chunks))

vectors = embedder.generate_embeddings(chunks[:10])
embedder.save_embeddings(vectors)
print("Vectors shape:", vectors.shape)



{
  "mapping": [
    {"file": "cache_engine.py", "chunk": 0},
    {"file": "cache_engine.py", "chunk": 1},
    {"file": "scheduler.py", "chunk": 0}
  ]
}