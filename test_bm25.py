from rank_bm25 import BM25Okapi

chunks = [
    "Python scheduler handles requests",
    "The scheduler manages running tasks",
    "The model loads weights into memory",
]

tokenized_chunks = [
    chunk.lower().split()
    for chunk in chunks
]

# print(tokenized_chunks)
bm25 = BM25Okapi(tokenized_chunks)

# 1. Term Frequency (TF) for each chunk
print("=== TERM FREQUENCY (TF) ===")
# print(bm25.doc_freqs)
for index, frequencies in enumerate(bm25.doc_freqs):
    print(f"Chunk {index + 1}: {frequencies}")

# 2. Document Frequency (DF) for each token
print("\n=== DOCUMENT FREQUENCY (DF) ===")
for token in sorted({t for chunk in tokenized_chunks for t in chunk}):
    df = sum(token in chunk_freq for chunk_freq in bm25.doc_freqs)
    print(f"{token}: {df}")

# 3. Inverse Document Frequency (IDF)
print("\n=== INVERSE DOCUMENT FREQUENCY (IDF) ===")
for token, idf in bm25.idf.items():
    print(f"{token}: {idf:.4f}")

# 4. Length of each chunk
print("\n=== CHUNK LENGTHS ===")
print(bm25.doc_len)

# 5. Average chunk length
print("\n=== AVERAGE CHUNK LENGTH ===")
print(bm25.avgdl)

# 6. Total number of chunks (N)
print("\n=== TOTAL CHUNKS (N) ===")
print(bm25.corpus_size)

