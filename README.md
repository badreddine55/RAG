*This project has been created as part of the 42 curriculum by badiyaf.*

# RAG against the machine

## Description

A local **Retrieval-Augmented Generation (RAG)** system that answers technical questions about the **vLLM v0.10.1** codebase and documentation. Instead of relying only on an LLM's internal knowledge, it retrieves relevant source snippets using BM25 and gives them to Qwen3-0.6B to generate a grounded answer.

The project focuses on information retrieval, text processing, prompt engineering, evaluation, and running a small LLM on CPU without retraining it.

## System architecture

```mermaid
flowchart LR
    A[Source files] --> B[Parser / Chunker]
    B --> C[Tokenizer / Indexer]
    C --> D[(JSON index)]
    Q[Question] --> E[BM25 Retriever]
    D --> E
    E --> F[Top-k sources]
    F --> G[Context Builder]
    G --> H[Qwen3-0.6B]
    H --> I[Answer + sources]
    F --> J[Recall@k evaluation]
```

| Component | Responsibility |
| --- | --- |
| Parser | Discover Python and documentation files. |
| Chunker | Split files and preserve character offsets. |
| Tokenizer / Indexer | Normalize terms and persist chunks, tokens and metadata. |
| BM25 / Retriever | Rank chunks and return the top-k relevant sources. |
| Context Builder | Read the original source spans and assemble the prompt context. |
| Generator | Generate an answer with the local Qwen model. |
| Evaluator | Compare retrieved sources against ground truth. |

Python Fire exposes the CLI and Pydantic validates the dataset and output schemas.

## Chunking strategy

- Python files (`.py`): language-aware recursive splitting.
- Documentation (`.md`, `.txt`, `.rst`): split recursively by headings, sentences, lines and words.
- Default maximum: **2,000 characters**, with zero overlap.
- Empty files are skipped; source paths and starting character offsets are preserved.

Each chunk can be traced back to its original file using `file_path`, `first_character_index` and `last_character_index` (exclusive). This is essential for recall evaluation and context reconstruction.

## Retrieval: Okapi BM25

BM25 is implemented from scratch and ranks chunks by lexical relevance to a query.

$$
\operatorname{IDF}(t)=\ln\left(1+\frac{N-DF(t)+0.5}{DF(t)+0.5}\right)
$$

$$
\operatorname{BM25}(q,d)=\sum_{t\in q}\operatorname{IDF}(t)
\frac{TF(t,d)(k_1+1)}{TF(t,d)+k_1(1-b+b\frac{|d|}{\operatorname{avgdl}})}
$$

- **TF:** how often a term appears in a chunk; saturation limits repeated terms.
- **DF / IDF:** how many chunks contain a term, and how informative its rarity is.
- **Length normalization:** compares chunk token count to the average.
- **Parameters:** `k1 = 1.2`, `b = 1.0`.

An inverted index maps terms to chunk IDs and frequencies, so scoring visits matching postings rather than scanning every chunk for every term. Tokenization normalizes case, splits snake_case and CamelCase identifiers, and retains full identifiers. Filename tokens are weighted three times, and common question words are filtered when possible.

BM25 measures term-based relevance, not whether a chunk truly answers a question. It can miss synonyms or semantically related text.

## Generation and design decisions

- **Grounding:** reconstruct original source snippets within a 6,000-character context budget and ask Qwen3-0.6B to avoid unsupported claims.
- **Inference:** use Transformers/PyTorch in inference mode, with deterministic decoding, thinking disabled and a maximum of 128 new tokens.
- **Separation:** retrieval can be evaluated independently without loading the LLM; dataset answers reuse saved search results.
- **Incremental indexing:** compare file timestamps and SHA-256 hashes; update changed files, remove deleted files and rebuild when indexing configuration changes. Save the JSON index atomically.
- **Caching:** persist search results and answers; invalidate cached results when the index fingerprint or BM25 configuration changes.
- **Local API:** FastAPI exposes `GET /search` and `GET /answer`.

## Instructions

Requirements: Python 3.10+, [uv](https://docs.astral.sh/uv/), sufficient disk space for PyTorch and Qwen, and the provided corpus and datasets.

Place vLLM v0.10.1 under `data/raw/vllm-0.10.1/`. For the subject's evaluation layout, place the datasets under `data/datasets/{UnansweredQuestions,AnsweredQuestions}/`.

```bash
make install
make lint
make index MAX_CHUNK_SIZE=2000
make search QUERY="What is PagedAttention?" K=5
make answer QUERY="What is PagedAttention?" K=5
```

The model is downloaded on first generation if not already cached. The other Makefile rules are `run`, `debug`, `clean` and `clean_cache`.

### Dataset workflow

Run from the project root:

```bash
uv run python -m src index --max_chunk_size 2000

uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Use the code dataset filename instead to evaluate code questions. The Makefile shortcuts `make search_dataset`, `make evaluate` and `make answer_dataset` use the local `datasets_public/public/` layout and accept `TYPE=docs` or `TYPE=code`.

For the optional API, run `make server` and open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Performance analysis

Recall@k measures the proportion of ground-truth sources found in the top-k retrieved results. A match requires the exact same file path and character-range intersection over union (IoU) of at least 0.05. The official evaluation uses the independent moulinette.

Historical moulinette results from December 7, 2026:

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: | ---: |
| Public docs | 62% | 80% | 85% | 90% |
| Public code | 55.6% | 76.8% | 81.8% | 87.9% |
| Private docs | 59% | 78% | 81% | 82% |
| Private code | 53% | 71% | 77% | 84% |

The recorded Recall@5 scores exceeded the subject's targets of 80% for documentation and 50% for code. In the same testing session, the two 100-question private retrieval runs took 4.111 s and 4.341 s (8.452 s combined), below the 90 s / 200-question target. The full indexing time target is 300 s; a fresh full indexing benchmark and recall run are needed to confirm performance for the current revision.

Recall measures retrieval quality, not generated-answer accuracy.

## Challenges and lessons learned

- Empty files initially appeared to fail chunking; they are now skipped.
- Exact source offsets and paths are essential for reproducible evaluation.
- Code identifiers and filename terms help lexical search find technical concepts.
- CPU inference is slower than retrieval; lazy model loading, batch reuse and caching avoid unnecessary work.
- Limited campus disk space is handled by placing uv environments and Hugging Face caches under `/goinfre` when available.
- A small LLM can still make mistakes: good retrieval, a limited context and grounded prompts improve reliability but do not guarantee correctness.

## Resources

- [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019)
- [vLLM documentation](https://docs.vllm.ai/)
- [LangChain text splitters](https://docs.langchain.com/)
- [Qwen3-0.6B model](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Pydantic](https://docs.pydantic.dev/), [Python Fire](https://github.com/google/python-fire), [FastAPI](https://fastapi.tiangolo.com/)

**Use of AI:** ChatGPT was used to explore RAG concepts and the BM25/IDF formulas, discuss implementation choices, debug indexing, retrieval and generation, review code, suggest testing approaches, and draft this README. AI suggestions must be reviewed and understood before use.
