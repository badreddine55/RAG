PYTHON = uv run python -m src

K ?= 10
MAX_CHUNK_SIZE ?= 2000
QUERY ?= What is PagedAttention?
TYPE ?= docs

HOST ?= 127.0.0.1
PORT ?= 8000

# Campus storage
ifneq ($(wildcard /goinfre/$(USER)),)
export UV_CACHE_DIR ?= /goinfre/$(USER)/.uv-cache
export UV_PROJECT_ENVIRONMENT ?= /goinfre/$(USER)/.venvs/RAG
export HF_HOME ?= /goinfre/$(USER)/.cache/huggingface
endif

# Dataset paths
DATASET_DIR = datasets_public/public
DATASET_FILE = dataset_$(TYPE)_public.json

DATASET = $(DATASET_DIR)/UnansweredQuestions/$(DATASET_FILE)
GROUND_TRUTH = $(DATASET_DIR)/AnsweredQuestions/$(DATASET_FILE)

SEARCH_DIR = data/output/search_results/public/UnansweredQuestions
ANSWER_DIR = data/output/search_results_and_answer/public/UnansweredQuestions
SEARCH_RESULT = $(SEARCH_DIR)/$(DATASET_FILE)

.DEFAULT_GOAL := install

.PHONY: install run debug clean lint index search \
	answer search_dataset answer_dataset evaluate server clean_cache

# Mandatory Makefile rules

install:
	uv sync

run:
	$(PYTHON)

debug:
	uv run python -m pdb -m src

clean:
	find src $(wildcard tests) -type d -name "__pycache__" \
		-prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs


# RAG commands

index:
	$(PYTHON) index --max_chunk_size $(MAX_CHUNK_SIZE)

search:
	$(PYTHON) search "$(QUERY)" --k $(K)

answer:
	$(PYTHON) answer "$(QUERY)" --k $(K)

search_dataset:
	$(PYTHON) search_dataset \
		--dataset_path "$(DATASET)" \
		--k $(K) \
		--save_directory "$(SEARCH_DIR)"

answer_dataset:
	$(PYTHON) answer_dataset \
		--student_search_results_path "$(SEARCH_RESULT)" \
		--save_directory "$(ANSWER_DIR)"

evaluate:
	$(PYTHON) evaluate \
		--student_search_results_path "$(SEARCH_RESULT)" \
		--dataset_path "$(GROUND_TRUTH)"

# Bonuses

server:
	uv run uvicorn src.api:app --host $(HOST) --port $(PORT)

clean_cache:
	rm -rf data/processed/cache