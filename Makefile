PYTHON = uv run python -m src

K ?= 10
MAX_CHUNK_SIZE ?= 2000
QUERY ?= What is Paged_Attention?
TYPE ?= docs

DATASET_DIR = datasets_public/public
DATASET_FILE = dataset_$(TYPE)_public.json

DATASET = $(DATASET_DIR)/UnansweredQuestions/$(DATASET_FILE)
GROUND_TRUTH = $(DATASET_DIR)/AnsweredQuestions/$(DATASET_FILE)

SEARCH_DIR = data/output/search_results/public/UnansweredQuestions
ANSWER_DIR = data/output/search_results_and_answer/public/UnansweredQuestions

SEARCH_RESULT = $(SEARCH_DIR)/$(DATASET_FILE)

HOST ?= 127.0.0.1
PORT ?= 8000

.DEFAULT_GOAL := install

.PHONY: install run debug clean lint test \
	index search search_content search_dataset \
	answer answer_dataset evaluate \
	search_all evaluate_all answer_all \
	server clean_cache

install:
	uv sync

run:
	$(PYTHON)

debug:
	uv run python -m pdb -m src

index:
	$(PYTHON) index \
		--max_chunk_size $(MAX_CHUNK_SIZE)

search:
	$(PYTHON) search "$(QUERY)" --k $(K)

search_content:
	$(PYTHON) search_content "$(QUERY)" --k $(K)

search_dataset:
	$(PYTHON) search_dataset \
		--dataset_path $(DATASET) \
		--k $(K) \
		--save_directory $(SEARCH_DIR)

answer:
	$(PYTHON) answer "$(QUERY)" --k $(K)

answer_dataset:
	$(PYTHON) answer_dataset \
		--student_search_results_path $(SEARCH_RESULT) \
		--save_directory $(ANSWER_DIR)

evaluate:
	$(PYTHON) evaluate \
		--student_search_results_path $(SEARCH_RESULT) \
		--dataset_path $(GROUND_TRUTH)

search_all:
	$(MAKE) search_dataset TYPE=docs
	$(MAKE) search_dataset TYPE=code

evaluate_all:
	$(MAKE) evaluate TYPE=docs
	$(MAKE) evaluate TYPE=code

answer_all:
	$(MAKE) answer_dataset TYPE=docs
	$(MAKE) answer_dataset TYPE=code

server:
	uv run uvicorn src.api:app \
		--host $(HOST) \
		--port $(PORT)

clean:
	find src $(wildcard tests) -type d -name "__pycache__" \
		-prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache

clean_cache:
	rm -rf data/processed
	rm -rf data/output

lint:
	uv run flake8 .
	uv run mypy . \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs

test:
	uv run python -m pytest