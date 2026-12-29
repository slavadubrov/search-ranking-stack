.DEFAULT_GOAL := help
.PHONY: help setup data run run-ollama query notebook format lint types scan test check

QUERY ?= zenphone 6

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked packages
	uv sync --locked

# ---- Stages ---------------------------------------------------------------------

data: ## Download the dataset (1.8 GB) and write the sample of 500 queries
	uv run --locked download-data

run: ## Run the four stages without an LLM and write the scores to results/
	uv run --locked run-all

run-ollama: ## The same, with llama3.2:3b in Ollama as the fifth stage
	uv run --locked run-all --llm-mode ollama

query: ## Follow one query through the stages: make query QUERY="usb c hub"
	uv run --locked run-all --query "$(QUERY)"

notebook: ## Open the notebook
	uv run --locked --extra notebook jupyter lab notebooks/walkthrough.ipynb

# ---- Checks ---------------------------------------------------------------------

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	uv run --locked --extra api pyrefly check

scan: ## Skylos: secrets, security findings, vulnerable dependencies
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Unit tests with stand-ins for the models: no download
	uv run --locked pytest -q

check: lint types scan test ## Everything above; run it before a commit
