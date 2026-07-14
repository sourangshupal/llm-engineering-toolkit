# Makefile — Shortcuts for LLM Libraries project
.PHONY: help install sync ollama-setup notebooks app nb test clean eval redteam fmt lint typecheck cost-report

help: ## Show this help message
	@echo "LLM Libraries — Available Commands"
	@echo "===================================="
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## First-time project setup (dependencies + kernel)
	bash setup.sh

sync: ## Sync uv dependencies
	uv sync --all-extras

ollama-setup: ## Pull local Ollama models for zero-cost mode
	bash scripts/ollama_setup.sh

notebooks: ## Start Jupyter Lab
	uv run jupyter lab --notebook-dir=notebooks --ip=0.0.0.0 --no-browser --port=8888

app: ## Start the Streamlit teaching app
	uv run streamlit run streamlit_app/Home.py

nb: ## Alias for notebooks
	$(MAKE) notebooks

eval: ## Run Promptfoo evaluation (requires promptfooconfig.yaml)
	promptfoo eval -c configs/promptfooconfig.yaml

redteam: ## Run Promptfoo redteam scan
	promptfoo redteam run

redteam-init: ## Initialize Promptfoo redteam config
	promptfoo redteam init

braintrust-eval: ## Run Braintrust evaluation
	uv run braintrust eval notebooks/05_braintrust/

fmt: ## Format code with ruff
	uv run ruff format src/ streamlit_app/ tests/ notebooks/

lint: ## Lint code with ruff
	uv run ruff check src/ streamlit_app/ tests/ notebooks/

typecheck: ## Type check with mypy
	uv run mypy src/ streamlit_app/ tests/

test: ## Run pytest
	uv run pytest tests/ -v

clean: ## Clean cache files and outputs
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name ".DS_Store" -delete 2>/dev/null || true
	find notebooks -type f -name "*.ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true
	@echo "✅ Cleaned cache files"

docker-build: ## Build Docker image for cloud GPU training
	docker build -t llm-libraries:latest -f scripts/Dockerfile .

cost-report: ## Show estimated costs for all notebooks
	uv run python -c "from src.cost_tracker import full_report; full_report()"
