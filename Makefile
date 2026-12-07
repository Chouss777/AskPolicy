.DEFAULT_GOAL := help
.PHONY: help setup ingest test eval-retrieval eval-security eval-generation run

help:
	@echo Available targets: setup ingest test eval-retrieval eval-security eval-generation run

setup:
	uv run --no-project --python 3.11 python scripts/operations.py setup

ingest:
	uv run --locked --no-sync python scripts/operations.py ingest

test:
	uv run --locked python -m pytest -v

eval-retrieval:
	uv run --locked --no-sync python eval/frozen_retrieval.py

eval-security:
	uv run --locked --no-sync python -B eval/security_evaluation.py

eval-generation:
	uv run --locked --no-sync python -B eval/frozen_generation.py

run:
	uv run --locked --no-sync python scripts/operations.py run
