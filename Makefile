.DEFAULT_GOAL := help
.PHONY: help setup ingest test eval-retrieval eval-security eval-generation run

help:
	@echo Available targets: setup ingest test eval-retrieval eval-security eval-generation run

setup:
	@echo Not implemented yet — Phase 8
	@exit 1

ingest:
	@echo Not implemented yet — Phase 3
	@exit 1

test:
	uv run --locked python -m pytest -v

eval-retrieval:
	uv run --locked --no-sync python eval/frozen_retrieval.py

eval-security:
	uv run --locked --no-sync python -B eval/security_evaluation.py

eval-generation:
	uv run --locked --no-sync python -B eval/frozen_generation.py

run:
	@echo Not implemented yet — Phase 8
	@exit 1
