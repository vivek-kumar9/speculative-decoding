# Commands for this project.
#
# The test suite runs on CPU with the GPT-2 pairs and should stay under ~5 minutes.
# It never uses MPS.

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: help venv install install-mac fetch-models test test-fast test-slow bench bench-resume plots reproduce clean lint

help:
	@echo "Targets:"
	@echo "  install      Install pinned deps (base, no torch) into .venv"
	@echo "  install-mac  Install base + the local CPU/MPS torch wheel"
	@echo "  fetch-models Download the dev-pair weights into the HF cache (run once)"
	@echo "  test         Full correctness suite on CPU (gpt2 pairs, ~5 min budget)"
	@echo "  test-fast    Analytic + unit tests only, no model weights (seconds)"
	@echo "  bench        Run the benchmark sweep (CUDA only; prints a warning otherwise)"
	@echo "  bench-resume Resume an interrupted sweep, skipping configs already on disk"
	@echo "  plots        Regenerate figures from committed results/*.json"
	@echo "  reproduce    Regenerate every README figure from scratch"

# The suite is offline by default (see tests/conftest.py), so the weights have to be
# downloaded once first.
fetch-models:
	SPECDEC_ALLOW_DOWNLOAD=1 $(PYTHON) scripts/fetch_models.py

venv:
	python3.12 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip

install:
	$(PYTHON) -m pip install -r requirements-base.txt

install-mac:
	$(PYTHON) -m pip install -r requirements-base.txt -r requirements-mac.txt

# Correctness tests. Everything exact and deterministic, including the shadow check.
# Tests that need many generations are marked "generation_volume" and run on Colab. A
# test gets that mark only for how much it generates, not for being slow.
test:
	$(PYTEST) tests/ -v -m "not generation_volume"

# Tests that need no model weights. Takes seconds.
test-fast:
	$(PYTEST) tests/ -v -m "not needs_model"

# Tests that generate a lot of text: the 50-prompt greedy test and the Phase 5 sweep
# validation. Run on Colab.
test-colab:
	$(PYTEST) tests/ -v -m "generation_volume"

bench:
	$(PYTHON) benchmarks/run_bench.py --config bench-t4

bench-resume:
	$(PYTHON) benchmarks/run_bench.py --config bench-t4 --resume

plots:
	$(PYTHON) scripts/make_plots.py

# Regenerates the README figures from the JSON files in results/.
reproduce: test plots
	@echo "Reproduced. Figures under results/."

clean:
	rm -rf .pytest_cache __pycache__ */__pycache__
	find . -name "*.pyc" -delete
