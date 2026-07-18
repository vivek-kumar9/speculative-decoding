# Speculative decoding -- developer entry points.
#
# The test suite runs on CPU with the GPT-2 pairs and must stay under ~5 minutes
# total. It never touches MPS: correctness must not depend on a backend whose
# numerics this project does not validate.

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
	@echo "  bench        Run the benchmark sweep (CUDA only; warns loudly otherwise)"
	@echo "  bench-resume Resume an interrupted sweep, skipping configs already on disk"
	@echo "  plots        Regenerate figures from committed results/*.json"
	@echo "  reproduce    Regenerate every README figure from scratch"

# The suite is offline by default (see tests/conftest.py), so weights must be
# fetched once up front. Splitting this out keeps `make test` hermetic: its
# runtime is a property of the code, not of the network.
fetch-models:
	SPECDEC_ALLOW_DOWNLOAD=1 $(PYTHON) scripts/fetch_models.py

venv:
	python3.12 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip

install:
	$(PYTHON) -m pip install -r requirements-base.txt

install-mac:
	$(PYTHON) -m pip install -r requirements-base.txt -r requirements-mac.txt

# The correctness gate. Split by AXIS, not runtime: everything exact and
# deterministic that does NOT need volume generation. This is the ~5-minute Mac
# gate. The shadow check stays here -- it is exact -- even though it generates a few
# sequences; "generation_volume" means MANY generations (a sweep-scale count), which
# is a Colab measurement concern, not a correctness one. A test is never moved out
# for being slow, only for needing volume generation, so a correctness test can
# never quietly fall out of the gate.
test:
	$(PYTEST) tests/ -v -m "not generation_volume"

# Everything that needs no model weights. Runs in seconds; use while iterating.
test-fast:
	$(PYTEST) tests/ -v -m "not needs_model"

# Volume-generation tests (the 50-prompt greedy gate, and Phase 5 sweep validation).
# Their cost is many autoregressive generations, so they belong on the GPU/Colab
# tier, not the Mac gate. Run explicitly or on Colab.
test-colab:
	$(PYTEST) tests/ -v -m "generation_volume"

bench:
	$(PYTHON) benchmarks/run_bench.py --config bench-t4

bench-resume:
	$(PYTHON) benchmarks/run_bench.py --config bench-t4 --resume

plots:
	$(PYTHON) scripts/make_plots.py

# Regenerates every figure in the README from committed raw results.
reproduce: test plots
	@echo "Reproduced. Figures under results/."

clean:
	rm -rf .pytest_cache __pycache__ */__pycache__
	find . -name "*.pyc" -delete
