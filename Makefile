PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTEST := $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)
RUFF := $(shell if [ -x .venv/bin/ruff ]; then echo .venv/bin/ruff; else echo ruff; fi)
MYPY := $(shell if [ -x .venv/bin/mypy ]; then echo .venv/bin/mypy; else echo mypy; fi)

.PHONY: run serve test bench lint docker-build clean

run:
	PYTHONPATH=src $(PYTHON) scripts/run_e2e.py

serve:
	PYTHONPATH=src $(PYTHON) scripts/run_e2e.py --serve

test:
	PYTHONPATH=src $(PYTEST) --cov=voice_audit --cov-report=term-missing

bench:
	PYTHONPATH=src $(PYTHON) scripts/run_benchmarks.py

lint:
	$(RUFF) check src tests scripts
	$(MYPY) src

docker-build:
	docker build -t yubi-voice-audit:latest .

clean:
	rm -rf artifacts/*.db* artifacts/*.pkl .pytest_cache .mypy_cache .ruff_cache .coverage
