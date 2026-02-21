SHELL := /bin/bash

.PHONY: help venv install test run1 clean

help:
	@echo "Targets:"
	@echo "  venv     - create .venv"
	@echo "  install  - install requirements into active env"
	@echo "  test     - run basic checks"
	@echo "  run1     - run Run 1 using configs/local.yaml"
	@echo "  clean    - remove derived outputs (careful)"

venv:
	python -m venv .venv
	@echo "Activate with: source .venv/bin/activate"

install:
	pip install -r requirements.txt
	pip install -e .

test:
	python -m compileall src scripts
	python -m pytest -q || true

run1:
	python scripts/run_dmkernel.py --config configs/local.yaml --run-id DMKERNEL-`date +%Y%m%d`-01

clean:
	rm -rf data/derived/dm_kernel figures
