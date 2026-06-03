PYTHON ?= python3
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
VENV_PIP := $(VENV)/bin/pip

.PHONY: venv smoke test docker-build-cpu docker-build-gpu

venv:
	$(PYTHON) -m venv $(VENV)
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install -e ".[dev]"

smoke:
	PYTHONPATH=src $(PYTHON) -m edgecvbench --help
	PYTHONPATH=src $(PYTHON) -m edgecvbench inspect-config --config configs/detection_v1.yaml

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests

docker-build-cpu:
	docker build -f docker/Dockerfile.cpu -t edgecvbench:cpu .

docker-build-gpu:
	docker build -f docker/Dockerfile.gpu -t edgecvbench:gpu .

