.PHONY: install test lint train eval falsify all clean

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	ruff check src tests
	mypy src

train:
	python -m safenav.train --generations 150 --out models/policy.npz

eval:
	python -m safenav.evaluate --policy models/policy.npz --episodes 200 --out results

falsify:
	python -m safenav.falsify --policy models/policy.npz --budget 400 --out results/falsification

all: test train eval falsify

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache
