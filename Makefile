.PHONY: install simulate explore baselines models lint test

install:
	pip install -r requirements.txt

simulate:
	python -m simulator.simulate

explore:
	python -m analysis.explore

baselines:
	python -m analysis.baselines

models:
	python -m analysis.models

lint:
	ruff check .

test:
	pytest -q
