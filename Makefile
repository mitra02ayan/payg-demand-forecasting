.PHONY: install simulate explore baselines models intervals decisions lint test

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

intervals:
	python -m analysis.intervals

decisions:
	python -m analysis.decisions

lint:
	ruff check .

test:
	pytest -q
