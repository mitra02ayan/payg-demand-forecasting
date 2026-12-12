.PHONY: install simulate explore baselines lint test

install:
	pip install -r requirements.txt

simulate:
	python -m simulator.simulate

explore:
	python -m analysis.explore

baselines:
	python -m analysis.baselines

lint:
	ruff check .

test:
	pytest -q
