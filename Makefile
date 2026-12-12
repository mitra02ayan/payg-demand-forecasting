.PHONY: install simulate explore lint test

install:
	pip install -r requirements.txt

simulate:
	python -m simulator.simulate

explore:
	python -m analysis.explore

lint:
	ruff check .

test:
	pytest -q
