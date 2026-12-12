.PHONY: install simulate lint test

install:
	pip install -r requirements.txt

simulate:
	python -m simulator.simulate

lint:
	ruff check .

test:
	pytest -q
