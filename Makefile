.PHONY: install simulate explore baselines models intervals decisions all app lint test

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

all: simulate explore baselines models intervals decisions

app:
	streamlit run app/app.py

lint:
	ruff check .

test:
	pytest -q
