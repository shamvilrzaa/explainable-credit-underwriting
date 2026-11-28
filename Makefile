.PHONY: install lint format test train train-gbm report serve docker-build docker-run dashboard up down model-card

install:
	pip install -e ".[api,dashboard,dev]"

lint:
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check --fix .

test:
	pytest

train:
	python -m credit_underwriting.train --model scorecard

report:
	python -m credit_underwriting.compare
	python -m credit_underwriting.explain_report
	python -m credit_underwriting.fairness_report
	python -m credit_underwriting.model_card

train-gbm:
	python -m credit_underwriting.train --model gbm

serve: train-gbm
	uvicorn credit_underwriting.api:app --reload

docker-build: train-gbm
	docker build -t klarlend .

docker-run:
	docker run --rm -p 8000:8000 klarlend

dashboard: train-gbm
	streamlit run dashboard/app.py

up: train-gbm
	docker compose up --build

down:
	docker compose down

model-card:
	python -m credit_underwriting.model_card
