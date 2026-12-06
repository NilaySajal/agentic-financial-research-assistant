.PHONY: install test lint api ui tools eval docker

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

lint:
	ruff check src tests

api:
	uvicorn finresearch.api.main:app --reload --port 8000

ui:
	streamlit run src/finresearch/ui/streamlit_app.py

tools:
	finresearch tools

eval:
	finresearch eval

docker:
	docker compose up --build
