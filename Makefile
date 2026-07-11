.PHONY: install ingest chat test lint eval clean

install:
	poetry install

ingest:            ## build vector store + seed dynamic DB (needs VPN)
	poetry run parking-ingest

chat:              ## start the terminal chatbot
	poetry run parking-chat

test:              ## run the offline test suite
	poetry run pytest

lint:
	poetry run ruff check src tests evaluation

eval:              ## run the RAG evaluation (needs VPN)
	poetry run python evaluation/evaluate.py --k 3

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ milvus_lite.db data/dynamic/parking.db
