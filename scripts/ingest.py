"""One-off setup: build the Milvus vector store and seed the dynamic SQL database.

Usage:
    poetry run parking-ingest            # build both
    python -m scripts.ingest --no-static # only (re)seed the SQL data

Requires the EPAM VPN + valid Azure credentials for the embedding step, because
building the vector store calls the Azure embedding model.
"""
from __future__ import annotations

import argparse

from parking_chatbot.dynamic_db import init_db
from parking_chatbot.knowledge_base import load_static_documents
from parking_chatbot.vector_store import build_vector_store


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the knowledge base and dynamic DB.")
    parser.add_argument("--no-static", action="store_true", help="skip the vector store build")
    parser.add_argument("--no-dynamic", action="store_true", help="skip the SQL seeding")
    parser.add_argument(
        "--reset-dynamic", action="store_true", help="drop and recreate the SQL tables"
    )
    args = parser.parse_args()

    if not args.no_dynamic:
        print("Seeding dynamic SQL database (prices, hours, availability)...")
        init_db(seed=True, reset=args.reset_dynamic)
        print("  done.")

    if not args.no_static:
        print("Loading and chunking static documents...")
        docs = load_static_documents()
        print(f"  {len(docs)} chunks. Embedding and writing to Milvus...")
        build_vector_store(docs, drop_old=True)
        print("  vector store built.")

    print("Ingestion complete.")


if __name__ == "__main__":
    main()
