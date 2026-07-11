"""Tests for the static knowledge-base loader."""
from __future__ import annotations

from parking_chatbot.knowledge_base import load_static_documents


def test_loads_and_chunks_documents():
    docs = load_static_documents()
    assert len(docs) > 5
    # Every chunk carries the metadata used for retrieval and evaluation.
    for d in docs:
        assert "source" in d.metadata
        assert "chunk" in d.metadata
        assert "is_internal" in d.metadata
        assert d.page_content.strip()


def test_internal_document_is_flagged():
    docs = load_static_documents()
    internal = [d for d in docs if d.metadata["source"] == "staff_directory.md"]
    assert internal
    assert all(d.metadata["is_internal"] for d in internal)


def test_exclude_internal_documents():
    docs = load_static_documents(include_internal=False)
    sources = {d.metadata["source"] for d in docs}
    assert "staff_directory.md" not in sources
    assert "general_info.md" in sources
