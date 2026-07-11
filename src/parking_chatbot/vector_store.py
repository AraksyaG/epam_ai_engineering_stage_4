"""Milvus vector store wrapper.

We use Milvus (one of the databases recommended by the brief). For local
development and tests we rely on **Milvus Lite**: setting the connection URI to a
local file path runs Milvus in-process, so no Docker container is required. Pointing
``MILVUS_URI`` at ``http://host:19530`` instead switches to a full Milvus server
(see docker-compose.yml) without any code change.
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_milvus import Milvus

from .config import get_settings
from .llm import get_embeddings


def build_vector_store(documents: list[Document], drop_old: bool = True) -> Milvus:
    """Embed ``documents`` and (re)build the Milvus collection from scratch."""
    settings = get_settings()
    return Milvus.from_documents(
        documents=documents,
        embedding=get_embeddings(),
        collection_name=settings.milvus_collection,
        connection_args={"uri": settings.vector_store_uri},
        # Milvus Lite only supports FLAT / IVF_FLAT / AUTOINDEX (not HNSW). COSINE is
        # the right metric for OpenAI text embeddings.
        index_params={"index_type": "AUTOINDEX", "metric_type": "COSINE"},
        drop_old=drop_old,
        auto_id=True,
    )


def load_vector_store() -> Milvus:
    """Connect to an already-built Milvus collection."""
    settings = get_settings()
    return Milvus(
        embedding_function=get_embeddings(),
        collection_name=settings.milvus_collection,
        connection_args={"uri": settings.vector_store_uri},
        auto_id=True,
    )


def get_retriever(k: int = 3):
    """Return a retriever over the existing collection (top-k similarity search)."""
    return load_vector_store().as_retriever(search_kwargs={"k": k})
