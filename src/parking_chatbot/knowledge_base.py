"""Load and chunk the static knowledge-base documents.

The static docs live as Markdown files in ``data/static``. We read them, split them
into overlapping chunks (so a chunk is small enough to embed well but still carries
enough context), and attach metadata used later for retrieval and evaluation.
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import PROJECT_ROOT

STATIC_DIR = PROJECT_ROOT / "data" / "static"

# Documents that hold internal / personal data. They are tagged so the pipeline can
# treat them carefully (guardrail redaction, and optional exclusion from indexing).
INTERNAL_SOURCES = {"staff_directory.md"}


def load_static_documents(
    static_dir: Path | None = None,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    include_internal: bool = True,
) -> list[Document]:
    """Read every Markdown file in ``static_dir`` and return chunked Documents.

    Each returned Document carries metadata:
      * ``source``       — the file name (used as the ground-truth id in evaluation)
      * ``chunk``        — the chunk index within that file
      * ``is_internal``  — True for documents that contain personal data
    """
    static_dir = static_dir or STATIC_DIR
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )

    documents: list[Document] = []
    for path in sorted(static_dir.glob("*.md")):
        is_internal = path.name in INTERNAL_SOURCES
        if is_internal and not include_internal:
            continue
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(splitter.split_text(text)):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"source": path.name, "chunk": i, "is_internal": is_internal},
                )
            )
    return documents
