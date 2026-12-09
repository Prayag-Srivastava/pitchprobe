"""
Pitch deck retrieval (RAG).

Single source of truth for vector store access. The Chroma store is built by
part3_advanced_pitch_deck_analyzer.py (or any ingestion code that writes
chunks with a ``document_name`` metadata field) into ``config.CHROMA_DIR``.

Nothing is loaded at import time; the embeddings client and the store are
created on first use and cached.
"""

from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.documents import Document

from pitchprobe import config


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL)


def vector_store_exists() -> bool:
    return os.path.isdir(config.CHROMA_DIR) and bool(os.listdir(config.CHROMA_DIR))


@lru_cache(maxsize=1)
def get_vector_store():
    """Return the Chroma store. Raises FileNotFoundError if it was never built."""
    from langchain_chroma import Chroma

    if not vector_store_exists():
        raise FileNotFoundError(
            f"No vector store found at {config.CHROMA_DIR}. "
            "Run part3_advanced_pitch_deck_analyzer.py first to build it."
        )
    return Chroma(embedding_function=get_embeddings(), persist_directory=config.CHROMA_DIR)


def get_available_decks() -> list[str]:
    """Distinct ``document_name`` values in the store ([] if no store exists yet)."""
    if not vector_store_exists():
        return []
    data = get_vector_store().get(include=["metadatas"])
    return sorted({m.get("document_name") for m in data["metadatas"] if m and m.get("document_name")})


def search_deck(query: str, deck_name: str, k: int = 5) -> list[tuple[Document, float]]:
    """
    Search one deck. Returns (Document, distance) pairs where lower distance is
    more relevant, keeping only those under ``config.SCORE_THRESHOLD``.
    """
    if not vector_store_exists():
        return []
    results = get_vector_store().similarity_search_with_score(
        query=query, k=k, filter={"document_name": deck_name}
    )
    return [(doc, score) for doc, score in results if score <= config.SCORE_THRESHOLD]
