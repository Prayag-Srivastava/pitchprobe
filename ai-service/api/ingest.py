"""
Runtime pitch-deck upload (Part 3 RAG, served over HTTP).

Uses the same Chroma directory + embedding model as pitchprobe_agents.rag_retriever,
so agents see uploaded decks immediately via the `document_name` metadata filter.
"""

from __future__ import annotations

import os
import tempfile


def _store():
    """Return (vector_store, after_write_hook) for whichever ai-service layout is present."""
    from langchain_chroma import Chroma

    try:  # restructured package (PR #1): lru_cached get_vector_store()
        from pitchprobe import config
        from pitchprobe.tools import retrieval

        if retrieval.vector_store_exists():
            return retrieval.get_vector_store(), retrieval.get_vector_store.cache_clear
        os.makedirs(config.CHROMA_DIR, exist_ok=True)
        store = Chroma(embedding_function=retrieval.get_embeddings(), persist_directory=str(config.CHROMA_DIR))
        return store, retrieval.get_vector_store.cache_clear
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("pitchprobe"):
            raise
    from pitchprobe_agents import rag_retriever as rag  # legacy layout: module-level cache

    if getattr(rag, "_vector_store", None) is None:
        os.makedirs(rag.PERSIST_DIR, exist_ok=True)
        rag._vector_store = Chroma(embedding_function=rag.get_embeddings(), persist_directory=rag.PERSIST_DIR)
    return rag._vector_store, (lambda: None)


def ingest_pdf(data: bytes, document_name: str, chunk_size: int = 500, chunk_overlap: int = 100) -> dict:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        pages = _load_pages(path)
        chunks = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap).split_documents(pages)
        if not chunks:
            raise ValueError("No text found in PDF (it may be image-only).")
        for c in chunks:
            c.metadata["document_name"] = document_name
        store, after_write = _store()
        # Replace earlier uploads with the same name so re-uploads don't duplicate chunks
        store.delete(where={"document_name": document_name})
        store.add_documents(chunks)
        after_write()  # so cached retrievers reload and see the new deck
        return {"document_name": document_name, "pages": len(pages), "chunks": len(chunks)}
    finally:
        os.unlink(path)


def _load_pages(path: str):
    try:
        from langchain_community.document_loaders import PyPDFLoader
    except ModuleNotFoundError:  # langchain-community is optional; use pypdf directly
        from langchain_core.documents import Document
        from pypdf import PdfReader

        reader = PdfReader(path)
        return [Document(page_content=p.extract_text() or "", metadata={"page": i}) for i, p in enumerate(reader.pages)]
    return PyPDFLoader(path).load()


def list_documents() -> list[str]:
    try:
        from pitchprobe.tools import retrieval

        return retrieval.get_available_decks() if retrieval.vector_store_exists() else []
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("pitchprobe"):
            raise
    from pitchprobe_agents import rag_retriever as rag

    try:
        return rag.get_available_decks()
    except FileNotFoundError:
        return []
