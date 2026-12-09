"""
Runtime pitch-deck upload (Part 3 RAG, served over HTTP).

Uses the same Chroma directory + embedding model as pitchprobe_agents.rag_retriever,
so agents see uploaded decks immediately via the `document_name` metadata filter.
"""

from __future__ import annotations

import os
import tempfile


def _rag_module():
    try:
        from pitchprobe.rag import retriever as rag  # type: ignore  # restructured layout (guess)
    except ModuleNotFoundError:
        from pitchprobe_agents import rag_retriever as rag
    return rag


def _store():
    from langchain_chroma import Chroma

    rag = _rag_module()
    if getattr(rag, "_vector_store", None) is None:
        os.makedirs(rag.PERSIST_DIR, exist_ok=True)
        rag._vector_store = Chroma(embedding_function=rag.get_embeddings(), persist_directory=rag.PERSIST_DIR)
    return rag._vector_store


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
        store = _store()
        # Replace earlier uploads with the same name so re-uploads don't duplicate chunks
        store.delete(where={"document_name": document_name})
        store.add_documents(chunks)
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
    rag = _rag_module()
    try:
        return rag.get_available_decks()
    except FileNotFoundError:
        return []
