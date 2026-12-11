"""Ties retrieval and answer generation together into a single call."""
from pathlib import Path
from typing import List

from langchain_core.documents import Document

from src.loader import chunk_documents, load_documents
from src.llm import generate_answer
from src.vectorstore import build_vectorstore, load_vectorstore, save_vectorstore

BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = BASE_DIR / "documents"


def ingest(doc_dir: Path = DOCUMENTS_DIR) -> int:
    """Loads, chunks, embeds, and indexes all documents in doc_dir."""
    docs = load_documents(doc_dir)
    chunks = chunk_documents(docs)
    store = build_vectorstore(chunks)
    save_vectorstore(store)
    return len(chunks)


def retrieve(question: str, k: int = 3) -> List[Document]:
    store = load_vectorstore()
    return store.similarity_search(question, k=k)


def answer_question(question: str, k: int = 3) -> dict:
    chunks = retrieve(question, k=k)
    answer = generate_answer(question, chunks)
    return {
        "question": question,
        "answer": answer,
        "sources": [
            {"source": c.metadata.get("source", "unknown"), "excerpt": c.page_content[:200]}
            for c in chunks
        ],
    }
