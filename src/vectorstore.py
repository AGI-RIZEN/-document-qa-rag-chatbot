"""Builds and loads the FAISS vector store used for retrieval."""
import pickle
from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.embeddings import TfidfEmbeddings

BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_DIR = BASE_DIR / "data" / "faiss_index"
EMBEDDER_PATH = BASE_DIR / "data" / "embedder.pkl"


def build_vectorstore(chunks: List[Document]) -> FAISS:
    embeddings = TfidfEmbeddings()
    store = FAISS.from_documents(chunks, embeddings)
    return store


def save_vectorstore(store: FAISS) -> None:
    INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
    store.save_local(str(INDEX_DIR))
    with open(EMBEDDER_PATH, "wb") as f:
        pickle.dump(store.embedding_function, f)


def load_vectorstore() -> FAISS:
    with open(EMBEDDER_PATH, "rb") as f:
        embeddings = pickle.load(f)
    return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)
