"""FastAPI endpoint exposing the RAG pipeline for querying."""
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from src import s3_store
from src.qa_chain import DOCUMENTS_DIR, answer_question, ingest

app = FastAPI(title="Document Q&A Chatbot (RAG)")


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


class IngestResponse(BaseModel):
    chunks_indexed: int


@app.post("/ingest", response_model=IngestResponse)
def ingest_documents() -> IngestResponse:
    chunks_indexed = ingest()
    return IngestResponse(chunks_indexed=chunks_indexed)


@app.post("/query")
def query(req: QueryRequest) -> dict:
    return answer_question(req.question, k=req.top_k)


@app.get("/documents")
def documents() -> dict:
    return {"documents": s3_store.list_documents()}


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents_dir": str(Path(DOCUMENTS_DIR))}
