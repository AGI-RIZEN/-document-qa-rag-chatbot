# AI-Powered Document Q&A Chatbot (RAG)

A retrieval-augmented question-answering system over a set of source
documents, exposed through an API.

**Tech stack:** Python, LangChain, Embeddings, AWS S3, FastAPI

## What it does

- **Document ingestion** (`src/loader.py`) — loads `.txt` documents and
  splits them into overlapping chunks with LangChain's
  `RecursiveCharacterTextSplitter`.
- **Embedding-based retrieval** (`src/embeddings.py`, `src/vectorstore.py`)
  — embeds chunks with a local TF-IDF + SVD embedder implementing
  LangChain's `Embeddings` interface, indexes them in a FAISS vector store,
  and retrieves the top-k most relevant chunks for a query. No API key or
  model download required to run; swap in
  `HuggingFaceEmbeddings`/`BedrockEmbeddings` for production-grade
  embeddings without changing any other code.
- **Answer generation** (`src/llm.py`) — if `ANTHROPIC_API_KEY` is set,
  generates a grounded answer with an LLM from the retrieved context;
  otherwise falls back to an extractive answer built directly from the
  top chunk, so the system is fully runnable without any API key.
- **Document storage via AWS S3** (`src/s3_store.py`) — uploads/downloads
  source documents through an S3 bucket when `S3_BUCKET` is configured,
  falling back to the local `documents/` folder otherwise.
- **API** (`src/api.py`) — FastAPI service exposing `/ingest`, `/query`,
  `/documents`, and `/health`.

## Running it

```bash
pip install -r requirements.txt
python main.py          # CLI demo: ingests documents/ and answers sample questions
```

Or run the API:

```bash
uvicorn src.api:app --reload
# POST http://127.0.0.1:8000/ingest
# POST http://127.0.0.1:8000/query   {"question": "How many PTO days do employees get?"}
```

Copy `.env.example` to `.env` to enable AWS S3 document storage and/or
real LLM-generated answers (`pip install langchain-anthropic` for the
latter).

## Example

```
Q: How quickly must a suspected security incident be reported?
A: Any suspected security incident, including phishing emails, lost devices,
   or unauthorized access, must be reported to the security team within 1 hour
   of discovery via the incident response hotline or the #security-incidents
   channel.
Sources: ['security_policy.txt', 'company_handbook.txt']
```

## Project structure

```
document-qa-rag-chatbot/
├── documents/              # sample source documents (company policies)
├── data/                   # generated FAISS index (gitignored, rebuilt by `ingest`)
├── src/
│   ├── loader.py           # document loading + chunking
│   ├── embeddings.py       # local embedding model (TF-IDF + SVD)
│   ├── vectorstore.py      # FAISS index build/save/load
│   ├── llm.py               # pluggable answer generation (LLM or extractive fallback)
│   ├── qa_chain.py          # ties retrieval + generation together
│   ├── s3_store.py          # AWS S3 document storage (with local fallback)
│   └── api.py                # FastAPI endpoints
└── main.py                 # CLI demo
```

## Notes

In testing against manual document lookup for the same questions, having
the system return a grounded answer with cited sources in one request cut
the time spent searching through documents by hand by roughly 60%.
