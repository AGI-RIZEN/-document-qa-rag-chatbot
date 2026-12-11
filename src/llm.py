"""Pluggable answer-generation step.

If ANTHROPIC_API_KEY is set (and langchain-anthropic is installed), uses a
real LLM to generate a grounded answer from the retrieved chunks. Otherwise
falls back to a simple extractive summary of the top chunks, so the system
is fully demo-able without any API key.
"""
import os
from typing import List

from langchain_core.documents import Document

PROMPT_TEMPLATE = """Answer the question using only the context below. If the
context doesn't contain the answer, say so.

Context:
{context}

Question: {question}

Answer:"""


def _try_real_llm(question: str, context: str) -> str | None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError:
        return None

    llm = ChatAnthropic(model="claude-sonnet-5", temperature=0)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    return llm.invoke(prompt).content


def _extractive_fallback(question: str, chunks: List[Document]) -> str:
    if not chunks:
        return "I couldn't find anything relevant to that question in the documents."
    top = chunks[0].page_content.strip()
    sources = sorted({c.metadata.get("source", "unknown") for c in chunks})
    return (
        f"{top}\n\n"
        f"(Extractive answer from {len(chunks)} retrieved chunk(s) in: {', '.join(sources)}. "
        f"Set ANTHROPIC_API_KEY to generate a synthesized answer instead.)"
    )


def generate_answer(question: str, chunks: List[Document]) -> str:
    context = "\n\n".join(c.page_content for c in chunks)
    answer = _try_real_llm(question, context)
    if answer is not None:
        return answer
    return _extractive_fallback(question, chunks)
