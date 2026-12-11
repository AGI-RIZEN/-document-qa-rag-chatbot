"""CLI demo: ingests the sample documents, then answers a few sample
questions end-to-end without needing to run the API server.
"""
from src.qa_chain import ingest, answer_question

SAMPLE_QUESTIONS = [
    "How many PTO days do full-time employees get per year?",
    "What is the daily meal reimbursement limit for international travel?",
    "How quickly must a suspected security incident be reported?",
]


def main() -> None:
    n_chunks = ingest()
    print(f"Indexed {n_chunks} chunks from documents/\n")

    for question in SAMPLE_QUESTIONS:
        result = answer_question(question)
        print(f"Q: {result['question']}")
        print(f"A: {result['answer']}")
        print(f"Sources: {[s['source'] for s in result['sources']]}")
        print("-" * 60)


if __name__ == "__main__":
    main()
