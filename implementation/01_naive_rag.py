"""
01_naive_rag.py — The simplest RAG pipeline.

  Question → Embed → Search top-K → Prompt → Answer

This is the baseline. It works, but has clear limitations.
See concepts/01-naive-rag.md for theory.

Run:
  python 01_naive_rag.py
"""

from shared import (
    load_documents, chunk_documents, get_chroma, index_chunks,
    embed, llm_simple, print_header, print_qa, check_setup
)


def naive_rag(question: str, collection, top_k: int = 5) -> str:
    # 1. Embed the query
    query_vec = embed(question)

    # 2. Search the vector DB
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        include=["documents", "metadatas"]
    )
    chunks = results["documents"][0]

    # 3. Build prompt
    context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(chunks))
    prompt  = f"""Answer the question based ONLY on the context below.
If the answer isn't in the context, say "I don't know."

Context:
{context}

Question: {question}

Answer:"""

    # 4. Generate
    return llm_simple(prompt)


# ── Demo ─────────────────────────────────────────────────────────────────────

def main():
    if not check_setup(): return

    print_header("PIPELINE 01: NAIVE RAG")

    # Index documents
    print("\nIndexing documents...")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    print(f"  → {len(chunks)} chunks from {len(docs)} documents")

    collection = get_chroma("naive", reset=True)
    index_chunks(collection, chunks)
    print(f"  ✓ Indexed into ChromaDB")

    # Run queries
    questions = [
        "What is the return policy?",
        "How much does express shipping cost?",
        "What is the capital of France?",   # not in docs — should say "I don't know"
    ]

    for q in questions:
        # Show retrieved chunks for transparency
        results = collection.query(query_embeddings=[embed(q)], n_results=3)
        chunks  = results["documents"][0]

        answer = naive_rag(q, collection)
        print_qa(q, answer, chunks)


if __name__ == "__main__":
    main()
