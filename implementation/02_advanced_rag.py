"""
02_advanced_rag.py — RAG with reranking + filtering.

Pipeline:
  Question → Embed → Vector search (top-20)
           → Cross-encoder rerank
           → Filter by score threshold
           → Take top-5
           → Prompt → Answer

The reranker dramatically improves retrieval quality.
See concepts/02-advanced-rag.md.

Run:
  python 02_advanced_rag.py
"""

from shared import (
    load_documents, chunk_documents, get_chroma, index_chunks,
    embed, llm_simple, print_header, print_qa, check_setup
)

# ── Reranker (free, local) ───────────────────────────────────────────────────

_reranker = None

def get_reranker():
    """Lazy-load a cross-encoder reranker."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        print("  Loading cross-encoder (first run downloads ~80MB)...")
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


def rerank(query: str, chunks: list[str]) -> list[tuple[str, float]]:
    """Score each chunk against the query. Returns (chunk, score) sorted desc."""
    reranker = get_reranker()
    pairs    = [(query, c) for c in chunks]
    scores   = reranker.predict(pairs)
    return sorted(zip(chunks, scores), key=lambda x: -x[1])


# ── Pipeline ─────────────────────────────────────────────────────────────────

def advanced_rag(
    question: str, collection,
    initial_k: int = 20, final_k: int = 5, min_score: float = 0.0
) -> tuple[str, list[str]]:
    """Returns (answer, used_chunks)."""

    # 1. Initial retrieval — get many candidates
    results = collection.query(
        query_embeddings=[embed(question)],
        n_results=initial_k,
        include=["documents"]
    )
    candidates = results["documents"][0]

    if not candidates:
        return "No relevant information found.", []

    # 2. Rerank with cross-encoder
    ranked = rerank(question, candidates)

    # 3. Filter by score and take top-K
    filtered = [(c, s) for c, s in ranked if s > min_score]
    top      = filtered[:final_k]

    if not top:
        return "I don't have relevant information about that.", []

    chunks  = [c for c, _ in top]
    context = "\n\n".join(
        f"[{i+1} | score: {s:.2f}] {c}"
        for i, (c, s) in enumerate(top)
    )

    # 4. Generate with LLM
    prompt = f"""Answer the question based on the most relevant context (already reranked).
Cite the source numbers [1], [2], etc. when stating facts.
If the context doesn't answer the question, say "I don't have that information."

Context:
{context}

Question: {question}

Answer:"""

    return llm_simple(prompt), chunks


# ── Demo ─────────────────────────────────────────────────────────────────────

def main():
    if not check_setup(): return

    print_header("PIPELINE 02: ADVANCED RAG (Rerank + Filter)")

    # Index
    print("\nIndexing documents...")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    collection = get_chroma("advanced", reset=True)
    index_chunks(collection, chunks)
    print(f"  ✓ {len(chunks)} chunks indexed")

    questions = [
        "What is the return policy and how long do refunds take?",
        "How does the rewards program work?",
        "Compare express and overnight shipping costs",
    ]

    for q in questions:
        answer, used = advanced_rag(q, collection)
        print_qa(q, answer, used[:3])  # show only top 3 for display


if __name__ == "__main__":
    main()
