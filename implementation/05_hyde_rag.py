"""
05_hyde_rag.py — HyDE (Hypothetical Document Embeddings).

Pipeline:
  Question
   → LLM generates a HYPOTHETICAL answer (might be wrong — that's OK!)
   → Embed the hypothetical answer (not the question)
   → Search with that vector (matches real docs better)
   → LLM generates the REAL answer using the retrieved chunks

Why? The hypothetical answer is in the same writing style as documents,
so it matches them better in embedding space than the question itself.

See concepts/05-hyde-rag.md.

Run:
  python 05_hyde_rag.py
"""

from shared import (
    load_documents, chunk_documents, get_chroma, index_chunks,
    embed, llm_simple, print_header, check_setup
)

HYDE_PROMPT = """Write a passage that answers this question.
The passage should be written in the style of formal documentation,
about 2-3 sentences. Don't worry about whether it's accurate — focus
on the style and content of a typical answer.

Question: {question}

Passage:"""


def generate_hypothetical(question: str) -> str:
    return llm_simple(HYDE_PROMPT.format(question=question))


def hyde_rag(question: str, collection, top_k: int = 5) -> tuple[str, str, list[str]]:
    # 1. Generate hypothetical answer
    hypothetical = generate_hypothetical(question)

    # 2. Embed the HYPOTHETICAL ANSWER (not the question)
    search_vec = embed(hypothetical)

    # 3. Search using that vector
    results = collection.query(
        query_embeddings=[search_vec],
        n_results=top_k,
        include=["documents"]
    )
    chunks = results["documents"][0]

    if not chunks:
        return "No information found.", hypothetical, []

    # 4. Generate REAL answer using REAL chunks for the REAL question
    context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(chunks))
    prompt  = f"""Answer the question based on the context below. Cite sources [1], [2], etc.

Context:
{context}

Question: {question}

Answer:"""

    return llm_simple(prompt), hypothetical, chunks


# ── Demo ─────────────────────────────────────────────────────────────────────

def main():
    if not check_setup(): return

    print_header("PIPELINE 05: HyDE (Hypothetical Document Embeddings)")

    print("\nIndexing documents...")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    collection = get_chroma("hyde", reset=True)
    index_chunks(collection, chunks)
    print(f"  ✓ {len(chunks)} chunks indexed")

    questions = [
        "How can I send something back?",        # casual phrasing
        "What about getting points?",            # vague
        "How do I update my password?",          # casual
    ]

    for q in questions:
        answer, hypothetical, used = hyde_rag(q, collection)

        print(f"\n❓ Q: {q}")
        print(f"\n💭 LLM hypothetical (used for search):")
        print(f"   {hypothetical[:200]}...")
        print(f"\n📄 Retrieved {len(used)} chunks using the hypothetical")
        print(f"\n💬 A: {answer}\n")
        print("─" * 60)


if __name__ == "__main__":
    main()
