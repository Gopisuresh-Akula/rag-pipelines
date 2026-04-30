"""
04_multi_query_rag.py — Generate multiple query variants and combine results.

Pipeline:
  Question → LLM generates 3 variants
           → Retrieve for each (in parallel)
           → Deduplicate union of all chunks
           → Rerank against original question
           → Top-K → Answer

Better recall on vague or multi-part questions.
See concepts/04-multi-query-rag.md.

Run:
  python 04_multi_query_rag.py
"""

import json
from shared import (
    load_documents, chunk_documents, get_chroma, index_chunks,
    embed, embed_batch, llm_simple, print_header, print_qa, check_setup
)

# ── Query Variant Generation ─────────────────────────────────────────────────

VARIANT_PROMPT = """Generate 3 different versions of the user's question 
to help retrieve relevant documents from a vector database.

The variants should:
- Use different phrasing and terminology
- Cover different angles of the question
- Vary in length and specificity

Return ONLY valid JSON in this exact format:
{{"variants": ["variant 1", "variant 2", "variant 3"]}}

Original question: {question}"""


def generate_variants(question: str) -> list[str]:
    response = llm_simple(VARIANT_PROMPT.format(question=question))
    try:
        # Strip code fences if present
        clean = response.strip()
        if clean.startswith("```"):
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        data = json.loads(clean.strip())
        return data.get("variants", [])[:3]
    except (json.JSONDecodeError, IndexError):
        return []


# ── Pipeline ─────────────────────────────────────────────────────────────────

def multi_query_rag(question: str, collection, top_k: int = 5) -> tuple[str, list[str], list[str]]:
    # 1. Generate variants
    variants = generate_variants(question)
    all_queries = [question] + variants

    # 2. Retrieve for each
    seen     = set()
    all_chunks: list[str] = []

    # Embed all queries in one API call
    query_vecs = embed_batch(all_queries)
    for q, vec in zip(all_queries, query_vecs):
        results = collection.query(
            query_embeddings=[vec],
            n_results=top_k,
            include=["documents"]
        )
        for chunk in results["documents"][0]:
            if chunk not in seen:
                seen.add(chunk)
                all_chunks.append(chunk)

    if not all_chunks:
        return "No information found.", [], variants

    # 3. Rerank with cross-encoder (optional but recommended)
    try:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        scored   = sorted(
            zip(all_chunks, reranker.predict([(question, c) for c in all_chunks])),
            key=lambda x: -x[1]
        )
        top_chunks = [c for c, _ in scored[:top_k]]
    except Exception:
        top_chunks = all_chunks[:top_k]

    # 4. Generate answer
    context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(top_chunks))
    prompt  = f"""Answer the question using the combined context from multiple search variants.
Cite source numbers [1], [2], etc.

Context:
{context}

Question: {question}

Answer:"""

    return llm_simple(prompt), top_chunks, variants


# ── Demo ─────────────────────────────────────────────────────────────────────

def main():
    if not check_setup(): return

    print_header("PIPELINE 04: MULTI-QUERY RAG")

    print("\nIndexing documents...")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    collection = get_chroma("multi", reset=True)
    index_chunks(collection, chunks)
    print(f"  ✓ {len(chunks)} chunks indexed")

    questions = [
        "How does authentication work?",
        "Tell me about your refund process",
        "What benefits do loyal customers get?",
    ]

    for q in questions:
        answer, used, variants = multi_query_rag(q, collection)

        print(f"\n❓ Q: {q}")
        if variants:
            print("\n🔄 Generated variants:")
            for i, v in enumerate(variants, 1):
                print(f"   {i}. {v}")
        print(f"\n📄 Top {len(used)} chunks (deduped from all variants)")
        print(f"\n💬 A: {answer}\n")
        print("─" * 60)


if __name__ == "__main__":
    main()
