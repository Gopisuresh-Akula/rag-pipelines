"""
09_contextual_rag.py — Contextual RAG (Anthropic, 2024).

For each chunk, the LLM generates 1-2 sentences of context based on
the WHOLE document. This context is prepended to the chunk BEFORE embedding.

Result: chunks carry their document context → much better retrieval.

Anthropic showed: 49% reduction in retrieval failures.

See concepts/09-contextual-rag.md.

Run:
  python 09_contextual_rag.py

Note: This is more expensive at indexing time. Use prompt caching in
production to drastically reduce cost.
"""

from shared import (
    load_documents, chunk_text, get_chroma, embed_batch,
    embed, llm_simple, print_header, check_setup
)

# ── Context generation prompt ────────────────────────────────────────────────

CONTEXT_PROMPT = """<document>
{document}
</document>

Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>

Provide a short, succinct context (1-2 sentences) to situate this chunk 
within the overall document for the purposes of improving search retrieval.
Answer ONLY with the succinct context, nothing else."""


def contextualize_chunk(document: str, chunk: str) -> str:
    """Generate 1-2 sentences of context for a chunk."""
    return llm_simple(CONTEXT_PROMPT.format(document=document, chunk=chunk))


# ── Indexing ─────────────────────────────────────────────────────────────────

def index_with_context(documents: list[dict]) -> tuple:
    """
    Build a Chroma collection where each chunk has prepended context.
    Also keep a separate collection without context for comparison.
    """
    contextual_chunks = []
    plain_chunks      = []
    metadatas         = []
    ids               = []

    print(f"\nIndexing {len(documents)} documents with context...")

    for doc in documents:
        text   = doc["text"]
        source = doc["source"]
        chunks = chunk_text(text)

        # If document is small enough, use it as-is. Otherwise truncate.
        doc_for_context = text if len(text) < 12000 else text[:12000] + "..."

        for i, chunk in enumerate(chunks):
            print(f"  Generating context for chunk {len(plain_chunks)+1}...", end="\r", flush=True)
            ctx = contextualize_chunk(doc_for_context, chunk)
            contextual_chunks.append(f"{ctx}\n\n{chunk}")
            plain_chunks.append(chunk)
            metadatas.append({"source": source, "chunk_index": i, "context": ctx})
            ids.append(f"chunk_{len(ids)}")

    print(f"  ✓ Generated context for {len(contextual_chunks)} chunks")

    # Embed contextualized chunks
    print("  Embedding contextualized chunks...")
    contextual_embeddings = embed_batch(contextual_chunks)

    # Plain index (for comparison)
    plain_embeddings = embed_batch(plain_chunks)

    # Store both in Chroma
    contextual_col = get_chroma("contextual", reset=True)
    contextual_col.upsert(ids=ids, documents=plain_chunks,    # store plain (so the LLM sees clean text)
                          embeddings=contextual_embeddings,    # but search using contextualized embeddings
                          metadatas=metadatas)

    plain_col = get_chroma("plain", reset=True)
    plain_col.upsert(ids=ids, documents=plain_chunks,
                     embeddings=plain_embeddings, metadatas=metadatas)

    return contextual_col, plain_col


# ── Pipeline ─────────────────────────────────────────────────────────────────

def query_collection(question: str, collection, top_k: int = 5) -> list[str]:
    results = collection.query(
        query_embeddings=[embed(question)], n_results=top_k,
        include=["documents"]
    )
    return results["documents"][0]


def contextual_rag(question: str, contextual_col, top_k: int = 5) -> str:
    chunks  = query_collection(question, contextual_col, top_k=top_k)
    context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(chunks))
    return llm_simple(f"""Answer using the context below. Cite [1], [2], etc.

Context:
{context}

Question: {question}

Answer:""")


# ── Demo ─────────────────────────────────────────────────────────────────────

def main():
    if not check_setup(): return

    print_header("PIPELINE 09: CONTEXTUAL RAG (Anthropic 2024)")

    docs = load_documents()
    contextual_col, plain_col = index_with_context(docs)

    # Compare retrieval: contextual vs plain
    queries = [
        "What is the return policy?",
        "How does the rewards program work?",
        "What payment methods are accepted?",
    ]

    for q in queries:
        plain_chunks  = query_collection(q, plain_col, top_k=3)
        ctx_chunks    = query_collection(q, contextual_col, top_k=3)

        print(f"\n❓ Q: {q}")

        print("\n📄 PLAIN retrieval (no context):")
        for i, c in enumerate(plain_chunks, 1):
            print(f"   {i}. {c[:80]}...")

        print("\n📄 CONTEXTUAL retrieval (with prepended context):")
        for i, c in enumerate(ctx_chunks, 1):
            print(f"   {i}. {c[:80]}...")

        answer = contextual_rag(q, contextual_col)
        print(f"\n💬 A: {answer}\n")
        print("─" * 60)


if __name__ == "__main__":
    main()
