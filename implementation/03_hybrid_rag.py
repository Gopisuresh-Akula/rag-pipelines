"""
03_hybrid_rag.py — Hybrid Search (BM25 keyword + Vector semantic).

Combines:
  - BM25:  keyword/exact matching (great for SKUs, codes, technical terms)
  - Vector: semantic matching (great for conceptual queries)

Combined with Reciprocal Rank Fusion (RRF).

See concepts/03-hybrid-rag.md.

Run:
  python 03_hybrid_rag.py
"""

from rank_bm25 import BM25Okapi
from shared import (
    load_documents, chunk_documents, embed, embed_batch,
    cosine_similarity, llm_simple, print_header, print_qa, check_setup
)

# ── Hybrid Retriever ─────────────────────────────────────────────────────────

class HybridRetriever:
    def __init__(self, chunks: list[dict]):
        self.chunks  = chunks
        self.texts   = [c["text"] for c in chunks]
        self.sources = [c["source"] for c in chunks]

        # BM25 index — tokenize by whitespace (good enough)
        print("  Building BM25 index...")
        self.bm25 = BM25Okapi([t.lower().split() for t in self.texts])

        # Vector index — embed all chunks once
        print(f"  Embedding {len(chunks)} chunks for vector index...")
        self.vectors = embed_batch(self.texts)

    def search_bm25(self, query: str, top_k: int = 20) -> list[int]:
        scores  = self.bm25.get_scores(query.lower().split())
        ranked  = sorted(range(len(scores)), key=lambda i: -scores[i])
        return ranked[:top_k]

    def search_vector(self, query: str, top_k: int = 20) -> list[int]:
        q_vec  = embed(query)
        sims   = [cosine_similarity(q_vec, v) for v in self.vectors]
        ranked = sorted(range(len(sims)), key=lambda i: -sims[i])
        return ranked[:top_k]

    def search_hybrid(self, query: str, top_k: int = 5, k_rrf: int = 60) -> list[dict]:
        """Reciprocal Rank Fusion of BM25 + Vector results."""
        bm25_ranks = self.search_bm25(query, top_k=20)
        vec_ranks  = self.search_vector(query, top_k=20)

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k_rrf + rank + 1)
        for rank, idx in enumerate(vec_ranks):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k_rrf + rank + 1)

        # Take top-K by combined RRF score
        top_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

        return [
            {
                "text":   self.texts[i],
                "source": self.sources[i],
                "rrf_score": rrf_scores[i],
                "in_bm25":   i in set(bm25_ranks[:5]),
                "in_vector": i in set(vec_ranks[:5]),
            }
            for i in top_indices
        ]


# ── Pipeline ─────────────────────────────────────────────────────────────────

def hybrid_rag(question: str, retriever: HybridRetriever, top_k: int = 5) -> tuple[str, list[dict]]:
    chunks = retriever.search_hybrid(question, top_k=top_k)

    if not chunks:
        return "No information found.", []

    context = "\n\n".join(
        f"[{i+1}] (RRF: {c['rrf_score']:.4f}) {c['text']}"
        for i, c in enumerate(chunks)
    )

    prompt = f"""Answer the question using the context below.
Cite source numbers [1], [2], etc.

Context:
{context}

Question: {question}

Answer:"""

    return llm_simple(prompt), chunks


# ── Demo ─────────────────────────────────────────────────────────────────────

def main():
    if not check_setup(): return

    print_header("PIPELINE 03: HYBRID RAG (BM25 + Vector)")

    print("\nIndexing documents...")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    retriever = HybridRetriever(chunks)
    print(f"  ✓ Indexed {len(chunks)} chunks (BM25 + Vector)")

    # Mix of conceptual + keyword queries
    questions = [
        "What is the return policy?",                      # conceptual
        "What does SKU code ACM-EL-12345 mean?",           # keyword (SKU)
        "Tell me about WELCOME15 promo code",              # keyword (specific code)
        "How does GDPR Article 17 affect my account?",     # keyword (legal ref)
        "What payment methods do you accept?",             # conceptual
    ]

    for q in questions:
        answer, used = hybrid_rag(q, retriever)
        # Show how each chunk was found (BM25, vector, or both)
        print(f"\n❓ Q: {q}")
        for i, c in enumerate(used[:3], 1):
            tag = "BM25+Vec" if c["in_bm25"] and c["in_vector"] else \
                  "BM25"     if c["in_bm25"] else \
                  "Vector"
            print(f"   {i}. [{tag}] {c['text'][:75]}...")
        print(f"\n💬 A: {answer}\n")
        print("─" * 60)


if __name__ == "__main__":
    main()
