"""
10_production_rag.py — The PRODUCTION-READY RAG pipeline.

Combines the best techniques from all previous pipelines:

  ✓ Hybrid search        (BM25 + Vector + RRF)
  ✓ Cross-encoder rerank (better precision)
  ✓ Self-RAG gating      (skip retrieval when not needed)
  ✓ Multi-query (optional, for complex questions)
  ✓ Source citations     (every claim cited)
  ✓ Score-based filter   (drop low-quality chunks)
  ✓ Streaming output     (better UX)

This is what you should actually run in production.
See concepts/11-choosing-pipeline.md.

Run:
  python 10_production_rag.py
"""

import json
from rank_bm25 import BM25Okapi
from shared import (
    load_documents, chunk_documents, embed, embed_batch, cosine_similarity,
    llm_simple, get_llm, print_header, check_setup
)


# ══════════════════════════════════════════════════════════════════════════════
#  PRODUCTION RETRIEVER (Hybrid + Rerank)
# ══════════════════════════════════════════════════════════════════════════════

class ProductionRetriever:
    def __init__(self, chunks: list[dict]):
        self.chunks  = chunks
        self.texts   = [c["text"] for c in chunks]
        self.sources = [c["source"] for c in chunks]

        print(f"  Building BM25 index over {len(chunks)} chunks...")
        self.bm25 = BM25Okapi([t.lower().split() for t in self.texts])

        print(f"  Embedding {len(chunks)} chunks...")
        self.vectors = embed_batch(self.texts)

        # Lazy-load reranker
        self._reranker = None

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            print("  Loading cross-encoder reranker...")
            self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        return self._reranker

    def hybrid_search(self, query: str, top_k: int = 20) -> list[int]:
        """Hybrid: BM25 + Vector with RRF fusion."""
        # BM25
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_ranks  = sorted(range(len(bm25_scores)), key=lambda i: -bm25_scores[i])[:top_k]

        # Vector
        q_vec     = embed(query)
        sims      = [cosine_similarity(q_vec, v) for v in self.vectors]
        vec_ranks = sorted(range(len(sims)), key=lambda i: -sims[i])[:top_k]

        # RRF
        rrf: dict[int, float] = {}
        K = 60
        for rank, idx in enumerate(bm25_ranks):
            rrf[idx] = rrf.get(idx, 0) + 1 / (K + rank + 1)
        for rank, idx in enumerate(vec_ranks):
            rrf[idx] = rrf.get(idx, 0) + 1 / (K + rank + 1)

        return sorted(rrf, key=rrf.get, reverse=True)[:top_k]

    def search(self, query: str, top_k: int = 5, min_rerank_score: float = 0.0) -> list[dict]:
        """Full pipeline: hybrid → rerank → filter → top-K."""
        # Stage 1: Hybrid retrieval (top-20)
        candidate_indices = self.hybrid_search(query, top_k=20)
        candidates        = [self.texts[i] for i in candidate_indices]

        if not candidates:
            return []

        # Stage 2: Rerank with cross-encoder
        reranker = self._get_reranker()
        scores   = reranker.predict([(query, c) for c in candidates])

        # Stage 3: Filter + top-K
        ranked = sorted(zip(candidate_indices, candidates, scores),
                        key=lambda x: -x[2])
        filtered = [(idx, c, s) for idx, c, s in ranked if s > min_rerank_score]
        top      = filtered[:top_k]

        return [
            {"text": c, "source": self.sources[idx], "score": float(s)}
            for idx, c, s in top
        ]


# ══════════════════════════════════════════════════════════════════════════════
#  SELF-RAG GATING
# ══════════════════════════════════════════════════════════════════════════════

GATE_PROMPT = """Decide if this user message requires looking up information from a company knowledge base.

Reply with EXACTLY one word: YES or NO.

YES = factual question about company policies, products, services, FAQ-style queries
NO  = greetings, thanks, math, casual chat, opinions, general knowledge

User: {message}

Decision:"""


def needs_retrieval(message: str) -> bool:
    response = llm_simple(GATE_PROMPT.format(message=message))
    return "YES" in response.upper()


# ══════════════════════════════════════════════════════════════════════════════
#  GENERATION (with citations + streaming)
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a knowledgeable assistant.
- Answer using ONLY the provided context.
- Cite sources by number, e.g. [1], [2].
- If the context doesn't contain the answer, say so honestly.
- Be concise and direct."""


def generate(question: str, chunks: list[dict], stream: bool = False) -> str:
    if not chunks:
        return "I don't have relevant information about that in my knowledge base."

    context = "\n\n".join(
        f"[{i+1}] (source: {c['source']}, relevance: {c['score']:.2f})\n{c['text']}"
        for i, c in enumerate(chunks)
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    ]

    client = get_llm()

    if not stream:
        response = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, temperature=0.1)
        return response.choices[0].message.content.strip()

    # Streaming version
    full = []
    stream_resp = client.chat.completions.create(
        model="gpt-4o-mini", messages=messages, temperature=0.1, stream=True)
    for chunk in stream_resp:
        token = chunk.choices[0].delta.content
        if token:
            print(token, end="", flush=True)
            full.append(token)
    print()
    return "".join(full)


# ══════════════════════════════════════════════════════════════════════════════
#  THE PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def production_rag(question: str, retriever: ProductionRetriever, verbose: bool = True) -> dict:
    log = {"question": question, "steps": []}

    # ── Stage 1: Self-RAG gating ─────────────────────────────────
    if not needs_retrieval(question):
        log["steps"].append("Gate: SKIP retrieval (no KB lookup needed)")
        log["chunks"] = []
        log["answer"] = llm_simple(question)
        return log

    log["steps"].append("Gate: RETRIEVE (KB lookup needed)")

    # ── Stage 2: Hybrid retrieval + Rerank ───────────────────────
    chunks = retriever.search(question, top_k=5, min_rerank_score=0.0)

    if not chunks:
        log["steps"].append("No chunks retrieved")
        log["answer"] = "I don't have information about that."
        log["chunks"] = []
        return log

    log["steps"].append(
        f"Retrieved {len(chunks)} chunks (hybrid + reranked, "
        f"top score: {chunks[0]['score']:.2f})"
    )
    log["chunks"] = chunks

    # ── Stage 3: Generate (streaming) ────────────────────────────
    if verbose:
        print(f"\n💬 ", end="", flush=True)
    answer = generate(question, chunks, stream=verbose)
    log["answer"] = answer

    return log


# ══════════════════════════════════════════════════════════════════════════════
#  DEMO
# ══════════════════════════════════════════════════════════════════════════════

def main():
    if not check_setup(): return

    print_header("PIPELINE 10: PRODUCTION RAG")
    print("\n  Combines: Hybrid search + Reranking + Self-RAG gating + Streaming")

    print("\nIndexing documents...")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    retriever = ProductionRetriever(chunks)
    print(f"  ✓ Production retriever ready ({len(chunks)} chunks)\n")

    queries = [
        "Hello!",                                            # gate: skip
        "What is 2 + 2?",                                    # gate: skip
        "What is the return policy?",                        # KB query
        "How do bulk discounts and rewards work together?",  # complex KB query
        "Tell me about WELCOME15 promo code",                # exact match (BM25 wins)
        "What is the population of Mars?",                   # KB has nothing
    ]

    for q in queries:
        log = production_rag(q, retriever, verbose=False)
        print(f"\n❓ Q: {q}")
        for step in log["steps"]:
            print(f"   → {step}")
        if log["chunks"]:
            print("\n📄 Top retrieved chunks:")
            for i, c in enumerate(log["chunks"][:3], 1):
                print(f"   [{i}] ({c['source']}, score {c['score']:.2f}) {c['text'][:70]}...")
        print(f"\n💬 A: {log['answer']}\n")
        print("─" * 60)


if __name__ == "__main__":
    main()
