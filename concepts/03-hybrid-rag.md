# 03 — Hybrid RAG (BM25 + Vector)

## The Problem with Pure Vector Search

Vector search is great at **semantic** matches but bad at **exact** matches:

| Query | Vector Search | Keyword Search (BM25) |
|-------|--------------|----------------------|
| "How do I return an item?" | ✅ Finds "refund process" | ❌ Misses (different words) |
| "Error code 500" | ❌ May miss exact code | ✅ Finds "Error code 500" exactly |
| "GDPR Article 17" | ❌ May find similar legal text | ✅ Finds the exact article |
| "What about returns?" | ✅ Finds "refund policy" | ❌ Misses (no "return" word) |

**Hybrid RAG** combines both for the best of both worlds.

---

## Pipeline Diagram

```
                        Question
                           │
                ┌──────────┴──────────┐
                │                     │
                ▼                     ▼
        ┌─────────────┐       ┌─────────────┐
        │  BM25 search│       │ Vector search│
        │ (keyword)   │       │ (semantic)   │
        └──────┬──────┘       └──────┬──────┘
               │                     │
               │  top 20 each        │
               │                     │
               └──────────┬──────────┘
                          │
                          ▼
                 ┌────────────────┐
                 │ Combine scores │   ← weighted or RRF
                 └────────┬───────┘
                          │
                          ▼
                 ┌────────────────┐
                 │ Top 5 unified  │
                 └────────┬───────┘
                          │
                          ▼
                       LLM → Answer
```

---

## What is BM25?

**BM25** (Best Match 25) is a classic keyword-based ranking function used in search engines. It scores documents based on:

1. **Term frequency** — how often the query word appears in the doc
2. **Inverse document frequency** — how rare the word is across all docs
3. **Document length normalization** — adjusts for longer docs

```python
score(query, doc) = Σ IDF(term) × TF(term, doc) / (TF + saturation_constant)
```

It's been around since the 1990s and works incredibly well for keyword queries.

---

## Two Ways to Combine Scores

### Option 1: Weighted Sum

```python
final_score = α × bm25_score + (1 - α) × vector_score

# Common weights:
# α = 0.4 → favor semantic
# α = 0.5 → balanced
# α = 0.6 → favor keywords
```

### Option 2: Reciprocal Rank Fusion (RRF) — recommended

Doesn't require normalizing scores — just combines ranks:

```python
def rrf(rank_lists, k=60):
    scores = {}
    for ranks in rank_lists:
        for rank, doc_id in enumerate(ranks):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])
```

RRF is **provably better** than weighted sum in most cases.

---

## Code Skeleton

```python
from rank_bm25 import BM25Okapi

class HybridRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.bm25   = BM25Okapi([c.split() for c in chunks])
        self.vectors = [embed(c) for c in chunks]

    def search(self, query, top_k=5):
        # BM25 scores
        bm25_scores = self.bm25.get_scores(query.split())
        bm25_top    = sorted(enumerate(bm25_scores), key=lambda x: -x[1])[:20]
        bm25_ranked = [idx for idx, _ in bm25_top]

        # Vector scores
        q_vec       = embed(query)
        sims        = [cosine(q_vec, v) for v in self.vectors]
        vec_top     = sorted(enumerate(sims), key=lambda x: -x[1])[:20]
        vec_ranked  = [idx for idx, _ in vec_top]

        # Reciprocal Rank Fusion
        combined = self._rrf([bm25_ranked, vec_ranked])

        return [self.chunks[idx] for idx, _ in combined[:top_k]]

    def _rrf(self, rank_lists, k=60):
        scores = {}
        for ranks in rank_lists:
            for rank, doc_id in enumerate(ranks):
                scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: -x[1])
```

---

## Real-World Quality Improvement

| Query Type | Naive RAG | Hybrid RAG |
|-----------|-----------|-----------|
| Conceptual ("policy on returns") | 85% | 87% |
| Exact term ("SKU-12345") | 30% | 95% |
| Mixed (technical + concept) | 60% | 90% |

---

## When to Use Hybrid

Use Hybrid RAG when your data includes:
- Product codes, SKUs, version numbers
- Technical terminology (API names, error codes)
- Legal references (case numbers, articles)
- Mixed natural-language + structured queries

→ See `implementation/03_hybrid_rag.py`.

---

→ Next: `04-multi-query-rag.md` — generate multiple queries from one user question.
