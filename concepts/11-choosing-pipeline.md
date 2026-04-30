# 11 — Choosing the Right Pipeline

A decision guide for picking the right RAG pipeline for your use case.

---

## Quick Decision Tree

```
START
  │
  ▼
Is this a prototype or quick demo?
  │
  ├─ YES ─► Use NAIVE RAG (01) — start simple
  │
  └─ NO ─► Continue ↓

Are you building a chat app (mixed queries)?
  │
  ├─ YES ─► Use AGENTIC RAG (08) — handles all query types
  │
  └─ NO ─► Continue ↓

Do you have technical/keyword-heavy queries?
  │
  ├─ YES ─► Use HYBRID RAG (03) — BM25 + vector
  │
  └─ NO ─► Continue ↓

Are documents long with shared context?
  │
  ├─ YES ─► Use CONTEXTUAL RAG (09) — Anthropic technique
  │
  └─ NO ─► Continue ↓

Do users ask vague/multi-part questions?
  │
  ├─ YES ─► Use MULTI-QUERY (04) or HYDE (05)
  │
  └─ NO ─► Continue ↓

Is high accuracy critical (legal, medical)?
  │
  ├─ YES ─► Use CRAG (07) + reranking — graded retrieval
  │
  └─ NO ─► Use ADVANCED RAG (02) — solid default

Do you need relationships/structure?
  │
  ├─ YES ─► Use GRAPH RAG (10)
  │
  └─ Default to Advanced RAG (02)
```

---

## By Use Case

### 🎯 Customer Support Chatbot
**Recommended:** Agentic RAG + Hybrid Search
**Why:** Handles greetings, FAQ lookup, calculations, escalation — all in one.

```python
Tools: search_docs, calculate, create_ticket, web_search
Indexing: Hybrid (BM25 + vector) + Contextual chunking
Generation: Self-grading + citation
```

### 📚 Internal Knowledge Base / Wiki
**Recommended:** Advanced RAG + Reranking
**Why:** Pure search use case — focus on retrieval quality.

```python
Indexing: Recursive chunker, 500 chars, 50 overlap
Retrieval: Top-20 → Cross-encoder rerank → Top-5
Generation: With source citations
```

### ⚖️ Legal / Medical / Compliance
**Recommended:** Corrective RAG (CRAG) + Web Fallback
**Why:** Accuracy is critical. Grade everything. Never make up facts.

```python
Indexing: Contextual + Hybrid
Retrieval: Top-10 → Grade each → Filter < 0.7 → Rerank
Generation: Verify grounding → Cite source for every claim
```

### 💰 Financial Q&A
**Recommended:** Agentic RAG with multiple data sources
**Why:** Mix of static reports + live market data + calculations.

```python
Tools: search_reports, get_stock_price, calculate, get_filing
Pipeline: LLM picks the right tools per query
```

### 🔍 Code Search / Documentation Assistant
**Recommended:** Hybrid + Multi-Query
**Why:** Code has both keywords (function names) and concepts.

```python
Indexing: Code-aware chunking (split by function/class)
Retrieval: BM25 (exact name) + Vector (concept) → RRF
Generation: Show code + explanation
```

### 📰 News Aggregator / Research Assistant
**Recommended:** CRAG + Multi-Query
**Why:** Need fresh data + comprehensive coverage.

```python
Pipeline: Multiple query variants → Search local + web → Grade → Synthesize
```

### 🏢 Enterprise Q&A (Notion, Confluence, Drive)
**Recommended:** Agentic + Contextual + Hybrid
**Why:** Documents are long, scattered, with shared context (project names, acronyms).

---

## By Constraint

### "I have 1 hour to build something"
→ **Naive RAG (01)** with ChromaDB + OpenAI

### "I have 1 week"
→ **Advanced RAG (02)** with reranker

### "I have 1 month"
→ **Production RAG (10_production_rag.py)** — combine Advanced + Hybrid + Self-RAG

### "Latency must be < 1 sec"
→ **Naive RAG** with FAISS in-memory (skip rerank)

### "Cost must be < $0.001 per query"
→ **Naive RAG** with `gpt-4o-mini` + free embeddings

### "Quality is everything, cost doesn't matter"
→ **Agentic + CRAG + Multi-Query + Reranking** + Claude 3.5 Sonnet

---

## Performance Comparison Table

| Pipeline | Recall | Precision | Speed | Cost (relative) |
|----------|--------|-----------|-------|-----------------|
| Naive | 60% | 60% | 1× | 1× |
| Advanced | 80% | 85% | 1.2× | 1.3× |
| Hybrid | 90% | 80% | 1.1× | 1.1× |
| Multi-Query | 92% | 75% | 2× | 3× |
| HyDE | 85% | 82% | 1.5× | 1.5× |
| Self-RAG | 75% | 90% | 0.7×* | 0.7×* |
| CRAG | 88% | 92% | 2.5× | 3× |
| Agentic | 85% | 88% | 2× | 2× |
| Contextual | 95% | 90% | 1.2× | 1.5× |
| **Production (10)** | **95%** | **93%** | **1.5×** | **2×** |

*Self-RAG is faster/cheaper because it skips retrieval for ~30% of queries.

---

## Combining Pipelines (What Production Does)

The **best** production system combines techniques:

```
INDEXING:
  - Contextual chunking (Anthropic)
  - Hybrid index (BM25 + vector)

QUERY (per request):
  - Self-RAG gating (skip retrieval if not needed)
  - Multi-query expansion (3 variants for complex queries)
  - Hybrid retrieval (RRF combine)
  - Cross-encoder reranking (top-20 → top-5)
  - Grade chunks (CRAG-style)
  - Web fallback if KB insufficient
  - Generate with citations
  - Verify grounding (Self-RAG step)
```

This is implemented in `implementation/10_production_rag.py`.

---

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Always retrieving (even on greetings) | Add Self-RAG gating |
| Top-K too small (3) | Use top-20 + rerank |
| Top-K too big (50) | Filter low scores |
| Same model for embed + rerank | Use cross-encoder for rerank |
| Vector only for technical docs | Add BM25 (Hybrid) |
| Long docs without context | Use Contextual RAG |
| Trust LLM not to hallucinate | Verify grounding |
| Ignore citations | Always cite sources |

---

## My Recommendation

For 90% of production apps, use this stack:

```
Hybrid Index + Cross-Encoder Reranker + Self-RAG Gating + Citations
```

= `implementation/10_production_rag.py`

It's the sweet spot of **quality, cost, and complexity**.
