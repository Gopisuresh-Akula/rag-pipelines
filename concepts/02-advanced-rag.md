# 02 — Advanced RAG (Rerank + Filter)

## What's Different from Naive

Naive RAG retrieves top-K and sends them all to the LLM. **Advanced RAG** adds quality controls:

1. Retrieve a **larger** initial pool (e.g. 20 instead of 5)
2. **Rerank** them with a more accurate model
3. **Filter** out low-relevance chunks
4. Pass only the **best 3-5** to the LLM

Result: better quality, slightly slower, similar cost.

---

## Pipeline Diagram

```
Question
   │
   ▼
[Embed]
   │
   ▼
[Vector Search] → top 20 candidates  (high recall, lower precision)
   │
   ▼
[Cross-Encoder Rerank] → reorder by relevance  (high precision)
   │
   ▼
[Filter by score > 0.5] → drop irrelevant chunks
   │
   ▼
[Take top 5] → final chunks
   │
   ▼
[Build prompt + LLM] → answer
```

---

## What is a Cross-Encoder Reranker?

| | Bi-Encoder (used for retrieval) | Cross-Encoder (used for reranking) |
|--|-------------------------------|-----------------------------------|
| **Speed** | Very fast (precomputed embeddings) | Slow (one model call per pair) |
| **Accuracy** | Good | **Much better** |
| **Used in** | Initial retrieval (millions of chunks) | Reranking 20-100 candidates |

```python
# Bi-encoder (vector search)
embed("query") · embed("chunk")  →  similarity score

# Cross-encoder (rerank)
model("query [SEP] chunk")  →  relevance score (more accurate)
```

A cross-encoder reads the query AND the chunk together — far more accurate, but only practical on a small set.

---

## Code Skeleton

```python
def advanced_rag(question: str) -> str:
    # 1. Initial retrieval — get many candidates
    candidates = vector_db.query(embed(question), top_k=20)

    # 2. Rerank with cross-encoder
    pairs  = [(question, c) for c in candidates]
    scores = cross_encoder.predict(pairs)

    # 3. Filter + take top 5
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    ranked = [(c, s) for c, s in ranked if s > 0.5]   # filter
    chunks = [c for c, s in ranked[:5]]

    if not chunks:
        return "No relevant information found."

    # 4. Generate
    context = "\n\n".join(chunks)
    return llm.complete(f"Context:\n{context}\n\nQuestion: {question}")
```

---

## Reranker Options

| Reranker | Provider | Speed | Quality | Cost |
|----------|----------|-------|---------|------|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | HuggingFace (free) | Fast | Good | Free |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | HuggingFace (free) | Medium | Better | Free |
| **Cohere Rerank** | Cohere API | Medium | Excellent | $1/1k searches |
| **Jina Reranker** | Jina API | Medium | Excellent | Free tier |
| **OpenAI** (no native reranker) | Use LLM as reranker | Slow | Excellent | $$$ |

---

## LLM as a Reranker (Alternative)

If you don't want a separate reranker model, use the LLM:

```python
prompt = f"""Score how relevant each document is to the question (0-10).

Question: {question}

Documents:
1. {doc1}
2. {doc2}
3. {doc3}

Return JSON: {{"scores": [score1, score2, score3]}}"""

scores = json.loads(llm.complete(prompt))
```

More expensive but very accurate.

---

## Quality Improvement Over Naive RAG

In real benchmarks, adding a reranker typically improves answer quality by **30-50%**:

| Metric | Naive | Advanced |
|--------|-------|---------|
| Context Precision | 50% | 85% |
| Answer Accuracy | 65% | 88% |
| User Satisfaction | 6.8/10 | 8.5/10 |

---

## When to Use Advanced RAG

Use this as your **default production setup**. The added complexity is small, the quality gain is large.

→ See `implementation/02_advanced_rag.py`.

---

→ Next: `03-hybrid-rag.md` — combine keyword + semantic search.
