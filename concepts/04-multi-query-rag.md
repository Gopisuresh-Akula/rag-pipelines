# 04 — Multi-Query RAG

## The Idea

A single user query is **one perspective**. Generate **multiple variations** of that query, retrieve for each, then combine the results.

```
User: "How does authentication work?"
            │
            ▼ (LLM generates 3 variants)
   1. "What is the login process?"
   2. "How are users authenticated in this system?"
   3. "What security methods protect user accounts?"
            │
            ▼ (Retrieve for each)
   Variant 1 → 5 chunks
   Variant 2 → 5 chunks
   Variant 3 → 5 chunks
            │
            ▼ (Deduplicate + rerank)
   Top 5 unique chunks
            │
            ▼
   LLM → comprehensive answer
```

---

## Why It Works

Vector embeddings are sensitive to phrasing. The same question phrased differently can match different chunks:

```
"How does authentication work?"     →  matches "OAuth implementation"
"What is the login flow?"           →  matches "user sign-in process"
"How are users verified?"           →  matches "identity verification"
```

By generating variants, you cover **more semantic ground** with the same question.

---

## Pipeline Diagram

```
User Question
     │
     ▼
[LLM generates N variants]
     │
     ├─► Variant 1 ──► Vector search ──► Chunks A
     ├─► Variant 2 ──► Vector search ──► Chunks B
     └─► Variant 3 ──► Vector search ──► Chunks C
     │
     ▼ (union + dedupe)
[Combined unique chunks]
     │
     ▼ (rerank with original query)
[Top-K most relevant]
     │
     ▼
LLM → Answer
```

---

## Code Skeleton

```python
GENERATE_PROMPT = """Generate 3 different versions of the user question
that would help retrieve relevant documents from a vector database.
The variants should explore different angles, terminology, and phrasings.

Original question: {question}

Output as JSON: {{"variants": ["...", "...", "..."]}}"""


def multi_query_rag(question: str) -> str:
    # 1. Generate query variants
    response = llm.complete(GENERATE_PROMPT.format(question=question))
    variants = json.loads(response)["variants"]

    # 2. Retrieve for the original + each variant
    all_chunks = set()
    for q in [question] + variants:
        chunks = vector_db.query(embed(q), top_k=5)
        all_chunks.update(chunks)

    # 3. Optional: rerank against the original question
    pairs = [(question, c) for c in all_chunks]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(all_chunks, scores), key=lambda x: -x[1])
    top_chunks = [c for c, _ in ranked[:5]]

    # 4. Generate answer
    context = "\n\n".join(top_chunks)
    return llm.complete(f"Context:\n{context}\n\nQuestion: {question}")
```

---

## Variants: Sub-Question Decomposition

For complex questions, break them into sub-questions instead:

```
Original: "How do I migrate from Postgres to MongoDB?"
            │
            ▼ (decompose)
   1. "What are the differences between Postgres and MongoDB?"
   2. "How do I export data from Postgres?"
   3. "How do I import data into MongoDB?"
   4. "What are common migration pitfalls?"
            │
            ▼
   Each retrieves different relevant docs
            │
            ▼
   LLM combines into comprehensive answer
```

---

## Cost Analysis

For each query you make:

| Operation | Naive | Multi-Query (3 variants) |
|-----------|-------|-------------------------|
| LLM calls (gen variants) | 0 | 1 |
| Embeddings | 1 | 4 |
| Vector searches | 1 | 4 |
| Rerank pairs | 0 | ~15 |
| LLM calls (answer) | 1 | 1 |

≈ **3x cost**, but ≈ **30-40% better recall** on complex queries.

---

## When to Use Multi-Query

Use it for:
- ✅ Complex, multi-part questions
- ✅ Vague or ambiguous queries
- ✅ Domains with diverse terminology (legal, medical, technical)
- ✅ When recall is more important than speed

Don't use it for:
- ❌ Simple FAQ queries
- ❌ Latency-critical apps (it's slower)
- ❌ Tight budget (3x cost)

---

→ See `implementation/04_multi_query_rag.py`.

→ Next: `05-hyde-rag.md` — embed a *hypothetical answer* instead of the question.
