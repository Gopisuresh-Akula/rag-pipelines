# 01 — Naive RAG (The Baseline)

## What It Is

The simplest possible RAG pipeline. Three steps. No tricks.

```
Question → Embed → Search → Top-K chunks → Prompt → LLM → Answer
```

This is what most "intro to RAG" tutorials show. It works for prototypes — but has clear limitations in production.

---

## Pipeline Diagram

```
INDEXING (offline)
─────────────────
Documents → Chunk (500 chars) → Embed → Store in Vector DB


QUERY (online)
──────────────
                    User: "What is the refund policy?"
                              │
                              ▼
                       ┌─────────────┐
                       │ Embed query │
                       └──────┬──────┘
                              │ vector [0.2, 0.5, ...]
                              ▼
                       ┌─────────────┐
                       │ Search Top-K│   ← cosine similarity
                       └──────┬──────┘
                              │ 5 chunks
                              ▼
                       ┌─────────────┐
                       │ Build prompt│
                       │ "Context:   │
                       │  {chunks}   │
                       │  Q: {query}"│
                       └──────┬──────┘
                              │
                              ▼
                       ┌─────────────┐
                       │     LLM     │
                       └──────┬──────┘
                              │
                              ▼
                          Final Answer
```

---

## Code Skeleton

```python
def naive_rag(question: str) -> str:
    # 1. Embed query
    query_vec = embed(question)

    # 2. Search vector DB
    chunks = vector_db.query(query_vec, top_k=5)

    # 3. Build prompt + answer
    context = "\n\n".join(chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}"
    return llm.complete(prompt)
```

That's it — 3 lines of real logic.

---

## Strengths

- ✅ Easy to build (1 hour)
- ✅ Easy to understand
- ✅ Cheap (1 embedding + 1 LLM call)
- ✅ Fast

---

## Weaknesses (Why You Need Other Pipelines)

| Problem | Example |
|---------|---------|
| **Bad on keyword queries** | Search "GDPR Article 17" — vector search may miss exact term |
| **Bad on vague queries** | "What's the deal with X?" — embedding doesn't capture intent |
| **No filtering** | Returns top 5 even if all are irrelevant |
| **Always retrieves** | Even for "Hello!" or "Thanks!" |
| **Wastes context** | Includes low-relevance chunks |
| **No source verification** | LLM might still hallucinate |

---

## When to Use Naive RAG

Use it when:
- Building a prototype or demo
- Documents are simple, well-formatted FAQ-style
- Users ask clear, specific questions
- Speed matters more than perfect accuracy

Don't use it for:
- Complex production apps
- Long, technical documents
- Conversational chatbots
- High-stakes applications (legal, medical, financial)

---

## Implementation

→ See `implementation/01_naive_rag.py` for the complete working code.

---

→ Next: `02-advanced-rag.md` adds reranking and filtering to fix the weaknesses.
