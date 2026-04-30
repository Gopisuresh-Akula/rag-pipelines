# 09 — Contextual RAG

> **Anthropic, September 2024:** "Contextual Retrieval reduces retrieval failures by 49%."

---

## The Problem

When you chunk a long document, **chunks lose their context**.

Original document:
> "ACME Corp's Q3 2024 financial report. Our cloud division revenue grew 34%. Total revenue was $2.4B. The CEO announced expansion plans."

After naive chunking:
> Chunk 1: "Our cloud division revenue grew 34%."
> Chunk 2: "Total revenue was $2.4B."

Now if you embed Chunk 1 and someone searches "What was ACME Q3 cloud revenue?":
- The chunk doesn't mention "ACME" or "Q3"
- Vector match is weaker than it should be

**Contextual RAG fixes this** by prepending document context to each chunk **before** embedding.

---

## The Technique

For each chunk:
1. Have the LLM write 1-2 sentences of context based on the **whole document**
2. **Prepend** that context to the chunk
3. Embed the **contextualized** chunk

---

## Pipeline Diagram

```
INDEXING
─────────
Document
  │
  ▼
[Split into chunks]
  │
  ▼ (for each chunk)
[LLM prepares context based on whole doc]
  │
  ▼ Context = "This chunk is from ACME's Q3 2024 financial report."
  │
  ▼
[Prepend context + original chunk]
  │ Final chunk:
  │ "This chunk is from ACME's Q3 2024 financial report.
  │  Our cloud division revenue grew 34%."
  │
  ▼
[Embed and store]


QUERY (same as normal RAG)
─────
Question → embed → search → top chunks → LLM → answer
```

---

## The Context Prompt

```python
CONTEXT_PROMPT = """<document>
{full_document}
</document>

Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>

Please give a short succinct context to situate this chunk within the 
overall document for the purposes of improving search retrieval. 
Answer only with the succinct context (1-2 sentences) and nothing else."""
```

---

## Code Skeleton

```python
def contextualize_chunks(document: str, chunks: list[str]) -> list[str]:
    """Prepend LLM-generated context to each chunk."""
    contextualized = []
    for chunk in chunks:
        context = llm.complete(
            CONTEXT_PROMPT.format(full_document=document, chunk=chunk)
        )
        # Prepend the context
        contextualized.append(f"{context}\n\n{chunk}")
    return contextualized


def index_documents(docs: list[str]):
    for doc in docs:
        # Chunk
        chunks = splitter.split_text(doc)

        # Contextualize (the new step!)
        contextualized = contextualize_chunks(doc, chunks)

        # Embed and store
        vectors = [embed(c) for c in contextualized]
        store(contextualized, vectors)
```

---

## Cost Optimization: Prompt Caching

The big issue: you're sending the **full document** with each chunk's context request. For a 100-chunk document, that's 100x the document content.

**Solution: prompt caching** (Anthropic & OpenAI both support this):

```python
# With prompt caching, the document is only "billed" once per cache lifetime
response = anthropic.messages.create(
    model="claude-3-5-sonnet",
    messages=[{
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": full_document,
                "cache_control": {"type": "ephemeral"}   # ← cached!
            },
            {
                "type": "text",
                "text": f"Generate context for this chunk: {chunk}"
            }
        ]
    }]
)
```

This makes Contextual RAG affordable: ~$1.02 per million tokens of document (with caching) vs $15+ without.

---

## Combine with Hybrid RAG for Best Results

Anthropic's research shows the best combination is:

```
Contextual Retrieval + Hybrid Search (BM25 + Vector) + Reranking
                ↓
   67% reduction in retrieval failures
```

```python
class ContextualHybridRAG:
    def index(self, docs):
        all_chunks_contextual = []
        for doc in docs:
            chunks = chunk(doc)
            contextual = contextualize_chunks(doc, chunks)
            all_chunks_contextual.extend(contextual)

        self.bm25    = BM25Okapi([c.split() for c in all_chunks_contextual])
        self.vectors = [embed(c) for c in all_chunks_contextual]
        self.chunks  = all_chunks_contextual

    def query(self, q, k=5):
        # Hybrid search using contextualized chunks
        bm25_top = self.bm25.get_top_n(q.split(), self.chunks, n=20)
        vec_top  = vector_search(q, self.vectors, n=20)

        # Combine with RRF
        combined = rrf(bm25_top, vec_top)

        # Rerank with cross-encoder
        return rerank(q, combined)[:k]
```

---

## Real-World Quality

From Anthropic's benchmarks (top-20 retrieval failure rate):

| Method | Failure Rate | Improvement |
|--------|-------------|-------------|
| Vector only (baseline) | 5.7% | — |
| Vector + BM25 | 4.5% | 21% better |
| Contextual Vector + BM25 | 2.9% | 49% better |
| + Reranker | 1.9% | 67% better |

---

## When to Use Contextual RAG

Use it when:
- ✅ Documents are long (>10k tokens)
- ✅ Each chunk is short and lacks context
- ✅ Topics are similar across documents (acronyms, names)
- ✅ You can use prompt caching for cost
- ✅ Quality is more important than indexing speed

Don't use when:
- ❌ Documents are short and self-contained
- ❌ Indexing must be real-time (it's slow)
- ❌ Budget is very tight (even with caching, more expensive)

---

→ See `implementation/09_contextual_rag.py`.

→ Next: `10-graph-rag.md` — knowledge graph traversal.
