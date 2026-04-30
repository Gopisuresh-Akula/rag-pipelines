# 07 — Corrective RAG (CRAG)

## The Idea

Sometimes your knowledge base doesn't have what the user is asking about. CRAG handles this **gracefully**:

1. Retrieve chunks
2. **Grade** their relevance
3. Decide:
   - **CORRECT** → use them as-is
   - **AMBIGUOUS** → use them BUT also fetch web results
   - **INCORRECT** → ignore them, use web search instead

The LLM never gives up. It always finds an answer somewhere.

---

## Pipeline Diagram

```
Question → [Retrieve from local KB]
              │
              ▼
         [Grade chunks: CORRECT / AMBIGUOUS / INCORRECT]
              │
     ┌────────┼────────┐
     │        │        │
   CORRECT  AMBIGUOUS  INCORRECT
     │        │        │
     │        ├────────┤
     │        │        │
     │     [Web Search]
     │        │        │
     ▼        ▼        ▼
  KB only   KB+Web   Web only
     │        │        │
     └────────┼────────┘
              ▼
        [Refine context]
              │
              ▼
            LLM → Answer
```

---

## The Grading Stage

CRAG uses a lightweight grader (LLM or fine-tuned model) to score chunks:

```python
GRADER_PROMPT = """Grade the following document for relevance to the question.

Question: {question}
Document: {chunk}

Grades:
- CORRECT: directly answers the question
- AMBIGUOUS: somewhat related, but doesn't fully answer
- INCORRECT: irrelevant or off-topic

Grade:"""
```

Or use a small classifier model (faster):

```python
score = grader_model.predict([(question, chunk)])
# score > 0.7 → CORRECT
# score 0.3-0.7 → AMBIGUOUS
# score < 0.3 → INCORRECT
```

---

## Code Skeleton

```python
def corrective_rag(question: str) -> str:
    # 1. Retrieve from local KB
    chunks = vector_db.query(embed(question), top_k=5)

    # 2. Grade each chunk
    grades = [grade(question, c) for c in chunks]
    correct    = [c for c, g in zip(chunks, grades) if g == "CORRECT"]
    ambiguous  = [c for c, g in zip(chunks, grades) if g == "AMBIGUOUS"]
    avg_quality = (len(correct) * 1.0 + len(ambiguous) * 0.5) / max(len(chunks), 1)

    # 3. Decide based on quality
    final_chunks = correct
    if avg_quality < 0.5:
        # KB is failing — fetch from web
        web_results = web_search(question, top_k=3)
        if avg_quality < 0.2:
            final_chunks = web_results        # web only
        else:
            final_chunks = correct + ambiguous + web_results  # mixed

    # 4. Refine: rewrite chunks for clarity (optional)
    refined = [refine(question, c) for c in final_chunks]

    # 5. Generate answer
    context = "\n\n".join(refined)
    return llm.complete(f"Context:\n{context}\n\nQuestion: {question}")


def web_search(query: str, top_k: int = 3) -> list[str]:
    """Use Tavily, Brave, SerpAPI, or DuckDuckGo."""
    results = tavily.search(query)
    return [r["content"] for r in results[:top_k]]
```

---

## The Refinement Step

CRAG includes a **knowledge refinement** step — break chunks into "knowledge strips" and keep only relevant ones:

```python
REFINE_PROMPT = """Extract only the parts of this text that are relevant 
to the question. Discard everything else.

Question: {question}
Text: {chunk}

Relevant extracts (or 'none'):"""

refined = llm.complete(REFINE_PROMPT.format(question=q, chunk=chunk))
```

This is essentially **just-in-time chunking** — extract only what matters at query time.

---

## Web Search Tools to Use

| Service | Cost | Quality | Setup |
|---------|------|---------|-------|
| **Tavily** | $/1k searches | Excellent for AI use | API key |
| **Brave Search** | Free tier | Good | API key |
| **SerpAPI** | Paid | Great | API key |
| **DuckDuckGo** | Free | Limited | No key needed |
| **Google Custom Search** | Paid | Excellent | API + cx ID |

```python
# Using Tavily (recommended for RAG)
from tavily import TavilyClient
tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
results = tavily.search(query, search_depth="advanced", max_results=5)
```

---

## Real-World Use Cases

### Hybrid knowledge base + web

```
User: "What was our Q3 revenue and how does it compare to industry average?"
       │
       ├─► KB: "Our Q3 revenue: $2.4B" (CORRECT)
       │
       └─► Web: "Industry average Q3 growth: 12%" (CORRECT)
       │
       ▼
   Combined answer with both sources
```

### Time-sensitive queries

```
User: "What is the latest CEO announcement?"
       │
       ├─► KB: chunks from last quarter (INCORRECT — outdated)
       │
       └─► Web search: latest news article
       │
       ▼
   Use web result instead of stale KB
```

---

## When to Use CRAG

Use CRAG when:
- ✅ Your KB might be incomplete or outdated
- ✅ Users ask both internal and general questions
- ✅ Accuracy is critical (avoid wrong answers from stale data)
- ✅ You can afford the extra LLM calls

Don't use CRAG when:
- ❌ Your KB is comprehensive (no need for fallback)
- ❌ Web access is restricted
- ❌ Latency must be < 1 second

---

→ See `implementation/07_corrective_rag.py`.

→ Next: `08-agentic-rag.md` — RAG as one tool among many.
