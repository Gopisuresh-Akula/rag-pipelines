# 06 — Self-RAG

## The Problem

Naive RAG **always retrieves**, even when it shouldn't:

```
User: "Hello!"
Naive RAG: [searches docs] → finds 5 random chunks → gives weird answer

User: "Thanks!"
Naive RAG: [searches docs] → wastes money + adds noise

User: "What's 2 + 2?"
Naive RAG: [searches docs] → distracts the LLM with irrelevant context
```

**Self-RAG** lets the LLM decide:
1. **Should I retrieve?** (gating decision)
2. **Is the retrieval relevant?** (grading)
3. **Is my answer grounded in it?** (verification)

---

## Pipeline Diagram

```
User Question
     │
     ▼
[LLM: "Do I need to retrieve?"]
     │
     ├─ NO ─► answer directly (fast, cheap)
     │
     └─ YES ─► [Retrieve top-K]
                  │
                  ▼
             [LLM: "Are these chunks relevant?"]
                  │
                  ├─ NO ─► retry / give up gracefully
                  │
                  └─ YES ─► [Generate answer]
                              │
                              ▼
                         [LLM: "Is my answer grounded?"]
                              │
                              ├─ NO  ─► regenerate
                              │
                              └─ YES ─► return answer ✓
```

---

## The Three Decisions

### Decision 1 — Should I retrieve?

```python
GATE_PROMPT = """Given this user message, decide if you need to look up 
information from documents.

Message: {message}

Reply with:
RETRIEVE: yes/no
REASON: short explanation"""
```

The LLM learns to say "no" for greetings, math, generic chat.

### Decision 2 — Is this chunk relevant?

```python
GRADE_PROMPT = """Is this document relevant to the question?

Question: {question}
Document: {chunk}

Reply with:
RELEVANT: yes/no"""
```

Filter out irrelevant chunks even if they had high similarity scores.

### Decision 3 — Is my answer grounded?

```python
VERIFY_PROMPT = """Is the answer fully supported by the context?

Context: {chunks}
Answer: {answer}

Reply with:
GROUNDED: yes/no
HALLUCINATED_PARTS: list of unsupported claims (if any)"""
```

If the LLM made up facts, regenerate.

---

## Code Skeleton

```python
def self_rag(question: str) -> str:
    # 1. Gate — should we retrieve?
    if not should_retrieve(question):
        return llm.complete(question)   # answer directly

    # 2. Retrieve
    chunks = vector_db.query(embed(question), top_k=10)

    # 3. Grade each chunk
    relevant = [c for c in chunks if grade_chunk(question, c)]

    if not relevant:
        return "I don't have relevant information."

    # 4. Generate
    answer = llm.complete(build_prompt(question, relevant))

    # 5. Verify (optional, for high-stakes)
    if not is_grounded(answer, relevant):
        answer = llm.complete(build_prompt(question, relevant) + 
                              "\n\nBe careful: only state facts from the context.")

    return answer


def should_retrieve(question: str) -> bool:
    response = llm.complete(GATE_PROMPT.format(message=question))
    return "RETRIEVE: yes" in response


def grade_chunk(question: str, chunk: str) -> bool:
    response = llm.complete(GRADE_PROMPT.format(question=question, chunk=chunk))
    return "RELEVANT: yes" in response


def is_grounded(answer: str, chunks: list[str]) -> bool:
    response = llm.complete(VERIFY_PROMPT.format(
        chunks="\n".join(chunks), answer=answer))
    return "GROUNDED: yes" in response
```

---

## Function Calling Approach (Cleaner)

You can implement Self-RAG using function calling — the LLM gates retrieval naturally:

```python
tools = [{
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": "Search the knowledge base for company-specific information.",
        "parameters": {...}
    }
}]

# LLM only calls search_documents when needed
# (e.g. not for "Hello!" or "What's 2+2?")
```

This is in fact what **Agentic RAG** is — see concept #08.

---

## Cost vs Quality

| | Naive | Self-RAG |
|--|-------|---------|
| **Cost per query** | 1× | 1.5–3× |
| **Wasted retrievals** | 30-50% | < 5% |
| **Hallucination rate** | High | Low |
| **Latency** | Fast | Slower |

The cost increase **only happens when retrieval is actually needed** — for greetings/math, Self-RAG is cheaper than naive.

---

## When to Use Self-RAG

Use Self-RAG when:
- ✅ Building a chatbot that handles mixed (chat + knowledge) queries
- ✅ Cost optimization matters (skip retrieval when not needed)
- ✅ Hallucination must be minimized
- ✅ User asks both questions and small talk

Skip it for:
- ❌ Pure search apps (every query is a knowledge query)
- ❌ Latency-sensitive apps

---

→ See `implementation/06_self_rag.py`.

→ Next: `07-corrective-rag.md` — what to do when retrieval fails entirely.
