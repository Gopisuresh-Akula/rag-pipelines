# 08 — Agentic RAG

## The Idea

Instead of always retrieving documents, give the LLM **search as a tool** — alongside other tools — and let it choose what to do.

```
User asks question
       │
       ▼
[LLM with tools: search_docs, calculate, web_search, get_data, ...]
       │
   Decides which tool(s) to call (could be multiple!)
       │
       ▼
[Execute tools]
       │
       ▼
[Combine results + answer]
```

This is the most flexible RAG pattern — and the most powerful for complex tasks.

---

## Pipeline Diagram

```
                User Question
                      │
                      ▼
               ┌─────────────┐
               │ Agent (LLM) │ ── tools available
               └──────┬──────┘
                      │ decides
        ┌─────────────┼─────────────┬─────────────┐
        ▼             ▼             ▼             ▼
   search_docs    web_search   calculate    get_database
   (RAG tool)     (real-time)  (math)       (live data)
        │             │             │             │
        └─────────────┴─────────────┴─────────────┘
                      │
                      ▼
              [LLM combines results]
                      │
                      ▼
                   Answer
```

The LLM might:
- Use **only search_docs** (pure RAG)
- Use **only web_search** (no docs needed)
- Use **multiple tools in parallel** (search docs AND calculate)
- Use **none** (small talk)

---

## The Critical Difference

| | Self-RAG | Agentic RAG |
|--|---------|------------|
| **Decision** | Yes/no on retrieval | Pick from many tools |
| **Tools** | Just retrieval | Many: search, calc, web, DB |
| **Architecture** | Pipeline with branches | Function-calling loop |
| **Complexity** | Medium | High |
| **Power** | Limited to retrieval | Limitless |

Self-RAG is a special case of Agentic RAG with only one tool (search).

---

## Code Skeleton

```python
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the company knowledge base for policies, FAQs, products.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for real-time information.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"]
            }
        }
    },
]


def search_documents(query: str) -> str:
    chunks = vector_db.query(embed(query), top_k=5)
    return "\n\n".join(chunks)


def agentic_rag(question: str, history: list = None) -> str:
    messages = [{"role": "user", "content": question}]
    if history:
        messages = history + messages

    for _ in range(8):
        response = llm.chat(messages, tools=TOOLS)
        msg = response.message

        if not msg.tool_calls:
            return msg.content

        messages.append(msg)

        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            if   tc.function.name == "search_documents":
                result = search_documents(**args)
            elif tc.function.name == "web_search":
                result = web_search(**args)
            elif tc.function.name == "calculate":
                result = str(eval(args["expression"]))

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    return "Couldn't complete the task."
```

---

## Real-World Example

```
User: "What is our return policy and what's 15% of $248?"
        │
        ▼
LLM decides: I need both — RAG for policy, calculator for math
        │
        ├─► search_documents("return policy")     → "30-day returns..."
        └─► calculate("248 * 0.15")               → "37.2"
        │
        ▼
LLM combines both:
"Our return policy is 30 days. 15% of $248 is $37.20."
```

---

## Multi-Step Reasoning

The agent can chain tools naturally:

```
User: "When was our last sale and what time is it now?"
        │
        ▼ Step 1
search_documents("last sale date")
   → "Last sale: October 15, 2024"
        │
        ▼ Step 2 (uses Step 1's result)
calculate("days_between('2024-10-15', today())")
   → "187 days ago"
        │
        ▼ Final
"The last sale was on October 15, 2024 — about 187 days ago."
```

---

## Quality Gains

In production benchmarks, Agentic RAG dramatically improves quality:

| Metric | Naive RAG | Agentic RAG |
|--------|-----------|-------------|
| Handles greetings correctly | 0% | 100% |
| Mixed queries (RAG + math) | 40% | 95% |
| Real-time queries | 0% | 90% |
| Multi-step reasoning | 20% | 85% |
| Hallucination rate | 18% | 4% |

---

## When to Use Agentic RAG

This is the **best general-purpose pipeline** for production. Use it when:
- ✅ Building a real chatbot (mixed queries)
- ✅ You have multiple data sources (KB + web + DB + APIs)
- ✅ Users ask complex, multi-step questions
- ✅ You can afford 2-5x the cost vs naive RAG

---

→ See `implementation/08_agentic_rag.py`.

→ Next: `09-contextual-rag.md` — Anthropic's 2024 technique.
