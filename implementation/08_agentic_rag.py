"""
08_agentic_rag.py — Agentic RAG using Function Calling.

The LLM has multiple tools and decides which to use:
  - search_kb       → RAG (search local knowledge base)
  - calculate       → math
  - web_search      → real-time data (simulated)
  - get_time        → current date/time

This is the most flexible RAG pattern. The LLM:
  - Skips retrieval for greetings/math
  - Calls multiple tools in parallel for complex queries
  - Chains tools (uses one result to call the next)

See concepts/08-agentic-rag.md.

Run:
  python 08_agentic_rag.py
"""

import json
import math
from datetime import datetime
from shared import (
    load_documents, chunk_documents, get_chroma, index_chunks,
    embed, get_llm, print_header, check_setup
)

# ── Tool implementations ──────────────────────────────────────────────────────

def search_kb(query: str, collection) -> str:
    results = collection.query(
        query_embeddings=[embed(query)], n_results=5,
        include=["documents", "metadatas"]
    )
    chunks = results["documents"][0]
    metas  = results["metadatas"][0]
    if not chunks:
        return "No matching documents found."
    parts = [f"[{m.get('source','?')}] {c}" for c, m in zip(chunks, metas)]
    return "\n\n".join(parts)


def calculate(expression: str) -> str:
    try:
        env = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
        return str(round(float(eval(expression, {"__builtins__": {}}, env)), 6))
    except Exception as e:
        return f"Error: {e}"


def web_search(query: str) -> str:
    """Simulated. In production, call Tavily/Brave/SerpAPI."""
    fake = {
        "weather": "Tokyo: 22°C clear; London: 15°C cloudy; Paris: 18°C sunny.",
        "stock":   "S&P 500: 5234 (+0.3%); NASDAQ: 16780 (-0.1%).",
        "news":    "Tech: AI continues rapid development; new model released today.",
    }
    q = query.lower()
    for k, v in fake.items():
        if k in q:
            return v
    return f"[Simulated web result for: {query}]"


def get_time() -> str:
    return datetime.now().strftime("%A, %B %d %Y %I:%M %p")


# ── Tool definitions for OpenAI ──────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": (
                "Search the company knowledge base for policies, products, FAQs, "
                "shipping, returns, payments, rewards. Use for any company-specific question."
            ),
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
            "description": "Evaluate any math expression. Use for arithmetic, percentages, etc.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for real-time info: weather, stocks, news, current events.",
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
            "name": "get_time",
            "description": "Get the current date and time.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    }
]


# ── Pipeline (function-calling agent loop) ────────────────────────────────────

SYSTEM = """You are a helpful assistant.
- Use search_kb for questions about company policies, products, returns, shipping, etc.
- Use calculate for math.
- Use web_search for real-time info (weather, stocks, news).
- Use get_time when asked about date/time.
- For greetings, thanks, or simple math: don't call any tool, just respond directly.
- You can call multiple tools in parallel when independent."""


def agentic_rag(question: str, collection, verbose: bool = True) -> dict:
    log = {"steps": [], "tool_calls": []}
    client = get_llm()

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": question},
    ]

    for step in range(8):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.1,
        )
        msg    = response.choices[0].message
        reason = response.choices[0].finish_reason

        if reason == "stop" or not msg.tool_calls:
            log["answer"] = msg.content
            return log

        messages.append(msg)

        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            log["tool_calls"].append({"name": name, "args": args})

            if   name == "search_kb":   result = search_kb(**args, collection=collection)
            elif name == "calculate":   result = calculate(**args)
            elif name == "web_search":  result = web_search(**args)
            elif name == "get_time":    result = get_time()
            else:                       result = f"Unknown tool: {name}"

            log["steps"].append(f"{name}({args}) → {result[:60]}...")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    log["answer"] = "Couldn't complete the task."
    return log


# ── Demo ─────────────────────────────────────────────────────────────────────

def main():
    if not check_setup(): return

    print_header("PIPELINE 08: AGENTIC RAG (RAG + Function Calling)")

    print("\nIndexing documents...")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    collection = get_chroma("agentic", reset=True)
    index_chunks(collection, chunks)
    print(f"  ✓ {len(chunks)} chunks indexed")

    queries = [
        "Hi! How are you?",                                    # no tool needed
        "What is the return policy?",                          # search_kb only
        "What is 15% of $248.50?",                            # calculate only
        "What's the weather in Tokyo?",                        # web_search only
        "What is the return policy AND what's 15% of $248?",   # search_kb + calculate (parallel)
        "What time is it now?",                               # get_time
    ]

    for q in queries:
        log = agentic_rag(q, collection)
        print(f"\n❓ Q: {q}")
        if log["tool_calls"]:
            print(f"\n🔧 Tools called ({len(log['tool_calls'])}):")
            for tc in log["tool_calls"]:
                print(f"   • {tc['name']}({tc['args']})")
        else:
            print("\n🔧 No tools called — answered directly")
        print(f"\n💬 A: {log['answer']}\n")
        print("─" * 60)


if __name__ == "__main__":
    main()
