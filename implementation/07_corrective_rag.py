"""
07_corrective_rag.py — CRAG (Corrective RAG).

Pipeline:
  1. Retrieve from local KB
  2. Grade each chunk: CORRECT / AMBIGUOUS / INCORRECT
  3. If most chunks are bad → fall back to web search
  4. Refine: keep only relevant parts of chunks
  5. Generate answer

The agent never gives up — uses local docs OR web OR both.
See concepts/07-corrective-rag.md.

Web search is simulated here (no API key required for the demo).
For production: use Tavily, Brave Search, or DuckDuckGo.

Run:
  python 07_corrective_rag.py
"""

from shared import (
    load_documents, chunk_documents, get_chroma, index_chunks,
    embed, llm_simple, print_header, check_setup
)

# ── Grading Prompt ───────────────────────────────────────────────────────────

GRADE_PROMPT = """Grade the relevance of this document to the question.

Question: {question}
Document: {chunk}

Reply with EXACTLY one word:
- CORRECT     (directly answers the question)
- AMBIGUOUS   (related but doesn't fully answer)
- INCORRECT   (irrelevant)"""


REFINE_PROMPT = """Extract ONLY the parts of this text that are relevant to answering the question.
Discard everything else. If nothing is relevant, reply with NONE.

Question: {question}
Text: {chunk}

Relevant extracts:"""


def grade(question: str, chunk: str) -> str:
    response = llm_simple(GRADE_PROMPT.format(question=question, chunk=chunk))
    upper = response.upper()
    if "CORRECT" in upper and "INCORRECT" not in upper.split()[0]:
        return "CORRECT"
    elif "AMBIGUOUS" in upper:
        return "AMBIGUOUS"
    else:
        return "INCORRECT"


def refine(question: str, chunk: str) -> str:
    response = llm_simple(REFINE_PROMPT.format(question=question, chunk=chunk))
    return "" if "NONE" in response.upper() else response.strip()


# ── Web Search (simulated) ───────────────────────────────────────────────────
# In production, replace with real web search.

def web_search(query: str, top_k: int = 3) -> list[str]:
    """
    Production: replace with a real API.

    Example with Tavily:
        from tavily import TavilyClient
        tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        results = tavily.search(query, max_results=top_k)
        return [r["content"] for r in results["results"]]
    """
    # SIMULATED web results for the demo
    fake_web = {
        "weather":    "Current weather data: Tokyo is 22°C and sunny today.",
        "population": "Population of Mars: 0 (Mars has no human population, robot missions only).",
        "stocks":     "S&P 500 today: 5,234.18 (+0.32%) as of market close.",
        "news":       "Latest news: AI advances continue to dominate tech headlines this week.",
    }
    q = query.lower()
    matches = [v for k, v in fake_web.items() if k in q]
    return matches if matches else [f"[Simulated web result for '{query[:50]}']"]


# ── Pipeline ─────────────────────────────────────────────────────────────────

def corrective_rag(question: str, collection, top_k: int = 5) -> dict:
    log = {"steps": [], "kb_grades": [], "web_used": False}

    # 1. Retrieve from local KB
    results = collection.query(
        query_embeddings=[embed(question)],
        n_results=top_k,
        include=["documents"]
    )
    kb_chunks = results["documents"][0]
    log["steps"].append(f"Retrieved {len(kb_chunks)} chunks from KB")

    # 2. Grade each chunk
    grades = [grade(question, c) for c in kb_chunks]
    log["kb_grades"] = grades
    correct   = [c for c, g in zip(kb_chunks, grades) if g == "CORRECT"]
    ambiguous = [c for c, g in zip(kb_chunks, grades) if g == "AMBIGUOUS"]
    incorrect_count = grades.count("INCORRECT")

    log["steps"].append(
        f"Grades: {len(correct)} correct, {len(ambiguous)} ambiguous, {incorrect_count} incorrect"
    )

    # 3. Decide on source mix
    quality = (len(correct) * 1.0 + len(ambiguous) * 0.5) / max(len(kb_chunks), 1)

    if quality >= 0.6:
        log["steps"].append("KB quality good — using KB only")
        sources = correct + ambiguous
    elif quality >= 0.2:
        log["steps"].append("KB quality mixed — using KB + web search")
        web_results = web_search(question, top_k=3)
        log["web_used"] = True
        sources = correct + ambiguous + web_results
    else:
        log["steps"].append("KB quality poor — using web only")
        web_results = web_search(question, top_k=5)
        log["web_used"] = True
        sources = web_results

    if not sources:
        log["answer"] = "I couldn't find relevant information for your question."
        return log

    # 4. Refine: extract only relevant parts (saves tokens, improves focus)
    refined = []
    for src in sources[:6]:
        ref = refine(question, src)
        if ref:
            refined.append(ref)

    if not refined:
        refined = sources[:6]
    log["steps"].append(f"Refined into {len(refined)} relevant extracts")

    # 5. Generate answer
    context = "\n\n".join(f"[{i+1}] {r}" for i, r in enumerate(refined))
    log["answer"] = llm_simple(f"""Answer the question using the refined context.
If web sources are used, mention that.

Context:
{context}

Question: {question}

Answer:""")
    log["used_sources"] = refined
    return log


# ── Demo ─────────────────────────────────────────────────────────────────────

def main():
    if not check_setup(): return

    print_header("PIPELINE 07: CORRECTIVE RAG (CRAG)")

    print("\nIndexing documents...")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    collection = get_chroma("crag", reset=True)
    index_chunks(collection, chunks)
    print(f"  ✓ {len(chunks)} chunks indexed")

    questions = [
        "What is the return policy?",                 # KB has the answer
        "What is the current weather in Tokyo?",      # KB doesn't — fall back to web
        "What is the population of Mars?",            # KB has nothing — web only
    ]

    for q in questions:
        log = corrective_rag(q, collection)
        print(f"\n❓ Q: {q}")
        for s in log["steps"]:
            print(f"   → {s}")
        if log["web_used"]:
            print(f"   🌐 Web search was used")
        print(f"\n💬 A: {log['answer']}\n")
        print("─" * 60)


if __name__ == "__main__":
    main()
