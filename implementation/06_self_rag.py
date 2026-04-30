"""
06_self_rag.py — Self-RAG: LLM gates retrieval and grades results.

Three decisions made by the LLM:
  1. SHOULD I RETRIEVE?   → skip retrieval for greetings, math, etc.
  2. ARE THESE RELEVANT?  → filter out bad chunks even if vector matched
  3. IS MY ANSWER GROUNDED? → verify the answer is supported by chunks

See concepts/06-self-rag.md.

Run:
  python 06_self_rag.py
"""

from shared import (
    load_documents, chunk_documents, get_chroma, index_chunks,
    embed, llm_simple, print_header, check_setup
)

# ── Decision Prompts ─────────────────────────────────────────────────────────

GATE_PROMPT = """Decide whether the user's message requires looking up information from documents.

Reply with EXACTLY one word: YES or NO.

YES means: factual question, asking for information, "what/how/when/where/why" about specific topics
NO means: greetings, thanks, simple math, casual chit-chat, opinions

User message: {message}

Decision:"""


GRADE_PROMPT = """Is this document relevant to answering the question?

Question: {question}
Document: {chunk}

Reply with EXACTLY one word: YES or NO."""


VERIFY_PROMPT = """Is the answer fully supported by the context?
The answer should not include facts that aren't in the context.

Context:
{context}

Answer: {answer}

Reply with EXACTLY one word: YES or NO."""


# ── Decisions ────────────────────────────────────────────────────────────────

def should_retrieve(message: str) -> bool:
    response = llm_simple(GATE_PROMPT.format(message=message))
    return "YES" in response.upper()


def is_relevant(question: str, chunk: str) -> bool:
    response = llm_simple(GRADE_PROMPT.format(question=question, chunk=chunk))
    return "YES" in response.upper()


def is_grounded(answer: str, chunks: list[str]) -> bool:
    response = llm_simple(VERIFY_PROMPT.format(
        context="\n".join(chunks), answer=answer))
    return "YES" in response.upper()


# ── Pipeline ─────────────────────────────────────────────────────────────────

def self_rag(message: str, collection, top_k: int = 8, verbose: bool = True) -> dict:
    log = {"steps": [], "retrieved": False}

    # ── Decision 1: Should we retrieve? ──────────────────────────
    needs_retrieval = should_retrieve(message)
    log["needs_retrieval"] = needs_retrieval

    if not needs_retrieval:
        log["steps"].append("Gate: SKIP retrieval — answer directly")
        log["answer"] = llm_simple(message)
        return log

    log["steps"].append("Gate: RETRIEVE")
    log["retrieved"] = True

    # ── Retrieve candidates ──────────────────────────────────────
    results = collection.query(
        query_embeddings=[embed(message)],
        n_results=top_k,
        include=["documents"]
    )
    candidates = results["documents"][0]

    # ── Decision 2: Grade each chunk ─────────────────────────────
    relevant = [c for c in candidates if is_relevant(message, c)]
    log["candidates_count"] = len(candidates)
    log["relevant_count"]   = len(relevant)
    log["steps"].append(f"Grade: {len(relevant)}/{len(candidates)} chunks relevant")

    if not relevant:
        log["answer"] = "I don't have relevant information about that in my knowledge base."
        return log

    # ── Generate answer ──────────────────────────────────────────
    context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(relevant[:5]))
    answer  = llm_simple(f"""Answer the question using ONLY the context below.

Context:
{context}

Question: {message}

Answer:""")

    # ── Decision 3: Verify grounding ─────────────────────────────
    grounded = is_grounded(answer, relevant[:5])
    log["grounded"] = grounded
    log["steps"].append(f"Verify: answer is {'GROUNDED' if grounded else 'NOT GROUNDED'}")

    if not grounded:
        # Regenerate with stricter instruction
        answer = llm_simple(f"""Answer the question using ONLY explicit facts from the context.
Do NOT add any information not present in the context.
If the context doesn't have the answer, say "I don't know."

Context:
{context}

Question: {message}

Answer:""")
        log["steps"].append("Regenerated with stricter grounding")

    log["answer"] = answer
    log["used_chunks"] = relevant[:5]
    return log


# ── Demo ─────────────────────────────────────────────────────────────────────

def main():
    if not check_setup(): return

    print_header("PIPELINE 06: SELF-RAG (gating + grading + verification)")

    print("\nIndexing documents...")
    docs   = load_documents()
    chunks = chunk_documents(docs)
    collection = get_chroma("selfrag", reset=True)
    index_chunks(collection, chunks)
    print(f"  ✓ {len(chunks)} chunks indexed")

    # Test mix of queries — some need retrieval, some don't
    queries = [
        "Hi there!",                              # gate: NO
        "What's 2 + 2?",                          # gate: NO
        "What is the return policy?",             # gate: YES
        "Thanks!",                                # gate: NO
        "Tell me about the rewards program",      # gate: YES
        "What is the population of Mars?",        # gate: YES, but no relevant docs
    ]

    for q in queries:
        log = self_rag(q, collection)

        print(f"\n❓ Q: {q}")
        for step in log["steps"]:
            print(f"   → {step}")
        print(f"\n💬 A: {log['answer']}\n")
        print("─" * 60)


if __name__ == "__main__":
    main()
