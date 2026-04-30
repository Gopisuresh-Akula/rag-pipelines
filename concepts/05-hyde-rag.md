# 05 — HyDE (Hypothetical Document Embeddings)

## The Insight

Search results are computed by comparing **vectors**. The user's **question vector** often doesn't match the **document vectors** very well — questions and answers are written in different styles.

**HyDE** fixes this:
1. Have the LLM **hallucinate a hypothetical answer** to the question (it might be wrong!)
2. **Embed that hypothetical answer**
3. Use it as the search vector instead of the question

The hypothetical answer is in the same "writing style" as real documents — it matches them much better in embedding space.

---

## Why It Works

```
Question: "How do I cancel my subscription?"
   ↑ written like a question

Real chunk: "To cancel your subscription, navigate to Settings > Billing..."
   ↑ written like an answer

These two vectors aren't very close.

HyDE generates a hypothetical answer:
"You can cancel your subscription by going to your account settings,
finding the billing section, and clicking the cancel button..."
   ↑ written like an answer ← matches the chunk style!
```

---

## Pipeline Diagram

```
User Question
   │
   ▼
[LLM generates hypothetical answer]
   │
   │  "You can return items by..."
   │  (might be inaccurate, that's OK!)
   │
   ▼
[Embed hypothetical answer]
   │
   ▼
[Vector search with this embedding]
   │
   ▼
Chunks (much better matches!)
   │
   ▼
[LLM generates REAL answer using retrieved chunks]
```

The trick: we use the **fake answer for search**, but the **real chunks for the final answer**.

---

## Code Skeleton

```python
HYDE_PROMPT = """Write a passage that answers this question. 
The passage should be detailed and written in the style of a 
documentation page. Don't worry about accuracy — focus on style.

Question: {question}

Passage:"""


def hyde_rag(question: str) -> str:
    # 1. Generate hypothetical answer
    hypothetical = llm.complete(HYDE_PROMPT.format(question=question))

    # 2. Embed the hypothetical (NOT the question)
    search_vector = embed(hypothetical)

    # 3. Retrieve using the hypothetical
    chunks = vector_db.query(search_vector, top_k=5)

    # 4. Use REAL chunks to answer the REAL question
    context = "\n\n".join(chunks)
    return llm.complete(f"Context:\n{context}\n\nQuestion: {question}")
```

---

## Worked Example

**Question:** "How do I reset my password?"

**Hypothetical answer (LLM-generated):**
> "To reset your password, click on the 'Forgot Password' link on the login page. Enter your registered email address, and you will receive a password reset link via email. Click the link, enter a new password, and confirm it. Your password will be updated immediately, and you can use the new credentials to log in."

**Real top chunk retrieved:** (from your docs)
> "Password reset: Click 'Forgot Password' on the login page. Enter your email. You'll receive a reset link valid for 24 hours..."

The hypothetical answer style perfectly matches the documentation — vector search excels.

---

## HyDE vs Multi-Query

| | HyDE | Multi-Query |
|--|------|------------|
| **Strategy** | One hypothetical answer | Multiple question variants |
| **LLM calls (gen)** | 1 | 1 |
| **Embeddings** | 1 | N variants |
| **Best for** | Style mismatch | Coverage |
| **Speed** | Fast | Slower |

You can also **combine** them: generate variants AND HyDE for each.

---

## Variations of HyDE

### Multi-HyDE: generate multiple hypothetical answers

```python
hypotheticals = [llm.complete(HYDE_PROMPT.format(question=question)) 
                  for _ in range(3)]
chunks = []
for hyp in hypotheticals:
    chunks.extend(vector_db.query(embed(hyp), top_k=5))
chunks = deduplicate(chunks)
```

### Conditioned HyDE: include context in the prompt

```python
HYDE_PROMPT = """Given this domain ({domain}), 
write a passage that would answer: {question}"""
```

---

## When to Use HyDE

Use HyDE when:
- ✅ Users ask short, conversational questions
- ✅ Documents are written in formal/technical style
- ✅ Initial recall is poor with naive retrieval
- ✅ Latency budget allows one extra LLM call

Don't use HyDE when:
- ❌ Questions are already long and detailed
- ❌ Documents are also conversational
- ❌ Latency is critical

---

→ See `implementation/05_hyde_rag.py`.

→ Next: `06-self-rag.md` — let the LLM decide WHEN to retrieve.
