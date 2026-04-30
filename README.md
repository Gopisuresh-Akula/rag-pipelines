# RAG Pipelines — All Production Patterns

A comprehensive, easy-to-understand guide to **every major RAG pipeline pattern** used in production — with theory **and** working code for each.

---

## Why So Many Pipelines?

Naive RAG (embed → search → answer) works for simple cases, but **real production systems** have problems:

| Problem | Solution |
|---------|----------|
| Wrong chunks retrieved | **Hybrid RAG** (BM25 + vector) |
| Single query misses context | **Multi-Query RAG** |
| Embeddings don't match casual queries | **HyDE** |
| LLM searches when it shouldn't | **Self-RAG** |
| Retrieved chunks are irrelevant | **Corrective RAG (CRAG)** |
| Need both knowledge AND actions | **Agentic RAG** |
| Chunks lose document context | **Contextual RAG** |
| Need relationships between data | **Graph RAG** |

This folder explains and implements all of them.

---

## Folder Structure

```
rag-pipelines/
├── README.md
├── concepts/
│   ├── 00-pipeline-overview.md      ← Compare all 10 pipelines
│   ├── 01-naive-rag.md              ← The baseline
│   ├── 02-advanced-rag.md           ← Reranking + filtering
│   ├── 03-hybrid-rag.md             ← BM25 + vector search
│   ├── 04-multi-query-rag.md        ← Multiple query variants
│   ├── 05-hyde-rag.md               ← Hypothetical Doc Embeddings
│   ├── 06-self-rag.md               ← LLM grades its own retrievals
│   ├── 07-corrective-rag.md         ← CRAG with web fallback
│   ├── 08-agentic-rag.md            ← RAG as a tool
│   ├── 09-contextual-rag.md         ← Anthropic's 2024 technique
│   ├── 10-graph-rag.md              ← Knowledge graph traversal
│   └── 11-choosing-pipeline.md      ← Decision guide
│
└── implementation/
    ├── requirements.txt
    ├── shared.py                    ← Common utilities (load, embed, store)
    ├── 01_naive_rag.py
    ├── 02_advanced_rag.py
    ├── 03_hybrid_rag.py
    ├── 04_multi_query_rag.py
    ├── 05_hyde_rag.py
    ├── 06_self_rag.py
    ├── 07_corrective_rag.py
    ├── 08_agentic_rag.py
    ├── 09_contextual_rag.py
    └── 10_production_rag.py         ← Best-of-all (production-ready)
```

---

## Quick Comparison

| Pipeline | When to use | Speed | Cost | Quality |
|----------|------------|-------|------|---------|
| **Naive** | Prototyping | ⚡⚡⚡ | $ | ★★ |
| **Advanced** | General production | ⚡⚡ | $$ | ★★★ |
| **Hybrid** | Mix of factual + conceptual queries | ⚡⚡ | $$ | ★★★★ |
| **Multi-Query** | Complex, vague questions | ⚡ | $$$ | ★★★★ |
| **HyDE** | Conversational queries | ⚡⚡ | $$$ | ★★★★ |
| **Self-RAG** | Chat — RAG only when needed | ⚡⚡ | $$ | ★★★★ |
| **Corrective (CRAG)** | High-accuracy systems | ⚡ | $$$ | ★★★★★ |
| **Agentic** | Tools + knowledge needed | ⚡ | $$$$ | ★★★★★ |
| **Contextual** | Long documents | ⚡⚡ | $$$ | ★★★★★ |
| **Graph** | Structured/relational data | ⚡ | $$$$ | ★★★★★ |

---

## Quick Start

```bash
cd implementation
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."

# Run any pipeline
python 01_naive_rag.py
python 03_hybrid_rag.py
python 10_production_rag.py    # the recommended one for production
```

---

## Read in Order

For a complete understanding, read concepts in this order:
1. `00-pipeline-overview.md` (the map)
2. `01-naive-rag.md` (the baseline)
3. Then each advanced pipeline in numerical order
4. Finally `11-choosing-pipeline.md` (decision guide)
