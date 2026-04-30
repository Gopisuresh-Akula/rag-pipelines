# 00 — Pipeline Overview

## The 10 RAG Pipelines (Visual Map)

```
                    ┌──────────────────────────┐
                    │     QUESTION ARRIVES      │
                    └────────────┬──────────────┘
                                 │
          ┌──────────────────────┴──────────────────────┐
          │                                              │
   Simple, factual                                Complex, vague
          │                                              │
          ▼                                              ▼
   ┌───────────┐                                  ┌────────────────┐
   │ NAIVE RAG │                                  │  MULTI-QUERY   │
   │ embed →   │                                  │  HyDE          │
   │ search    │                                  │  generate      │
   │           │                                  │  variations    │
   └───────────┘                                  └────────────────┘
          │                                              │
          ▼                                              ▼
   ┌───────────────┐  Need keyword match?         ┌────────────────┐
   │ ADVANCED RAG  │ ────► HYBRID RAG (BM25+vec)  │ better recall  │
   │ +rerank+filter│                              └────────────────┘
   └───────────────┘                                      │
          │                                              ▼
          │                                       ┌────────────────┐
          ├──── LLM should decide when? ──────►   │   SELF-RAG     │
          │                                       │   gates        │
          │                                       └────────────────┘
          │
          ├──── Need web fallback? ─────────────► ┌────────────────┐
          │                                       │ CORRECTIVE RAG │
          │                                       │ (CRAG)         │
          │                                       └────────────────┘
          │
          ├──── Mix tools + RAG? ───────────────► ┌────────────────┐
          │                                       │  AGENTIC RAG   │
          │                                       │ (RAG as tool)  │
          │                                       └────────────────┘
          │
          ├──── Long documents? ─────────────────► ┌────────────────┐
          │                                       │ CONTEXTUAL RAG │
          │                                       │ (add context)  │
          │                                       └────────────────┘
          │
          └──── Structured/relational? ──────────► ┌────────────────┐
                                                  │   GRAPH RAG    │
                                                  └────────────────┘
```

---

## Side-by-Side Comparison

| Pipeline | Key Idea | Best For | Complexity |
|----------|----------|----------|------------|
| **Naive** | Embed → search → answer | Prototyping | ⭐ |
| **Advanced** | + Rerank + filter | Most apps | ⭐⭐ |
| **Hybrid** | BM25 + Vector combined | Mixed queries | ⭐⭐ |
| **Multi-Query** | Generate query variations | Vague questions | ⭐⭐⭐ |
| **HyDE** | Embed hypothetical answer | Conversational | ⭐⭐⭐ |
| **Self-RAG** | LLM gates retrieval | Chat apps | ⭐⭐⭐ |
| **CRAG** | Grade + web fallback | High accuracy | ⭐⭐⭐⭐ |
| **Agentic** | RAG as a tool in agent | Mixed tasks | ⭐⭐⭐⭐ |
| **Contextual** | Context-prepended chunks | Long docs | ⭐⭐⭐ |
| **Graph** | Graph traversal | Relations | ⭐⭐⭐⭐⭐ |

---

## The Common Pipeline Stages

Every RAG pipeline has these stages — different pipelines just modify some of them:

```
INDEXING (offline, once):
  Documents → Load → Chunk → [optional: enrich/contextualize] → Embed → Store

QUERY (online, per request):
  Question → [optional: rewrite/expand] → Retrieve → [optional: rerank/grade]
           → Build prompt → [optional: validate output] → Answer
```

Each pipeline is just a different recipe — choosing what to add to which stage.

---

## What Improves What

| Problem | Pipeline that fixes it |
|---------|----------------------|
| Wrong chunks retrieved | **Advanced** (rerank), **Hybrid** (BM25) |
| Vague questions miss data | **Multi-Query**, **HyDE** |
| LLM hallucinates | **CRAG** (grade), **Self-RAG** |
| Searches even on "Hi!" | **Self-RAG**, **Agentic** |
| Long documents lose context | **Contextual RAG** |
| Need real-time data | **Agentic** + tools |
| Need relationships | **Graph RAG** |
| All of the above | **Production RAG** (combination) |

---

→ Read the individual pipeline files in order, or jump to `11-choosing-pipeline.md` for a decision guide.
