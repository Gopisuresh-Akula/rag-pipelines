# 10 — Graph RAG

## The Idea

Vector search finds **similar** chunks, but it can't follow **relationships**.

Some questions need **structure**:
- "Who founded the company that owns Amazon Music?"
- "What products use the same payment gateway as Stripe?"
- "Show me the dependency chain from package A to package Z"

**Graph RAG** stores knowledge as a **graph** (entities + relationships) and traverses it instead of (or alongside) vector search.

---

## Vector vs Graph Retrieval

```
Vector RAG:
   Question → similar chunks → answer
   Good for: factual lookup

Graph RAG:
   Question → start nodes → traverse edges → connected nodes → answer
   Good for: relationships, multi-hop reasoning
```

---

## Knowledge Graph Structure

```
            ┌─────────────┐
            │  Apple Inc  │
            └──────┬──────┘
                   │ founded_by
                   ▼
            ┌─────────────┐
            │ Steve Jobs  │
            └──────┬──────┘
                   │ co_founded
                   ▼
            ┌─────────────┐
            │   Pixar     │
            └──────┬──────┘
                   │ acquired_by
                   ▼
            ┌─────────────┐
            │   Disney    │
            └─────────────┘
```

Question: "Who founded the company that was later acquired by Disney?"
1. Find node: "Disney"
2. Traverse edge: `acquired_by` (reverse) → Pixar
3. Traverse edge: `co_founded` (reverse) → Steve Jobs

A vector search would never find this answer.

---

## Pipeline Diagram

```
INDEXING
─────────
Documents → [LLM extracts entities + relationships] → Knowledge Graph
                                                          (Neo4j, NetworkX,
                                                           Memgraph, etc.)


QUERY
─────
Question
   │
   ▼
[Identify start entities]
   │
   ▼
[Graph traversal] ── follow relationships, depth N
   │
   ▼
[Subgraph of relevant nodes/edges]
   │
   ▼
[Format as text + LLM] → Answer
```

---

## Two Variants

### Variant 1: Microsoft GraphRAG (Community-based)

Microsoft's open-source approach:
1. Extract entities + relationships using an LLM
2. Build a graph
3. Detect **communities** (clusters of related entities)
4. Generate **summaries** for each community
5. At query time, search summaries first, then drill into details

Best for: "What are the main themes in this corpus?"

### Variant 2: Cypher / Query-based

For specific entity questions:
1. LLM generates a Cypher query (Neo4j) or graph query
2. Execute the query
3. Format results for the LLM

Best for: "What's the relationship between X and Y?"

---

## Code Skeleton (NetworkX, simple version)

```python
import networkx as nx

# ─── INDEXING ──────────────────────────────────────────

EXTRACT_PROMPT = """Extract entities and relationships from the text below.
Return JSON: {"entities": ["..."], "relationships": [{"from":"X","to":"Y","type":"..."}]}

Text: {text}"""

def build_graph(documents):
    g = nx.DiGraph()
    for doc in documents:
        result = json.loads(llm.complete(EXTRACT_PROMPT.format(text=doc)))
        # Add entities as nodes
        for ent in result["entities"]:
            g.add_node(ent)
        # Add relationships as edges
        for rel in result["relationships"]:
            g.add_edge(rel["from"], rel["to"], type=rel["type"])
    return g


# ─── QUERY ──────────────────────────────────────────────

def graph_rag(g, question):
    # 1. Identify start entities mentioned in question
    entities = list(g.nodes())
    found = [e for e in entities if e.lower() in question.lower()]

    if not found:
        return "No relevant entities found in graph."

    # 2. Get neighbors (1-2 hops)
    subgraph = set()
    for entity in found:
        subgraph.add(entity)
        # 1-hop
        subgraph.update(g.successors(entity))
        subgraph.update(g.predecessors(entity))

    # 3. Format edges as text
    edges_text = []
    for u, v, data in g.subgraph(subgraph).edges(data=True):
        edges_text.append(f"{u} --{data['type']}--> {v}")

    # 4. LLM answers using the subgraph
    context = "\n".join(edges_text)
    return llm.complete(f"Knowledge graph:\n{context}\n\nQuestion: {question}")
```

---

## Hybrid: Graph + Vector RAG

Combine both for the best of both worlds:

```
Question
   │
   ├─► Vector search → text chunks
   │
   └─► Graph search → relationship triples
   │
   ▼ (combined into prompt)
   LLM → Answer
```

```python
def hybrid_graph_vector_rag(question):
    chunks = vector_db.query(embed(question), top_k=3)
    triples = graph_search(question)

    context = f"""Documents:
{chr(10).join(chunks)}

Relationships:
{chr(10).join(triples)}"""

    return llm.complete(f"{context}\n\nQuestion: {question}")
```

---

## Tools for Graph RAG

| Tool | Type | Best for |
|------|------|---------|
| **Neo4j** | Graph DB | Production scale, Cypher |
| **NetworkX** | Python lib | Prototyping |
| **Memgraph** | Graph DB | Real-time |
| **TigerGraph** | Graph DB | Massive graphs |
| **LangChain GraphCypherQAChain** | Wrapper | LangChain users |
| **Microsoft GraphRAG** | Open source | Community-based |

---

## When to Use Graph RAG

Use Graph RAG when:
- ✅ Your data has rich relationships (org charts, supply chains, social networks)
- ✅ Questions involve multi-hop reasoning
- ✅ You need to follow chains: "X causes Y which leads to Z"
- ✅ Domain has clear entities (people, companies, products)

Skip Graph RAG when:
- ❌ Data is mostly unstructured text
- ❌ Questions are factual lookups (vector RAG is enough)
- ❌ You don't have time/expertise to build the graph

---

## When You DON'T Need Graph RAG

Most apps **do not need it**. Vector + reranking + agentic RAG handles 90% of use cases.

Graph RAG shines for:
- Legal entity research
- Drug discovery (compounds → effects → diseases)
- Fraud detection (account → transaction → account)
- Software dependency analysis
- Academic citation networks

---

→ See implementation in `mcp-app/` patterns; full Graph RAG is too complex for a single demo file. Refer to `microsoft/graphrag` on GitHub for production setup.

→ Next: `11-choosing-pipeline.md` — decision guide.
