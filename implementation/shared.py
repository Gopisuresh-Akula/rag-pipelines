"""
shared.py — Common utilities used by all RAG pipeline implementations.

Provides:
  - load_documents()   → load text files from sample_docs/
  - chunk_text()       → split into overlapping chunks
  - embed()            → OpenAI embeddings (single + batch)
  - cosine_similarity()
  - get_chroma()       → get or create a ChromaDB collection
  - get_llm()          → OpenAI client
  - llm_chat()         → simple chat helper
  - print_demo()       → consistent demo output formatting
"""

import os
import math
from pathlib import Path
import numpy as np
import chromadb
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Configuration ────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL      = "gpt-4o-mini"
SAMPLE_DOCS_DIR = Path(__file__).parent / "sample_docs"

# ── Singletons ───────────────────────────────────────────────────────────────

_client: OpenAI | None = None

def get_llm() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


# ── Document loading ─────────────────────────────────────────────────────────

def load_documents() -> list[dict]:
    """Load all .txt files from sample_docs/ as documents with metadata."""
    docs = []
    for path in sorted(SAMPLE_DOCS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs.append({"text": text, "source": path.name})
    return docs


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks, respecting natural boundaries."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [c.strip() for c in splitter.split_text(text) if len(c.strip()) >= 20]


def chunk_documents(docs: list[dict], **kwargs) -> list[dict]:
    """Chunk a list of documents while preserving source metadata."""
    chunks = []
    for doc in docs:
        for i, chunk in enumerate(chunk_text(doc["text"], **kwargs)):
            chunks.append({"text": chunk, "source": doc["source"], "chunk_index": i})
    return chunks


# ── Embeddings ───────────────────────────────────────────────────────────────

def embed(text: str) -> list[float]:
    """Embed a single string. Returns a list of floats."""
    response = get_llm().embeddings.create(model=EMBEDDING_MODEL, input=text)
    return response.data[0].embedding


def embed_batch(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    """Embed many strings, batched to respect API limits."""
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        response = get_llm().embeddings.create(model=EMBEDDING_MODEL, input=batch)
        out.extend([item.embedding for item in response.data])
    return out


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    av = np.array(a)
    bv = np.array(b)
    return float(np.dot(av, bv) / (np.linalg.norm(av) * np.linalg.norm(bv)))


# ── Vector DB (ChromaDB) ─────────────────────────────────────────────────────

def get_chroma(name: str = "rag_demo", reset: bool = False):
    """Get or create a Chroma collection. Set reset=True to clear it."""
    client = chromadb.Client()   # in-memory (per-script)
    if reset:
        try: client.delete_collection(name)
        except: pass
    return client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


def index_chunks(collection, chunks: list[dict]):
    """Index chunks into a Chroma collection (computes embeddings)."""
    if not chunks:
        return
    texts     = [c["text"] for c in chunks]
    ids       = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]
    embeddings = embed_batch(texts)
    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)


# ── LLM helpers ──────────────────────────────────────────────────────────────

def llm_chat(messages: list[dict], temperature: float = 0.1, model: str | None = None) -> str:
    """Simple chat completion. Returns the assistant's text reply."""
    response = get_llm().chat.completions.create(
        model=model or CHAT_MODEL,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def llm_simple(prompt: str, **kwargs) -> str:
    """Run a one-shot prompt — returns the LLM's response."""
    return llm_chat([{"role": "user", "content": prompt}], **kwargs)


# ── Output formatting ────────────────────────────────────────────────────────

def print_header(title: str):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


def print_qa(question: str, answer: str, chunks: list[str] = None):
    print(f"\n❓ Q: {question}")
    if chunks:
        print(f"\n📄 Retrieved {len(chunks)} chunks:")
        for i, c in enumerate(chunks, 1):
            preview = c.replace("\n", " ")[:80]
            print(f"   {i}. {preview}...")
    print(f"\n💬 A: {answer}\n")
    print("─" * 60)


# ── Sanity check ─────────────────────────────────────────────────────────────

def check_setup():
    if not os.environ.get("OPENAI_API_KEY"):
        print("✗ OPENAI_API_KEY environment variable not set")
        print("  Set it: export OPENAI_API_KEY='sk-...'")
        return False
    if not SAMPLE_DOCS_DIR.exists():
        print(f"✗ Sample docs missing: {SAMPLE_DOCS_DIR}")
        return False
    return True
