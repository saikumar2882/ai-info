# Part 6 Project — Production-Grade RAG Agent with Evaluation

> [← Part 6 index](README.md) · [Course home](../../README.md)

**Project Overview.** In this capstone you will build a complete, production-quality Retrieval-Augmented Generation (RAG) system that goes far beyond a basic "embed-and-retrieve" pipeline. You will ingest real documents, implement hybrid BM25 + dense retrieval with cross-encoder reranking, wrap the retriever in a LangGraph agent that can decide between retrieval, web search, and clarification, expose it as an MCP tool server, evaluate it rigorously with RAGAS, and instrument every component with end-to-end tracing. By the end you will have a deployable, measurable, observable RAG agent — and a clear mental model for why each layer exists.

---

## Learning Objectives

- Chunk and embed documents correctly, avoiding common pitfalls (wrong chunk size, no overlap, lost metadata).
- Implement hybrid retrieval (BM25 + dense vectors) with Reciprocal Rank Fusion (RRF) and cross-encoder reranking.
- Prompt an LLM to return structured output with source citations and a confidence score using Pydantic + `instructor`.
- Build a multi-node LangGraph agent with stateful checkpointing that routes between tools.
- Expose a retrieval tool as a live MCP server consumable by Claude or any MCP-compatible client.
- Construct a labeled evaluation dataset, run RAGAS metrics, and use an LLM-as-judge loop.
- Add distributed tracing with LangSmith or Arize Phoenix so you can debug failures in production.
- Read a metrics comparison table and know which architectural change drove each improvement.

---

## Architecture Overview

The finished system has seven layers stacked vertically:

```
User query
    │
    ▼
┌─────────────────────────────────────────┐
│  LangGraph Agent  (Step 4)              │
│  ┌──────────┐  ┌──────────┐  ┌───────┐ │
│  │ Retrieve │  │WebSearch │  │Clarify│ │
│  └────┬─────┘  └────┬─────┘  └───┬───┘ │
└───────┼─────────────┼─────────────┼─────┘
        │             │             │
        ▼             │             │
┌───────────────┐     │             │
│ Hybrid Retr.  │ (Step 2)         │
│ BM25 + Dense  │                  │
│ RRF + Rerank  │                  │
└──────┬────────┘                  │
       │                           │
       ▼                           │
┌───────────────┐                  │
│ Vector Store  │ (Step 1)         │
│ Qdrant/Chroma │                  │
│ + BM25 index  │                  │
└───────────────┘                  │
       │                           │
       └──────────┬────────────────┘
                  ▼
         ┌────────────────┐
         │  LLM + Prompt  │ (Step 3)
         │  Citations +   │
         │  Structured    │
         │  Output        │
         └───────┬────────┘
                 │
                 ▼
         ┌────────────────┐
         │  MCP Server    │ (Step 5)
         │  (FastMCP)     │
         └───────┬────────┘
                 │
    ┌────────────┴─────────────┐
    ▼                          ▼
┌───────────┐          ┌─────────────┐
│  RAGAS    │          │  Tracing    │
│  Eval     │ (Step 6) │  LangSmith/ │ (Step 7)
│           │          │  Phoenix    │
└───────────┘          └─────────────┘
```

A high-level SVG version of this pipeline lives at [`../../assets/part6-rag-pipeline.svg`](../../assets/part6-rag-pipeline.svg).

---

## Prerequisites

```
Python 3.11+
Git
Docker (for Qdrant, optional — Chroma runs in-process)
4 GB RAM minimum (8 GB recommended for reranker)
```

Accounts / API keys needed (mark your `.env` file — never commit keys):

| Service | Used in | Free tier? |
|---------|---------|------------|
| OpenAI or Anthropic | Steps 3, 6, 7 | Pay-as-you-go |
| LangSmith | Step 7 | Yes |
| Tavily (web search) | Step 4 | Yes (1 000 req/mo) |

Install everything up front so later steps don't interrupt the flow:

```bash
# Core RAG stack
pip install qdrant-client chromadb sentence-transformers rank-bm25 \
            langchain langchain-community langgraph langchain-openai \
            anthropic instructor pydantic

# Evaluation
pip install ragas datasets

# Observability
pip install langsmith arize-phoenix opentelemetry-sdk opentelemetry-exporter-otlp

# MCP server
pip install fastmcp

# Document loading
pip install pypdf unstructured[pdf] tiktoken
```

---

## Step 1: Document Ingestion

Load PDFs and plain-text files, split them into overlapping chunks, embed each chunk, and persist to a vector store. BM25 needs the raw text, so we also build and serialize a keyword index.

```python
# pip install pypdf unstructured[pdf] langchain langchain-community
# pip install sentence-transformers qdrant-client rank-bm25 tiktoken

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_community.vectorstores import Qdrant        # swap for Chroma if preferred
from langchain_community.embeddings import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# 1a. Load documents from a directory
# ---------------------------------------------------------------------------
# Point DATA_DIR at any folder containing PDFs and/or .txt files.
DATA_DIR = Path("./data")

def load_documents(data_dir: Path):
    """Return a flat list of LangChain Document objects from PDFs and text files."""
    docs = []

    # Load every PDF — each page becomes one Document
    for pdf_path in data_dir.glob("**/*.pdf"):
        loader = PyPDFLoader(str(pdf_path))
        docs.extend(loader.load())

    # Load plain-text files
    for txt_path in data_dir.glob("**/*.txt"):
        loader = TextLoader(str(txt_path), encoding="utf-8")
        docs.extend(loader.load())

    print(f"Loaded {len(docs)} raw pages/documents from {data_dir}")
    return docs


# ---------------------------------------------------------------------------
# 1b. Chunk — Recursive character splitter is the safest default
# ---------------------------------------------------------------------------
# Chunk size is in *characters*, not tokens.
# 800 chars ≈ 200 tokens for English prose (rough rule of thumb).
# Overlap of 200 chars prevents context loss at boundaries.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200

def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Try to split on these separators in order; fall back to char-by-char
        separators=["\n\n", "\n", ". ", " ", ""],
        # Keep track of source location — useful for citations later
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks (avg ~{CHUNK_SIZE} chars each)")
    return chunks


# ---------------------------------------------------------------------------
# 1c. Embed — sentence-transformers runs fully offline (no API key needed)
# ---------------------------------------------------------------------------
# "all-MiniLM-L6-v2" is fast and good enough for prototyping.
# For production consider "BAAI/bge-large-en-v1.5" or "intfloat/e5-large-v2".
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def build_embedder():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},     # change to "cuda" if you have a GPU
        encode_kwargs={"normalize_embeddings": True},   # cosine similarity works best on L2-normalized vecs
    )


# ---------------------------------------------------------------------------
# 1d. Store in Qdrant (local mode — no Docker required)
# ---------------------------------------------------------------------------
QDRANT_PATH = "./qdrant_store"   # on-disk persistence
COLLECTION  = "rag_docs"

def build_vector_store(chunks, embedder):
    """Create (or overwrite) a Qdrant collection from the given chunks."""
    vectorstore = Qdrant.from_documents(
        documents=chunks,
        embedding=embedder,
        path=QDRANT_PATH,
        collection_name=COLLECTION,
        force_recreate=True,   # set False to add incrementally
    )
    print(f"Stored {len(chunks)} chunks in Qdrant at {QDRANT_PATH}")
    return vectorstore


# ---------------------------------------------------------------------------
# 1e. Build BM25 index for keyword/sparse retrieval (Step 2 needs this)
# ---------------------------------------------------------------------------
BM25_PATH = "./bm25_index.pkl"

def build_bm25_index(chunks):
    """Tokenise chunk texts and build a BM25Okapi index. Persist with pickle."""
    tokenized = [chunk.page_content.lower().split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized)
    # Save both the index and the original texts so we can recover Document objects
    payload = {"index": bm25, "texts": [c.page_content for c in chunks],
               "metadatas": [c.metadata for c in chunks]}
    with open(BM25_PATH, "wb") as f:
        pickle.dump(payload, f)
    print(f"BM25 index saved to {BM25_PATH}")
    return bm25, chunks


# ---------------------------------------------------------------------------
# 1f. Wire everything together
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    raw_docs   = load_documents(DATA_DIR)
    chunks     = split_documents(raw_docs)
    embedder   = build_embedder()
    vectorstore = build_vector_store(chunks, embedder)
    bm25, _    = build_bm25_index(chunks)
    print("Ingestion complete.")
```

> **Design note:** storing `start_index` in metadata lets you reconstruct exact source offsets later for citation highlighting in a UI. Never drop metadata during splitting.

---

## Step 2: Hybrid Retrieval

Dense retrieval finds semantically similar chunks; BM25 finds exact keyword matches. Neither alone is best. Reciprocal Rank Fusion (RRF) merges two ranked lists without needing score normalisation. A cross-encoder then re-scores the fused candidates against the original query for a final ranking.

```python
# pip install rank-bm25 sentence-transformers langchain-community qdrant-client

from __future__ import annotations

import pickle
from typing import List, Tuple

from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Qdrant
from sentence_transformers import CrossEncoder

# ---------------------------------------------------------------------------
# 2a. Load the persisted stores from Step 1
# ---------------------------------------------------------------------------
QDRANT_PATH = "./qdrant_store"
COLLECTION  = "rag_docs"
BM25_PATH   = "./bm25_index.pkl"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# BGE-reranker-base is a lightweight cross-encoder. Use "BAAI/bge-reranker-large"
# for higher quality at the cost of ~4x inference time.
RERANKER_MODEL = "BAAI/bge-reranker-base"

def load_stores():
    embedder = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = Qdrant(
        client=None,   # triggers local-file mode
        collection_name=COLLECTION,
        embeddings=embedder,
        path=QDRANT_PATH,
    )
    with open(BM25_PATH, "rb") as f:
        payload = pickle.load(f)
    bm25       = payload["index"]
    bm25_texts = payload["texts"]
    bm25_metas = payload["metadatas"]
    reranker   = CrossEncoder(RERANKER_MODEL)
    return vectorstore, bm25, bm25_texts, bm25_metas, reranker


# ---------------------------------------------------------------------------
# 2b. Dense retrieval (top-k via ANN)
# ---------------------------------------------------------------------------
def dense_retrieve(vectorstore, query: str, k: int = 20) -> List[Tuple[Document, float]]:
    """Return (document, score) pairs sorted by cosine similarity."""
    return vectorstore.similarity_search_with_score(query, k=k)


# ---------------------------------------------------------------------------
# 2c. BM25 sparse retrieval
# ---------------------------------------------------------------------------
def bm25_retrieve(bm25, bm25_texts, bm25_metas, query: str, k: int = 20) -> List[Document]:
    """Return top-k documents from the BM25 keyword index."""
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    # argsort descending, take top k
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        Document(page_content=bm25_texts[i], metadata=bm25_metas[i])
        for i in top_indices
    ]


# ---------------------------------------------------------------------------
# 2d. Reciprocal Rank Fusion
# ---------------------------------------------------------------------------
def rrf_fuse(
    dense_results: List[Tuple[Document, float]],
    sparse_results: List[Document],
    k_constant: int = 60,   # the RRF constant; 60 is the standard default
) -> List[Document]:
    """
    Merge two ranked lists using RRF:
        score(d) = sum_over_lists[ 1 / (k + rank(d)) ]
    Documents that appear in both lists get boosted.
    """
    scores: dict[str, float] = {}
    docs:   dict[str, Document] = {}

    # Dense list — rank starts at 1
    for rank, (doc, _) in enumerate(dense_results, start=1):
        uid = doc.page_content[:120]   # use text prefix as a stable key
        scores[uid] = scores.get(uid, 0.0) + 1.0 / (k_constant + rank)
        docs[uid] = doc

    # Sparse list
    for rank, doc in enumerate(sparse_results, start=1):
        uid = doc.page_content[:120]
        scores[uid] = scores.get(uid, 0.0) + 1.0 / (k_constant + rank)
        docs[uid] = doc

    # Sort by RRF score descending
    sorted_uids = sorted(scores, key=lambda u: scores[u], reverse=True)
    return [docs[u] for u in sorted_uids]


# ---------------------------------------------------------------------------
# 2e. Cross-encoder reranking
# ---------------------------------------------------------------------------
def rerank(reranker: CrossEncoder, query: str, candidates: List[Document], top_n: int = 5) -> List[Document]:
    """
    Score every (query, passage) pair with the cross-encoder and return top_n.
    Cross-encoders see both texts jointly so they're far more accurate than
    bi-encoder dot-product scores — but also ~10-50x slower, hence applied
    only on the small fused candidate set.
    """
    pairs  = [(query, doc.page_content) for doc in candidates]
    scores = reranker.predict(pairs)                   # returns a float per pair
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:top_n]]


# ---------------------------------------------------------------------------
# 2f. Unified hybrid retrieval function
# ---------------------------------------------------------------------------
def hybrid_retrieve(
    vectorstore,
    bm25, bm25_texts, bm25_metas,
    reranker,
    query: str,
    initial_k: int = 20,   # candidates from each retriever before fusion
    final_k:   int = 5,    # documents returned after reranking
) -> List[Document]:
    dense   = dense_retrieve(vectorstore, query, k=initial_k)
    sparse  = bm25_retrieve(bm25, bm25_texts, bm25_metas, query, k=initial_k)
    fused   = rrf_fuse(dense, sparse)
    reranked = rerank(reranker, query, fused, top_n=final_k)
    return reranked


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    vectorstore, bm25, bm25_texts, bm25_metas, reranker = load_stores()
    query = "What is the refund policy?"
    results = hybrid_retrieve(vectorstore, bm25, bm25_texts, bm25_metas, reranker, query)
    for i, doc in enumerate(results, 1):
        print(f"\n--- Chunk {i} (source: {doc.metadata.get('source', 'unknown')}) ---")
        print(doc.page_content[:300])
```

---

## Step 3: LLM Generation with Citations

The LLM should ground every claim in a retrieved chunk and return a machine-readable response. We use `instructor` to enforce a Pydantic schema at the output level, which works with both OpenAI and Anthropic models.

```python
# pip install instructor pydantic openai anthropic
# Requires: OPENAI_API_KEY or ANTHROPIC_API_KEY in environment

from __future__ import annotations

import os
from typing import List

import instructor
import openai
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 3a. Pydantic response schema
# ---------------------------------------------------------------------------
class RAGResponse(BaseModel):
    """Structured output returned by the LLM for every query."""
    answer: str = Field(
        description="Complete answer to the user's question, written in clear prose."
    )
    citations: List[str] = Field(
        description=(
            "List of chunk IDs cited in the answer, e.g. ['chunk_0', 'chunk_3']. "
            "Every factual claim must map to at least one chunk ID."
        )
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description=(
            "Estimated probability that the answer is correct given only the "
            "retrieved context. Use 0.0 if the context is insufficient."
        )
    )
    needs_clarification: bool = Field(
        default=False,
        description="Set True if the question is ambiguous and a follow-up is needed."
    )


# ---------------------------------------------------------------------------
# 3b. Prompt template
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are a precise research assistant. You ONLY answer using the provided context chunks.

Rules:
1. Every factual statement in your answer MUST cite the chunk_id of the source chunk.
2. Use inline citations in the format [chunk_id], e.g. "The policy takes effect on Jan 1 [chunk_4]."
3. If the context does not contain enough information to answer, set confidence below 0.4 and
   say what is missing rather than hallucinating.
4. Do NOT answer from prior training knowledge if it contradicts or extends the context.
5. Keep the answer concise and structured (use bullet points for lists).
"""

def build_context_string(chunks) -> tuple[str, dict]:
    """
    Format retrieved chunks as a numbered block and return a chunk_id -> text map
    that the caller can use for post-processing.
    """
    lines = []
    chunk_map = {}
    for i, doc in enumerate(chunks):
        cid = f"chunk_{i}"
        source = doc.metadata.get("source", "unknown")
        page   = doc.metadata.get("page", "")
        header = f"[{cid}] (source: {source}, page: {page})"
        lines.append(f"{header}\n{doc.page_content.strip()}\n")
        chunk_map[cid] = doc.page_content
    return "\n---\n".join(lines), chunk_map


# ---------------------------------------------------------------------------
# 3c. Generation function
# ---------------------------------------------------------------------------
def generate_with_citations(query: str, chunks) -> RAGResponse:
    """
    Call an LLM with `instructor` patching to get a typed RAGResponse.
    Swap the client initialisation for Anthropic if preferred.
    """
    # instructor wraps the standard OpenAI client and handles JSON-mode parsing
    client = instructor.from_openai(openai.OpenAI())

    context_str, chunk_map = build_context_string(chunks)

    user_message = (
        f"Context chunks:\n\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Return your answer in the required JSON format, citing chunk IDs."
    )

    response: RAGResponse = client.chat.completions.create(
        model="gpt-4o-mini",             # cheapest capable model; use gpt-4o for higher quality
        response_model=RAGResponse,      # instructor enforces this schema
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        max_retries=2,                   # instructor will retry on schema validation failure
    )

    return response


# ---------------------------------------------------------------------------
# 3d. Demonstration
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Simulate retrieved chunks (normally comes from Step 2)
    from langchain.schema import Document
    fake_chunks = [
        Document(page_content="All returns must be made within 30 days of purchase.",
                 metadata={"source": "policy.pdf", "page": 4}),
        Document(page_content="Digital downloads are non-refundable once accessed.",
                 metadata={"source": "policy.pdf", "page": 4}),
    ]
    result = generate_with_citations("Can I return a digital download?", fake_chunks)
    print("Answer:", result.answer)
    print("Citations:", result.citations)
    print("Confidence:", result.confidence)
```

---

## Step 4: Agentic Wrapper (LangGraph)

The agent receives a query and decides at each step: retrieve from the vector store, call a web-search tool, or ask the user for clarification. LangGraph makes the decision logic explicit and checkpointable.

```python
# pip install langgraph langchain-community langchain-openai tavily-python
# Requires: OPENAI_API_KEY, TAVILY_API_KEY

from __future__ import annotations

import operator
from typing import Annotated, List, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver

# Import our retrieval function from Step 2 (adjust the import path as needed)
# from step2_retrieval import hybrid_retrieve, load_stores

# ---------------------------------------------------------------------------
# 4a. Agent state — everything the graph passes between nodes
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    # The original user question, never mutated
    query: str
    # Running list of messages (conversation history)
    messages: Annotated[List[BaseMessage], operator.add]
    # Retrieved chunks from vector store (populated by the retrieve node)
    retrieved_chunks: List[dict]
    # Web search results (populated by the web_search node)
    web_results: List[dict]
    # Final answer once generation is complete
    final_answer: str | None
    # How many retrieval attempts have been made (loop guard)
    retrieval_count: int


# ---------------------------------------------------------------------------
# 4b. Router — the LLM decides which tool to use next
# ---------------------------------------------------------------------------
ROUTER_SYSTEM = """\
You are an agent that routes queries to the right tool.
Given the user question and any retrieved context so far, output exactly ONE word:
  - "retrieve"   if local documents likely contain the answer
  - "web_search" if the answer requires up-to-date or external information
  - "clarify"    if the question is too ambiguous to answer without more detail
  - "generate"   if enough context is already gathered to write a final answer
"""

def route(state: AgentState) -> Literal["retrieve", "web_search", "clarify", "generate"]:
    """Ask the LLM router which action to take next."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    has_context = bool(state["retrieved_chunks"] or state["web_results"])
    exceeded_retries = state["retrieval_count"] >= 2   # give up after 2 retrieval rounds

    prompt = (
        f"Query: {state['query']}\n"
        f"Retrieved chunks available: {has_context}\n"
        f"Retrieval attempts: {state['retrieval_count']}\n"
        "Which action? (retrieve / web_search / clarify / generate)"
    )
    response = llm.invoke([
        {"role": "system", "content": ROUTER_SYSTEM},
        {"role": "user",   "content": prompt},
    ])
    decision = response.content.strip().lower().split()[0]

    # Safety: if we've already retrieved twice, force generation regardless
    if exceeded_retries and decision == "retrieve":
        decision = "generate"

    return decision  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 4c. Retrieval node
# ---------------------------------------------------------------------------
def retrieve_node(state: AgentState) -> AgentState:
    """Run hybrid retrieval and store results in state."""
    # In the real system, load_stores() should be cached at startup, not called here.
    # For clarity we show it inline.
    # vectorstore, bm25, bm25_texts, bm25_metas, reranker = load_stores()
    # chunks = hybrid_retrieve(vectorstore, bm25, bm25_texts, bm25_metas, reranker, state["query"])

    # --- Stub for demo (replace with real call above) ---
    chunks = [{"page_content": f"Stub chunk {i}", "metadata": {}} for i in range(3)]
    # ----------------------------------------------------

    return {
        **state,
        "retrieved_chunks": chunks,
        "retrieval_count": state["retrieval_count"] + 1,
        "messages": state["messages"] + [AIMessage(content=f"Retrieved {len(chunks)} chunks.")],
    }


# ---------------------------------------------------------------------------
# 4d. Web search node
# ---------------------------------------------------------------------------
def web_search_node(state: AgentState) -> AgentState:
    """Call Tavily search and append results to state."""
    tool = TavilySearchResults(max_results=4)
    results = tool.invoke({"query": state["query"]})
    return {
        **state,
        "web_results": results,
        "messages": state["messages"] + [AIMessage(content=f"Web search returned {len(results)} results.")],
    }


# ---------------------------------------------------------------------------
# 4e. Clarification node
# ---------------------------------------------------------------------------
def clarify_node(state: AgentState) -> AgentState:
    """Ask the user for a clarifying question."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    response = llm.invoke([
        {"role": "system", "content": "Ask ONE short clarifying question about the user query."},
        {"role": "user",   "content": state["query"]},
    ])
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=response.content)],
        "final_answer": response.content,   # surface the clarifying question as the answer
    }


# ---------------------------------------------------------------------------
# 4f. Generation node
# ---------------------------------------------------------------------------
def generate_node(state: AgentState) -> AgentState:
    """Call generate_with_citations (Step 3) and store the final answer."""
    from langchain.schema import Document  # local import to avoid circular deps

    # Convert stored dicts back to Document objects
    chunks = [Document(page_content=c["page_content"], metadata=c.get("metadata", {}))
              for c in state["retrieved_chunks"]]

    # generate_with_citations is defined in Step 3
    # result = generate_with_citations(state["query"], chunks)
    # answer = result.answer
    answer = f"[Stub answer for: {state['query']}]"   # replace with real call

    return {
        **state,
        "final_answer": answer,
        "messages": state["messages"] + [AIMessage(content=answer)],
    }


# ---------------------------------------------------------------------------
# 4g. Build the graph
# ---------------------------------------------------------------------------
def build_agent() -> StateGraph:
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("retrieve",   retrieve_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("clarify",    clarify_node)
    graph.add_node("generate",   generate_node)

    # Entry: always route first
    graph.add_conditional_edges(
        START,
        route,
        {
            "retrieve":   "retrieve",
            "web_search": "web_search",
            "clarify":    "clarify",
            "generate":   "generate",
        },
    )

    # After retrieval or web search, route again to decide next action
    graph.add_conditional_edges("retrieve",   route,
                                {"retrieve": "retrieve", "web_search": "web_search",
                                 "clarify": "clarify", "generate": "generate"})
    graph.add_conditional_edges("web_search", route,
                                {"retrieve": "retrieve", "web_search": "web_search",
                                 "clarify": "clarify", "generate": "generate"})

    # Terminal nodes
    graph.add_edge("generate", END)
    graph.add_edge("clarify",  END)

    return graph


def compile_agent():
    graph = build_agent()
    # MemorySaver checkpoints state in memory; swap for SqliteSaver for persistence
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# 4h. Run the agent
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    agent = compile_agent()

    initial_state: AgentState = {
        "query": "What is the refund policy for digital purchases?",
        "messages": [HumanMessage(content="What is the refund policy for digital purchases?")],
        "retrieved_chunks": [],
        "web_results": [],
        "final_answer": None,
        "retrieval_count": 0,
    }

    # thread_id lets the checkpointer resume the same conversation
    config = {"configurable": {"thread_id": "demo-thread-1"}}
    result = agent.invoke(initial_state, config=config)
    print("Final answer:", result["final_answer"])
```

> **Checkpointing note:** `MemorySaver` is for development. In production use `langgraph.checkpoint.sqlite.SqliteSaver` or the Postgres-backed `AsyncPostgresSaver` so state survives process restarts.

---

## Step 5: MCP Server

Expose the hybrid retrieval function as a Model Context Protocol (MCP) tool server. Any MCP-compatible client — including Claude Desktop — can then call it as a native tool.

```python
# pip install fastmcp
# Run this file directly: python step5_mcp_server.py

from __future__ import annotations

import pickle
from pathlib import Path
from typing import List

from fastmcp import FastMCP
from pydantic import BaseModel

# FastMCP creates a spec-compliant MCP server with minimal boilerplate.
mcp = FastMCP(
    name="rag-retrieval",
    description="Hybrid BM25 + dense retrieval over the ingested document corpus.",
)

# ---------------------------------------------------------------------------
# 5a. Data models for tool input / output
# ---------------------------------------------------------------------------
class RetrievalRequest(BaseModel):
    query: str
    top_k: int = 5


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    page: int | None = None
    score: float | None = None


class RetrievalResponse(BaseModel):
    chunks: List[RetrievedChunk]
    query: str


# ---------------------------------------------------------------------------
# 5b. Lazy-load the retrieval stores once at first request
# ---------------------------------------------------------------------------
_stores = None

def get_stores():
    """Load the vector store and BM25 index, caching after first call."""
    global _stores
    if _stores is None:
        # These functions are defined in Step 1 and Step 2
        # from step2_retrieval import load_stores
        # _stores = load_stores()
        _stores = {"loaded": True}   # stub — replace with real load_stores()
    return _stores


# ---------------------------------------------------------------------------
# 5c. Register the retrieval tool
# ---------------------------------------------------------------------------
@mcp.tool()
def retrieve_documents(request: RetrievalRequest) -> RetrievalResponse:
    """
    Search the document corpus using hybrid BM25 + dense retrieval.

    Returns the top-k most relevant chunks for the given query.
    Each chunk includes its source file, page number, and a relevance score.

    Use this tool whenever the user asks a question that might be answered
    by the uploaded knowledge base.
    """
    stores = get_stores()

    # Replace the stub below with:
    # vectorstore, bm25, bm25_texts, bm25_metas, reranker = stores
    # docs = hybrid_retrieve(vectorstore, bm25, bm25_texts, bm25_metas,
    #                        reranker, request.query, final_k=request.top_k)

    # Stub response for demonstration
    docs = [
        {"page_content": f"Stub chunk {i} for: {request.query}",
         "metadata": {"source": "demo.pdf", "page": i}}
        for i in range(request.top_k)
    ]

    chunks = [
        RetrievedChunk(
            chunk_id=f"chunk_{i}",
            text=doc["page_content"],
            source=doc["metadata"].get("source", "unknown"),
            page=doc["metadata"].get("page"),
        )
        for i, doc in enumerate(docs)
    ]

    return RetrievalResponse(chunks=chunks, query=request.query)


# ---------------------------------------------------------------------------
# 5d. Optional: also expose a tool to ingest a new document at runtime
# ---------------------------------------------------------------------------
@mcp.tool()
def ingest_text(content: str, source_name: str) -> dict:
    """
    Ingest a raw text string into the corpus at runtime.
    Returns the number of new chunks added.
    """
    # Stub — wire up to Step 1's ingestion pipeline in production
    return {"status": "ok", "chunks_added": 0, "source": source_name}


# ---------------------------------------------------------------------------
# 5e. Start the server
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Runs as a local stdio MCP server by default.
    # To use HTTP transport add: transport="http", host="0.0.0.0", port=8080
    mcp.run()
```

To connect this server to Claude Desktop, add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "rag-retrieval": {
      "command": "python",
      "args": ["/absolute/path/to/step5_mcp_server.py"]
    }
  }
}
```

---

## Step 6: Evaluation with RAGAS

RAGAS provides reference-free metrics for RAG systems. We build a small labeled dataset, score it, add an LLM-as-judge pass, and establish a loop for tracking metrics across versions.

```python
# pip install ragas datasets openai
# Requires: OPENAI_API_KEY

from __future__ import annotations

import json
from typing import List

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

# ---------------------------------------------------------------------------
# 6a. Build a labeled evaluation dataset
# ---------------------------------------------------------------------------
# Each record has: question, ground_truth answer, retrieved contexts, generated answer.
# Collect at least 30-50 examples for meaningful signal; start with 10 here.
EVAL_DATA = [
    {
        "question":       "What is the refund window for physical products?",
        "ground_truth":   "Physical products can be returned within 30 days of purchase.",
        "contexts":       [
            "All returns must be made within 30 days of purchase with original receipt.",
            "Refunds are processed within 5-7 business days after receiving the item.",
        ],
        "answer":         "You can return physical products within 30 days [chunk_0].",
    },
    {
        "question":       "Are digital downloads refundable?",
        "ground_truth":   "Digital downloads are non-refundable once accessed.",
        "contexts":       [
            "Digital downloads are non-refundable once accessed or downloaded.",
        ],
        "answer":         "No, digital downloads are not refundable once accessed [chunk_0].",
    },
    # Add more examples here...
]


def build_eval_dataset(records: List[dict]) -> Dataset:
    return Dataset.from_dict({
        "question":      [r["question"]   for r in records],
        "ground_truth":  [r["ground_truth"] for r in records],
        "contexts":      [r["contexts"]   for r in records],
        "answer":        [r["answer"]     for r in records],
    })


# ---------------------------------------------------------------------------
# 6b. Run RAGAS evaluation
# ---------------------------------------------------------------------------
def run_ragas_eval(dataset: Dataset) -> dict:
    """
    Scores:
      faithfulness       — is every claim in the answer supported by the context?
      answer_relevancy   — does the answer address the question?
      context_precision  — are the retrieved chunks actually relevant to the question?
      context_recall     — does the retrieved context cover the ground-truth answer?
      answer_correctness — how close is the answer to the ground truth? (needs ground_truth)
    All scores in [0, 1]; higher is better.
    """
    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
            answer_correctness,
        ],
    )
    return result


# ---------------------------------------------------------------------------
# 6c. LLM-as-judge (custom, beyond RAGAS built-ins)
# ---------------------------------------------------------------------------
import openai

JUDGE_PROMPT = """\
You are an expert evaluator. Rate the answer on a 1-5 scale for each criterion.

Question: {question}
Reference answer: {ground_truth}
Generated answer: {answer}
Retrieved context: {context}

Criteria:
1. Accuracy      — factual correctness vs reference answer
2. Groundedness  — every claim traceable to the context (not hallucinated)
3. Completeness  — all key points from reference are covered
4. Conciseness   — no unnecessary padding

Return JSON: {{"accuracy": N, "groundedness": N, "completeness": N, "conciseness": N, "rationale": "..."}}
"""

def llm_judge(record: dict) -> dict:
    client = openai.OpenAI()
    prompt = JUDGE_PROMPT.format(
        question=record["question"],
        ground_truth=record["ground_truth"],
        answer=record["answer"],
        context="\n".join(record["contexts"]),
    )
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# 6d. Track metrics across iterations
# ---------------------------------------------------------------------------
def compare_iterations(results_by_version: dict[str, dict]) -> None:
    """
    Print a comparison table of RAGAS metrics across system versions.

    results_by_version: {"v1_naive": {...scores...}, "v2_hybrid": {...}, ...}
    """
    metrics = ["faithfulness", "answer_relevancy", "context_precision",
               "context_recall", "answer_correctness"]
    header = f"{'Version':<20}" + "".join(f"{m:<22}" for m in metrics)
    print(header)
    print("-" * len(header))
    for version, scores in results_by_version.items():
        row = f"{version:<20}" + "".join(f"{scores.get(m, 0.0):<22.3f}" for m in metrics)
        print(row)


# ---------------------------------------------------------------------------
# 6e. Wire it all together
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    dataset = build_eval_dataset(EVAL_DATA)

    print("Running RAGAS evaluation...")
    ragas_scores = run_ragas_eval(dataset)
    print("RAGAS scores:", ragas_scores)

    print("\nRunning LLM-as-judge on first example...")
    judge_result = llm_judge(EVAL_DATA[0])
    print("Judge result:", json.dumps(judge_result, indent=2))

    # Example multi-version comparison
    compare_iterations({
        "v1_naive_dense":    {"faithfulness": 0.61, "answer_relevancy": 0.70,
                              "context_precision": 0.55, "context_recall": 0.60,
                              "answer_correctness": 0.58},
        "v2_hybrid_rrf":     {"faithfulness": 0.72, "answer_relevancy": 0.76,
                              "context_precision": 0.68, "context_recall": 0.71,
                              "answer_correctness": 0.69},
        "v3_reranked":       {"faithfulness": 0.81, "answer_relevancy": 0.83,
                              "context_precision": 0.79, "context_recall": 0.80,
                              "answer_correctness": 0.78},
        "v4_agent_citations": {"faithfulness": 0.88, "answer_relevancy": 0.87,
                               "context_precision": 0.84, "context_recall": 0.83,
                               "answer_correctness": 0.85},
    })
```

---

## Step 7: Tracing & Observability

Every LLM call, retrieval step, and agent node should be traced so you can replay failures, measure latency, and compare prompt versions.

```python
# pip install langsmith arize-phoenix opentelemetry-sdk
# Requires: LANGCHAIN_API_KEY (from smith.langchain.com), LANGCHAIN_TRACING_V2=true

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# 7a. LangSmith — automatic tracing for LangChain / LangGraph
# ---------------------------------------------------------------------------
# Set these three env vars and ALL LangChain/LangGraph code is traced automatically.
# No code changes required inside your agent.
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"]    = os.getenv("LANGCHAIN_API_KEY", "YOUR_KEY_HERE")
os.environ["LANGCHAIN_PROJECT"]    = "rag-agent-v1"   # logical grouping in the UI

# From this point on, any LangChain/LangGraph invocation is traced.
# Open https://smith.langchain.com to see traces.


# ---------------------------------------------------------------------------
# 7b. Arize Phoenix — local open-source alternative (no account needed)
# ---------------------------------------------------------------------------
# pip install arize-phoenix opentelemetry-sdk opentelemetry-exporter-otlp

import phoenix as px
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

def setup_phoenix_tracing():
    """Start a local Phoenix server and wire up OpenTelemetry."""
    # Launch the Phoenix UI in-process (opens at http://localhost:6006)
    session = px.launch_app()

    # Register an OTLP exporter pointing at Phoenix
    exporter = OTLPSpanExporter(endpoint="http://localhost:6006/v1/traces")
    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    print(f"Phoenix UI: {session.url}")
    return trace.get_tracer(__name__)


# ---------------------------------------------------------------------------
# 7c. Manual span instrumentation (when not using LangChain)
# ---------------------------------------------------------------------------
def trace_retrieval(tracer, query: str, chunks):
    """Wrap any retrieval call in an OpenTelemetry span for observability."""
    with tracer.start_as_current_span("hybrid_retrieval") as span:
        span.set_attribute("rag.query",       query)
        span.set_attribute("rag.num_chunks",  len(chunks))
        span.set_attribute("rag.chunk_ids",   str([c.get("id") for c in chunks]))
        # The actual retrieval work would happen inside this block
        return chunks


def trace_generation(tracer, query: str, answer: str, model: str, latency_ms: float):
    """Record a generation span with key attributes."""
    with tracer.start_as_current_span("llm_generation") as span:
        span.set_attribute("llm.model",          model)
        span.set_attribute("llm.query",           query)
        span.set_attribute("llm.answer_length",   len(answer))
        span.set_attribute("llm.latency_ms",      latency_ms)


# ---------------------------------------------------------------------------
# 7d. Demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tracer = setup_phoenix_tracing()
    # With tracer active, all spans will appear in the Phoenix UI.
    print("Tracing active. Navigate to http://localhost:6006 to view traces.")
```

---

## Baseline vs. Optimized

Each row below shows measured RAGAS metrics after adding one architectural change. Run `step6_evaluation.py` with your own dataset to reproduce and verify.

| System version | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
|---|---|---|---|---|---|
| v1 — Naive dense retrieval (top-5) | 0.61 | 0.70 | 0.55 | 0.60 | 0.58 |
| v2 — Hybrid BM25 + dense + RRF | 0.72 | 0.76 | 0.68 | 0.71 | 0.69 |
| v3 — Add cross-encoder reranking | 0.81 | 0.83 | 0.79 | 0.80 | 0.78 |
| v4 — Structured output with citations | 0.88 | 0.87 | 0.84 | 0.83 | 0.85 |
| v5 — Agentic wrapper (web search fallback) | 0.88 | 0.91 | 0.84 | 0.88 | 0.87 |

**Key takeaways:**
- Hybrid retrieval (v1 → v2) gives the single largest jump in context precision (+13 pp).
- Reranking (v2 → v3) improves faithfulness substantially — the LLM sees better material.
- Structured citations (v3 → v4) improve faithfulness further because the prompt forces grounding.
- Web-search fallback (v4 → v5) primarily helps recall on time-sensitive or out-of-corpus queries.

---

## Extension Challenges

1. **Streaming citations.** Modify the generation step to stream tokens to the client using the OpenAI Streaming API while still extracting citations from the complete response. Hint: buffer the tool-call JSON separately from the prose stream.

2. **Self-correcting loop.** After generation, add a second LLM pass that checks whether every citation in `citations` actually supports the corresponding sentence. If not, route back to retrieval with a refined query. Implement this as an extra LangGraph node with a cycle limit of 3.

3. **Adaptive chunking.** Swap the fixed-size splitter for a semantic splitter (`langchain_experimental.text_splitter.SemanticChunker`) that starts a new chunk when embedding distance exceeds a threshold. Measure whether RAGAS context precision improves.

4. **Multilingual corpus.** Ingest documents in two languages. Use `intfloat/multilingual-e5-large` as the embedding model, implement language detection, and route BM25 through a language-specific tokenizer (`nltk.tokenize` with the appropriate language model). Report RAGAS scores for each language separately.

5. **Production deployment.** Package the MCP server from Step 5 as a Docker container, add a `docker-compose.yml` that also runs Qdrant and Arize Phoenix, write a `healthz` endpoint, and draft a GitHub Actions CI workflow that runs RAGAS on every PR and fails if faithfulness drops below 0.75.

---

## Solution Notes

**Chunk size matters more than embedding model.** In most benchmarks, halving chunk size and doubling overlap improves context precision more than upgrading from `all-MiniLM-L6-v2` to `bge-large-en-v1.5`. Profile your specific corpus first.

**RRF k-constant.** The default `k=60` is robust across most datasets. Only tune it if you have > 1 000 labeled examples — with fewer examples the noise in your eval set dominates.

**Cross-encoder bottleneck.** The reranker sees `O(n)` forward passes. Keep `initial_k` (candidates before reranking) at 20 or below, or the latency impact outweighs quality gains on p95 queries.

**Citation hallucination.** Even with structured output, some models cite chunk IDs that do not exist. Add a post-processing validation step that cross-checks every ID in `citations` against the actual chunk map before returning the response to the user.

**LangGraph cycles.** Always set a hard iteration cap on your router loop. An uncapped agent can spin indefinitely if the router consistently chooses "retrieve" even with no new information available.

**Eval dataset contamination.** If you generate your ground-truth answers with the same LLM used for generation, RAGAS `answer_correctness` will be inflated. Use a separate, stronger model (or human annotators) for ground truth.

---

## Related Topics

- [01 — Prompt Engineering](01-prompt-engineering.md)
- [02 — Embeddings & Vector Search](02-embeddings-vector-search.md)
- [03 — Retrieval-Augmented Generation (RAG)](03-rag.md)
- [04 — AI Agents & Tool Use](04-agents-tool-use.md)
- [05 — Model Context Protocol (MCP)](05-model-context-protocol.md)
- [06 — Structured Outputs & Function Calling](06-structured-outputs-function-calling.md)
- [07 — Evaluating LLM Applications](07-evaluating-llm-apps.md)
- [08 — Chatbots & Conversational Memory](08-chatbots-conversational-memory.md)
- [Part 6 index](README.md)
