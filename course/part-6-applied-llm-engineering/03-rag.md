# 6.3 Retrieval-Augmented Generation (RAG)

> [← Part 6 index](README.md) · [Course home](../../README.md)

**TL;DR.** RAG grounds an LLM in external, updatable knowledge by retrieving relevant text at inference time and injecting it as context. A naive implementation (embed → cosine search → stuff into prompt) works but under-performs. Production systems add hybrid retrieval (dense vectors + BM25), cross-encoder reranking, query rewriting (HyDE, multi-query), small-to-big chunk retrieval, RAGAS evaluation, and latency optimizations. Hybrid search alone adds +8–15 % recall over dense-only; reranking adds another +5–12 % precision. This chapter covers every layer from math to deployment.

---

## Definition

**Retrieval-Augmented Generation (RAG)** is an architecture that augments a language model with a retrieval component so it can access information beyond its training data at inference time.

Formally, given a query **q** and a corpus **D**, RAG:

1. Retrieves a set of documents **R = Retrieve(q, D)** where |R| = k
2. Generates an answer **a = Generate(q, R)** conditioned on both the query and the retrieved context

The key insight: the model's parametric memory (weights) is supplemented by non-parametric memory (retrieved text). This splits responsibilities cleanly — weights learn *how to reason*, retrieval supplies *what to reason about*.

**Variants by architecture:**

| Variant | Retrieval timing | Weights frozen? | Key paper |
|---|---|---|---|
| Naive RAG | Once, pre-generation | Yes | Lewis et al. 2020 |
| Advanced RAG | Pre, mid, post-generation | Yes | Gao et al. 2023 |
| Modular RAG | Configurable pipeline modules | Yes | Gao et al. 2023 |
| RAG-Fusion | Multiple query variants | Yes | Rackauckas 2023 |
| Self-RAG | On-demand, model decides | No (fine-tuned) | Asai et al. 2023 |
| CRAG | Corrective refinement | No (fine-tuned) | Yan et al. 2024 |
| Agentic RAG | Multi-hop, iterative | Yes | Various 2024 |
| GraphRAG | Graph traversal | Yes | Edge et al. 2024 |

---

## Intuition

Imagine a brilliant analyst who has read everything ever published (an LLM's parametric memory), but their knowledge is frozen at a date two years ago. Now give that analyst a research assistant who can search a live library in real time. Before the analyst writes their report, the assistant fetches the five most relevant documents. The analyst cites them while writing.

That is RAG.

**Why not just use a huge context window?** Several reasons:

- **Cost.** Stuffing 100 k tokens of docs into every request is expensive. Retrieval fetches only the 3–10 most relevant chunks.
- **"Lost in the middle" problem.** LLMs attend less effectively to content in the middle of very long contexts (Liu et al. 2023). Retrieving only relevant chunks avoids burying signal in noise.
- **Freshness.** Your vector store can be updated nightly; model weights cannot.
- **Auditability.** Retrieved chunks provide a citation trail — you can show users exactly which source passage supported each claim.
- **Hallucination reduction.** Grounding the model in retrieved text reduces confabulation; RAGAS faithfulness scores typically jump 15–30 % over no-RAG baselines.

**When RAG fails:**

- The retrieval step misses the relevant document (recall problem).
- The retrieved chunks contain the answer but the LLM ignores it in favour of its parametric memory (faithfulness problem).
- The query is too vague to produce a useful retrieval signal.
- Chunk boundaries cut concepts in half.

Every optimisation in this chapter addresses one of these failure modes.

---

## The Math

### 1. Vector Similarity (Dense Retrieval)

Given a query embedding **q** ∈ ℝ^d and a document embedding **d** ∈ ℝ^d:

**Cosine similarity:**

```
cos(q, d) = (q · d) / (‖q‖ · ‖d‖)
```

Most embedding models are L2-normalised at inference time, so `‖q‖ = ‖d‖ = 1` and cosine similarity reduces to the dot product:

```
sim(q, d) = q · d = Σᵢ qᵢ dᵢ
```

**Why cosine instead of Euclidean?** Cosine measures angular distance, which is invariant to the magnitude of the vectors. Two documents about the same topic but one is longer (and thus has larger L2 norm) still score identically when normalised.

**Approximate Nearest Neighbour (ANN) algorithms** speed up search at scale:

- **HNSW** (Hierarchical Navigable Small World): graph-based, O(log N) query, high recall, widely used in Qdrant, Weaviate, pgvector.
- **IVF-PQ** (Inverted File + Product Quantisation): clusters centroids then quantises residuals, lower memory, used in FAISS.
- **ScaNN** (Google): asymmetric quantisation, state-of-the-art latency-vs-recall tradeoff.

Recall vs. speed tradeoff is controlled by the `ef_search` parameter (HNSW) — higher ef = more candidates explored = higher recall = slower.

### 2. BM25 (Sparse / Lexical Retrieval)

BM25 (Best Match 25) is the dominant lexical ranking function, widely used as the sparse component in hybrid search.

```
BM25(q, d) = Σ_{t ∈ q} IDF(t) · [ f(t, d) · (k₁ + 1) ] / [ f(t, d) + k₁ · (1 - b + b · |d|/avgdl) ]
```

Where:

| Symbol | Meaning |
|---|---|
| t | A term in the query |
| f(t, d) | Term frequency of t in document d |
| IDF(t) | Inverse document frequency = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1) |
| N | Total number of documents |
| df(t) | Number of documents containing t |
| \|d\| | Length of document d in words |
| avgdl | Average document length |
| k₁ | Term frequency saturation (typically 1.2–2.0) |
| b | Length normalisation (typically 0.75) |

**Key properties:**
- **IDF** down-weights common words (e.g. "the") and up-weights rare, distinctive terms.
- **k₁** controls how quickly term frequency saturates — beyond a certain count, more occurrences add diminishing returns.
- **b = 0.75** partially normalises document length to prevent long documents from dominating just because they contain more words.

BM25 is extremely good at **exact keyword matching** and is complementary to dense retrieval which excels at **semantic similarity**. Their combination (hybrid search) consistently outperforms either alone.

### 3. Hybrid Search: RRF (Reciprocal Rank Fusion)

RRF is the simplest and most robust method for merging ranked lists from multiple retrieval systems.

```
RRF_score(d, Lₙ) = Σₙ 1 / (k + rank_n(d))
```

Where:
- **rank_n(d)** is the rank of document d in ranked list n (1 = top)
- **k** is a smoothing constant (typically 60; originally chosen empirically)
- The sum is over all ranking lists Lₙ (e.g. dense ranking + BM25 ranking)

**Why k = 60?** It prevents any single top-ranked document from completely dominating. With k=0, the top document gets score 1.0 while rank-2 gets 0.5 (2× advantage). With k=60, rank-1 gets 1/61 ≈ 0.0164 and rank-2 gets 1/62 ≈ 0.0161 (only 1.6 % advantage). This makes the fusion robust to a single system's confident-but-wrong top result.

**Alternative: Linear interpolation (alpha weighting):**

```
hybrid_score(d) = α · dense_score(d) + (1 - α) · bm25_score(d)
```

This requires normalising both score distributions (min-max or z-score) to the same range before combining. RRF is preferred when score scales differ wildly; alpha-weighting is preferred when you have a validation set to tune α (typical production value: α ≈ 0.5–0.7 favouring dense).

### 4. Cross-Encoder Reranking Score

A **bi-encoder** (used for retrieval) encodes query and document independently:

```
score(q, d) = E_q(q) · E_d(d)    — fast, but independently encoded
```

A **cross-encoder** (used for reranking) takes the query–document pair as a single input:

```
score(q, d) = CrossEncoder([CLS] q [SEP] d [SEP])
```

The cross-encoder has full attention across both query and document, capturing fine-grained interactions that a bi-encoder cannot. Typically implemented as a BERT/RoBERTa model fine-tuned on relevance classification, outputting a scalar relevance score.

**Cost:** A cross-encoder must process every (query, candidate) pair at query time, making it O(k) slower than bi-encoder retrieval for k candidates. This is why reranking is applied to a **pre-filtered shortlist** of top-50 to top-100 candidates from retrieval, then the cross-encoder re-orders them to produce the final top-k (k = 3–10).

### 5. RAGAS Evaluation Metrics (Formula)

**Faithfulness** — Does the answer contain only claims supported by the retrieved context?

```
Faithfulness = |{claims in answer that are supported by context}| / |{total claims in answer}|
```

Claims are extracted by an LLM and then verified against the context by another LLM call (or the same one with a verification prompt).

**Answer Relevancy** — Is the generated answer relevant to the question?

```
AnswerRelevancy = (1/N) Σᵢ cos(E(qᵢ), E(q_original))
```

N candidate questions qᵢ are reverse-generated from the answer; their embeddings are compared to the original question embedding. High similarity = the answer addresses what was asked.

**Context Precision** — Of the retrieved chunks, what fraction were actually useful?

```
ContextPrecision = (1/K) Σₖ Precisionₖ · vₖ
```

Where vₖ = 1 if chunk k was relevant to answering the question, 0 otherwise. This penalises retrieving irrelevant noise.

**Context Recall** — Were all aspects of the ground-truth answer covered by the retrieved context?

```
ContextRecall = |{ground truth claims attributable to retrieved context}| / |{total ground truth claims}|
```

---

## Code

### 0. Setup and Dependencies

```python
# pip install langchain langchain-openai langchain-community
# pip install chromadb rank-bm25 cohere sentence-transformers
# pip install ragas datasets

import os
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
COHERE_API_KEY = os.environ.get("COHERE_API_KEY", "")
```

### 1. Document Loading and Chunking

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.schema import Document


def load_documents(source_dir: str) -> List[Document]:
    """Load PDF and text files from a directory."""
    loader = DirectoryLoader(
        source_dir,
        glob="**/*.{pdf,txt,md}",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    return loader.load()


def chunk_documents(
    docs: List[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    strategy: str = "recursive",
) -> List[Document]:
    """
    Chunk documents using a configurable strategy.

    Strategies:
        recursive   : RecursiveCharacterTextSplitter — best general-purpose
        fixed       : CharacterTextSplitter with fixed size
        sentence    : SentenceTransformersTokenTextSplitter — sentence-aware
        semantic    : SemanticChunker — uses embedding similarity (requires setup)
    """
    if strategy == "recursive":
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            length_function=len,
        )
    elif strategy == "fixed":
        from langchain.text_splitter import CharacterTextSplitter
        splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator=" ",
        )
    elif strategy == "sentence":
        from langchain.text_splitter import SentenceTransformersTokenTextSplitter
        splitter = SentenceTransformersTokenTextSplitter(
            chunk_overlap=chunk_overlap // 4,
            tokens_per_chunk=chunk_size // 4,  # tokens, not chars
        )
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    chunks = splitter.split_documents(docs)

    # Preserve chunk index metadata for citation
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        chunk.metadata["chunk_strategy"] = strategy

    return chunks


def create_parent_document_retriever(
    docs: List[Document],
    child_chunk_size: int = 200,
    parent_chunk_size: int = 1000,
) -> Tuple[Any, Any]:
    """
    Small-to-big / parent-document retriever.

    Stores large parent chunks in a docstore.
    Embeds small child chunks for retrieval.
    When a child matches, returns its parent.
    """
    from langchain.retrievers import ParentDocumentRetriever
    from langchain.storage import InMemoryStore
    from langchain_community.vectorstores import Chroma
    from langchain_openai import OpenAIEmbeddings

    child_splitter = RecursiveCharacterTextSplitter(chunk_size=child_chunk_size)
    parent_splitter = RecursiveCharacterTextSplitter(chunk_size=parent_chunk_size)

    vectorstore = Chroma(
        collection_name="child_chunks",
        embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    )
    store = InMemoryStore()

    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=store,
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )
    retriever.add_documents(docs)
    return retriever, store
```

### 2. Embedding and Indexing

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
import chromadb


def build_vector_store(
    chunks: List[Document],
    persist_dir: str = "./chroma_db",
    model: str = "text-embedding-3-small",
    batch_size: int = 512,
) -> Chroma:
    """Embed chunks and build a persistent Chroma vector store."""
    embeddings = OpenAIEmbeddings(
        model=model,
        # text-embedding-3-small: 1536-dim, $0.02/1M tokens
        # text-embedding-3-large: 3072-dim, $0.13/1M tokens (use for high-stakes)
    )

    # Chroma handles batching internally but we control persistence
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )
    vectorstore.persist()
    print(f"Indexed {len(chunks)} chunks into {persist_dir}")
    return vectorstore


def load_vector_store(
    persist_dir: str = "./chroma_db",
    model: str = "text-embedding-3-small",
) -> Chroma:
    """Load an existing vector store from disk."""
    embeddings = OpenAIEmbeddings(model=model)
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
```

### 3. BM25 Index

```python
from rank_bm25 import BM25Okapi
import re


class BM25Index:
    """Lightweight BM25 index over document chunks."""

    def __init__(self, chunks: List[Document]):
        self.chunks = chunks
        tokenised = [self._tokenize(c.page_content) for c in chunks]
        self.bm25 = BM25Okapi(tokenised)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        # Lowercase, keep alphanumeric, split on whitespace
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return text.split()

    def search(self, query: str, top_k: int = 20) -> List[Tuple[Document, float]]:
        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in top_indices]
```

### 4. Hybrid Search with RRF

```python
from typing import List, Tuple
from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[Document, float]]],
    k: int = 60,
) -> List[Tuple[Document, float]]:
    """
    Merge multiple ranked document lists using Reciprocal Rank Fusion.

    Args:
        ranked_lists: List of [(doc, score)] lists, each already sorted by score desc
        k: smoothing constant (default 60, from Cormack et al. 2009)

    Returns:
        Merged list of (doc, rrf_score) sorted by rrf_score desc
    """
    rrf_scores: Dict[str, float] = defaultdict(float)
    doc_map: Dict[str, Document] = {}

    for ranked_list in ranked_lists:
        for rank, (doc, _score) in enumerate(ranked_list, start=1):
            doc_id = doc.metadata.get("chunk_id", doc.page_content[:64])
            rrf_scores[doc_id] += 1.0 / (k + rank)
            doc_map[doc_id] = doc

    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)
    return [(doc_map[doc_id], rrf_scores[doc_id]) for doc_id in sorted_ids]


class HybridRetriever:
    """
    Combines dense vector search and BM25, fused with RRF.

    Usage:
        retriever = HybridRetriever(vectorstore, bm25_index)
        results = retriever.search("explain attention mechanism", top_k=10)
    """

    def __init__(
        self,
        vectorstore: Chroma,
        bm25_index: BM25Index,
        dense_top_k: int = 40,
        bm25_top_k: int = 40,
        rrf_k: int = 60,
    ):
        self.vectorstore = vectorstore
        self.bm25_index = bm25_index
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.rrf_k = rrf_k

    def search(
        self, query: str, top_k: int = 10
    ) -> List[Tuple[Document, float]]:
        # Dense retrieval
        dense_results = self.vectorstore.similarity_search_with_score(
            query, k=self.dense_top_k
        )
        # Chroma returns (doc, distance) where lower = more similar for L2
        # Invert to (doc, similarity)
        dense_ranked = [(doc, 1.0 - score) for doc, score in dense_results]
        dense_ranked.sort(key=lambda x: x[1], reverse=True)

        # BM25 retrieval
        bm25_ranked = self.bm25_index.search(query, top_k=self.bm25_top_k)

        # RRF fusion
        fused = reciprocal_rank_fusion([dense_ranked, bm25_ranked], k=self.rrf_k)
        return fused[:top_k]
```

### 5. Reranking with Cross-Encoder

```python
import cohere


class Reranker:
    """
    Reranks retrieved chunks using a cross-encoder.

    Supports:
        - Cohere Rerank API (cohere-rerank-3.5)
        - Local BGE reranker (BAAI/bge-reranker-v2-m3)
        - Local cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2)
    """

    def __init__(self, backend: str = "cohere", model: Optional[str] = None):
        self.backend = backend
        if backend == "cohere":
            self.client = cohere.Client(api_key=COHERE_API_KEY)
            self.model = model or "rerank-english-v3.0"
        elif backend in ("bge", "local"):
            from sentence_transformers import CrossEncoder
            model_name = model or "BAAI/bge-reranker-v2-m3"
            self.cross_encoder = CrossEncoder(model_name)
        else:
            raise ValueError(f"Unknown reranker backend: {backend}")

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float]],
        top_k: int = 5,
    ) -> List[Tuple[Document, float]]:
        if not candidates:
            return []

        docs = [doc for doc, _ in candidates]
        texts = [doc.page_content for doc in docs]

        if self.backend == "cohere":
            response = self.client.rerank(
                query=query,
                documents=texts,
                model=self.model,
                top_n=top_k,
            )
            return [
                (docs[r.index], r.relevance_score)
                for r in response.results
            ]
        else:
            # Local cross-encoder
            pairs = [(query, text) for text in texts]
            scores = self.cross_encoder.predict(pairs)
            ranked = sorted(
                zip(docs, scores), key=lambda x: x[1], reverse=True
            )
            return ranked[:top_k]
```

### 6. Query Rewriting Strategies

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate


class QueryRewriter:
    """
    Transforms a user query to improve retrieval recall.

    Available strategies:
        hyde         : Generate a hypothetical answer, embed it
        multi_query  : Generate N query variants, retrieve for each, merge
        step_back    : Rewrite as a higher-level, more general question
        decompose    : Split complex query into sub-questions
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        self.llm = ChatOpenAI(model=model, temperature=0)

    def hyde(self, query: str) -> str:
        """
        Hypothetical Document Embeddings (HyDE).
        Generate a plausible answer, then embed THAT instead of the query.
        The embedding space of a fake-but-plausible answer is closer to
        real answers than the embedding of the question itself.
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Write a detailed, factual-sounding passage that would be "
                       "the ideal answer to the following question. "
                       "Do not indicate uncertainty. Be specific and informative."),
            ("human", "{query}"),
        ])
        chain = prompt | self.llm
        return chain.invoke({"query": query}).content

    def multi_query(self, query: str, n: int = 3) -> List[str]:
        """Generate N semantically diverse paraphrases of the query."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"Generate {n} different versions of the following question "
                       "that capture the same information need from different angles. "
                       "Output only the questions, one per line, no numbering."),
            ("human", "{query}"),
        ])
        chain = prompt | self.llm
        result = chain.invoke({"query": query}).content
        variants = [line.strip() for line in result.strip().split("\n") if line.strip()]
        return [query] + variants[:n]  # always include original

    def step_back(self, query: str) -> str:
        """Rewrite as a broader, more general question."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Rewrite the following specific question as a more general, "
                       "higher-level question that would retrieve background knowledge "
                       "useful for answering the original. Output only the rewritten question."),
            ("human", "{query}"),
        ])
        chain = prompt | self.llm
        return chain.invoke({"query": query}).content

    def decompose(self, query: str) -> List[str]:
        """Decompose a complex query into atomic sub-questions."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Decompose the following complex question into simpler, "
                       "independent sub-questions that together cover the full question. "
                       "Output only the sub-questions, one per line."),
            ("human", "{query}"),
        ])
        chain = prompt | self.llm
        result = chain.invoke({"query": query}).content
        return [line.strip() for line in result.strip().split("\n") if line.strip()]
```

### 7. Generation with Citations

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate


RAG_SYSTEM_PROMPT = """You are a knowledgeable assistant. Answer the user's question \
using ONLY the provided context passages. 

Rules:
- Cite each claim with [n] where n is the passage number (1-indexed).
- If the context does not contain enough information, say so explicitly.
- Do not use prior knowledge not present in the context.
- Be concise but complete.

Context passages:
{context}
"""


def format_context(chunks: List[Tuple[Document, float]]) -> str:
    """Format retrieved chunks with numbered citations."""
    parts = []
    for i, (doc, score) in enumerate(chunks, start=1):
        source = doc.metadata.get("source", "unknown")
        chunk_id = doc.metadata.get("chunk_id", "?")
        parts.append(
            f"[{i}] (source: {source}, chunk: {chunk_id}, score: {score:.3f})\n"
            f"{doc.page_content.strip()}"
        )
    return "\n\n".join(parts)


def generate_answer(
    query: str,
    retrieved_chunks: List[Tuple[Document, float]],
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Generate a grounded answer with inline citations."""
    llm = ChatOpenAI(model=model, temperature=temperature)

    context = format_context(retrieved_chunks)
    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human", "{query}"),
    ])

    chain = prompt | llm
    answer = chain.invoke({"context": context, "query": query}).content

    return {
        "answer": answer,
        "sources": [
            {
                "index": i + 1,
                "source": doc.metadata.get("source"),
                "chunk_id": doc.metadata.get("chunk_id"),
                "score": score,
                "text": doc.page_content[:200] + "...",
            }
            for i, (doc, score) in enumerate(retrieved_chunks)
        ],
    }
```

### 8. Full Pipeline Orchestrator

```python
class RAGPipeline:
    """
    Full production RAG pipeline combining:
        - Hybrid retrieval (dense + BM25)
        - Query rewriting (HyDE or multi-query)
        - Cross-encoder reranking
        - Citation-grounded generation
    """

    def __init__(
        self,
        vectorstore: Chroma,
        bm25_index: BM25Index,
        reranker: Optional[Reranker] = None,
        query_rewriter: Optional[QueryRewriter] = None,
        generation_model: str = "gpt-4o-mini",
        retrieval_top_k: int = 40,
        rerank_top_k: int = 5,
        query_strategy: str = "multi_query",  # none | hyde | multi_query | step_back
    ):
        self.retriever = HybridRetriever(
            vectorstore, bm25_index, dense_top_k=retrieval_top_k
        )
        self.reranker = reranker
        self.query_rewriter = query_rewriter
        self.generation_model = generation_model
        self.rerank_top_k = rerank_top_k
        self.query_strategy = query_strategy

    def _rewrite_query(self, query: str) -> List[str]:
        if not self.query_rewriter or self.query_strategy == "none":
            return [query]
        if self.query_strategy == "hyde":
            hypo = self.query_rewriter.hyde(query)
            return [hypo]  # embed the hypothetical doc, not the query
        if self.query_strategy == "multi_query":
            return self.query_rewriter.multi_query(query, n=3)
        if self.query_strategy == "step_back":
            broader = self.query_rewriter.step_back(query)
            return [query, broader]
        return [query]

    def _retrieve_and_merge(
        self, queries: List[str], top_k: int
    ) -> List[Tuple[Document, float]]:
        """Run retrieval for each query variant and merge with RRF."""
        all_ranked_lists = []
        for q in queries:
            results = self.retriever.search(q, top_k=top_k)
            all_ranked_lists.append(results)

        if len(all_ranked_lists) == 1:
            return all_ranked_lists[0]
        return reciprocal_rank_fusion(all_ranked_lists)

    def query(self, user_query: str) -> Dict[str, Any]:
        """End-to-end RAG query."""
        # Step 1: Query rewriting
        query_variants = self._rewrite_query(user_query)

        # Step 2: Hybrid retrieval + RRF over query variants
        candidates = self._retrieve_and_merge(
            query_variants, top_k=40
        )

        # Step 3: Reranking
        if self.reranker:
            final_chunks = self.reranker.rerank(
                user_query, candidates, top_k=self.rerank_top_k
            )
        else:
            final_chunks = candidates[: self.rerank_top_k]

        # Step 4: Generation
        result = generate_answer(
            user_query, final_chunks, model=self.generation_model
        )
        result["query_variants"] = query_variants
        result["num_candidates"] = len(candidates)
        return result


# Example usage
if __name__ == "__main__":
    # Build pipeline (one-time setup)
    docs = load_documents("./data/")
    chunks = chunk_documents(docs, chunk_size=512, strategy="recursive")
    vectorstore = build_vector_store(chunks)
    bm25 = BM25Index(chunks)
    reranker = Reranker(backend="cohere")
    rewriter = QueryRewriter()

    pipeline = RAGPipeline(
        vectorstore=vectorstore,
        bm25_index=bm25,
        reranker=reranker,
        query_rewriter=rewriter,
        query_strategy="multi_query",
    )

    result = pipeline.query("How does the attention mechanism work in transformers?")
    print(result["answer"])
    for src in result["sources"]:
        print(f"  [{src['index']}] {src['source']} — score {src['score']:.3f}")
```

### 9. RAGAS Evaluation

```python
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
)
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI


def evaluate_rag_pipeline(
    pipeline: RAGPipeline,
    eval_questions: List[str],
    ground_truths: List[str],
) -> Dict[str, float]:
    """
    Run RAGAS evaluation on a RAG pipeline.

    Args:
        pipeline: RAGPipeline instance
        eval_questions: List of test questions
        ground_truths: Corresponding ground truth answers

    Returns:
        Dict of metric_name -> score (0-1, higher is better)
    """
    rows = []
    for question, ground_truth in zip(eval_questions, ground_truths):
        result = pipeline.query(question)
        rows.append({
            "question": question,
            "answer": result["answer"],
            "contexts": [src["text"] for src in result["sources"]],
            "ground_truth": ground_truth,
        })

    dataset = Dataset.from_list(rows)
    llm_wrapper = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))

    scores = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
            answer_correctness,
        ],
        llm=llm_wrapper,
    )

    return {
        "faithfulness": scores["faithfulness"],
        "answer_relevancy": scores["answer_relevancy"],
        "context_precision": scores["context_precision"],
        "context_recall": scores["context_recall"],
        "answer_correctness": scores["answer_correctness"],
    }


# Minimal test dataset example
EVAL_QUESTIONS = [
    "What is the transformer architecture?",
    "How does backpropagation work?",
    "What is the vanishing gradient problem?",
]

GROUND_TRUTHS = [
    "The transformer uses self-attention to relate positions in a sequence ...",
    "Backpropagation computes gradients via the chain rule ...",
    "Vanishing gradients occur when gradients shrink exponentially through layers ...",
]
```

---

## Diagrams

### Pipeline Overview

The following diagram shows the complete data flow from raw documents through ingestion (chunking, embedding, indexing) to retrieval (hybrid search, reranking) and generation with citations:

![RAG Pipeline with Reranking](../../assets/part6-rag-pipeline.svg)

**Reading the diagram:**
- **Blue (left):** Ingestion — documents are chunked, embedded, and stored in a vector DB. In parallel, a BM25 inverted index is built.
- **Green (centre):** Retrieval — the user query is rewritten, then both the dense index and BM25 index are searched. RRF merges the ranked lists. A cross-encoder reranker scores the top-N candidates.
- **Orange (right):** Generation — the LLM receives the original query plus the top-k reranked chunks as context and produces an answer with inline citations.

### Chunking Strategies

The following diagram contrasts the five most common chunking strategies:

![Chunking Strategies](../../assets/part6-chunking-strategies.svg)

### Hierarchical Retrieval

For multi-level document structures (e.g., book → chapter → section → paragraph), a hierarchical index improves precision by routing queries to the right level:

![Hierarchical Retrieval](../../assets/retrieval_hierarchical.svg)

---

## Best Practices & How to Improve

This section is the core optimisation reference. Each subsection explains the problem it solves, the mechanism, and production guidance.

---

### A. Chunking Strategies

The chunking strategy is the single most consequential early decision in a RAG system. Poor chunking cannot be compensated by better retrieval or a stronger LLM.

#### Comprehensive Comparison Table

| Strategy | Typical Size | Overlap | Pros | Cons | When to Use |
|---|---|---|---|---|---|
| **Fixed-size** | 256–1024 chars | 10–20 % of chunk | Simple, fast, predictable | Splits sentences/concepts mid-way | Homogeneous plain text; baseline |
| **Sentence** | 2–5 sentences | 0–1 sentence | Preserves complete thoughts | Variable length (GPU batching inefficiency) | Prose, articles, FAQs |
| **Recursive** | 256–1024 tokens | 10–15 % | Respects document structure (\n\n → \n → space) | Needs separator tuning per doc type | Code, Markdown, structured docs |
| **Semantic** | Variable (50–2000 tokens) | None (boundary-based) | Topically coherent; best RAG quality | Expensive (needs embedding model); slow indexing | Mixed-topic long docs |
| **Small-to-big** | Child: 100–300, Parent: 500–2000 | None | High precision retrieval + full context returned | More complex storage (docstore + vectorstore) | Long documents with repeated sub-themes |
| **RAPTOR** | Recursive summaries at each level | None | Supports global (summary) and local (detail) queries | Very expensive; LLM needed for summarisation | Entire books, knowledge bases needing multi-granularity queries |

#### Fixed-Size Chunking

The simplest approach: split every N characters (or tokens) with an M-character overlap.

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
```

**Overlap is critical.** Without overlap, a query matching text that straddles a boundary will find neither chunk fully informative. The overlap window ensures the boundary context appears in both adjacent chunks.

**Rule of thumb:** overlap = 10–20 % of chunk size. For chunk_size=512, use overlap=50–100.

#### Semantic Chunking

Split at topic boundaries detected by embedding similarity drops.

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

splitter = SemanticChunker(
    embeddings=OpenAIEmbeddings(),
    breakpoint_threshold_type="percentile",  # or "standard_deviation", "interquartile"
    breakpoint_threshold_amount=95,          # 95th percentile cosine drop = new chunk
)
```

Algorithm:
1. Split text into sentences.
2. Embed each sentence.
3. Compute consecutive cosine similarity.
4. Place a boundary wherever similarity drops below the threshold.

Quality gain: +5–10 % on context precision vs. fixed-size (empirical across enterprise RAG deployments). Cost: ~1× the document size in embedding tokens during indexing.

#### RAPTOR (Recursive Abstractive Processing)

RAPTOR builds a **tree of summaries**:

1. Embed leaf chunks.
2. Cluster them (Gaussian Mixture Model).
3. Summarise each cluster with an LLM → new "summary node".
4. Repeat recursively until a single root summary.

At query time, search all levels. This allows:
- **Local queries** ("What was the sample size in study 3?") → answered by leaf chunks.
- **Global queries** ("What is the overall conclusion of this report?") → answered by summary nodes.

Best suited to books, technical manuals, and corpora requiring multi-granularity retrieval. Indexing cost: O(N log N) LLM calls. Not suitable for real-time or low-latency indexing.

---

### B. Hybrid Search

Dense retrieval excels at semantic matching but fails on **exact keyword queries** (product codes, person names, version numbers). BM25 excels at exact matching but misses synonyms and paraphrases. Combining them is almost always better than either alone.

**Empirical gains (from production RAG benchmarks):**
- Dense-only Recall@10: ~72 %
- BM25-only Recall@10: ~65 %
- Hybrid (RRF): ~82–87 % (+10–15 % over dense alone)

#### Tuning Alpha in Linear Fusion

When using `α · dense + (1-α) · bm25`:

| Domain | Recommended α | Reason |
|---|---|---|
| General Q&A, Wikipedia | 0.5–0.6 | Balanced semantic + lexical need |
| Legal / medical documents | 0.3–0.4 | Precise terminology critical; BM25 more important |
| Code search | 0.2–0.4 | Function names, symbols are exact-match critical |
| Conversational Q&A | 0.7–0.8 | High paraphrase variance; dense dominates |
| Product catalogues | 0.3–0.5 | SKUs and model numbers need exact matching |

Use a held-out validation set (50–200 question-answer pairs) and grid-search α ∈ {0.2, 0.3, …, 0.8} maximising Recall@k.

#### RRF vs. Linear Fusion — When to Choose

- **RRF** is robust with no normalisation required. Prefer when score distributions differ wildly between systems (e.g., BM25 scores in [0, 20] vs. cosine in [-1, 1]).
- **Linear fusion** is slightly better when you have a validation set and can tune α precisely. Normalise scores to [0, 1] first.
- **RRF + normalisation** is overkill; just use RRF.

---

### C. Reranking

Reranking is the highest-ROI single optimisation in RAG. A cross-encoder that sees both query and document together can exploit fine-grained lexical interactions invisible to bi-encoders.

**Typical gains:**
- Dense retrieval + no reranking: MRR@5 ≈ 0.55
- Dense retrieval + cross-encoder reranking: MRR@5 ≈ 0.65–0.70 (+15–25 %)
- Hybrid + reranking: MRR@5 ≈ 0.72–0.78

#### Bi-Encoder vs. Cross-Encoder

| Property | Bi-Encoder | Cross-Encoder |
|---|---|---|
| Input | Query alone; doc alone | [Query, Doc] pair jointly |
| Encoding | Independent | Joint attention |
| Offline indexing | Yes (pre-compute doc embeddings) | No |
| Latency | O(1) lookup in ANN index | O(k) forward passes at query time |
| Quality | Good (retrieval stage) | Excellent (reranking stage) |
| Use case | First-stage retrieval (k=40–200) | Second-stage reranking (k=5–20) |

#### Popular Reranker Models

| Model | Size | Speed | BEIR Score | Notes |
|---|---|---|---|---|
| cohere-rerank-3.5 | API | ~300 ms/50 docs | ~56 | Best quality API option |
| BAAI/bge-reranker-v2-m3 | 568M | ~100 ms/50 docs locally | ~55.7 | Best open-source overall |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 22M | ~15 ms/50 docs | ~46 | Fast, good for latency-constrained |
| Jina Reranker v2 | 137M | ~50 ms/50 docs | ~52 | Good multilingual |

**Reranking budget rule:** retrieve `min(200, 5 × final_k)` candidates, rerank to `final_k`. For final_k=5, retrieve 25–50 candidates.

#### When NOT to Rerank

- Sub-100 ms latency requirement and no GPU available.
- Corpus is very small (<1 000 documents) — retrieval quality is already near-perfect.
- Queries are highly structured/formulaic (SQL-like) — BM25 alone may suffice.

---

### D. Query Transforms

#### HyDE (Hypothetical Document Embeddings)

**Problem:** The embedding of a question lives in a different space from the embedding of its answer. "What causes transformer attention to scale poorly?" is semantically far from "Self-attention has O(n²) complexity because each token attends to every other token."

**Solution:** Use an LLM to generate a hypothetical answer. Embed that answer. The embedding of a plausible answer is much closer to real answer embeddings in the vector space.

**Gain:** +5–12 % Recall@10 on open-domain QA benchmarks. Most effective when queries are short and answers are long.

**Risk:** The hypothetical answer may introduce false premises. Mitigate by retrieving on the hypothetical embedding but passing the original query to the LLM for generation.

#### Multi-Query Retrieval

Generate N paraphrases of the query, retrieve independently for each, merge results with RRF.

**Gain:** +4–8 % Recall@10. Especially effective for ambiguous queries where different formulations retrieve non-overlapping relevant chunks.

**Cost:** N × retrieval cost. With N=3, this is 3× retrieval latency (can be parallelised). Typical N = 3–5.

#### Step-Back Prompting

Before retrieving specific facts, retrieve background knowledge by asking a more general version of the question. Then combine general background + specific details in the final prompt.

Example:
- Original: "What was Einstein's position at the Institute for Advanced Study in 1940?"
- Step-back: "What is the Institute for Advanced Study and who are its prominent members?"

Both results are combined in the final context. Gains +8–10 % on multi-hop reasoning questions.

#### Query Decomposition

For complex questions requiring multi-hop reasoning, decompose into sub-questions, answer each independently, then synthesise.

```
Complex: "Compare the energy efficiency of LSTM and Transformer architectures for sequence lengths under 100"
Sub-1:   "What is the computational complexity of LSTM per token?"
Sub-2:   "What is the computational complexity of Transformer self-attention?"
Sub-3:   "At what sequence length does Transformer complexity match LSTM?"
```

---

### E. GraphRAG

Standard RAG over a flat document corpus answers **local queries** well ("What did the report say about Q3 revenue?") but fails on **global queries** ("What are the main themes across all customer feedback?"). GraphRAG addresses this with knowledge graph construction.

#### Knowledge Graph Construction

```python
# High-level schema (using LLM extraction)
# Entity: {name, type, description}
# Relationship: {source_entity, target_entity, relation_type, description}

ENTITY_EXTRACTION_PROMPT = """
Given the following text, extract all entities (people, organisations, concepts, 
technologies) and the relationships between them. 

Output as JSON:
{
  "entities": [{"name": "...", "type": "...", "description": "..."}],
  "relationships": [{"source": "...", "target": "...", "relation": "...", "description": "..."}]
}

Text: {text}
"""
```

#### Community Detection

After building the graph:
1. Run **Leiden algorithm** (community detection) to find clusters of closely related entities.
2. Generate a **community summary** for each cluster using an LLM.
3. Store community summaries at multiple granularity levels.

#### Query Routing

| Query type | Route | Mechanism |
|---|---|---|
| Local ("what did X say about Y?") | Entity subgraph + text chunks | Find entity nodes, traverse edges, retrieve associated chunks |
| Global ("what are the main themes?") | Community summaries | Map-reduce over community summaries at appropriate level |
| Hybrid | Both | Combine entity retrieval and summary retrieval |

**When to use GraphRAG:**
- Large, interconnected corpora (>1 000 documents)
- Need to answer questions about relationships between entities
- Require thematic or global summarisation
- Analytical Q&A (e.g., research reports, financial filings)

**Cost:** Indexing is expensive (1–3 LLM calls per chunk for extraction + community summarisation). Query time is similar to standard RAG. Microsoft's production implementation costs ~$20–$50 per million tokens indexed.

---

### F. Agentic and Hierarchical Retrieval

#### Self-RAG

Self-RAG (Asai et al. 2023) trains a model to decide *when* to retrieve and *whether retrieved passages are relevant*. The model generates special reflection tokens:

- `[Retrieve]` — the model requests a retrieval call mid-generation.
- `[Relevant]` / `[Irrelevant]` — scores each retrieved passage.
- `[Fully supported]` / `[Partially supported]` / `[No support]` — self-verifies each generated sentence.

This allows dynamic retrieval (only retrieve when needed) and reduces hallucination by explicit self-verification. Requires fine-tuning; not suitable for off-the-shelf deployment.

#### CRAG (Corrective RAG)

CRAG adds a **relevance evaluator** that assesses retrieval quality and triggers corrective actions:

1. Retrieve documents.
2. Classify each as **Correct / Incorrect / Ambiguous** using a lightweight scorer.
3. If **Correct**: proceed to generation.
4. If **Incorrect**: discard and issue a web search for fresh information.
5. If **Ambiguous**: use both retrieved docs and web search, decompose into knowledge strips, filter, recompose.

**Gain over naive RAG:** +10–20 % on TriviaQA, PopQA, and WebQ benchmarks.

#### Adaptive RAG

Classifies incoming queries by complexity and routes them:

```
Simple factual query    → Direct retrieval → Generate
Multi-hop query         → Iterative retrieval → Generate
Aggregation query       → GraphRAG or MapReduce
No retrieval needed     → Direct LLM generation (parametric)
```

The classifier is typically a small fine-tuned model (BERT-sized) trained on labelled query-complexity data.

#### Multi-Hop Iterative Retrieval

For questions requiring chaining evidence:

```
Q: "Which country was the birthplace of the inventor of the transformer architecture?"

Hop 1: "Who invented the transformer architecture?" → Ashish Vaswani (and co-authors at Google)
Hop 2: "Where was Ashish Vaswani born?" → India

Answer: India
```

Implementation: after each retrieval + partial answer, use the partial answer as the query for the next retrieval hop. Continue until the stopping condition is met (max hops reached or confidence threshold achieved).

---

### G. Evaluation Metrics (RAGAS Deep Dive)

RAGAS provides an LLM-as-judge evaluation framework requiring no human labelling beyond ground-truth answers.

| Metric | Range | What it catches | Typical baseline | After optimisation |
|---|---|---|---|---|
| Faithfulness | 0–1 | Hallucinations (claims not in context) | 0.65–0.75 | 0.85–0.95 |
| Answer Relevancy | 0–1 | Off-topic responses | 0.75–0.80 | 0.88–0.95 |
| Context Precision | 0–1 | Noisy chunks (irrelevant retrieved docs) | 0.55–0.65 | 0.75–0.90 |
| Context Recall | 0–1 | Missing evidence (relevant docs not retrieved) | 0.65–0.75 | 0.80–0.92 |
| Answer Correctness | 0–1 | Factual accuracy vs. ground truth | 0.55–0.70 | 0.75–0.88 |

**Interpreting low scores:**

| Low on... | Root cause | Fix |
|---|---|---|
| Faithfulness | LLM ignoring context / hallucinating | Stronger system prompt; temperature → 0; RAG-aware fine-tuning |
| Answer Relevancy | Query ambiguity; off-topic LLM tangents | Query rewriting; stricter system prompt |
| Context Precision | Too many chunks retrieved; reranking too loose | Reduce top_k; add reranker; tighten similarity threshold |
| Context Recall | Relevant chunks missing from index | Better chunking; hybrid search; check coverage |
| Answer Correctness | Factual errors despite context | Check if ground truth in corpus; test chunk boundaries |

**Building your evaluation set:** Create 100–500 (question, ground truth) pairs by:
1. Sampling random chunks.
2. Generating questions from them with an LLM.
3. Using the source chunk text as the ground truth answer.

This is called **synthetic evaluation** and scales without human annotation.

---

### H. Latency and Cost Optimisation

| Technique | Latency savings | Cost savings | Notes |
|---|---|---|---|
| **Semantic caching** | 50–90 % on cache hits | 50–90 % | Cache (query_embedding, answer) pairs; threshold ~0.97 cosine |
| **Async parallel retrieval** | 30–60 % | 0 % | Run dense + BM25 + rewrite concurrently (asyncio) |
| **Chunk compression** | 10–20 % generation speedup | 10–20 % | Summarise retrieved chunks before injection; loses detail |
| **Context compression** | 40–60 % context reduction | 40–60 % | Extract only relevant sentences from chunks (LLMLingua) |
| **Smaller reranker** | 3–5× vs. large cross-encoder | 0 % | MiniLM (22M) vs. BGE-large (560M); small loses ~4 % MRR |
| **Reduce top_k** | Linear with k | Linear with k | Diminishing returns beyond k=5 for most queries |
| **Embedding caching** | Large for repeated queries | Large | Cache embedding of frequent queries in Redis |
| **Quantised embeddings** | 2–4× index memory | Storage cost | Binary quantisation in Qdrant; ~2 % recall loss |

#### Semantic Cache Implementation

```python
import hashlib
from typing import Optional
import numpy as np


class SemanticCache:
    """
    Cache RAG answers by query embedding similarity.
    Returns a cached answer if a semantically similar query was seen.
    """

    def __init__(self, embedder, threshold: float = 0.97, max_size: int = 10_000):
        self.embedder = embedder
        self.threshold = threshold
        self.entries: List[Dict] = []  # [{embedding, answer, sources}]
        self.max_size = max_size

    def get(self, query: str) -> Optional[Dict]:
        if not self.entries:
            return None
        q_emb = np.array(self.embedder.embed_query(query))
        for entry in self.entries:
            cos_sim = np.dot(q_emb, entry["embedding"]) / (
                np.linalg.norm(q_emb) * np.linalg.norm(entry["embedding"])
            )
            if cos_sim >= self.threshold:
                return entry["result"]
        return None

    def set(self, query: str, result: Dict):
        q_emb = np.array(self.embedder.embed_query(query))
        self.entries.append({"embedding": q_emb, "result": result})
        if len(self.entries) > self.max_size:
            self.entries.pop(0)  # FIFO eviction
```

#### LLMLingua Context Compression

```python
# pip install llmlingua
from llmlingua import PromptCompressor

compressor = PromptCompressor(
    model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
    use_llmlingua2=True,
    device_map="cpu",
)

def compress_context(chunks: List[str], query: str, ratio: float = 0.5) -> str:
    """Compress retrieved chunks to ratio fraction of original tokens."""
    combined = "\n\n".join(chunks)
    result = compressor.compress_prompt(
        combined,
        instruction=query,
        ratio=ratio,
    )
    return result["compressed_prompt"]
```

---

### I. Naive RAG vs. Optimised RAG — Before/After Comparison

| Dimension | Naive RAG | Optimised RAG | Delta |
|---|---|---|---|
| **Architecture** | Embed → cosine top-5 → generate | Hybrid retrieval → query rewrite → rerank → compress → generate | — |
| **Chunking** | Fixed 512 chars, no overlap | Recursive 512 tokens, 64 overlap + parent-doc fallback | — |
| **Retrieval** | Dense only (cosine k=5) | Dense + BM25 (RRF), k=40 then rerank to k=5 | — |
| **Faithfulness** | 0.68 | 0.91 | +34 % |
| **Answer Relevancy** | 0.77 | 0.93 | +21 % |
| **Context Precision** | 0.55 | 0.82 | +49 % |
| **Context Recall** | 0.66 | 0.87 | +32 % |
| **P50 Latency** | 1.2 s | 1.8 s (no cache) / 0.4 s (with cache) | +50 % / -67 % |
| **Cost per query** | $0.0015 | $0.0040 (no cache) / $0.0008 (with cache) | +167 % / -47 % |
| **Hallucination rate** | ~18 % | ~4 % | -78 % |

*Numbers are representative across 3–5 production RAG deployments; exact figures vary by domain and corpus.*

---

### J. Decision Tree: Which Optimisation to Apply First

```
Is Recall@10 < 0.75?
├── YES → Add hybrid search (BM25 + dense, RRF)
│         Still low? → Add query rewriting (multi-query)
│         Still low? → Check chunking (semantic chunker, reduce chunk size)
│         Still low? → Verify corpus coverage (is the answer even in the corpus?)
└── NO
    Is Context Precision < 0.75? (too many irrelevant chunks retrieved)
    ├── YES → Add cross-encoder reranker
    │         Still low? → Reduce retrieval k; tighten reranker threshold
    └── NO
        Is Faithfulness < 0.85? (LLM not grounding in context)
        ├── YES → Harden system prompt ("only use provided context")
        │         Still low? → RAG-specific fine-tuning; lower temperature
        └── NO
            Is Answer Correctness < 0.80? (factually wrong despite good retrieval)
            ├── YES → Check chunk boundaries (are answers split across chunks?)
            │         Try larger chunk size or parent-doc retriever
            └── NO
                Latency > SLA?
                ├── YES → Add semantic cache; async retrieval; smaller model
                └── NO → System is well-optimised. Measure cost and iterate.
```

---

## Common Pitfalls & Debugging

### 1. The "Lost in the Middle" Problem

**Symptom:** High context recall (relevant chunks are retrieved) but low faithfulness (LLM ignores them).

**Cause:** When k > 5 chunks are injected, LLMs pay less attention to chunks in the middle of the context window (Liu et al. 2023). The first and last chunks receive disproportionate attention.

**Fix:**
- Reduce k to 3–5.
- Place the most relevant chunk **first** in the context (reranker score = order them descending).
- Use "lost in the middle" mitigations: repeat the most important chunk at the end of the context.

### 2. Chunk Boundary Fragmentation

**Symptom:** Context Recall is high but answers are incomplete or inconsistent.

**Cause:** An answer requires a sentence from chunk N and a sentence from chunk N+1, but they are retrieved in different queries or only one is in the top-k.

**Fix:** Increase overlap (up to 25 % of chunk size). Use sentence-aware splitting. Try the parent-document retriever.

### 3. Embedding Model Mismatch

**Symptom:** Dense retrieval precision collapses after updating the embedding model.

**Cause:** Embeddings in the index were generated with model-v1, but query embeddings now use model-v2. The vector spaces are incompatible.

**Fix:** Always re-index the entire corpus when changing the embedding model. Never mix embeddings from different models in the same index. Pin the embedding model version in your config.

### 4. BM25 Vocabulary Drift

**Symptom:** BM25 scores are consistently near-zero for recent queries.

**Cause:** New terminology in queries doesn't appear in the BM25 vocabulary (built at indexing time).

**Fix:** Rebuild the BM25 index regularly (nightly or weekly depending on corpus update frequency). This is a non-issue if using a managed service like Elasticsearch which updates incrementally.

### 5. Stale Vector Index

**Symptom:** New documents are not retrieved.

**Fix:** Implement an incremental indexing pipeline. On document update:
1. Delete old chunk embeddings from the vector store.
2. Re-chunk the updated document.
3. Re-embed and upsert.
4. Rebuild BM25 index or update incrementally.

Use document-level version hashing to detect changes.

### 6. Long Document With No Dense Hit

**Symptom:** Very long PDF (100+ pages) consistently yields low recall.

**Cause:** The document's key facts are spread across many pages; no single chunk is a strong semantic match.

**Fix:** Use RAPTOR or hierarchical summarisation. Also try increasing chunk size or using a coarser chunking pass that creates section-level chunks alongside paragraph-level chunks (multi-granularity index).

### 7. Query Too Short / Terse

**Symptom:** Single-word or two-word queries retrieve irrelevant chunks.

**Cause:** Embeddings of very short strings are noisy; BM25 IDF breaks down.

**Fix:** Apply query expansion (HyDE or step-back prompting). Set a minimum query length threshold; if below 5 words, force query expansion.

### 8. Retrieval Diversity Collapse

**Symptom:** Multiple retrieved chunks say the same thing (near-duplicate passages).

**Cause:** The corpus has many similar chunks; dense retrieval clusters around the most common embedding centroid.

**Fix:** Apply **Maximal Marginal Relevance (MMR)** retrieval which balances relevance and diversity:

```python
results = vectorstore.max_marginal_relevance_search(
    query, k=5, fetch_k=50, lambda_mult=0.5
    # lambda_mult=1.0 is pure relevance, 0.0 is pure diversity
)
```

---

## 2026 State of the Art

### Long-Context Models vs. RAG: The Ongoing Debate

Models with 1M+ token context windows (Gemini 1.5 Pro, Claude 3.5, GPT-4o with 128k) have reignited the debate: *why not just stuff the whole corpus into the context?*

**Arguments for long-context over RAG:**

- Simpler architecture: no chunking, indexing, retrieval infrastructure.
- No recall ceiling: no "document not found" failure mode.
- Better cross-document reasoning: model sees everything simultaneously.

**Arguments for RAG over long-context:**

- **Cost:** Gemini 1.5 Pro at 1M tokens per query costs ~$3.50 per query vs. ~$0.004 for a well-optimised RAG pipeline — a 1 000× cost difference at scale.
- **Latency:** TTFT (time to first token) scales with context length. At 1M tokens, TTFT can exceed 30 seconds.
- **"Lost in the middle" still applies** even at 1M tokens, just at larger scales.
- **Privacy:** Stuffing an entire internal knowledge base into every query context may violate data governance constraints.
- **Dynamic knowledge:** RAG supports real-time updates; model context is static per-call.

**Emerging synthesis (2025–2026):** The "RAG-or-long-context" framing is being replaced by **"RAG + long context"**:

1. Use RAG to narrow to the top-20–50 relevant chunks.
2. Pass those 20–50 chunks (still 10–50k tokens) into a 128k+ context window model.
3. The model can reason across all retrieved chunks simultaneously without the cost of full-corpus ingestion.

### Multimodal RAG

Images, tables, charts, and diagrams carry significant information not captured in text OCR alone. Multimodal RAG addresses this via two architectures:

**Architecture 1: Caption + Text Index**
- Generate LLM captions for images and tables at indexing time.
- Store captions alongside text chunks.
- Retrieve captions just like text.

**Architecture 2: Multimodal Embedding**
- Use a multimodal embedding model (CLIP, OpenCLIP, ColPali) to embed images directly.
- Query with text; retrieve images by cross-modal similarity.
- Pass retrieved images directly to a vision-language model.

ColPali (2024) introduced **late interaction over image patches**, achieving state-of-the-art retrieval on document-heavy benchmarks (DocVQA, TAT-QA) without any OCR. Each image is represented as a grid of patch embeddings; query tokens interact with all patch embeddings via MaxSim:

```
score(q, d_img) = Σ_{t ∈ q} max_{p ∈ d_img} sim(E_t, E_p)
```

### Streaming RAG

Traditional RAG waits for retrieval to complete before starting generation. Streaming RAG pipelines tokens to the user as soon as retrieval completes:

```python
import asyncio
from langchain_openai import ChatOpenAI

async def stream_rag(pipeline: RAGPipeline, query: str):
    """Stream tokens to the user as they are generated."""
    # Retrieval runs synchronously (blocking is acceptable; it's fast)
    result = pipeline.query(query)  # ~200-400 ms for retrieval
    context = format_context(result["chunks"])

    llm = ChatOpenAI(model="gpt-4o-mini", streaming=True)
    prompt = build_prompt(query, context)

    # Stream generation tokens
    async for chunk in llm.astream(prompt):
        yield chunk.content
```

This reduces **perceived latency** (user sees first tokens sooner) even if total latency is unchanged.

### Notable 2025–2026 Advances

| Development | Impact |
|---|---|
| ColPali / ColQwen2 | Multimodal document RAG without OCR, SOTA on DocVQA |
| LLMLingua-2 | 2–5× context compression with < 3 % quality loss |
| RAPTOR adoption | Now available in LangChain and LlamaIndex as first-class retrievers |
| Qdrant Sparse+Dense | Native hybrid search without external BM25; single API call |
| GraphRAG (Microsoft) | Open-sourced; now supports incremental indexing |
| Self-RAG-2 / CRAG-2 | Improved reflection tokens; 3–5 % further gains on open-domain QA |
| Contextual Retrieval (Anthropic) | Prepending document-level context to each chunk before embedding; +35–49 % recall improvement reported by Anthropic on their benchmark |

---

## Hands-On Exercise

### Exercise 1: Benchmark Chunking Strategies (1 hour)

**Objective:** Measure the impact of chunking strategy on RAG quality.

1. Take a 100-page PDF (e.g., a technical manual or research paper).
2. Chunk it using fixed-size (512, no overlap), fixed-size (512, 64 overlap), recursive, and semantic strategies.
3. Create a 30-question evaluation set from the document using an LLM.
4. Run RAGAS evaluation for each chunking strategy.
5. Plot Context Recall vs. Context Precision for each strategy.

**Expected outcome:** Recursive ≥ fixed+overlap > fixed-no-overlap. Semantic often best on Context Precision.

### Exercise 2: Hybrid Search A/B Test (45 minutes)

**Objective:** Quantify the recall gain from adding BM25 to dense retrieval.

1. Build two retrievers: dense-only and hybrid (RRF).
2. Use the same 30 questions from Exercise 1.
3. Compute Recall@5 and Recall@10 for each.
4. Identify the query types where hybrid wins most (hint: exact-match keywords).

**Expected outcome:** Hybrid adds +8–15 % Recall@10 on queries containing specific technical terms, product names, or version numbers.

### Exercise 3: Reranking Impact (30 minutes)

**Objective:** Measure MRR improvement from cross-encoder reranking.

1. Using the hybrid retriever from Exercise 2, retrieve k=20 candidates.
2. Measure MRR@5 without reranking (take top-5 by RRF score).
3. Apply `BAAI/bge-reranker-v2-m3` to rerank.
4. Measure MRR@5 after reranking.
5. Compute latency overhead (median reranking time per query).

**Expected outcome:** +10–25 % MRR@5 improvement; ~50–150 ms latency overhead on CPU.

### Exercise 4: End-to-End RAGAS Dashboard (2 hours)

**Objective:** Build a monitoring dashboard for your RAG pipeline.

1. Instrument your RAGPipeline to log: query, retrieved chunks (with scores), answer, latency, model used.
2. Run 50 queries through the pipeline.
3. Compute all 5 RAGAS metrics.
4. Build a simple CSV report: `question, faithfulness, answer_relevancy, context_precision, context_recall, latency_ms`.
5. Identify the 5 lowest-scoring queries and diagnose why each failed.

---

## Further Reading

| Resource | Why read it |
|---|---|
| Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) | The original RAG paper; foundational probabilistic formulation. |
| Gao et al. (2023). *Retrieval-Augmented Generation for Large Language Models: A Survey.* [arXiv:2312.10997](https://arxiv.org/abs/2312.10997) | Comprehensive survey of naive/advanced/modular RAG; great taxonomy. |
| Edge et al. (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarisation.* [arXiv:2404.16130](https://arxiv.org/abs/2404.16130) | Microsoft GraphRAG paper; community detection + global query support. |
| Es et al. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* [arXiv:2309.15217](https://arxiv.org/abs/2309.15217) | RAGAS metrics paper; defines faithfulness, answer relevancy, context precision/recall. |
| Asai et al. (2023). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* [arXiv:2310.11511](https://arxiv.org/abs/2310.11511) | Self-RAG fine-tuning approach; best for production systems that can fine-tune. |
| Gao et al. (2022). *Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE).* [arXiv:2212.10496](https://arxiv.org/abs/2212.10496) | Hypothetical Document Embeddings; one of the most reliable query-side optimisations. |
| Shi et al. (2023). *Lost in the Middle: How Language Models Use Long Contexts.* [arXiv:2307.03172](https://arxiv.org/abs/2307.03172) | Key paper on primacy/recency bias in long contexts; motivates k reduction and ordering. |
| Faysse et al. (2024). *ColPali: Efficient Document Retrieval with Vision Language Models.* [arXiv:2407.01449](https://arxiv.org/abs/2407.01449) | Multimodal RAG via late interaction; state-of-the-art for document-heavy corpora. |
| Anthropic (2024). *Contextual Retrieval.* [Blog post](https://www.anthropic.com/news/contextual-retrieval) | Document-level context prepended to chunks before embedding; +49 % retrieval improvement. |
| LlamaIndex documentation — [Advanced RAG guide](https://docs.llamaindex.ai/en/stable/optimizing/advanced_retrieval/) | Practical implementation of parent-doc retriever, RAPTOR, and more. |

---

## Related Topics

- [Prompt Engineering](01-prompt-engineering.md) — Writing effective RAG system prompts; few-shot citation examples
- [Embeddings & Vector Search](02-embeddings-vector-search.md) — Embedding model selection, ANN algorithms, vector DB comparison
- [Agents & Tool Use](04-agents-tool-use.md) — Agentic RAG, multi-hop tool-calling, self-RAG patterns
- [Structured Outputs & Function Calling](06-structured-outputs-function-calling.md) — Extracting structured answers from RAG responses
- [Evaluating LLM Apps](07-evaluating-llm-apps.md) — RAGAS in CI/CD, regression testing, golden dataset management
- Production deployment: [Part 7 — Production LLMOps](../part-7-production-llmops/README.md) — Serving RAG at scale, semantic caching infra, observability

---

*Chapter 6.3 · Applied LLM Engineering · AI Engineer Course*
