# 6.2 Embeddings & Vector Search

> [← Part 6 index](README.md) · [Course home](../../README.md)

**TL;DR.** Embeddings are dense, fixed-length numerical vectors that encode the *meaning* of text (or images, audio, code) such that semantically similar inputs cluster together in high-dimensional space. Vector search—also called nearest-neighbor search—retrieves the most similar embeddings to a query vector, unlocking semantic search, retrieval-augmented generation (RAG), recommendation, deduplication, and clustering at scale. Contrastive learning (InfoNCE / NT-Xent loss) trains encoders to pull matching pairs together and push non-matching pairs apart. Approximate Nearest Neighbor (ANN) indexes—particularly HNSW and IVF-PQ—make billion-scale retrieval fast and memory-efficient by trading a small amount of recall for orders-of-magnitude speedup. As of mid-2026 the top general embedding models approach 0.70 MTEB average score, domain fine-tuning adds 5–15 points on in-distribution tasks, and vector databases have matured into a competitive market with managed and self-hosted options covering every deployment scenario.

---

## Definition

An **embedding** is a function `f: X → ℝᵈ` that maps an input (sentence, document, image, code snippet) to a dense real-valued vector in a fixed-dimensional space, where **geometric proximity encodes semantic similarity**.

A **vector index** is a data structure that allows efficient retrieval of the *k* vectors in a corpus that are closest to a query vector under some distance metric, without scanning every stored vector (approximate indexes) or by scanning all of them (exact/flat indexes).

Together they form the backbone of **semantic search**: instead of matching keywords, you retrieve by meaning.

Key terms you need to know:

| Term | Meaning |
|---|---|
| Embedding model | Neural encoder that produces the vector; examples: `text-embedding-3-large`, `e5-large-v2`, `nomic-embed-text-v2` |
| Vector store / vector DB | System that stores, indexes, and queries embeddings at scale |
| ANN | Approximate Nearest Neighbor — trades small recall loss for large speed gain |
| HNSW | Hierarchical Navigable Small World — graph-based ANN index |
| IVF-PQ | Inverted File + Product Quantization — cluster + compress ANN index |
| Cosine similarity | Angle-based similarity; invariant to vector magnitude |
| Dot product | Magnitude-aware similarity; used when vectors are normalized (equals cosine) |
| Bi-encoder | Two independent encoders; fast; used for retrieval |
| Cross-encoder | Query and document fed jointly; slow but more accurate; used for re-ranking |

---

## Intuition

### The Library Analogy

Imagine a library where every book's *meaning* has been compressed into a GPS coordinate in a 1536-dimensional city. Books about machine learning occupy one neighborhood; books about cooking occupy another; books about both occupy a bridge district between them. When you want "a book about Italian pasta with a machine learning twist," you don't search by title—you calculate your GPS coordinate for that concept and walk to the nearest shelf.

That GPS coordinate is your query embedding. The nearest shelf is the result of vector search.

### The Mental Model: Similarity as Proximity

Train a model so that:
- `"dog"` and `"puppy"` → vectors close together (cosine ~0.95)
- `"dog"` and `"automobile"` → vectors far apart (cosine ~0.10)
- `"bank (financial)"` and `"bank (river)"` → somewhere in between (~0.45)

The encoder learns this from millions of (question, answer) or (sentence, paraphrase) pairs during contrastive training. The geometry is not hand-designed; it *emerges* from the data.

### Bi-Encoder vs. Cross-Encoder

```
Bi-encoder (retrieval):
   query ──► encoder ──► q_vec ─────┐
                                    ├──► dot(q_vec, d_vec) → score
   doc ────► encoder ──► d_vec ─────┘

Cross-encoder (re-ranking):
   [query + doc] ──► encoder ──► CLS token ──► linear ──► score
```

Bi-encoders are fast because `d_vec` can be pre-computed and cached. Cross-encoders are more accurate but require joint encoding at query time (O(n) computation). The typical production pipeline is: **bi-encoder for top-100 retrieval → cross-encoder re-ranking for top-10**.

---

## The Math

### Contrastive Learning: InfoNCE / NT-Xent Loss

The goal is to train an encoder `f` such that similar pairs score high and dissimilar pairs score low. The **InfoNCE** loss (also called NT-Xent in SimCLR) over a mini-batch of N pairs achieves this:

```
For a batch with N positive pairs (aᵢ, pᵢ), i = 1..N
Each positive aᵢ is contrasted against 2N-2 negatives (all other examples in the batch)

L_InfoNCE = -1/N · Σᵢ log [
    exp(sim(aᵢ, pᵢ) / τ)
    ─────────────────────────────────────────────────────────
    Σⱼ≠ᵢ [ exp(sim(aᵢ, aⱼ)/τ) + exp(sim(aᵢ, pⱼ)/τ) ]
]
```

Where:
- `sim(u, v) = u·v / (‖u‖ · ‖v‖)` — cosine similarity
- `τ` (tau) — temperature hyperparameter (typically 0.05–0.1); lower τ sharpens the distribution, making training harder
- In-batch negatives: all other examples in the batch serve as negatives (efficient; no separate negative mining)

**Key insight:** The model is trained to solve a softmax classification where, for each anchor, the model must identify its positive among N negatives. This is why larger batch sizes improve training—more negatives = harder task = better representations.

### Sentence-BERT (Siamese Architecture)

Sentence-BERT (Reimers & Gurevych, 2019, arXiv:1908.10084) introduced the modern bi-encoder approach:

```
Input A ──► BERT ──► mean-pool ──► uₐ
Input B ──► BERT ──► mean-pool ──► u_b

Training:
  Classification: concat(uₐ, u_b, |uₐ - u_b|) → softmax(NLI labels)
  Regression:     cosine(uₐ, u_b) → MSE loss against similarity score
  Triplet:        max(0, cos(a, p) - cos(a, n) + margin)
```

After fine-tuning, the *single* BERT tower can encode any text to a fixed vector that can be compared directly.

### Cosine Similarity vs. Dot Product vs. L2

| Metric | Formula | When to use |
|---|---|---|
| Cosine similarity | `cos(u,v) = u·v / (‖u‖·‖v‖)` | When you care only about direction (angle); magnitude invariant; most common for text |
| Dot product | `u·v = Σ uᵢvᵢ` | Equivalent to cosine when vectors are L2-normalized; MIPS (maximum inner product search) for recommendation |
| L2 / Euclidean | `‖u-v‖ = √(Σ(uᵢ-vᵢ)²)` | Less common for text; used in image embeddings and some clustering |

**Practical tip:** Always L2-normalize embeddings before storing them. Then dot product = cosine similarity, and you can use faster dot product operations.

### HNSW: Hierarchical Navigable Small World

HNSW (Malkov & Yashunin, 2018, arXiv:1603.09320) builds a layered proximity graph:

**Construction:**
1. Each vector is assigned to one or more layers; probability of appearing in layer `l+1` is `1/mL` (geometric distribution), where `mL` controls the layer multiplier
2. At each layer, each node connects to its `M` nearest neighbors (typical M = 16–64)
3. The top layer is very sparse (few nodes, long-range connections); bottom layer is dense (all nodes, short-range connections)

**Search (greedy beam search):**
```
1. Enter at a random node in the top layer
2. Greedily move to the neighbor that minimizes distance to the query
3. When no neighbor is closer, drop to the next layer
4. Repeat until layer 0; collect ef_search candidates
5. Return top-k from candidates
```

**Key parameters:**

| Parameter | Meaning | Typical value |
|---|---|---|
| `M` | Max edges per node | 16–64; higher = better recall, more memory |
| `ef_construction` | Beam width during build | 100–200; higher = better quality, slower build |
| `ef_search` | Beam width during query | 50–200; higher = better recall, slower query |

**Complexity:**
- Build: O(n · M · log n) per node
- Query: O(log n) hops × M comparisons per hop — effectively O(M · log n)
- Memory: O(n · M) edges + O(n · d) vectors

**Recall vs. speed:** Tuning `ef_search` gives a continuous tradeoff. At `ef_search=50`, typical recall@10 is ~97%; at `ef_search=200`, ~99.5%, but ~4× slower.

### IVF-PQ: Inverted File + Product Quantization

Designed for billion-scale datasets where HNSW's memory footprint (O(n·M·4 bytes)) is prohibitive.

**Inverted File (IVF):**
1. Cluster the corpus into `nlist` centroids (k-means, typically √n)
2. Each vector is assigned to its nearest centroid
3. At query time: find the `nprobe` nearest centroids, then search only those clusters

**Product Quantization (PQ):**
1. Split each d-dimensional vector into `M` sub-vectors of dimension `d/M`
2. For each sub-space, train a codebook of `K=256` centroids (fits in 1 byte)
3. Each vector is compressed to M bytes instead of d×4 bytes

**Compression ratio example:**
- Original: 1536 dims × 4 bytes = 6144 bytes per vector
- PQ with M=96: 96 bytes per vector → **64× compression**

**Asymmetric Distance Computation (ADC):**
Query is NOT quantized. Compute sub-vector distances to each of the 256 codebook entries once (lookup table), then sum across sub-spaces. O(M) per vector instead of O(d).

**Combined IVF-PQ search:**
```
1. Find top nprobe cluster centroids for query
2. For each candidate in those clusters, compute ADC distance
3. Return top-k by score
```

### ANN Recall vs. Speed Tradeoff

```
Recall@10 (%)
100 ├──────────────────────────────────────────── Flat (exact)
    │
 98 │                                    HNSW (ef=200)
    │
 96 │                           HNSW (ef=100)
    │
 90 │              IVF-PQ (nprobe=64)
    │
 80 │   IVF-PQ (nprobe=8)
    │
    └─────────────────────────────────────────────────────
      0.1ms    1ms    5ms    10ms    50ms   100ms   Query latency
```

The key insight: for most production applications, 95–98% recall at 5–10ms is far better than 100% recall at 500ms.

### Dimensionality and Curse of Dimensionality

At high dimensions (d > 1000), the ratio of max-to-min distances between random points converges to 1, making "nearest neighbor" meaningless. Solutions:
- **Dimensionality reduction:** PCA, UMAP, or trained projection heads
- **Matryoshka embeddings** (see Best Practices): train models to produce good embeddings at multiple truncated lengths
- **Subspace search:** IVF-PQ naturally partitions into sub-spaces

---

## Code

### Installation

```bash
pip install sentence-transformers faiss-cpu numpy psycopg2-binary
# For GPU FAISS:
pip install faiss-gpu
```

### End-to-End Semantic Search with sentence-transformers + FAISS

```python
"""
end_to_end_semantic_search.py
Self-contained example: encode a corpus, build a FAISS index, query it.
"""
from __future__ import annotations

import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ── 1. Load model ─────────────────────────────────────────────────────────────
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"   # 384-dim, fast
# For production quality, prefer:
# "intfloat/e5-large-v2"            # 1024-dim, strong MTEB
# "nomic-ai/nomic-embed-text-v1.5"  # 768-dim, matryoshka-trained
# "BAAI/bge-m3"                     # 1024-dim, multilingual, hybrid

model = SentenceTransformer(MODEL_NAME)
dim = model.get_sentence_embedding_dimension()
print(f"Model: {MODEL_NAME}, dimension: {dim}")

# ── 2. Encode corpus ──────────────────────────────────────────────────────────
corpus = [
    "The transformer architecture relies on self-attention mechanisms.",
    "BERT is a bidirectional language model pre-trained on masked language modeling.",
    "GPT models use causal (left-to-right) attention for text generation.",
    "Vector databases store and query high-dimensional embeddings efficiently.",
    "FAISS is a library for efficient similarity search developed by Meta AI.",
    "Cosine similarity measures the angle between two vectors in embedding space.",
    "Retrieval-augmented generation combines search with text generation.",
    "Fine-tuning adapts a pre-trained model to a specific downstream task.",
    "The attention mechanism allows models to weigh token importance dynamically.",
    "Product quantization compresses vectors to reduce memory usage.",
    "Italian pasta recipes vary widely by region and tradition.",
    "Machine learning pipelines require careful data preprocessing steps.",
]

# NOTE: For e5 models, prepend "passage: " to corpus and "query: " to queries
t0 = time.perf_counter()
corpus_embeddings = model.encode(
    corpus,
    batch_size=32,
    normalize_embeddings=True,   # L2 normalize → dot product = cosine
    show_progress_bar=False,
)
print(f"Encoded {len(corpus)} docs in {(time.perf_counter()-t0)*1000:.1f}ms")

corpus_embeddings = corpus_embeddings.astype("float32")
print(f"Embedding shape: {corpus_embeddings.shape}")

# ── 3. Build FAISS index ──────────────────────────────────────────────────────
# Option A: Flat (exact) — best for < 100K vectors
index_flat = faiss.IndexFlatIP(dim)   # Inner Product (= cosine when normalized)
index_flat.add(corpus_embeddings)
print(f"Flat index: {index_flat.ntotal} vectors")

# Option B: HNSW — good balance of speed/recall for millions of vectors
index_hnsw = faiss.IndexHNSWFlat(dim, 32)   # M=32 edges per node
index_hnsw.hnsw.efConstruction = 200
index_hnsw.hnsw.efSearch = 64
index_hnsw.add(corpus_embeddings)

# Option C: IVF-PQ — for very large corpora
# nlist = number of clusters (rule of thumb: 4 * sqrt(n))
nlist = max(4, int(4 * np.sqrt(len(corpus))))
quantizer = faiss.IndexFlatIP(dim)
index_ivfpq = faiss.IndexIVFPQ(quantizer, dim, nlist, 8, 8)  # 8 sub-vecs, 8 bits
index_ivfpq.train(corpus_embeddings)   # MUST train before adding
index_ivfpq.add(corpus_embeddings)
index_ivfpq.nprobe = 4                 # Search 4 nearest clusters

# ── 4. Query ──────────────────────────────────────────────────────────────────
queries = [
    "How does self-attention work in transformers?",
    "What is a vector database used for?",
    "Tell me about pasta from Italy",
]

query_embeddings = model.encode(
    queries,
    normalize_embeddings=True,
).astype("float32")

# Search with flat (exact) index
k = 3
distances, indices = index_flat.search(query_embeddings, k)

print("\n=== Semantic Search Results (Flat Index) ===")
for q_idx, query in enumerate(queries):
    print(f"\nQuery: '{query}'")
    for rank, (score, doc_idx) in enumerate(
        zip(distances[q_idx], indices[q_idx]), start=1
    ):
        print(f"  #{rank} (score={score:.4f}): {corpus[doc_idx]}")

# ── 5. Benchmark flat vs HNSW ─────────────────────────────────────────────────
def benchmark_index(name: str, index, queries_vec: np.ndarray, k: int = 3):
    runs = 100
    t0 = time.perf_counter()
    for _ in range(runs):
        index.search(queries_vec, k)
    elapsed = (time.perf_counter() - t0) / runs * 1000
    print(f"{name:15s}: {elapsed:.3f}ms per batch of {len(queries_vec)} queries")

benchmark_index("Flat",    index_flat,   query_embeddings)
benchmark_index("HNSW",    index_hnsw,   query_embeddings)
benchmark_index("IVF-PQ",  index_ivfpq,  query_embeddings)

# ── 6. Save and load index ────────────────────────────────────────────────────
faiss.write_index(index_hnsw, "/tmp/my_hnsw.index")
loaded = faiss.read_index("/tmp/my_hnsw.index")
print(f"\nLoaded HNSW index with {loaded.ntotal} vectors from disk")
```

### pgvector: PostgreSQL as a Vector Database

pgvector brings vector search into Postgres, making it ideal when you already run Postgres and want to avoid a separate vector DB service.

```sql
-- Install extension (once per database)
CREATE EXTENSION IF NOT EXISTS vector;

-- Create a table with an embedding column
CREATE TABLE documents (
    id         BIGSERIAL PRIMARY KEY,
    content    TEXT NOT NULL,
    metadata   JSONB,
    embedding  vector(1536)   -- set to your model's output dim
);

-- Create an HNSW index (pgvector ≥ 0.5)
-- m=16, ef_construction=64 are typical defaults
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Alternatively, IVFFlat (older but simpler)
-- CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops)
--     WITH (lists = 100);

-- Semantic search: nearest 5 documents by cosine similarity
SELECT id, content, 1 - (embedding <=> '[0.1, 0.2, ...]'::vector) AS similarity
FROM documents
ORDER BY embedding <=> '[0.1, 0.2, ...]'::vector
LIMIT 5;

-- Hybrid search: metadata filter + vector search (pre-filter)
SELECT id, content, 1 - (embedding <=> $1::vector) AS similarity
FROM documents
WHERE metadata->>'category' = 'technical'
  AND metadata->>'lang'     = 'en'
ORDER BY embedding <=> $1::vector
LIMIT 10;
```

```python
"""
pgvector_example.py  — Python side using psycopg2
"""
import psycopg2
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/e5-large-v2")

conn = psycopg2.connect("postgresql://user:password@localhost:5432/mydb")
cur  = conn.cursor()

def upsert_document(doc_id: int, content: str, metadata: dict):
    # e5 models need "passage: " prefix for corpus docs
    vec = model.encode("passage: " + content, normalize_embeddings=True).tolist()
    cur.execute(
        """INSERT INTO documents (id, content, metadata, embedding)
           VALUES (%s, %s, %s, %s)
           ON CONFLICT (id) DO UPDATE
           SET content = EXCLUDED.content,
               metadata = EXCLUDED.metadata,
               embedding = EXCLUDED.embedding""",
        (doc_id, content, psycopg2.extras.Json(metadata), vec),
    )
    conn.commit()

def semantic_search(query: str, top_k: int = 5, category: str | None = None):
    # e5 models need "query: " prefix for queries
    q_vec = model.encode("query: " + query, normalize_embeddings=True).tolist()
    if category:
        cur.execute(
            """SELECT id, content, 1 - (embedding <=> %s::vector) AS score
               FROM documents
               WHERE metadata->>'category' = %s
               ORDER BY embedding <=> %s::vector
               LIMIT %s""",
            (q_vec, category, q_vec, top_k),
        )
    else:
        cur.execute(
            """SELECT id, content, 1 - (embedding <=> %s::vector) AS score
               FROM documents
               ORDER BY embedding <=> %s::vector
               LIMIT %s""",
            (q_vec, q_vec, top_k),
        )
    return cur.fetchall()

# Example
upsert_document(1, "HNSW is a graph-based ANN algorithm.", {"category": "technical"})
results = semantic_search("approximate nearest neighbor graph", top_k=3, category="technical")
for doc_id, content, score in results:
    print(f"[{score:.4f}] {content}")
```

### Embedding Model Comparison Code

```python
"""
compare_embedding_models.py
Evaluate multiple models on the same query-document pairs.
"""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from sentence_transformers import SentenceTransformer

@dataclass
class ModelConfig:
    name: str
    model_id: str
    dim: int
    prefix_query: str = ""
    prefix_doc: str   = ""

MODELS = [
    ModelConfig("MiniLM-L6",     "sentence-transformers/all-MiniLM-L6-v2",  384),
    ModelConfig("E5-large-v2",   "intfloat/e5-large-v2",                   1024,
                prefix_query="query: ", prefix_doc="passage: "),
    ModelConfig("BGE-large-en",  "BAAI/bge-large-en-v1.5",                 1024),
    ModelConfig("Nomic-v1.5",    "nomic-ai/nomic-embed-text-v1.5",          768,
                prefix_query="search_query: ", prefix_doc="search_document: "),
]

queries = [
    "What is contrastive learning?",
    "How does product quantization work?",
]
documents = [
    "Contrastive learning trains encoders by pulling similar pairs together.",
    "Product quantization splits vectors into sub-spaces and compresses each.",
    "Gradient descent minimizes loss by following the negative gradient direction.",
    "Transformer models use multi-head self-attention layers.",
]

print(f"{'Model':<20} {'Dim':>6} {'QPS':>8} {'Sim(q0,d0)':>12} {'Sim(q0,d2)':>12}")
print("-" * 65)

for cfg in MODELS:
    m = SentenceTransformer(cfg.model_id)

    q_vecs = m.encode(
        [cfg.prefix_query + q for q in queries],
        normalize_embeddings=True,
    ).astype("float32")

    d_vecs = m.encode(
        [cfg.prefix_doc + d for d in documents],
        normalize_embeddings=True,
    ).astype("float32")

    # Throughput
    t0 = time.perf_counter()
    for _ in range(20):
        m.encode(documents, normalize_embeddings=True)
    qps = int(len(documents) * 20 / (time.perf_counter() - t0))

    # Cosine similarity (dot product of normalized vecs)
    sim_relevant    = float(np.dot(q_vecs[0], d_vecs[0]))  # should be high
    sim_irrelevant  = float(np.dot(q_vecs[0], d_vecs[2]))  # should be low

    print(f"{cfg.name:<20} {cfg.dim:>6} {qps:>8} {sim_relevant:>12.4f} {sim_irrelevant:>12.4f}")
```

### Fine-Tuning an Embedding Model

```python
"""
finetune_embeddings.py
Fine-tune a bi-encoder on custom (query, positive, negative) triplets.
Uses sentence-transformers' built-in training loop.
"""
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from datasets import Dataset

# Prepare training data — list of (anchor, positive, negative) triplets
train_examples = [
    {
        "anchor":   "What causes high blood pressure?",
        "positive": "Hypertension is caused by a combination of genetic and lifestyle factors.",
        "negative": "The mitochondria is the powerhouse of the cell.",
    },
    {
        "anchor":   "How to treat a sprained ankle?",
        "positive": "RICE: Rest, Ice, Compression, Elevation reduces swelling and pain.",
        "negative": "SQL joins combine rows from two or more tables based on a condition.",
    },
    # Add thousands of domain-specific examples here
]

train_dataset = Dataset.from_list(train_examples)

# Load a strong base model
model = SentenceTransformer("BAAI/bge-large-en-v1.5")

# MultipleNegativesRankingLoss = InfoNCE — best for (anchor, positive) pairs
# TripletLoss works when you have explicit negatives
loss = losses.MultipleNegativesRankingLoss(model)

args = SentenceTransformerTrainingArguments(
    output_dir="./ft-embedding-model",
    num_train_epochs=3,
    per_device_train_batch_size=32,   # Larger = more in-batch negatives = better
    learning_rate=2e-5,
    warmup_ratio=0.1,
    fp16=True,
    save_strategy="epoch",
    logging_steps=10,
)

trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    loss=loss,
)
trainer.train()
model.save_pretrained("./ft-embedding-model-final")
```

### Matryoshka Representation Learning (MRL)

```python
"""
matryoshka_demo.py
Train a model with Matryoshka loss so that the first d' dimensions
form a good embedding for any d' ≤ d_full.
"""
from sentence_transformers import SentenceTransformer, losses, SentenceTransformerTrainer
from sentence_transformers.losses import MatryoshkaLoss

model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5")

# MatryoshkaLoss wraps another loss and evaluates at multiple dimensions
base_loss = losses.MultipleNegativesRankingLoss(model)
matryoshka_loss = MatryoshkaLoss(
    model,
    base_loss,
    matryoshka_dims=[768, 512, 256, 128, 64],  # train all simultaneously
)

# After training, you can truncate embeddings to any of these dims:
embedding_full  = model.encode("hello world", normalize_embeddings=True)  # 768-d
embedding_small = embedding_full[:64]   # still a meaningful 64-d embedding!
embedding_small = embedding_small / np.linalg.norm(embedding_small)       # renormalize
```

---

## Diagrams

### Existing Asset

![Embeddings and Vector DB Overview](../../assets/embeddings_vectordb.svg)

*Figure 6.2.1: High-level overview of the embedding pipeline — text goes through an encoder model, the output vectors are stored in a vector database, and at query time the query vector is compared against stored vectors to retrieve top-k results.*

### ANN Index Types Comparison

![ANN Index Types](../../assets/part6-ann-index-types.svg)

*Figure 6.2.2: The three main ANN index families. Flat (exact) scans all vectors — perfect recall but O(n) cost. HNSW builds a layered proximity graph — near-perfect recall at O(log n) cost but high memory overhead. IVF-PQ clusters the space and compresses vectors — lowest memory at some recall cost, best for billion-scale corpora.*

### Suggested New SVG to Author: `part6-contrastive-training.svg`

**What to show:**
- A mini-batch of 4 pairs displayed as two columns: `(anchor, positive)` pairs in green, the other 6 cross-pairs as negatives in red
- The encoder tower (shared weights) shown once, with arrows from each input to a latent vector
- A similarity matrix heatmap (4×4) showing high scores on the diagonal (positives) and low scores off-diagonal (negatives)
- InfoNCE loss formula overlaid as `L = -log(exp(sim+/τ) / Σ exp(sim/τ))`
- Arrow pointing from the loss back to the encoder with label "backprop"

**Visual style:** White background, 900×400 viewBox, green for positive pairs (#22c55e), red for negatives (#ef4444), gray for architecture boxes (#6b7280), LaTeX-style math rendered as `<text>` elements.

---

## Best Practices & How to Improve

### 1. Embedding Model Selection via MTEB

The **Massive Text Embedding Benchmark** (MTEB) is the gold standard for embedding model selection. It covers 58 datasets across 8 tasks: retrieval, reranking, classification, clustering, pair classification, STS, summarization, and bitext mining.

**Mid-2026 MTEB Leaderboard (English, selected models):**

| Model | MTEB Avg | Retrieval avg | Dim | Params | Notes |
|---|---|---|---|---|---|
| `voyage-3-large` (Voyage AI) | 70.2 | 64.8 | 1024 | ~1B | Managed API only; best general |
| `text-embedding-3-large` (OpenAI) | 64.6 | 55.4 | 3072 (↓ to 256) | — | Matryoshka; managed API |
| `gte-Qwen2-7B-instruct` (Alibaba) | 70.1 | 66.5 | 3584 | 7B | Instruct-tuned; high mem |
| `BAAI/bge-m3` | 65.7 | 59.4 | 1024 | 568M | Multilingual, hybrid sparse+dense |
| `intfloat/e5-mistral-7b-instruct` | 66.6 | 61.0 | 4096 | 7B | LLM-based; high quality |
| `nomic-ai/nomic-embed-text-v1.5` | 62.0 | 53.4 | 768 | 137M | Matryoshka; open-source |
| `intfloat/e5-large-v2` | 62.3 | 56.0 | 1024 | 335M | Strong baseline; widely deployed |
| `BAAI/bge-large-en-v1.5` | 63.6 | 58.3 | 1024 | 335M | Strong open-source baseline |
| `sentence-transformers/all-MiniLM-L6-v2` | 56.3 | 41.9 | 384 | 22M | Fast; good for prototyping |
| `sentence-transformers/all-mpnet-base-v2` | 57.8 | 43.8 | 768 | 109M | Reliable base model |

**Reading the table:**
- "Retrieval avg" is the most relevant column for RAG/vector search use cases
- Dim reduction (Matryoshka models like `text-embedding-3-large`, `nomic-embed-text-v1.5`) lets you trade quality for speed/cost
- LLM-based models (7B+) deliver highest quality but require GPUs and substantial latency

**Selection heuristic:**
```
prototype / low cost      → all-MiniLM-L6-v2 (384-dim, CPU-friendly)
production open-source    → BAAI/bge-large-en-v1.5 or e5-large-v2
production managed        → voyage-3-large or text-embedding-3-large
multilingual              → BAAI/bge-m3 or multilingual-e5-large
domain-specific           → fine-tune bge-large or e5-large on your data
```

Always check MTEB for the task category closest to your use case — retrieval rankings differ from STS rankings.

### 2. Fine-Tuning Embeddings for Domain

Out-of-the-box MTEB scores are measured on general web text. For specialized domains (legal, medical, code, internal enterprise), domain fine-tuning typically adds **5–15 MTEB retrieval points**.

**Data strategies:**
- **Supervised:** (query, positive document) pairs from existing search logs, QA datasets, annotation
- **LLM-generated:** Prompt an LLM to generate questions for each document in your corpus (`gpt-4o` or `claude-3-7-sonnet` work well)
- **Synthetic negatives:** Hard negatives mined via BM25 or from another embedding model's top-10 (excluding the true positive)

**Hard negative mining (recommended):**
```python
from sentence_transformers.util import mine_hard_negatives

hard_negatives = mine_hard_negatives(
    dataset=train_dataset,
    model=model,
    range_min=5,    # skip top-5 (might be true positives)
    range_max=50,   # mine from rank 5–50
    num_negatives=5,
    sampling_strategy="top",
    batch_size=128,
)
```

### 3. Matryoshka Embeddings

Matryoshka Representation Learning (MRL, Kusupati et al. 2022) trains the model to produce representations where the **first d dimensions are themselves a good d-dimensional embedding**.

```
Full embedding (1024-d): [x₁, x₂, ..., x₁₀₂₄]
                          ┌────────────────┐
Truncated to 256-d:       │ x₁, ..., x₂₅₆ │ ← still high quality
                          └────────────────┘
Truncated to 64-d:        │ x₁, ..., x₆₄  │ ← usable for coarse re-rank
                          └────────────────┘
```

**Why it matters:**
- 4× cheaper storage and 4× faster search if you truncate from 1024→256
- Enables **two-stage retrieval**: fast 64-dim first stage, precise 1024-dim re-rank
- OpenAI `text-embedding-3-*` and Nomic's models support this natively

### 4. Late Interaction: ColBERT

ColBERT (Khattab & Zaharia, 2020) provides a middle ground between bi-encoders and cross-encoders:

```
Bi-encoder: single vector per query, single vector per doc → 1 comparison
ColBERT:    one vector per token in query, one per token in doc
            → MaxSim operation: for each query token, find max similarity
              with any doc token, then sum across query tokens

MaxSim(q, d) = Σ_qᵢ max_dⱼ (qᵢ · dⱼ)
```

**Tradeoffs:**
- **Better recall** than bi-encoder at moderate corpus size
- **Doc token vectors pre-computed** (like bi-encoder) — offline indexing
- **More storage** (L vectors per doc instead of 1)
- Implemented in: RAGatouille library, Vespa, Qdrant with multi-vector support

### 5. Index Selection Guide

```
Corpus size         Latency SLA    Recommended index
─────────────────────────────────────────────────────
< 10K               any            Flat (IndexFlatIP in FAISS)
10K – 2M            < 50ms         HNSW (M=32, ef=100)
2M – 100M           < 20ms         HNSW (M=16) + ef tuning
> 100M or GPU       < 5ms          IVF-PQ or ScaNN
> 1B                RAM-limited    IVFSQ8 or IVF-PQ on GPU
```

### 6. Dimensionality Reduction

If your model produces 1024-dim vectors but you need to reduce storage:

```python
from sklearn.decomposition import PCA
import numpy as np

# Fit PCA on a representative sample
pca = PCA(n_components=256, whiten=True)
pca.fit(sample_embeddings)

# Apply to all embeddings
reduced = pca.transform(all_embeddings)
reduced /= np.linalg.norm(reduced, axis=1, keepdims=True)   # renormalize

# Check explained variance
print(f"Explained variance (256d / 1024d): {pca.explained_variance_ratio_.sum():.3f}")
```

UMAP is preferred for visualization (2D/3D) but loses the metric structure needed for retrieval. For retrieval dimensionality reduction, stick to PCA or trained projection heads.

### 7. Always Normalize Embeddings

```python
# BAD: raw embeddings, mix of cosine and magnitude
embeddings = model.encode(texts)

# GOOD: L2-normalized, cosine = dot product
embeddings = model.encode(texts, normalize_embeddings=True)

# Or manually:
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings = embeddings / np.maximum(norms, 1e-8)   # avoid div-by-zero
```

Failure to normalize leads to spurious results where long documents dominate simply because their embeddings have larger magnitude.

### 8. Metadata Filtering

Pre-filtering (SQL-style `WHERE` clause before ANN search) is far cheaper than post-filtering:

```
Post-filter (bad):  search top-10000, then filter → you may get < k results
Pre-filter (good):  restrict candidate set first, then ANN within that set
```

Vector databases handle this differently:
- **Qdrant**: payload filter pushed into HNSW traversal — highly efficient
- **Weaviate**: pre-filter with inverted index, then vector search on filtered set
- **pgvector**: Postgres planner decides; add GIN index on JSONB for metadata
- **Pinecone**: metadata filter applied at query time with approximate filtering

**Rule of thumb:** If your filter removes > 50% of the corpus, pre-filter first. If < 10% is filtered, post-filter is acceptable.

### 9. Sparse + Dense Hybrid Search

Dense vectors capture semantics; sparse vectors (BM25/SPLADE) capture exact keyword matches. Hybrid combines both:

```
hybrid_score = α · dense_score + (1 - α) · sparse_score
```

**When hybrid helps:**
- Rare proper nouns, product codes, version numbers ("PyTorch 2.3.1")
- Technical jargon where sparse signals are strong
- Short queries where dense embedding is noisy

```python
# Using FAISS for dense + BM25 for sparse
from rank_bm25 import BM25Okapi

# Sparse
tokenized_corpus = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

def hybrid_search(query: str, alpha: float = 0.5, top_k: int = 5):
    # Dense scores
    q_vec = model.encode([query], normalize_embeddings=True).astype("float32")
    dense_scores, dense_idx = index_flat.search(q_vec, len(corpus))
    dense_scores = dense_scores[0]
    dense_rank = {idx: score for idx, score in zip(dense_idx[0], dense_scores)}

    # Sparse scores
    sparse_scores = bm25.get_scores(query.lower().split())
    sparse_max = sparse_scores.max() or 1.0
    sparse_scores = sparse_scores / sparse_max   # normalize to [0,1]

    # Combine (Reciprocal Rank Fusion is another popular approach)
    combined = alpha * np.array([dense_rank.get(i, 0) for i in range(len(corpus))]) \
             + (1 - alpha) * sparse_scores

    top_indices = np.argsort(-combined)[:top_k]
    return [(corpus[i], float(combined[i])) for i in top_indices]
```

---

## Common Pitfalls & Debugging

### Pitfall 1: Using the Wrong Similarity Metric

**Symptom:** Results look random; good documents score poorly.
**Cause:** Using Euclidean distance on unnormalized embeddings, or using cosine similarity with a model trained with dot product.
**Fix:** Check your model card. Most modern models use cosine or normalized dot product. Always `normalize_embeddings=True`.

```python
# Verify by checking if norms are all ~1.0 after encoding
vecs = model.encode(texts, normalize_embeddings=True)
norms = np.linalg.norm(vecs, axis=1)
assert np.allclose(norms, 1.0, atol=1e-5), f"Not normalized: {norms[:5]}"
```

### Pitfall 2: Missing Model-Specific Prompt Prefixes

**Symptom:** E5 or BGE-Instruct model performs below expectation on MTEB.
**Cause:** E5 models require `"query: "` prefix on queries and `"passage: "` on documents. BGE-Instruct needs a task-specific instruction prefix.

```python
# E5 model correct usage
query_embedding = model.encode("query: " + query_text)
doc_embedding   = model.encode("passage: " + doc_text)

# BGE-Instruct correct usage
instruction = "Represent this sentence for searching relevant passages: "
query_embedding = model.encode(instruction + query_text)
```

### Pitfall 3: Dimension Mismatch After Model Swap

**Symptom:** FAISS throws `AssertionError: d1 != d2` or pgvector raises type error.
**Cause:** You swapped embedding models (e.g., from 384-dim to 1024-dim) without re-indexing the corpus.
**Fix:** Any model change requires full re-embedding of the corpus and rebuilding the index from scratch. Document your embedding model version alongside your index.

```python
# Store model metadata alongside the index
import json
metadata = {
    "model_id": MODEL_NAME,
    "dimension": dim,
    "normalize": True,
    "created_at": "2026-06-30",
}
with open("/tmp/index_metadata.json", "w") as f:
    json.dump(metadata, f)
```

### Pitfall 4: Index Not Trained Before Adding Vectors (IVF)

**Symptom:** `AssertionError: train index before adding vectors`
**Cause:** IVFFlat and IVFPQ require a training step (k-means clustering) before adding vectors.
**Fix:**

```python
# MUST train on a representative sample before add()
index.train(training_vectors)   # typically a random 10% of the corpus
index.add(all_vectors)
assert index.is_trained, "Index must be trained"
```

### Pitfall 5: Low Recall from IVF with Default nprobe

**Symptom:** IVF-PQ returns unrelated results; recall@10 is 60%.
**Cause:** Default `nprobe=1` searches only 1 cluster — far too few.
**Fix:** Set `nprobe` to at least 8–16% of `nlist`:

```python
index.nprobe = max(8, int(0.1 * nlist))   # search 10% of clusters
```

Benchmark recall vs. nprobe for your data:

```python
for nprobe in [1, 4, 8, 16, 32, 64]:
    index.nprobe = nprobe
    # Measure recall@10 against ground truth from flat index
    _, ann_indices = index.search(query_vecs, 10)
    _, exact_indices = index_flat.search(query_vecs, 10)
    recall = np.mean([
        len(set(ann_indices[i]) & set(exact_indices[i])) / 10
        for i in range(len(query_vecs))
    ])
    print(f"nprobe={nprobe:3d}: recall@10 = {recall:.3f}")
```

### Pitfall 6: Embedding Long Documents (Token Truncation)

**Symptom:** Long document retrieval quality is poor; key facts at the end of documents are missed.
**Cause:** Most embedding models have a 512-token limit. Content beyond the limit is silently truncated.
**Fix:**
- **Chunk documents** into 256–512 token windows with 50-token overlap before embedding
- Use a **late chunking** model (e.g., `jina-embeddings-v3`) that embeds the full document and segments post-hoc
- Use `longformer` or `big-bird` based embeddings for long documents

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""],
)
chunks = splitter.split_text(long_document)
chunk_embeddings = model.encode(chunks, normalize_embeddings=True)
# Store all chunks; at query time, aggregate top-k chunks per document
```

### Pitfall 7: Memory Overflow When Building Large HNSW

**Symptom:** Python process OOM-killed during HNSW construction.
**Cause:** HNSW keeps all vectors in RAM plus the graph structure (O(n·M·8 bytes) for 64-bit pointers).
**Fix:**
- Use `faiss.IndexHNSWSQ` (scalar quantization) to halve memory
- Pre-quantize with SQ8 (`faiss.ScalarQuantizer.QT_8bit`)
- Switch to IVF-PQ or use a dedicated vector DB (Qdrant, Weaviate) that streams from disk

### Pitfall 8: Semantic Drift After Fine-Tuning

**Symptom:** Fine-tuned model is great on domain queries but poor on general queries.
**Cause:** Catastrophic forgetting — the model over-fits to fine-tuning distribution.
**Fix:**
- Use a lower learning rate (1e-5 instead of 2e-5)
- Mix in general-purpose training data (MS-MARCO passages, NLI pairs)
- Use `LoRA` (Rank ≤ 16) for parameter-efficient fine-tuning that preserves base representations

---

## 2026 State of the Art

### Embedding Model Frontier

**Instruction-tuned LLM encoders** (e.g., `gte-Qwen2-7B-instruct`, `e5-mistral-7b-instruct`) have become practical for offline batch embedding. They achieve MTEB scores 3–5 points above 335M-class models but require A100-class GPUs and have 5–10× higher latency. The cost/quality tradeoff favors them for once-per-week batch indexing but not for real-time user query encoding.

**Multimodal embeddings** now handle text, images, and code in a unified space. CLIP successors (OpenAI's `clip-vit-large`, Google's `SigLIP2`) and purpose-built models like Voyage AI's `voyage-multimodal-3` allow cross-modal retrieval — query with text, retrieve images.

**Code embeddings** have their own leaderboard (CodeSearchNet). `voyage-code-2` and `UniXcoder` are specialized for code-to-code and natural-language-to-code retrieval.

### Vector Database Landscape (mid-2026)

| Vector DB | Type | Filtering | Hybrid Search | Max Scale | Notable Features |
|---|---|---|---|---|---|
| **Pinecone** | Managed SaaS | Metadata filter | Sparse+Dense | Billions | Serverless tier; easiest setup; integrated re-ranking |
| **Qdrant** | Self-hosted / Cloud | Payload filter (native) | Sparse+Dense (SPLADE) | Hundreds of millions | Rust-based; fast; rich filter language; ColBERT multi-vector |
| **Weaviate** | Self-hosted / Cloud | GraphQL + BM25 | BM25 + vector | Hundreds of millions | Schema-based; modules (OpenAI, Cohere embed); generative search |
| **Milvus** | Self-hosted / Cloud | Scalar filter | Sparse+Dense | Billions | Most battle-tested for billion-scale; Kubernetes-native; Attu UI |
| **Chroma** | Self-hosted (embedded) | Metadata where-filter | Limited | Millions | Embeddable in Python; simplest API; great for prototypes |
| **pgvector** | Self-hosted (Postgres) | Full SQL | BM25 via pg_bm25 | Tens of millions | No new service; SQL joins; ACID transactions; HNSW in ≥0.5 |
| **FAISS** | Library (in-process) | None (DIY) | None (DIY) | Billions (with sharding) | Meta's library; most flexible; CPU+GPU; basis for other DBs |

**Recommendation by use case:**

```
Prototype / notebook             → Chroma or FAISS
Existing Postgres stack          → pgvector
Production, self-hosted          → Qdrant or Milvus
Production, no infra overhead    → Pinecone or Weaviate Cloud
Billion-scale, maximum control   → Milvus on Kubernetes
Multi-modal / generative search  → Weaviate + modules
ColBERT / late interaction       → Qdrant (multi-vector) or Vespa
```

### Algorithmic Advances

**ScaNN (Google):** Anisotropic quantization — quantize in the direction that matters most for inner product search. Outperforms IVF-PQ at similar memory budgets. Available in `scann` Python library.

**DiskANN:** ANN index that uses SSDs for the bulk of vector storage, RAM only for a compressed version. Enables billion-scale search on commodity machines. Integrated in Azure AI Search.

**SPLADE:** Sparse Learned Encoder — uses a BERT model to produce a sparse vector over vocabulary tokens, with learned importance weights. Much more effective than BM25 for out-of-vocabulary generalization. `naver/splade-v3` is the current state of the art.

**RaBitQ:** Recent quantization technique (2024) that achieves better recall than PQ at the same bit budget through a rotation-aware binary quantization scheme.

**Vector streaming:** Weaviate and Milvus 2.4+ support streaming ingestion — new vectors are queryable within seconds of insertion without rebuilding the full index, using a "real-time layer" (unindexed buffer) + background indexing.

---

## Hands-On Exercise

### Exercise 6.2: Build a Domain-Specific Semantic Search Engine

**Goal:** Build an end-to-end semantic search system over a Wikipedia subset, compare three embedding models, and implement hybrid search.

**Part A: Setup and Indexing (30 min)**

1. Download the first 500 articles from the Wikipedia-Simple dataset:
   ```python
   from datasets import load_dataset
   wiki = load_dataset("wikipedia", "20220301.simple", split="train[:500]")
   corpus = [{"id": row["id"], "title": row["title"], "text": row["text"][:512]}
             for row in wiki]
   ```

2. Encode the corpus using `all-MiniLM-L6-v2` and build a FAISS HNSW index (M=32, ef_construction=128).

3. Save the index to disk and verify it loads correctly.

**Part B: Evaluation (30 min)**

4. Create 20 query-relevant document pairs by hand (or use an LLM to generate queries for 20 documents).

5. Measure Recall@5 and Recall@10 on your query set.

6. Repeat with `BAAI/bge-large-en-v1.5`. Compare MTEB-predicted improvement vs. observed improvement on your dataset. Do they match?

**Part C: Hybrid Search (45 min)**

7. Add BM25 scoring using `rank_bm25`.

8. Implement Reciprocal Rank Fusion (RRF):
   ```
   RRF_score(d) = Σ_r 1 / (k + rank_r(d))    where k=60 is a constant
   ```

9. Sweep `alpha` from 0 to 1 (dense-only to sparse-only). At what alpha does hybrid beat both pure approaches?

**Part D: pgvector (30 min)**

10. Spin up Postgres with pgvector via Docker:
    ```bash
    docker run -e POSTGRES_PASSWORD=secret -p 5432:5432 ankane/pgvector
    ```

11. Insert your 500 documents with embeddings into a `documents` table.

12. Create an HNSW index and run the same 20 queries. Verify results match FAISS (allowing for ANN approximation).

**Bonus: Fine-Tuning (1 hr)**

13. Use an LLM to generate 200 synthetic (query, passage) pairs from your Wikipedia subset.

14. Fine-tune `all-MiniLM-L6-v2` using `MultipleNegativesRankingLoss` for 2 epochs with batch size 32.

15. Evaluate the fine-tuned model on your 20 query set. Report absolute Recall@10 improvement.

**Expected outputs:**
- Recall@10 baseline (MiniLM): ~0.75–0.85
- Recall@10 bge-large: ~0.82–0.92
- Recall@10 hybrid: ~0.85–0.93
- Fine-tuned MiniLM: ~0.80–0.90

---

## Further Reading

### Primary Papers

- **Sentence-BERT** — Reimers & Gurevych (2019). "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." arXiv:[1908.10084](https://arxiv.org/abs/1908.10084). The foundational paper for modern bi-encoder text embeddings.

- **HNSW** — Malkov & Yashunin (2018). "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs." arXiv:[1603.09320](https://arxiv.org/abs/1603.09320). The algorithm behind most production ANN search systems.

- **Matryoshka Representation Learning** — Kusupati et al. (2022). "Matryoshka Representation Learning." NeurIPS 2022. arXiv:[2205.13147](https://arxiv.org/abs/2205.13147). Efficient flexible-dimension embeddings.

- **ColBERT** — Khattab & Zaharia (2020). "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT." SIGIR 2020. arXiv:[2004.12832](https://arxiv.org/abs/2004.12832). Late interaction for better retrieval quality.

- **SPLADE** — Formal et al. (2021). "SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking." arXiv:[2107.05720](https://arxiv.org/abs/2107.05720). Learned sparse representations for hybrid retrieval.

- **DiskANN** — Subramanya et al. (2019). "DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node." NeurIPS 2019. SSD-based ANN for billion-scale search.

### Benchmarks & Leaderboards

- **MTEB** — Muennighoff et al. (2022). "MTEB: Massive Text Embedding Benchmark." arXiv:[2210.07316](https://arxiv.org/abs/2210.07316). Live leaderboard at [huggingface.co/spaces/mteb/leaderboard](https://huggingface.co/spaces/mteb/leaderboard).

- **ANN Benchmarks** — [ann-benchmarks.com](https://ann-benchmarks.com). Standardized recall vs. QPS benchmarks for FAISS, HNSW, ScaNN, and others.

### Documentation & Libraries

- **FAISS docs** — [github.com/facebookresearch/faiss/wiki](https://github.com/facebookresearch/faiss/wiki). Comprehensive guide to index types, GPU usage, and tuning.

- **pgvector** — [github.com/pgvector/pgvector](https://github.com/pgvector/pgvector). PostgreSQL extension for vector similarity search.

- **sentence-transformers** — [sbert.net](https://www.sbert.net). Library for training and using bi-encoders; includes evaluation harness.

- **Qdrant documentation** — [qdrant.tech/documentation](https://qdrant.tech/documentation). Especially the payload filtering and multi-vector (ColBERT) sections.

- **RAGatouille** — [github.com/bclavie/RAGatouille](https://github.com/bclavie/RAGatouille). Simplest way to use ColBERT in Python.

### Books & Courses

- **"Designing Machine Learning Systems"** (Chip Huyen, O'Reilly 2022) — Chapter on feature engineering covers embeddings in MLOps context.
- **Vector Search** tutorial series on [pinecone.io/learn](https://www.pinecone.io/learn/) — practical end-to-end guides.

---

## Related Topics

- [6.1 Prompt Engineering](01-prompt-engineering.md) — Prompts feed into LLMs; embeddings feed into vector search. Understanding both is prerequisite to RAG.
- [6.3 RAG: Retrieval-Augmented Generation](03-rag.md) — Direct application of vector search: retrieve relevant context, inject into prompt, generate. All the retrieval machinery here underpins RAG.
- [6.4 Agents & Tool Use](04-agents-tool-use.md) — Agents use vector search as a memory mechanism ("episodic memory") and for tool selection when tool names are embedded and searched.
- [6.7 Evaluating LLM Apps](07-evaluating-llm-apps.md) — Evaluating retrieval quality (NDCG, MRR, Recall@k) is covered in depth here. Fine-tuned embedding quality must be benchmarked correctly.
- [Part 4: Transformers & LLMs](../part-4-transformers-llms/01-self-attention.md) — The transformer architecture underlying all modern embedding models; attention mechanisms that produce the token representations that are mean-pooled into sentence embeddings.
