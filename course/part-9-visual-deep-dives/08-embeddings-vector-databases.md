# 9.8 Embeddings & Vector Databases (Visual)

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** An **embedding** turns text (or images/audio) into a vector such that **similar meaning → nearby vectors**. A **vector database** stores these and finds nearest neighbors fast.

![embeddings_vectordb diagram](../../assets/embeddings_vectordb.svg)

*Figure 9.8 — Indexing: documents → chunks → embeddings → vector DB. Querying: embed the query, then approximate-nearest-neighbor search returns the most similar chunks.*

- **Indexing (once):** split documents into **chunks**, run each through an **embedding model**, and store the vectors in a **vector DB** with an **ANN index** (e.g., HNSW) for fast search ([§6.2](../part-6-applied-llm-engineering/02-embeddings-vector-search.md)).
- **Meaning becomes geometry:** "refund policy", "how to get money back", and "return an item" land near each other; "reset my password" lands far away. Closeness is measured by **cosine similarity**.
- **Querying (per request):** embed the user's query with the **same** model, then do **ANN search** to fetch the top-k most similar chunks. Those chunks become grounding context for the LLM.

Vector DBs to know: Pinecone, Weaviate, Qdrant, Milvus, Chroma, **pgvector** (Postgres), and the **FAISS** library. Selection and code are in [§6.2](../part-6-applied-llm-engineering/02-embeddings-vector-search.md).

## Go deeper
- Embedding models, ANN indexes (HNSW/IVF), and DB selection: [§6.2 Embeddings & Vector Search](../part-6-applied-llm-engineering/02-embeddings-vector-search.md)
- Putting retrieval to work: [§6.3 RAG](../part-6-applied-llm-engineering/03-rag.md)

## Related Topics
[Retrieval Strategies](09-retrieval-strategies.md) · [Embeddings & Vector Search](../part-6-applied-llm-engineering/02-embeddings-vector-search.md) · [RAG](../part-6-applied-llm-engineering/03-rag.md)
