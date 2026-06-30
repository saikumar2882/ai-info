# 9.9 Retrieval Strategies — Including Hierarchical Retrieval

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** Not all retrieval is "embed everything and grab top-k." The strategy strongly affects quality. Three families: naive flat retrieval; hybrid + rerank; and hierarchical (headings/summaries first, then drill into detailed chunks).

![retrieval_hierarchical diagram](../../assets/retrieval_hierarchical.svg)

*Figure 9.9 — Three approaches: naive flat retrieval; hybrid + rerank; and hierarchical retrieval, which matches summaries/headings first and only then drills into the detailed chunks.*

**1. Naive (flat) retrieval.** Embed the query, return the top-k chunks, answer. Simple, but it misses exact keywords and **loses document structure** (a chunk is retrieved with no awareness of which section it came from).

**2. Hybrid + rerank.** Combine **dense** (vector) and **sparse/keyword** (BM25) retrieval, then reorder candidates with a **cross-encoder reranker**. This is the highest-ROI upgrade for most apps and fixes proper-noun/keyword misses ([§6.3](../part-6-applied-llm-engineering/03-rag.md)).

**3. Hierarchical retrieval ("headings first, then full data").** Search a **coarse level first** — document or section **summaries/headings** — pick the best-matching section, and only **then** retrieve the **detailed chunks within it**. This keeps document structure, narrows the search, and improves precision:
- Query *"what's the 401k match?"* → match the **"Benefits"** section summary (not HR or IT) → fetch only Benefits' detailed chunks → answer.

This family has several named variants you'll see in LlamaIndex/LangChain:
- **Parent-document / small-to-big:** retrieve on small precise chunks but feed the LLM the **larger parent** passage.
- **Auto-merging:** if many sibling child-chunks match, merge up to their parent automatically.
- **Summary index / document-summary retrieval:** route via per-document summaries first.
- **Recursive retrieval & RAPTOR:** build a **tree** of summaries-of-summaries and traverse it for very large corpora.

**Minimal two-level (heading-first) retrieval in code:**
```python
import numpy as np
from sentence_transformers import SentenceTransformer
emb = SentenceTransformer("all-MiniLM-L6-v2")

# Corpus organized by section -> its detailed chunks
corpus = {
  "Benefits": ["401k match is 5% of salary.", "Health plan covers dental and vision."],
  "HR policies": ["PTO accrues at 1.5 days/month.", "Remote work allowed 3 days/week."],
  "IT setup": ["Request a laptop via the IT portal.", "VPN uses Okta SSO."],
}
section_names = list(corpus)
section_vecs = emb.encode(section_names, normalize_embeddings=True)   # level 1: headings

def hierarchical_search(query, k=2):
    q = emb.encode([query], normalize_embeddings=True)[0]
    # Level 1: pick the best section (heading-first)
    best = section_names[int(np.argmax(section_vecs @ q))]
    # Level 2: search only inside that section's detailed chunks
    chunks = corpus[best]
    cvecs = emb.encode(chunks, normalize_embeddings=True)
    order = np.argsort(cvecs @ q)[::-1][:k]
    return best, [chunks[i] for i in order]

print(hierarchical_search("what is the 401k match?"))
# -> ('Benefits', ['401k match is 5% of salary.', 'Health plan covers dental and vision.'])
```

## Go deeper
- Chunking, hybrid search, rerankers, GraphRAG, and RAG evaluation: [§6.3 RAG](../part-6-applied-llm-engineering/03-rag.md)
- Embedding the corpus and querying it: [§6.2 Embeddings & Vector Search](../part-6-applied-llm-engineering/02-embeddings-vector-search.md)

## Related Topics
[Embeddings & Vector Databases](08-embeddings-vector-databases.md) · [RAG](../part-6-applied-llm-engineering/03-rag.md)
