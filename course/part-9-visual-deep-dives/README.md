# Part 9 — Visual Deep Dives & Expanded Topics

> [← Course home](../README.md)

This part zooms in — **with diagrams** — on the questions students ask most: *how does an LLM actually turn text into the next word? what is each "node" doing? how does the KV cache make generation fast? what exactly are neurons, CNNs, RNNs, embeddings, and the different kinds of retrieval — and when do I use LangChain vs LangGraph?* Each section is a guided walkthrough; the earlier Parts hold the full math and code.

All diagrams are standalone SVG files in [`assets/`](../../assets) referenced by relative path, so they render on **GitHub, VS Code, Obsidian, Typora, JupyterLab, and any browser**.

| # | Topic | What it answers |
|---|-------|-----------------|
| 9.1 | [The Big Picture — How an LLM Works End-to-End](01-llm-end-to-end.md) | Prompt → tokens → vectors → blocks → logits → next token, then the loop |
| 9.2 | [How the Next Token Is Predicted](02-next-token-prediction.md) | Why text is split into tokens and how attention uses context |
| 9.3 | [Inside the Transformer — What Each "Node" Does](03-inside-the-transformer.md) | Attention heads (across tokens) vs FFN neurons (within a token) |
| 9.4 | [The KV Cache — Step by Step](04-kv-cache.md) | Prefill vs decode; the $O(n^2)\to O(n)$ trick that makes generation fast |
| 9.5 | [Neurons, Nodes & Activation Functions](05-neurons-activations.md) | The neuron equation and ReLU/GELU/Sigmoid/Tanh |
| 9.6 | [CNNs at a Glance](06-cnns-at-a-glance.md) | Convolution, pooling, depth → abstraction |
| 9.7 | [RNNs & LSTMs at a Glance](07-rnns-lstms-at-a-glance.md) | Recurrence, gates, and why attention replaced them |
| 9.8 | [Embeddings & Vector Databases](08-embeddings-vector-databases.md) | Meaning → geometry; indexing and ANN querying |
| 9.9 | [Retrieval Strategies (incl. Hierarchical)](09-retrieval-strategies.md) | Naive vs hybrid+rerank vs heading-first hierarchical retrieval |
| 9.10 | [LangChain vs LangGraph](10-langchain-vs-langgraph.md) | Linear pipelines vs stateful agent graphs, with code |

> This part is intentionally a **visual recap** that ties the whole book together. For the full math, derivations, and runnable code, follow the "Go deeper" links into Parts 3, 4, 6, and 7.
