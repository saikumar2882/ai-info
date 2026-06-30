# Part 6 — Applied LLM Engineering

Part 6 moves from understanding how language models work to building reliable systems on top of them. You will learn how to craft prompts that consistently produce the outputs you need, wire models to structured-output schemas and external tools, design and optimise multi-stage RAG pipelines, evaluate those pipelines with automated metrics, and expose your work as interoperable MCP servers. The techniques here are the ones practitioners reach for every day — they do not require retraining a model, only careful engineering around one.

---

## Files in This Part

| File | Topic | Description |
|------|-------|-------------|
| [README.md](README.md) | Part index | This file — overview, table of contents, and navigation links |
| [01-prompt-engineering.md](01-prompt-engineering.md) | Prompt Engineering | Techniques for improving LLM outputs: few-shot, chain-of-thought, self-consistency, decomposition, structured & role prompting, meta-prompting, model routing |
| [02-embeddings-vector-search.md](02-embeddings-vector-search.md) | Embeddings & Vector Search | Contrastive embeddings, ANN indexes (HNSW, IVF-PQ), and vector databases (Qdrant, Chroma, Pinecone, pgvector, FAISS) |
| [03-rag.md](03-rag.md) | Retrieval-Augmented Generation | Full RAG pipeline plus deep RAG optimisation: chunking, hybrid search, reranking, query transforms, GraphRAG, agentic retrieval, evaluation |
| [04-agents-tool-use.md](04-agents-tool-use.md) | AI Agents & Tool Use | ReAct loop, tool/function design, single- vs multi-agent systems, LangGraph orchestration, memory, and loop guards |
| [05-model-context-protocol.md](05-model-context-protocol.md) | Model Context Protocol (MCP) | The MCP spec, building servers with FastMCP, clients, transports, and security; the "USB-C for AI" integration standard |
| [06-structured-outputs-function-calling.md](06-structured-outputs-function-calling.md) | Structured Outputs & Function Calling | JSON mode, schema-constrained decoding, `instructor`/Pydantic typed extraction, and tool-calling mechanics |
| [07-evaluating-llm-apps.md](07-evaluating-llm-apps.md) | Evaluating LLM Applications | LLM-as-judge, RAGAS metrics, offline/online eval, regression testing, tracing, and the benchmark landscape |
| [08-chatbots-conversational-memory.md](08-chatbots-conversational-memory.md) | Chatbots & Conversational Memory | Improving chatbots: memory strategies, session state, multi-turn context, persona design, guardrails, streaming UX, fallbacks, human handoff |
| [99-project.md](99-project.md) | Capstone Project | End-to-end production RAG agent with hybrid retrieval, LangGraph routing, MCP server, RAGAS evaluation, and tracing |

---

## Part Themes

- **Improving LLM Outputs** — prompt engineering, structured output, and function calling let you reliably shape what a model returns without any fine-tuning.
- **Optimising RAG Systems** — hybrid retrieval, cross-encoder reranking, and citation-enforcing prompts each lift measurable RAGAS metrics; the capstone project traces the gains step by step.
- **Improving Chatbots** — agentic wrappers (LangGraph), tool use, MCP servers, and observability tracing turn a single-turn Q&A system into a stateful, debuggable assistant.

---

## Prerequisites

This part assumes you have completed:

- [Part 4 — Transformers & LLMs](../part-4-transformers-llms/01-self-attention.md): attention, tokenisation, and how decoder-only models generate text.
- [Part 5 — Training & Alignment](../part-5-training-alignment/README.md): fine-tuning, RLHF, and instruction-following behaviour.

Familiarity with Python async/await and basic REST APIs is helpful but not required.

---

## Next Steps

After finishing Part 6, continue to:

[Part 7 — Production LLMOps](../part-7-production-llmops/README.md)

Part 7 covers deploying and operating LLM applications in production: CI/CD for prompts, latency and cost optimisation, canary deployments, guardrails, and monitoring at scale.

---

[← Course home](../../README.md)
