# Part 7 — Production, Deployment & LLMOps

This part bridges the gap between a working prototype and a production-grade LLM service. You will learn how to optimize inference throughput, choose the right deployment model, instrument end-to-end observability, and keep costs under control as traffic scales. By the end you will be able to stand up, operate, and continuously improve an LLM system that meets real SLOs.

[← Course home](../README.md)

---

## Topics

| # | File | Description |
|---|------|-------------|
| 7.1 | [Inference Optimization](01-inference-optimization.md) | KV cache, PagedAttention, continuous batching, speculative decoding, and serving runtimes (vLLM, TGI, SGLang). |
| 7.2 | [Deployment Patterns](02-deployment-patterns.md) | API vs. self-host tradeoffs, the cost/latency/control triangle, serverless/dedicated/hybrid options, and break-even analysis. |
| 7.3 | [Observability & Monitoring](03-observability-monitoring.md) | Distributed tracing, LLM metrics, drift detection, LLM-as-judge evaluation, and tooling (LangSmith, Langfuse, OpenTelemetry). |
| 7.4 | [MLOps Fundamentals](04-mlops-fundamentals.md) | CI/CD for ML, model registries, data and version control, experiment tracking, and reproducibility practices. |
| 7.5 | [Distributed Training](05-distributed-training.md) | Data, tensor, and pipeline parallelism; FSDP; ZeRO optimizer stages; and DeepSpeed configuration. |
| 7.6 | [LLM Gateways, Proxies & Rate Limiting](06-llm-gateways-proxies-rate-limiting.md) | LiteLLM/Portkey-style unified API gateways, model routing, token-bucket and sliding-window rate limiting, budgets, and multi-provider failover. |
| 7.7 | [Productionizing Pipelines](07-productionizing-pipelines.md) | Reference architectures, async queues, RAG index refresh, eval gates, canary/blue-green/shadow deployments, guardrails, and SLO design. |
| 7.8 | [Cost Optimization](08-cost-optimization.md) | Prompt and semantic caching, model cascades, quantization for serving, throughput math, API-vs-self-host break-even, and unit economics. |

---

## Part Project — Serve, Optimize & Operate an LLM Service

**Goal:** Take a model from a local checkpoint to a production-ready endpoint with full operational coverage.

**Deliverables:**

1. **vLLM endpoint** — Stand up a vLLM server, tune continuous-batching parameters, and benchmark throughput (tokens/sec) and latency (TTFT, ITL) under realistic load.
2. **Gateway with rate limiting** — Layer a LiteLLM (or equivalent) gateway in front of the endpoint; implement per-tenant token-bucket rate limiting and a monthly budget cap; add a secondary API provider as failover.
3. **Observability** — Instrument the full request path with OpenTelemetry traces; emit LLM-specific metrics (token counts, latency histograms, cache hit rate) to a dashboard; wire an LLM-as-judge eval that flags quality regressions.
4. **Eval CI gate** — Add a GitHub Actions (or equivalent) workflow that runs your eval suite on every PR and blocks merge if pass-rate drops below threshold.
5. **Cost analysis** — Write a one-page break-even analysis comparing your self-hosted vLLM setup against the equivalent API provider cost at three traffic levels (low / medium / high), accounting for GPU amortization, idle cost, and egress.

**Acceptance criteria:** The endpoint sustains target throughput under load, the gateway correctly enforces rate limits, the dashboard shows live traces and metrics, the CI gate catches a deliberately injected regression, and the cost analysis is grounded in real measured numbers.
