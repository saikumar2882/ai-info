# §7.8 Cost Optimization

> [← Part 7 index](README.md) · [Course home](../README.md)

**TL;DR.** Running LLMs at scale is expensive by default — but a disciplined stack of techniques (model routing, prompt/semantic caching, quantization, context trimming, spot GPUs, and batching) can reduce a naive API bill by 80–95% with negligible quality loss. The core insight is that production query workloads are highly skewed: a small fraction genuinely requires a frontier model; the rest can be answered cheaply. The engineer's job is to measure, segment, and route aggressively — then close the loop with unit-economics dashboards that make cost drift visible before it becomes a crisis. Every formula in this chapter includes a worked numeric example; every code snippet runs with Python stdlib + numpy only.

---

## Definition

**LLM cost optimization** is the engineering discipline of minimizing the monetary cost of generating high-quality language-model outputs subject to latency, accuracy, and reliability constraints. It spans three layers:

1. **Token economics** — reducing the number of tokens billed, or the per-token price, through caching, compression, and model selection.
2. **Infrastructure economics** — maximizing the useful work extracted from each GPU-hour through quantization, batching, and spot/preemptible instances.
3. **Architectural economics** — restructuring workflows so expensive model calls are reserved for queries that genuinely require them (routing, cascades, distillation).

---

### Cost Anatomy

| Cost driver | Dominant in | Typical share |
|---|---|---|
| GPU compute (A100/H100) | Self-hosted | 60–80% of total |
| API token fees | API-first | 70–90% of total |
| Embedding inference | Both | 2–8% |
| Object storage (logs, model weights) | Self-hosted | 3–10% |
| Egress / networking | Self-hosted | 2–5% |
| Human evaluation & labeling | Both | 5–15% |

**GPU compute** dominates self-hosted deployments. A single H100 SXM5 at on-demand pricing runs ~$5.50/hr (mid-2026); a 70B-parameter BF16 model needs 2× A100 (≈$6/hr) minimum. Idle time is the enemy: a GPU sitting at 10% utilization still bills the full rate.

**API tokens** dominate cloud-first deployments. The per-token price is transparent and linear in volume but hides variance: output tokens cost 4–10× more per unit than input tokens, so a response that unexpectedly produces 2,000 tokens instead of 200 blows the per-request budget by 10×.

**Storage** is often underestimated. A 70B model in BF16 is 140 GB; if you store 10 fine-tuned checkpoints, that is 1.4 TB in S3 at $0.023/GB/month = $32/month — trivial. But log storage for 10M requests/day at 2 KB per log = 20 GB/day = 600 GB/month = ~$14/month, and LLM traces can be 10× larger.

**Human evaluation** is typically charged per task ($0.05–$0.30 per evaluation) and can become the dominant cost for quality-gating pipelines.

---

### Model Price Table (mid-2026 approximate snapshots)

> Prices change frequently. Always verify current pricing at provider documentation before budgeting. These are approximate mid-2026 snapshots provided for illustration.

| Model | Input $/1M tok | Output $/1M tok | Context | Notes |
|---|---|---|---|---|
| GPT-4o | $2.50 | $10.00 | 128K | OpenAI flagship |
| GPT-4o-mini | $0.15 | $0.60 | 128K | OpenAI efficient tier |
| Claude 3.5 Sonnet | $3.00 | $15.00 | 200K | Anthropic flagship |
| Claude 3 Haiku | $0.25 | $1.25 | 48K | Anthropic efficient tier |
| Gemini 1.5 Pro | $3.50 | $10.50 | 1M | Google flagship |
| Gemini Flash 1.5 | $0.075 | $0.30 | 1M | Google efficient tier |
| Llama-3-70B (self-host est.) | ~$0.50 | ~$0.75 | 131K | Estimated at 2× A100, batch=32 |

Effective blended $/1M token for a request with 1000 input + 500 output tokens:

| Model | Blended cost per req | Cost at 100K req/day/month |
|---|---|---|
| GPT-4o | $0.00750 | $22,500/mo |
| GPT-4o-mini | $0.00045 | $1,350/mo |
| Claude 3.5 Sonnet | $0.01050 | $31,500/mo |
| Claude 3 Haiku | $0.000875 | $2,625/mo |
| Gemini Flash 1.5 | $0.000225 | $675/mo |
| Llama-3-70B (self-host) | variable | fixed GPU cost |

The ratio between the cheapest and most expensive model at this traffic level is **33×**. That gap is the raw material cost optimization works with.

---

### Caching Taxonomy

There are three distinct caching layers, each with different mechanics and savings potential:

**1. Exact-match caching** — The prompt is hashed (SHA-256 of model + messages + parameters). On a cache hit, the stored response is returned without an LLM call. Savings: 100% of the token cost for matched requests. Best for: deterministic, templated queries (report generation, data extraction from fixed schemas, FAQ with exact wording). Implementation: Redis with TTL. Expected hit rate: 5–40% depending on workload diversity.

**2. Semantic caching** — The query is embedded into a dense vector; the nearest neighbor in the cache is found using cosine similarity. If similarity exceeds a threshold τ, the cached response is returned. Savings: 100% of token cost on hits, plus small embedding cost on all requests. Best for: conversational Q&A, customer support, documentation lookup. Expected hit rate: 20–70% for FAQ-heavy workloads. Threshold τ is the critical tuning parameter (see Best Practices).

**3. Prefix caching (provider-side)** — The LLM provider caches the KV cache for a repeated prompt prefix. Subsequent requests that share the same prefix only pay for the new tokens. Savings: 50–90% on input token cost for long, repeated system prompts. Claude charges 10% of normal input price for cache reads (90% discount); OpenAI charges 50% of normal price (50% discount). Zero application-side implementation required — just structure prompts with static content first.

---

### Model Routing Cascades (FrugalGPT Approach)

The cascade pattern (introduced in FrugalGPT, Chen et al. 2023) routes queries sequentially through models from cheapest to most expensive, escalating only when the cheaper model's output quality falls below a threshold.

**Try-and-escalate** (cheap model runs first):
- Query → Small model → Quality gate → Accept OR escalate → Large model

**Pre-classify** (router runs before any model):
- Query → Router classifier → Small model OR Large model

The try-and-escalate approach always pays the small model cost for every request (including those that escalate). The pre-classify approach pays only the router cost (typically negligible) before deciding. For most workloads where the small model handles 60–80% of requests, try-and-escalate is simpler and nearly as cost-effective; pre-classify wins when the small model is expensive.

Empirical results from FrugalGPT on standard benchmarks: **60–80% cost savings** with <1% quality degradation on tasks where cheap models are already capable (FAQ, classification, short-form QA).

---

### Quantization for Serving

Quantization reduces the precision of model weights from 32-bit or 16-bit floats to lower-bit representations, shrinking memory footprint and often increasing throughput:

| Precision | Bits/param | Memory (70B model) | Quality impact | Throughput gain |
|---|---|---|---|---|
| FP32 | 32 | 280 GB | Baseline | 1× |
| BF16 | 16 | 140 GB | Indistinguishable | ~1× |
| FP8 (H100) | 8 | 70 GB | <0.5% degradation | ~1.5–2× |
| INT8 | 8 | 70 GB | <1% degradation | ~1.2–1.5× |
| INT4 (AWQ/GPTQ) | 4 | 35 GB | 1–3% degradation | ~2–4× |

**AWQ** (Activation-aware Weight Quantization): protects the 1% of weights that carry the most activation signal, achieving INT4 quality near INT8. Preferred for production deployment.

**GPTQ**: one-shot post-training quantization using second-order Hessian information. Slightly higher quality than naive INT4 but slower to quantize.

---

### Context Trimming

LLM context windows are expensive: a 200K token context at Claude's $3/1M rate costs $0.60 per request in input tokens alone. Techniques to reduce context:

- **Rolling window**: Keep only the last N turns of a conversation. Drop oldest turns first. Simple, effective, risks losing early context.
- **Hierarchical summarization**: When rolling window triggers, summarize the oldest N turns into a short summary message before appending new turns. Preserves semantic content with 80–90% token reduction.
- **LLMLingua token compression**: A small compressor model removes semantically redundant tokens from long documents while preserving meaning. Achieves 3–5× compression with <5% quality loss on RAG-retrieved context.
- **Selective RAG**: Instead of stuffing the full knowledge base, retrieve only the 3–5 most relevant chunks. Each retrieval step trades token cost for retrieval infrastructure cost.

---

### Spot / Preemptible GPUs

Cloud providers offer spot (AWS), preemptible (GCP), or spot (Azure) GPU instances at 50–80% below on-demand price. The catch: the cloud provider can reclaim the instance with 30–90 seconds notice.

**Engineering requirements to use spot GPUs safely:**
1. Request queue (Redis/SQS) persisting all in-flight requests
2. SIGTERM handler that checkpoints current request state and drains the queue
3. Spot interruption monitor polling cloud metadata every 30 seconds
4. Warm pool: 1–2 on-demand instances always running as fallback
5. Autoscaler (KEDA) scaling warm pool up when spot capacity drops

For batch/async workloads, spot is almost always worth it. For synchronous, latency-sensitive APIs, use spot for overflow capacity only.

---

### GPU Utilization and the Roofline Model

LLM decode is **memory-bandwidth bound** at small batch sizes. Each generated token requires one full read of all model weights from VRAM. This means:

- Adding more compute (TFLOP/s) does not help when bandwidth is the bottleneck
- The only way to improve single-stream latency is more VRAM bandwidth or a smaller model
- **Batching** is the key to GPU efficiency: by processing B requests simultaneously, you amortize the weight-read cost over B tokens

**Model FLOP Utilization (MFU)**: the ratio of achieved FLOPS to peak hardware FLOPS. A well-tuned production serving system should achieve 40–60% MFU for decode. Values below 20% indicate underutilization (small batch size, poor kernel efficiency, or memory fragmentation).

---

### Break-Even Analysis: API vs. Self-Host

The break-even framework answers: "At what monthly request volume does self-hosting become cheaper than paying the API?"

Let:
- $F$ = monthly fixed cost of self-hosting (GPU compute + engineering overhead)
- $c_{\text{api}}$ = API cost per token
- $c_{\text{self\_var}}$ = variable cost per token (self-hosted: near zero for power/networking)

Self-hosting wins when: $F < n \cdot (c_{\text{api}} - c_{\text{self\_var}})$

Break-even volume: $N^* = F / (c_{\text{api}} - c_{\text{self\_var}})$

At volumes above $N^*$, self-hosting is cheaper; below it, use the API.

---

### Unit Economics Tracking

Unit economics turns raw cost figures into actionable business metrics:

| Metric | Definition | Target |
|---|---|---|
| Cost per request | Total monthly LLM cost / monthly requests | <$0.01 for chat |
| Cost per user per month | Total monthly cost / MAU | <$0.50 for freemium |
| Cost per query answered | Cost / (requests × success_rate) | Track trend |
| Cache savings rate | $ saved by cache / $ that would have been spent | >30% |
| Model routing efficiency | % queries to cheap model × quality preservation | >60% cheap routing |
| GPU utilization (self-host) | Average MFU | >40% |

---

## Intuition

### The Cost Optimization Hierarchy

Cost optimization has a natural priority order. Tackle the highest-leverage items first:

```
1. Eliminate unnecessary work     [highest impact, lowest effort]
   - Cache exact-match queries
   - Deduplicate repeated system prompts via prefix caching
   - Short-circuit obvious non-LLM tasks (keyword lookups, SQL queries)

2. Route to cheaper models        [high impact, medium effort]
   - Model cascade (FrugalGPT pattern)
   - Distill task-specific small model for high-volume routes

3. Compress inputs and context    [medium impact, low effort]
   - Rolling window or summarization for long conversations
   - LLMLingua compression for RAG context
   - Semantic caching for near-duplicate queries

4. Optimize hardware utilization  [medium impact, high effort]
   - Quantization (INT4/INT8/FP8)
   - Continuous batching / maximizing batch size
   - Spot GPU instances for async workloads

5. Squeeze the last 10-20%        [low marginal impact, high effort]
   - Speculative decoding
   - Custom kernels (Flash Attention, Triton)
   - Model distillation / pruning
```

**Why the biggest wins come from reducing unnecessary work, not squeezing hardware**: A request that is never sent to the LLM saves 100% of its cost. A request processed at 80% GPU MFU instead of 40% saves 0% — the bill is the same; you just get more requests per hour. Reducing unnecessary work is the only path to zero cost; hardware optimization reduces cost-per-request but not total cost.

### The Compounding Multiplier Mental Model

Think of cost reduction as a sequence of multipliers applied to your baseline bill:

| Technique | Typical multiplier | Notes |
|---|---|---|
| Baseline | 1.00× | Starting point |
| Model routing (70% to small model) | 0.37× | Biggest single lever |
| Semantic caching (40% hit rate) | 0.60× | Applied on remaining |
| Prefix caching (60% of input cached) | 0.65× | Applied on remaining |
| INT4 quantization (self-host) | 0.50× | Applied on GPU cost |
| Context trimming (20% reduction) | 0.80× | Applied on remaining |
| Spot GPUs (70% discount) | 0.30× | Applied on GPU cost |

Compounding from $10,000 baseline: $10,000 × 0.37 × 0.60 × 0.65 × 0.50 × 0.80 ≈ **$578/month** — a 94% reduction. No single technique gets close to this; the stack does.

**The law of diminishing returns**: the first 50% cost reduction is relatively easy (switch models, add caching). The next 30% requires real engineering effort. The final 10–15% requires deep systems expertise and may not be worth the effort.

---

## The Math

### 1. Baseline Cost Formula

For an API-served model, the cost of a single request is:

$$
C_{\text{req}} = \frac{n_{\text{in}} \cdot p_{\text{in}} + n_{\text{out}} \cdot p_{\text{out}}}{10^6}
$$

where:
- $n_{\text{in}}$ = number of input (prompt) tokens
- $n_{\text{out}}$ = number of output (completion) tokens
- $p_{\text{in}}$ = price per 1M input tokens (USD)
- $p_{\text{out}}$ = price per 1M output tokens (USD)

**Worked example.** Claude 3.5 Sonnet ($3/1M in, $15/1M out). Request: 800 input + 300 output tokens:

$$
C_{\text{req}} = \frac{800 \times 3 + 300 \times 15}{10^6} = \frac{2400 + 4500}{10^6} = \$0.0069
$$

At 100,000 requests/day: $0.0069 × 100,000 × 30 = **$20,700/month**.

---

### 2. Break-Even Derivation: API vs. Self-Host

Let $F$ = monthly fixed cost of self-hosting (GPU + eng overhead), $c_{\text{api}}$ = API $/token, $c_{\text{var}}$ = self-host marginal $/token (≈0), $n$ = monthly tokens processed.

**API total cost**: $C_{\text{api}} = n \cdot c_{\text{api}}$

**Self-host total cost**: $C_{\text{self}} = F + n \cdot c_{\text{var}} \approx F$

**Break-even**: set $C_{\text{api}} = C_{\text{self}}$:

$$
n \cdot c_{\text{api}} = F \implies N^* = \frac{F}{c_{\text{api}} - c_{\text{var}}} \approx \frac{F}{c_{\text{api}}}
$$

In terms of requests (with $t$ avg tokens/request):

$$
R^* = \frac{N^*}{t} = \frac{F}{c_{\text{api}} \cdot t}
$$

**Worked example.** Self-host Llama 3.1 70B on 2× A100:
- $F = 2 \times \$3.00 \times 24 \times 30 + \$2000 = \$4320 + \$2000 = \$6320$/month
- API equivalent: GPT-4o blended at $c_{\text{api}} = 6 \times 10^{-6}$ $/token
- Average $t = 1500$ tokens/request

$$
R^* = \frac{6320}{6 \times 10^{-6} \times 1500} = \frac{6320}{0.009} \approx 702{,}222 \text{ req/month} \approx 23{,}400 \text{ req/day}
$$

Below 23,400 req/day: use the API. Above it: self-hosting saves money.

---

### 3. Semantic Cache Expected Savings

Let $h$ = cache hit rate (0 ≤ h ≤ 1), $C_{\text{api}}$ = cost per request without cache, $C_{\text{embed}}$ = cost of embedding lookup per request.

**Expected cost per request with caching:**

$$
\mathbb{E}[C_{\text{cached}}] = (1 - h) \cdot C_{\text{api}} + h \cdot C_{\text{embed}}
$$

Since $C_{\text{embed}} \ll C_{\text{api}}$:

$$
\mathbb{E}[\text{savings}] \approx h \cdot C_{\text{api}}
$$

For a Zipf-distributed workload with exponent $\alpha$ and cache of size $k$ (out of $N$ unique queries):

$$
h_k = \frac{\sum_{r=1}^{k} r^{-\alpha}}{\sum_{j=1}^{N} j^{-\alpha}}
$$

For $\alpha = 1.2$, $k = 10{,}000$, $N = 100{,}000$: $h_k \approx 0.62$ (62% hit rate).

**Worked example.** $C_{\text{api}} = \$0.007$/req, $h = 0.62$, $C_{\text{embed}} = \$0.0001$/req:

$$
\mathbb{E}[C_{\text{cached}}] = 0.38 \times 0.007 + 0.62 \times 0.0001 = 0.00266 + 0.000062 \approx \$0.00272
$$

vs $\$0.007$ uncached. **Savings: 61%.**

---

### 4. Cascade Expected Cost

For a two-model cascade where the small model runs first on every query:

$$
\mathbb{E}[C_{\text{cascade}}] = p_s \cdot c_s + (1 - p_s) \cdot (c_s + c_L)
$$

where $p_s$ = fraction accepted by small model, $c_s$ = small model cost, $c_L$ = large model cost. Simplifying:

$$
\mathbb{E}[C_{\text{cascade}}] = c_s + (1 - p_s) \cdot c_L
$$

For a pre-classify router (router runs before any model call):

$$
\mathbb{E}[C_{\text{cascade}}] = p_s \cdot c_s + (1 - p_s) \cdot c_L + c_{\text{router}}
$$

where $c_{\text{router}} \ll c_s$.

For a general N-stage sequential cascade:

$$
\mathbb{E}[C] = \sum_{i=1}^{N} \left(\prod_{j=1}^{i-1}(1-p_j)\right) p_i \sum_{k=1}^{i} c_k
$$

**Worked example.** $p_s = 0.70$, $c_s = \$0.001$, $c_L = \$0.012$, $c_{\text{router}} = \$0.00002$:

$$
\mathbb{E}[C] = 0.70 \times 0.001 + 0.30 \times 0.012 + 0.00002 = 0.0007 + 0.0036 + 0.00002 = \$0.00432
$$

vs always-large: $\$0.012$. **Savings: 64%.**

---

### 5. Context Compression Cost Impact

If context compression reduces average input tokens by a fraction $r$ (compression ratio):

$$
C_{\text{compressed}} = C_{\text{original}} \times (1 - r)
$$

For input-heavy workloads where $n_{\text{in}} \gg n_{\text{out}}$:

$$
\Delta C \approx r \cdot n_{\text{in}} \cdot \frac{p_{\text{in}}}{10^6}
$$

**Worked example.** RAG context: 3,000 tokens in, 200 tokens out. LLMLingua achieves $r = 0.65$ compression:

$$
C_{\text{original}} = \frac{3000 \times 3 + 200 \times 15}{10^6} = \$0.012
$$

$$
C_{\text{compressed}} = \frac{1050 \times 3 + 200 \times 15}{10^6} = \$0.00615
$$

$$\text{Savings: } 48.75\%$$

---

### 6. Quantization Memory Savings

A model with $P$ parameters at $b$ bits/parameter uses:

$$
M = \frac{P \times b}{8 \times 10^9} \text{ GB}
$$

Memory reduction ratio from precision $b_1$ to $b_2$:

$$
R_M = \frac{b_1}{b_2}
$$

FP16 → INT4: $R_M = 16/4 = 4\times$ (4× more models fit in the same GPU cluster)

Since GPU cost scales with number of GPUs required:

$$
C_{\text{quant}} = C_{\text{baseline}} \times \frac{b_2}{b_1} = C_{\text{baseline}} / R_M
$$

**Worked example.** Llama 70B serving on BF16 requires 2× A100 at $\$6$/hr. INT4 (AWQ) requires 1× A100 at $\$3$/hr:

$$
C_{\text{INT4}} = \$3/\text{hr} \quad \text{vs} \quad C_{\text{BF16}} = \$6/\text{hr}
$$

**Savings: 50% on GPU compute costs.**

---

### 7. GPU Roofline Model

The achievable inference throughput is bounded by two limits:

$$
T_{\text{decode}} = \min\left(\text{Peak Compute [FLOP/s]},\ \text{Bandwidth [B/s]} \times \text{Arithmetic Intensity [FLOP/B]}\right)
$$

For LLM decode, arithmetic intensity is approximately:

$$
I = \frac{2P}{2 \times b/8 \times P} = \frac{1}{b/8} \text{ FLOP/Byte} = \frac{8}{b} \text{ FLOP/Byte}
$$

At BF16 ($b=16$): $I = 0.5$ FLOP/Byte — solidly memory-bandwidth bound for batch ≤ ~32.

Single-stream decode throughput (memory-bandwidth limited):

$$
T_1 = \frac{\text{BW} \times \eta}{M_{\text{model}}} \text{ tokens/s}
$$

where $M_{\text{model}}$ is model size in bytes and $\eta$ is utilization fraction.

Batched throughput (linear until compute-bound):

$$
T_B = \min\!\left(B \times T_1,\ \frac{\text{FLOP/s}}{2 \times P}\right)
$$

**Worked example.** A100 (2 TB/s BW, $\eta = 0.80$), BF16 70B (140 GB):

$$
T_1 = \frac{2 \times 10^{12} \times 0.80}{140 \times 10^9} \approx 11.4 \text{ tok/s per stream}
$$

With batch $B = 32$: $T_{32} = 32 \times 11.4 = 365$ tok/s (still BW-bound).

---

### 8. MFU (Model FLOP Utilization)

$$
\text{MFU} = \frac{\text{Achieved TFLOP/s}}{\text{Peak TFLOP/s of hardware}}
$$

The achieved FLOP/s during a forward pass generating $T$ tokens/s on a model with $P$ parameters:

$$
\text{Achieved FLOP/s} = T \times 2P
$$

(Factor of 2: multiply + accumulate per weight)

For A100 (312 TFLOP/s FP16), generating 365 tok/s on 70B:

$$
\text{MFU} = \frac{365 \times 2 \times 70 \times 10^9}{312 \times 10^{12}} = \frac{5.11 \times 10^{13}}{3.12 \times 10^{14}} \approx 16.4\%
$$

This is below the target of 40%. Increase batch size to approach the compute-bound regime.

---

### 9. Throughput-Cost Tradeoff Under Fixed Budget (Little's Law)

Little's Law: in a stable queuing system:

$$
L = \lambda \times W
$$

where $L$ = mean number of requests in system, $\lambda$ = arrival rate (req/s), $W$ = mean time in system (latency, s).

Under a fixed cost budget $B$ (USD/month) and cost per request $C$:

$$
\lambda_{\max} = \frac{B}{C \times T_{\text{month}}}
$$

where $T_{\text{month}} = 30 \times 24 \times 3600 = 2{,}592{,}000$ seconds/month.

**Worked example.** $B = \$5000$/month, $C = \$0.007$/req:

$$
\lambda_{\max} = \frac{5000}{0.007 \times 2{,}592{,}000} \approx 0.276 \text{ req/s} = 23{,}900 \text{ req/day}
$$

Exceeding this rate exceeds the budget. The budget tracker must enforce this limit dynamically.

---

### 10. Prefix Cache Discount Model

When a fraction $f$ of input tokens come from a cached prefix (at discount factor $d$, e.g., $d = 0.10$ for Claude):

$$
C_{\text{prefix-cached}} = \frac{n_{\text{in}} \left[(1 - f) \cdot p_{\text{in}} + f \cdot d \cdot p_{\text{in}}\right] + n_{\text{out}} \cdot p_{\text{out}}}{10^6}
$$

$$= \frac{n_{\text{in}} \cdot p_{\text{in}} \cdot [1 - f(1-d)] + n_{\text{out}} \cdot p_{\text{out}}}{10^6}$$

Maximum savings (entire input is cached prefix, $f \to 1$):

$$
\text{Savings}_{\max} = f(1 - d) \cdot \frac{n_{\text{in}} \cdot p_{\text{in}}}{10^6}
$$

**Worked example.** System prompt = 2,000 tokens (cached at $d = 0.10$), user = 200 tokens, output = 400 tokens. Claude Sonnet $p_{\text{in}} = 3$, $p_{\text{out}} = 15$:

$f = 2000/2200 \approx 0.909$

$$
C_{\text{cached}} = \frac{2000 \times 0.10 \times 3 + 200 \times 3 + 400 \times 15}{10^6} = \frac{600 + 600 + 6000}{10^6} = \$0.0072
$$

vs no caching: $\frac{2200 \times 3 + 400 \times 15}{10^6} = \$0.0126$.

**Savings: 42.9%** from prefix caching alone.

---

## Code

```python
"""
LLM Cost Optimization Toolkit
==============================
Runnable with Python 3.9+ stdlib and numpy only.
No external LLM libraries required — all LLM calls are stubbed.
Run: python 08-cost-optimization.py
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

# Optional numpy for semantic cache — falls back to pure Python if absent
try:
    import numpy as np
    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


# ===========================================================================
# 1. COST CALCULATOR
# ===========================================================================

@dataclass
class ModelPricing:
    """
    Per-million-token pricing for a model.
    All prices in USD per 1,000,000 tokens.
    NOTE: mid-2026 snapshots — verify current pricing before use.
    """
    name: str
    input_per_1m: float    # USD per 1M input tokens
    output_per_1m: float   # USD per 1M output tokens
    context_window: int    # maximum context in tokens
    notes: str = ""

    def cost_per_request(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_prefix_tokens: int = 0,
        cache_read_discount: float = 0.10,
    ) -> float:
        """
        Compute USD cost of a single request.

        Args:
            input_tokens:          total input tokens (including cached prefix)
            output_tokens:         generated tokens
            cached_prefix_tokens:  portion of input served from prefix cache
            cache_read_discount:   fraction of normal input price for cache reads
                                   (0.10 = 90% discount, Claude default)
        """
        uncached = input_tokens - cached_prefix_tokens
        cached   = cached_prefix_tokens
        in_cost  = (uncached * self.input_per_1m +
                    cached   * self.input_per_1m * cache_read_discount) / 1e6
        out_cost = output_tokens * self.output_per_1m / 1e6
        return in_cost + out_cost


# Mid-2026 snapshot — prices change frequently; always verify.
MODELS: dict[str, ModelPricing] = {
    "gpt-4o":            ModelPricing("gpt-4o",             2.50, 10.00, 128_000,
                                      "OpenAI flagship (mid-2026 snapshot)"),
    "gpt-4o-mini":       ModelPricing("gpt-4o-mini",        0.15,  0.60, 128_000,
                                      "OpenAI efficient (mid-2026 snapshot)"),
    "claude-3-5-sonnet": ModelPricing("claude-3-5-sonnet",  3.00, 15.00, 200_000,
                                      "Anthropic flagship (mid-2026 snapshot)"),
    "claude-3-haiku":    ModelPricing("claude-3-haiku",     0.25,  1.25,  48_000,
                                      "Anthropic efficient (mid-2026 snapshot)"),
    "gemini-1-5-pro":    ModelPricing("gemini-1-5-pro",     3.50, 10.50, 1_000_000,
                                      "Google flagship (mid-2026 snapshot)"),
    "gemini-flash-1-5":  ModelPricing("gemini-flash-1-5",   0.075, 0.30, 1_000_000,
                                      "Google efficient (mid-2026 snapshot)"),
    "llama-3-70b-self":  ModelPricing("llama-3-70b-self",   0.50,  0.75, 131_072,
                                      "Self-hosted 70B est. 2×A100 batch=32 (mid-2026 snapshot)"),
}


class CostCalculator:
    """
    Track per-model, per-user, per-feature costs with unit economics.

    Usage:
        calc = CostCalculator()
        calc.record(model_name="gpt-4o-mini", user_id="u1", feature="chat",
                    input_tokens=800, output_tokens=300)
        calc.print_unit_economics(monthly_active_users=5000)
    """

    def __init__(self) -> None:
        self._events: list[dict] = []

    def record(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        user_id: str = "unknown",
        feature: str = "unknown",
        cached_prefix_tokens: int = 0,
        cache_hit: bool = False,
    ) -> float:
        """
        Record an LLM call. Returns the USD cost of this call.
        Returns 0.0 for cache hits (no LLM call was made).
        """
        if cache_hit:
            cost = 0.0
        else:
            model = MODELS.get(model_name)
            if model is None:
                raise ValueError(f"Unknown model: {model_name}. "
                                 f"Available: {list(MODELS)}")
            cost = model.cost_per_request(input_tokens, output_tokens,
                                          cached_prefix_tokens)

        self._events.append({
            "ts": time.time(),
            "model": model_name,
            "user": user_id,
            "feature": feature,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost,
            "cache_hit": cache_hit,
        })
        return cost

    def total_cost(self) -> float:
        return sum(e["cost_usd"] for e in self._events)

    def total_requests(self) -> int:
        return len(self._events)

    def cost_by_model(self) -> dict[str, float]:
        result: dict[str, float] = defaultdict(float)
        for e in self._events:
            result[e["model"]] += e["cost_usd"]
        return dict(result)

    def cost_by_feature(self) -> dict[str, float]:
        result: dict[str, float] = defaultdict(float)
        for e in self._events:
            result[e["feature"]] += e["cost_usd"]
        return dict(result)

    def cost_by_user(self) -> dict[str, float]:
        result: dict[str, float] = defaultdict(float)
        for e in self._events:
            result[e["user"]] += e["cost_usd"]
        return dict(result)

    def cache_hit_rate(self) -> float:
        if not self._events:
            return 0.0
        hits = sum(1 for e in self._events if e["cache_hit"])
        return hits / len(self._events)

    def print_unit_economics(self, monthly_active_users: int = 1) -> None:
        total = self.total_cost()
        n_req = self.total_requests()
        if n_req == 0:
            print("No events recorded.")
            return

        avg_cost_per_req = total / n_req
        cost_per_user = total / monthly_active_users

        print(f"\n{'='*65}")
        print(f"Unit Economics Report")
        print(f"{'='*65}")
        print(f"  Total requests:          {n_req:>10,}")
        print(f"  Total cost:              ${total:>10.4f}")
        print(f"  Cost per request:        ${avg_cost_per_req:>10.6f}")
        print(f"  Cost per MAU/month:      ${cost_per_user:>10.4f}"
              f"  ({monthly_active_users:,} MAU)")
        print(f"  Cache hit rate:          {self.cache_hit_rate():>9.1%}")

        print(f"\n  By model:")
        for m, c in sorted(self.cost_by_model().items(), key=lambda x: -x[1]):
            pct = c / total * 100 if total else 0
            print(f"    {m:<25} ${c:>8.4f}  ({pct:.1f}%)")

        print(f"\n  By feature:")
        for f, c in sorted(self.cost_by_feature().items(), key=lambda x: -x[1]):
            pct = c / total * 100 if total else 0
            bar = "█" * int(pct / 3)
            print(f"    {f:<20} {bar:<35} ${c:.4f}")

        print(f"{'='*65}\n")


def monthly_cost_table(
    input_tokens_per_req: int,
    output_tokens_per_req: int,
    requests_per_day: int,
    models: Optional[list[ModelPricing]] = None,
    cached_prefix_tokens: int = 0,
) -> None:
    """Print a comparison table of monthly cost across models."""
    if models is None:
        models = list(MODELS.values())

    monthly_requests = requests_per_day * 30
    print(f"\n{'='*75}")
    print(f"Monthly Cost Comparison — mid-2026 snapshot prices")
    print(f"  {requests_per_day:,} req/day · {input_tokens_per_req} in "
          f"+ {output_tokens_per_req} out tokens/req")
    if cached_prefix_tokens:
        print(f"  {cached_prefix_tokens} tokens served from prefix cache per request")
    print(f"{'='*75}")
    print(f"{'Model':<28} {'$/req':>9} {'$/day':>10} {'$/month':>12}")
    print(f"{'-'*75}")
    for m in models:
        cpr     = m.cost_per_request(input_tokens_per_req, output_tokens_per_req,
                                     cached_prefix_tokens)
        daily   = cpr * requests_per_day
        monthly = daily * 30
        print(f"{m.name:<28} ${cpr:>8.5f} ${daily:>10.2f} ${monthly:>12.2f}")
    print(f"{'='*75}")
    print("All prices are mid-2026 approximate snapshots.\n")


# ---------------------------------------------------------------------------
# Demo 1
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Demo 1: Cost Calculator ---")
    rng_demo = random.Random(99)
    calc = CostCalculator()
    features = ["chat", "search", "summary", "code"]
    model_names = list(MODELS.keys())
    for i in range(400):
        mn = rng_demo.choice(["gpt-4o-mini", "claude-3-haiku", "gpt-4o"])
        calc.record(
            model_name=mn,
            user_id=f"user_{i % 50}",
            feature=rng_demo.choice(features),
            input_tokens=rng_demo.randint(200, 1500),
            output_tokens=rng_demo.randint(50, 600),
            cache_hit=(rng_demo.random() < 0.30),
        )
    calc.print_unit_economics(monthly_active_users=50)

    monthly_cost_table(
        input_tokens_per_req=1000,
        output_tokens_per_req=500,
        requests_per_day=100_000,
    )


# ===========================================================================
# 2. BREAK-EVEN ANALYZER
# ===========================================================================

def break_even_analysis(
    gpu_cost_per_hour: float,
    num_gpus: int,
    engineering_monthly: float,
    blended_price_per_token_api: float,
    avg_tokens_per_request: int,
    requests_per_day_scenarios: Optional[list[int]] = None,
) -> None:
    """
    Print a break-even table comparing API vs. self-hosting cost.

    Args:
        gpu_cost_per_hour:              USD/hr for one GPU (on-demand)
        num_gpus:                       number of GPUs in self-hosted setup
        engineering_monthly:            amortized eng + ops cost per month ($)
        blended_price_per_token_api:    blended $/token for equivalent API model
        avg_tokens_per_request:         average total tokens per request (in + out)
        requests_per_day_scenarios:     traffic levels to evaluate

    Algebraic derivation:
        F = gpu_cost_per_hour * num_gpus * 24 * 30 + engineering_monthly
        N* = F / (blended_price_per_token * avg_tokens_per_req)   [req/month]
    """
    if requests_per_day_scenarios is None:
        requests_per_day_scenarios = [
            1_000, 5_000, 10_000, 25_000, 50_000,
            100_000, 250_000, 500_000, 1_000_000,
        ]

    gpu_monthly   = gpu_cost_per_hour * num_gpus * 24 * 30
    fixed_monthly = gpu_monthly + engineering_monthly
    monthly_tokens_breakeven = fixed_monthly / blended_price_per_token_api
    req_breakeven_monthly    = monthly_tokens_breakeven / avg_tokens_per_request
    req_breakeven_daily      = req_breakeven_monthly / 30

    print(f"\n{'='*82}")
    print(f"BREAK-EVEN ANALYSIS: API vs. Self-Hosting  (mid-2026 snapshot prices)")
    print(f"{'='*82}")
    print(f"  Self-host: {num_gpus}× GPU at ${gpu_cost_per_hour}/hr "
          f"= ${gpu_monthly:,.0f}/mo compute + ${engineering_monthly:,.0f}/mo eng "
          f"= ${fixed_monthly:,.0f}/mo fixed")
    print(f"  API blended price: ${blended_price_per_token_api*1e6:.2f}/1M tokens")
    print(f"  Avg tokens/request: {avg_tokens_per_request:,}")
    print(f"  *** Break-even: {req_breakeven_daily:,.0f} req/day "
          f"({req_breakeven_monthly:,.0f} req/month) ***")
    print(f"{'='*82}")
    print(f"{'Req/day':>12} {'API $/mo':>14} {'Self-host $/mo':>16} "
          f"{'Cheaper':>12} {'Save $':>10}")
    print(f"{'-'*82}")

    for rpd in requests_per_day_scenarios:
        monthly_req = rpd * 30
        api_cost    = monthly_req * avg_tokens_per_request * blended_price_per_token_api
        self_cost   = fixed_monthly
        winner      = "API" if api_cost < self_cost else "SELF-HOST"
        saving      = abs(api_cost - self_cost)
        near_be     = "  <-- ~break-even" if abs(rpd/req_breakeven_daily - 1) < 0.4 else ""
        print(f"{rpd:>12,} ${api_cost:>13,.0f} ${self_cost:>15,.0f} "
              f"{winner:>12} ${saving:>9,.0f}{near_be}")

    print(f"{'='*82}\n")


# ---------------------------------------------------------------------------
# Demo 2
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Demo 2: Break-Even Analyzer ---")
    break_even_analysis(
        gpu_cost_per_hour=3.0,       # A100 80GB on-demand (mid-2026 snapshot)
        num_gpus=2,
        engineering_monthly=2_000,
        blended_price_per_token_api=6e-6,   # GPT-4o blended
        avg_tokens_per_request=1_500,
    )


# ===========================================================================
# 3. SEMANTIC CACHE
# ===========================================================================

def _trigram_embed(text: str, dim: int = 64) -> list[float]:
    """
    Deterministic pseudo-embedding via random projection of character trigrams.
    FOR DEMO ONLY — replace with a real embedding model in production.
    """
    ngrams: dict[str, int] = defaultdict(int)
    t = text.lower()
    for i in range(len(t) - 2):
        ngrams[t[i:i+3]] += 1

    rng = random.Random(42)
    seeds = [(rng.randint(0, 2**31),) for _ in range(dim)]
    vector = []
    for d in range(dim):
        val = 0.0
        r2 = random.Random(seeds[d][0])
        for ng, cnt in ngrams.items():
            # Hash the ngram to a projection weight
            h = int(hashlib.md5(f"{d}{ng}".encode()).hexdigest(), 16)
            w = 1.0 if h % 2 == 0 else -1.0
            val += w * cnt
        vector.append(val)

    norm = math.sqrt(sum(v * v for v in vector)) + 1e-10
    return [v / norm for v in vector]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two L2-normalised vectors (pure Python)."""
    if _HAS_NUMPY:
        return float(np.dot(a, b))
    return sum(x * y for x, y in zip(a, b))


@dataclass
class _CacheEntry:
    query:      str
    embedding:  list[float]
    response:   str
    hits:       int = 0
    created_at: float = field(default_factory=time.time)
    last_hit:   float = field(default_factory=time.time)


class SemanticCache:
    """
    In-memory semantic cache for LLM responses.

    Workflow:
        cache = SemanticCache(threshold=0.88)
        hit = cache.lookup(query)
        if hit is None:
            response = call_llm(query)          # make the real API call
            cache.store(query, response)
        else:
            response = hit                      # free — no API call

    Threshold guidance:
        τ = 0.95  conservative: only near-identical queries hit
        τ = 0.88  recommended starting point for FAQ workloads
        τ = 0.80  aggressive: similar questions share answers (risk of errors)

    Production notes:
        - Replace _trigram_embed() with text-embedding-3-small or BGE-small
        - Replace in-memory store with Redis + pgvector or FAISS index
        - Set TTL appropriate to data freshness requirements
    """

    def __init__(
        self,
        threshold: float = 0.90,
        embed_fn: Optional[Callable[[str], list[float]]] = None,
        max_size: int = 10_000,
        ttl_seconds: float = 86_400.0,
    ) -> None:
        self.threshold   = threshold
        self.embed_fn    = embed_fn or _trigram_embed
        self.max_size    = max_size
        self.ttl_seconds = ttl_seconds
        self._entries: list[_CacheEntry] = []
        self._hits = 0
        self._misses = 0
        self._savings_usd = 0.0

    def _evict(self) -> None:
        now = time.time()
        self._entries = [e for e in self._entries
                         if now - e.created_at < self.ttl_seconds]
        if len(self._entries) >= self.max_size:
            self._entries.sort(key=lambda e: e.last_hit)
            self._entries = self._entries[self.max_size // 10:]   # evict 10% LRU

    def lookup(self, query: str) -> Optional[str]:
        """Return cached response or None on miss."""
        self._evict()
        emb = self.embed_fn(query)
        best_sim   = -1.0
        best_entry: Optional[_CacheEntry] = None
        for entry in self._entries:
            sim = _cosine_similarity(emb, entry.embedding)
            if sim > best_sim:
                best_sim   = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.threshold:
            best_entry.hits    += 1
            best_entry.last_hit = time.time()
            self._hits += 1
            return best_entry.response

        self._misses += 1
        return None

    def store(self, query: str, response: str, cost_avoided_usd: float = 0.0) -> None:
        """Cache a query-response pair."""
        self._evict()
        emb = self.embed_fn(query)
        self._entries.append(_CacheEntry(query=query, embedding=emb, response=response))
        # Record the cost this future hits will save (for retrospective analysis)
        # In production, accumulate self._savings_usd on each hit instead

    def record_saving(self, cost_usd: float) -> None:
        """Call on each cache hit, passing the LLM cost it avoided."""
        self._savings_usd += cost_usd

    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "hit_rate":       self._hits / total if total else 0.0,
            "hits":           self._hits,
            "misses":         self._misses,
            "cache_size":     len(self._entries),
            "savings_usd":    self._savings_usd,
        }

    def print_stats(self) -> None:
        s = self.stats()
        print(f"\nSemantic Cache Stats")
        print(f"  Threshold:    {self.threshold:.2f}")
        print(f"  Hit rate:     {s['hit_rate']:.1%}  "
              f"({s['hits']} hits / {s['misses']} misses)")
        print(f"  Cache size:   {s['cache_size']} entries")
        print(f"  Est. savings: ${s['savings_usd']:.4f}\n")


class ExactMatchCache:
    """
    Exact-match cache keyed on SHA-256(model + messages + params).
    In production: replace in-memory dict with Redis.
    """

    def __init__(self, ttl_seconds: float = 3600.0) -> None:
        self._store: dict[str, tuple[str, float]] = {}
        self.ttl = ttl_seconds
        self._hits = 0
        self._misses = 0

    @staticmethod
    def make_key(model: str, messages: list[dict],
                 temperature: float, max_tokens: int) -> str:
        payload = json.dumps(
            {"model": model, "messages": messages,
             "temperature": temperature, "max_tokens": max_tokens},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> Optional[str]:
        entry = self._store.get(key)
        if entry and time.time() < entry[1]:
            self._hits += 1
            return entry[0]
        self._misses += 1
        return None

    def set(self, key: str, response: str) -> None:
        self._store[key] = (response, time.time() + self.ttl)

    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total else 0.0


# ---------------------------------------------------------------------------
# Demo 3
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Demo 3: Semantic Cache ---")
    cache = SemanticCache(threshold=0.85)
    model = MODELS["claude-3-haiku"]

    query_pairs = [
        ("What is the capital of France?",         "Paris."),
        ("How do I reset my password?",            "Go to Settings → Security → Reset."),
        ("What are your business hours?",          "Mon–Fri 9am–6pm EST."),
        ("What's the return policy?",              "30-day no-questions return."),
        # Near-duplicates — should hit cache
        ("Capital of France?",                     None),
        ("How can I change my password?",          None),
        ("What time does customer service open?",  None),
        ("What is your return/refund policy?",     None),
    ]

    for query, answer in query_pairs:
        hit = cache.lookup(query)
        cpr = model.cost_per_request(len(query) // 4 + 20, 30)
        if hit:
            cache.record_saving(cpr)
            print(f"  HIT   '{query[:45]:<45}' → '{hit[:35]}'")
        else:
            resp = answer or "Default fallback answer."
            cache.store(query, resp, cost_avoided_usd=cpr)
            print(f"  MISS  '{query[:45]:<45}' → stored")
    cache.print_stats()


# ===========================================================================
# 4. CASCADE ROUTER WITH COST TRACKING
# ===========================================================================

@dataclass
class CascadeResult:
    response:        str
    model_used:      str
    total_cost_usd:  float
    escalated:       bool
    small_in_tokens: int
    small_out_tokens: int
    large_in_tokens:  int = 0
    large_out_tokens: int = 0


class CascadeRouter:
    """
    Two-stage model cascade: try cheap model first, escalate on low confidence.

    The quality_gate function receives (query, response, in_tokens, out_tokens)
    and returns a float confidence score in [0, 1].

    In production:
        - Replace _stub_small / _stub_large with real API calls
        - Implement quality_gate with logprob-based scoring or LLM-as-judge

    Cost tracking:
        - Tracks total cost and cost if always using large model (baseline)
        - Computes savings vs. baseline on print_summary()
    """

    def __init__(
        self,
        small_model: ModelPricing,
        large_model: ModelPricing,
        threshold: float = 0.75,
        small_fn: Optional[Callable] = None,
        large_fn: Optional[Callable] = None,
        quality_gate: Optional[Callable] = None,
    ) -> None:
        self.small      = small_model
        self.large      = large_model
        self.threshold  = threshold
        self._small_fn  = small_fn  or self._stub_small
        self._large_fn  = large_fn  or self._stub_large
        self._gate      = quality_gate or self._stub_gate
        self._total_cost       = 0.0
        self._baseline_cost    = 0.0  # cost if always-large
        self._total_requests   = 0
        self._escalations      = 0

    # ------------------------------------------------------------------
    # Stubs — replace with real API calls in production
    # ------------------------------------------------------------------
    @staticmethod
    def _stub_small(query: str) -> tuple[str, int, int]:
        """Returns (response, input_tokens, output_tokens)."""
        n_words = len(query.split())
        return ("Small model answer.", n_words * 4 + 20, min(50, n_words * 2))

    @staticmethod
    def _stub_large(query: str) -> tuple[str, int, int]:
        n_words = len(query.split())
        return ("Large model thorough answer.", n_words * 4 + 20, min(200, n_words * 4))

    @staticmethod
    def _stub_gate(query: str, response: str, in_tok: int, out_tok: int) -> float:
        """
        Stub quality gate: simulate confidence based on query complexity.
        Short, simple queries → high confidence; long complex queries → low.
        """
        n_words = len(query.split())
        # Simulate: simple queries get high confidence from small model
        if n_words <= 5:
            return 0.95
        elif n_words <= 12:
            return 0.72
        else:
            return 0.45

    # ------------------------------------------------------------------
    def call(self, query: str) -> CascadeResult:
        self._total_requests += 1

        # Always run small model first
        s_resp, s_in, s_out = self._small_fn(query)
        s_cost = self.small.cost_per_request(s_in, s_out)
        confidence = self._gate(query, s_resp, s_in, s_out)

        # Baseline: what always-large would have cost
        _, l_in_est, l_out_est = self._stub_large(query)
        baseline_cost = self.large.cost_per_request(l_in_est, l_out_est)
        self._baseline_cost += baseline_cost

        if confidence >= self.threshold:
            self._total_cost += s_cost
            return CascadeResult(
                response=s_resp, model_used=self.small.name,
                total_cost_usd=s_cost, escalated=False,
                small_in_tokens=s_in, small_out_tokens=s_out,
            )

        # Escalate
        self._escalations += 1
        l_resp, l_in, l_out = self._large_fn(query)
        l_cost = self.large.cost_per_request(l_in, l_out)
        total  = s_cost + l_cost
        self._total_cost += total

        return CascadeResult(
            response=l_resp, model_used=self.large.name,
            total_cost_usd=total, escalated=True,
            small_in_tokens=s_in, small_out_tokens=s_out,
            large_in_tokens=l_in, large_out_tokens=l_out,
        )

    def print_summary(self) -> None:
        if self._total_requests == 0:
            print("No requests processed.")
            return
        esc_rate = self._escalations / self._total_requests
        avg_cost = self._total_cost / self._total_requests
        savings_pct = (1.0 - self._total_cost / self._baseline_cost) * 100 \
                      if self._baseline_cost > 0 else 0.0

        print(f"\nCascade Router Summary")
        print(f"  Total requests:          {self._total_requests:,}")
        print(f"  Escalation rate:         {esc_rate:.1%}")
        print(f"  Threshold used:          {self.threshold}")
        print(f"  Total cost:              ${self._total_cost:.4f}")
        print(f"  Always-large baseline:   ${self._baseline_cost:.4f}")
        print(f"  Average cost/request:    ${avg_cost:.6f}")
        print(f"  Cost savings vs baseline:{savings_pct:>7.1f}%\n")


# ---------------------------------------------------------------------------
# Demo 4
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Demo 4: Cascade Router ---")
    router = CascadeRouter(
        small_model=MODELS["claude-3-haiku"],
        large_model=MODELS["claude-3-5-sonnet"],
        threshold=0.75,
    )
    test_queries = [
        "Hi",
        "What is 2+2?",
        "What's the weather?",
        "Explain quantum entanglement and its implications for cryptography",
        "What time is it?",
        "Analyze the geopolitical impact of the 2024 US election on ASEAN trade",
        "How are you?",
        "Write a comprehensive essay on the history of artificial intelligence",
    ]
    for q in test_queries:
        result = router.call(q)
        tag = " [ESCALATED]" if result.escalated else ""
        print(f"  '{q[:55]:<55}' → {result.model_used:<20} ${result.total_cost_usd:.5f}{tag}")
    router.print_summary()


# ===========================================================================
# 5. CONTEXT TRIMMER
# ===========================================================================

@dataclass
class Message:
    role:    str    # "system" | "user" | "assistant"
    content: str

    @property
    def approx_tokens(self) -> int:
        """Rough token estimate: ~4 characters per token."""
        return max(1, len(self.content) // 4)


class ContextTrimmer:
    """
    Manage conversation context within a token budget.

    Strategies applied in priority order:
      1. Rolling window: drop oldest non-system turns
      2. Summarization: when rolling window alone is insufficient,
         replace oldest N turns with a summary message
      3. Hard truncation: last resort — trim middle of long messages

    Critical design note:
        System messages are NEVER evicted. They are pinned to the top.
        Extract critical user data (account IDs, order numbers) into the
        system message before sessions begin to guarantee retention.

    In production:
        Replace _stub_summarize() with a cheap model API call
        (e.g., Claude Haiku summarization costs ~$0.001 per summary).
    """

    def __init__(
        self,
        max_tokens: int = 4096,
        summarize_threshold: int = 3000,
        summarize_fn: Optional[Callable[[list[Message]], str]] = None,
    ) -> None:
        self.max_tokens          = max_tokens
        self.summarize_threshold = summarize_threshold
        self._summarize          = summarize_fn or self._stub_summarize
        self._trim_events        = 0

    @staticmethod
    def _stub_summarize(messages: list[Message]) -> str:
        """Stub — replace with real LLM summarization in production."""
        roles  = [m.role for m in messages]
        words  = []
        for m in messages:
            words.extend(m.content.split()[:8])
        return (f"[Summary: {len(messages)} turns ({', '.join(set(roles))}) "
                f"covering: {' '.join(words[:12])}...]")

    def total_tokens(self, messages: list[Message]) -> int:
        return sum(m.approx_tokens for m in messages)

    def trim(self, messages: list[Message]) -> list[Message]:
        """Return trimmed copy fitting within max_tokens. System msgs always preserved."""
        if self.total_tokens(messages) <= self.max_tokens:
            return list(messages)

        sys_msgs  = [m for m in messages if m.role == "system"]
        conv_msgs = [m for m in messages if m.role != "system"]

        # Strategy 1: rolling window
        while (self.total_tokens(sys_msgs + conv_msgs) > self.max_tokens
               and len(conv_msgs) > 2):
            conv_msgs.pop(0)
            self._trim_events += 1

        # Strategy 2: summarize oldest half if still over threshold
        if self.total_tokens(sys_msgs + conv_msgs) > self.summarize_threshold:
            n_sum   = max(2, len(conv_msgs) // 2)
            to_sum  = conv_msgs[:n_sum]
            rest    = conv_msgs[n_sum:]
            summary = self._summarize(to_sum)
            conv_msgs = [Message("user", f"Context summary: {summary}")] + rest
            self._trim_events += n_sum

        # Strategy 3: hard truncate longest non-system message
        result = sys_msgs + conv_msgs
        while self.total_tokens(result) > self.max_tokens:
            non_sys = [m for m in result if m.role != "system"]
            if not non_sys:
                break
            longest = max(non_sys, key=lambda m: len(m.content))
            idx = result.index(longest)
            cut = int(len(longest.content) * 0.70)
            result[idx] = Message(
                role=longest.role,
                content=longest.content[:cut] + "...[trimmed]",
            )

        return result


# ---------------------------------------------------------------------------
# Demo 5
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Demo 5: Context Trimmer ---")
    trimmer = ContextTrimmer(max_tokens=400, summarize_threshold=300)
    long_convo = [
        Message("system",    "You are a helpful customer support agent."),
        Message("user",      "My account number is 12345. " + "Tell me about neural networks. " * 8),
        Message("assistant", "Neural networks are... " * 6),
        Message("user",      "What about transformers and attention? " * 5),
        Message("assistant", "Transformers rely on self-attention. " * 5),
        Message("user",      "How does RLHF fine-tuning work?"),
    ]
    before = trimmer.total_tokens(long_convo)
    trimmed = trimmer.trim(long_convo)
    after  = trimmer.total_tokens(trimmed)
    print(f"  Before: {before} tokens ({len(long_convo)} messages)")
    print(f"  After:  {after} tokens ({len(trimmed)} messages)")
    print(f"  Saved:  {before - after} tokens ({(before-after)/before:.1%} reduction)")
    for m in trimmed:
        preview = m.content[:60].replace('\n', ' ')
        print(f"    [{m.role:<9}] {preview}...")


# ===========================================================================
# 6. GPU UTILIZATION ESTIMATOR (ROOFLINE MODEL)
# ===========================================================================

@dataclass
class GPUSpec:
    name:              str
    memory_gb:         float    # VRAM in GB
    bandwidth_tb_s:    float    # memory bandwidth in TB/s
    fp16_tflops:       float    # FP16 TFLOP/s
    cost_per_hour_usd: float    # on-demand $/hr (mid-2026 snapshot)
    notes:             str = ""


# Mid-2026 snapshot — verify current pricing
GPU_SPECS: dict[str, GPUSpec] = {
    "a100-80gb": GPUSpec("A100 80GB",  80,  2.0,   312,  3.00,
                         "NVIDIA A100 SXM4 80GB (mid-2026 snapshot)"),
    "h100-80gb": GPUSpec("H100 80GB",  80,  3.35,  989,  5.50,
                         "NVIDIA H100 SXM5 80GB (mid-2026 snapshot)"),
    "h200-141gb":GPUSpec("H200 141GB", 141, 4.8,  989,  8.00,
                         "NVIDIA H200 SXM5 141GB (mid-2026 snapshot)"),
    "a40":       GPUSpec("A40",         48, 0.696, 150,  1.28,
                         "NVIDIA A40 (mid-2026 snapshot)"),
    "l4":        GPUSpec("L4",          24, 0.300,  60,  0.54,
                         "NVIDIA L4 (mid-2026 snapshot)"),
}


class GPUUtilizationEstimator:
    """
    Roofline model for LLM decode throughput and cost estimation.

    Key insight: LLM decode is memory-bandwidth bound at small batch sizes.
    Each generated token requires loading all model weights from VRAM once.

    MFU (Model FLOP Utilization) = achieved_TFLOPS / peak_TFLOPS.
    Target: 40–60% MFU for well-tuned serving. Below 20% = underutilized.
    """

    def __init__(self, gpu: GPUSpec, n_gpus: int = 1) -> None:
        self.gpu    = gpu
        self.n_gpus = n_gpus

    def model_size_gb(self, params_b: float, bits: int) -> float:
        return params_b * 1e9 * (bits / 8) / 1e9

    def single_stream_throughput(
        self, params_b: float, bits: int, utilization: float = 0.80
    ) -> float:
        """Tokens/s for a single concurrent request (BW-bound regime)."""
        bw        = self.gpu.bandwidth_tb_s * 1e12 * self.n_gpus
        model_b   = params_b * 1e9 * (bits / 8)
        return (bw * utilization) / model_b

    def batched_throughput(
        self, params_b: float, bits: int, batch: int, utilization: float = 0.80
    ) -> float:
        """Tokens/s for batch concurrent requests (min of BW-bound and compute-bound)."""
        t1         = self.single_stream_throughput(params_b, bits, utilization)
        bw_limit   = t1 * batch
        # Compute-bound ceiling: FLOP/s / (2 * P) [2 flops per param per token]
        compute_lim = (self.gpu.fp16_tflops * 1e12 * self.n_gpus) / (2 * params_b * 1e9)
        return min(bw_limit, compute_lim)

    def mfu(self, params_b: float, achieved_tok_s: float) -> float:
        """Model FLOP Utilization."""
        peak_flops     = self.gpu.fp16_tflops * 1e12 * self.n_gpus
        achieved_flops = achieved_tok_s * 2 * params_b * 1e9
        return achieved_flops / peak_flops

    def cost_per_1m_tokens(self, tokens_per_sec: float) -> float:
        """USD cost per 1M tokens served, given throughput."""
        gpu_cost_per_s = self.gpu.cost_per_hour_usd * self.n_gpus / 3600.0
        return (gpu_cost_per_s / tokens_per_sec) * 1e6

    def estimate_and_print(
        self, params_b: float, bits: int, batch: int, utilization: float = 0.80
    ) -> None:
        m_gb    = self.model_size_gb(params_b, bits)
        t1      = self.single_stream_throughput(params_b, bits, utilization)
        t_batch = self.batched_throughput(params_b, bits, batch, utilization)
        mfu_val = self.mfu(params_b, t_batch)
        c1m     = self.cost_per_1m_tokens(t_batch)
        kvcache = batch * 0.5
        total_vram = m_gb + kvcache
        fits    = total_vram <= self.gpu.memory_gb * self.n_gpus

        print(f"\n{'='*70}")
        print(f"  {self.gpu.name} × {self.n_gpus}  |  "
              f"{params_b:.0f}B params  |  {bits}-bit  |  batch={batch}")
        print(f"{'='*70}")
        print(f"  Model size:             {m_gb:.1f} GB")
        print(f"  KV-cache overhead:      ~{kvcache:.1f} GB")
        print(f"  Total VRAM needed:      {total_vram:.1f} GB "
              f"/ {self.gpu.memory_gb * self.n_gpus:.0f} GB available")
        print(f"  Fits in VRAM:           {'YES' if fits else 'NO — reduce batch or add GPUs'}")
        print(f"  Single-stream tok/s:    {t1:.1f}")
        print(f"  Batched tok/s:          {t_batch:.0f}")
        print(f"  MFU:                    {mfu_val:.1%}")
        print(f"  Cost per 1M tokens:     ${c1m:.2f}  (mid-2026 snapshot)")
        print(f"  GPU cost:               ${self.gpu.cost_per_hour_usd * self.n_gpus:.2f}/hr")
        print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# Demo 6
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Demo 6: GPU Utilization Estimator ---")
    configs = [
        (GPU_SPECS["a100-80gb"], 2, 70, 16, 16),   # BF16 on 2×A100
        (GPU_SPECS["a100-80gb"], 1, 70,  4, 16),   # INT4 on 1×A100
        (GPU_SPECS["h100-80gb"], 1, 70,  8, 32),   # FP8 on H100
        (GPU_SPECS["l4"],        1,  7, 16, 32),   # BF16 7B on L4
    ]
    for spec, n_gpu, params_b, bits, batch in configs:
        est = GPUUtilizationEstimator(spec, n_gpus=n_gpu)
        est.estimate_and_print(params_b, bits, batch)


# ===========================================================================
# 7. BUDGET TRACKER
# ===========================================================================

class BudgetTracker:
    """
    Track cumulative LLM spend with per-dimension breakdowns and alert callbacks.

    Usage:
        tracker = BudgetTracker(daily_budget=100.0)
        tracker.add_alert(0.80, lambda: notify_slack("80% budget consumed"))
        tracker.add_alert(1.00, lambda: enable_throttle())

        # After each LLM call:
        over_budget = tracker.record(cost_usd=0.012, user_id="u1", feature="chat")
        if over_budget:
            return {"error": "daily_budget_exceeded"}

    Note: Uses in-memory state — replace with Redis for multi-process deployments.
    """

    def __init__(
        self,
        daily_budget: float,
        period_seconds: float = 86_400.0,
    ) -> None:
        self.daily_budget   = daily_budget
        self.period_seconds = period_seconds
        self._period_start  = time.time()
        self._total         = 0.0
        self._by_user:    dict[str, float] = defaultdict(float)
        self._by_feature: dict[str, float] = defaultdict(float)
        self._by_team:    dict[str, float] = defaultdict(float)
        self._all_costs:  list[float] = []
        # alert: [threshold_fraction, callback, fired_flag, name]
        self._alerts: list[list] = []

    def add_alert(self, threshold: float, callback: Callable, name: str = "") -> None:
        """Register callback for when spend reaches threshold × daily_budget."""
        self._alerts.append([threshold, callback, False, name])

    def _reset_if_new_period(self) -> None:
        if time.time() - self._period_start >= self.period_seconds:
            self._period_start = time.time()
            self._total        = 0.0
            self._by_user      = defaultdict(float)
            self._by_feature   = defaultdict(float)
            self._by_team      = defaultdict(float)
            self._all_costs    = []
            for a in self._alerts:
                a[2] = False

    def record(
        self,
        cost_usd: float,
        user_id:  str = "unknown",
        feature:  str = "unknown",
        team:     str = "unknown",
    ) -> bool:
        """
        Record a cost event. Returns True if hard budget cap is reached
        (caller should throttle or reject subsequent requests).
        """
        self._reset_if_new_period()
        self._total           += cost_usd
        self._by_user[user_id] += cost_usd
        self._by_feature[feature] += cost_usd
        self._by_team[team]    += cost_usd
        self._all_costs.append(cost_usd)

        fraction = self._total / self.daily_budget
        for alert in self._alerts:
            thresh, cb, fired, _ = alert
            if fraction >= thresh and not fired:
                alert[2] = True
                cb()

        return fraction >= 1.0

    def is_over_budget(self) -> bool:
        self._reset_if_new_period()
        return self._total >= self.daily_budget

    def remaining(self) -> float:
        self._reset_if_new_period()
        return max(0.0, self.daily_budget - self._total)

    def percentile_cost(self, p: float) -> float:
        """p95/p99 cost per request — identifies expensive outliers."""
        if not self._all_costs:
            return 0.0
        sorted_costs = sorted(self._all_costs)
        idx = int(len(sorted_costs) * p / 100)
        return sorted_costs[min(idx, len(sorted_costs) - 1)]

    def print_report(self) -> None:
        self._reset_if_new_period()
        n = len(self._all_costs)
        pct = self._total / self.daily_budget * 100
        avg = self._total / n if n else 0

        print(f"\n{'='*65}")
        print(f"Budget Report")
        print(f"  Period spend: ${self._total:.4f} / ${self.daily_budget:.2f} ({pct:.1f}%)")
        print(f"  Remaining:    ${self.remaining():.4f}")
        print(f"  Requests:     {n:,}")
        if n > 0:
            print(f"  Avg cost/req: ${avg:.5f}")
            print(f"  p95 cost/req: ${self.percentile_cost(95):.5f}")
            print(f"  p99 cost/req: ${self.percentile_cost(99):.5f}")

        if self._by_feature:
            print(f"\n  Spend by feature:")
            for feat, usd in sorted(self._by_feature.items(), key=lambda x: -x[1]):
                bar = "█" * int(usd / self._total * 30) if self._total else 0
                print(f"    {feat:<20} {'█'*bar:<30} ${usd:.4f}")

        if self._by_user:
            top_users = sorted(self._by_user.items(), key=lambda x: -x[1])[:5]
            print(f"\n  Top 5 spenders:")
            for uid, usd in top_users:
                print(f"    {uid:<20} ${usd:.4f}")

        print(f"{'='*65}\n")


# ---------------------------------------------------------------------------
# Demo 7
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n--- Demo 7: Budget Tracker ---")
    tracker = BudgetTracker(daily_budget=50.0)
    tracker.add_alert(0.50, lambda: print("  [ALERT] 50% budget consumed"), "50%")
    tracker.add_alert(0.80, lambda: print("  [ALERT] 80% budget — review usage"), "80%")
    tracker.add_alert(1.00, lambda: print("  [ALERT] HARD CAP reached — throttling"), "100%")

    rng2 = random.Random(7)
    for i in range(300):
        cost = rng2.uniform(0.001, 0.08)
        over = tracker.record(
            cost_usd=cost,
            user_id=f"user_{i % 30}",
            feature=rng2.choice(["chat", "search", "summary", "code", "analysis"]),
            team=rng2.choice(["eng", "product", "support"]),
        )
        if over and i < 299:
            print(f"  Budget exceeded at request {i+1} — throttling remaining requests")
            break

    tracker.print_report()
    print("All demos complete.\n")
```

---

## Diagrams

### Cost Optimization Hierarchy

![Cost Optimization Hierarchy](../../assets/part7-cost-optimization-hierarchy.svg)

The hierarchy shows seven cost-reduction levers ranked from highest to lowest typical ROI. The critical insight is that the techniques should be implemented in order: model routing and caching deliver the largest savings and should be implemented first, even before the application goes to production. Semantic caching follows. Quantization, context trimming, and batching are secondary optimizations that compound on top.

The pyramid structure reflects implementation effort vs. savings: the base (do less work, cache more) is cheap to implement and yields the most savings. The apex (speculative decoding, custom kernels) is expensive to implement and yields marginal incremental savings on top of an already-optimized system.

### Cascade Routing

![Cascade Routing](../../assets/part7-cascade-routing.svg)

The cascade diagram illustrates the try-cheap-first pattern. Every request first hits the small model. The quality gate (the central design decision) evaluates the response and decides whether to accept it or escalate to the expensive model.

Quality gate implementation options (in increasing sophistication):
1. **Logprob threshold**: model assigns probabilities to its tokens; low average logprob = low confidence
2. **Response length heuristic**: very short responses to complex questions signal low confidence
3. **LLM-as-judge**: send both the query and small-model response to a cheap judge model that scores correctness
4. **Classifier**: train a binary classifier on (query, response, correct/incorrect) labels from production data

The threshold is the most important parameter. Start conservative (high threshold = more escalations = higher quality + cost). Reduce it as you gather empirical data on where the small model fails.

---

## Best Practices & How to Improve

### 1. Instrument Everything Before Optimizing

You cannot optimize what you do not measure. Before any cost-reduction work, add structured logging to every LLM call:

```json
{
  "timestamp": "2026-06-30T10:15:30Z",
  "model": "gpt-4o-mini",
  "feature": "customer_support_chat",
  "user_id": "u_8721",
  "input_tokens": 847,
  "output_tokens": 312,
  "cost_usd": 0.000314,
  "cache_hit": false,
  "latency_ms": 1840,
  "escalated": false
}
```

Build a cost dashboard on day one. Target a `cost_per_useful_request` metric (denominator excludes requests that failed quality checks). A spiking `cost_per_useful_request` is the first signal that something is broken.

### 2. Enable Prompt Caching — Saves 60–90% on Repeated System Prompts

For any application with a system prompt longer than ~500 tokens, enabling provider-side prefix caching is the single highest-ROI optimization available. It requires zero quality tradeoffs and minimal code changes.

**Claude prefix caching**: Add `"cache_control": {"type": "ephemeral"}` to any static content block. Cache reads are charged at 10% of normal input price (90% discount). Cache entries persist for 5 minutes, refreshed on each hit. For an application sending 1,000 tokens of system prompt with each request, this saves ~90% of system prompt input costs.

**Structural rule**: Put all static content (instructions, examples, knowledge base) at the very beginning of the prompt. Variable content (user message, current date, session data) goes at the end. Any change to earlier tokens invalidates the cache.

### 3. Route 80% of Queries to Small Models — Typical Savings 40–65%

Most production workloads are bimodal: a large fraction of requests are simple (classification, short Q&A, extraction) and a small fraction require frontier model capability (complex reasoning, nuanced writing, multi-step analysis).

Implementation path:
1. **Sample 500 random production queries** and manually label them "small model OK" vs. "needs large model"
2. **Measure small model accuracy** on your labeled set — if it's >90% on "small model OK" queries, start routing
3. **Build a router** — simplest version: a keyword/heuristic rule set. Better: a lightweight classifier trained on your labels
4. **Set escalation threshold conservatively** — prefer over-escalating initially to avoid quality regressions
5. **Monitor downstream quality metrics** — track re-ask rate, thumbs down, support tickets by model used

A well-calibrated cascade routes 70–85% of queries to the cheap model, achieving 50–70% total cost reduction.

### 4. Implement Semantic Caching for FAQ-Heavy Workloads — 30–70% Savings

For customer support, documentation Q&A, and product FAQ applications, semantic caching can eliminate 30–70% of LLM calls. Key implementation decisions:

- **Threshold**: Start at τ = 0.92 (conservative). Audit 100 cache hits weekly. Lower to τ = 0.88 if false positives are below 2%.
- **Embedding model**: `text-embedding-3-small` at $0.02/1M tokens, or self-hosted BGE-small. The embedding cost is negligible (<1%) compared to the LLM call it avoids.
- **TTL**: 1–6 hours for time-sensitive data; 24–72 hours for stable factual content.
- **Cache size**: 10K–100K entries for most FAQ workloads. LRU eviction.
- **Never cache**: responses containing personal account data, real-time information, or anything with "today", "now", "current" in the query.

### 5. Quantize to INT4 by Default for Self-Hosted Open Models

When serving open-weight models, AWQ INT4 quantization should be the production default. Quality impact is minimal (<2% on standard benchmarks for instruction-following) and the memory savings allow fitting a larger model on fewer GPUs, directly reducing serving cost.

**Quantization decision matrix:**

| Task | Recommended | Rationale |
|---|---|---|
| General chat | AWQ INT4 | Minimal quality impact, 4× memory savings |
| Code generation | AWQ INT4 | Tolerates quantization well |
| Math reasoning | INT8 or BF16 | Multi-step arithmetic degrades at INT4 |
| Embeddings | BF16 or INT8 | Similarity distances are precision-sensitive |
| Structured extraction | AWQ INT4 | Works well for classification-like outputs |

Always re-quantize after each fine-tuning run; do not reuse quantization calibration data across model versions.

### 6. Set Per-User, Per-Feature Budget Caps Before Launch

Without hard budget caps, a single automation bug or adversarial user can consume a week's budget in an hour. Implement rate limits at three levels:

- **Per-user**: $5/day soft limit, $20/day hard limit (example values)
- **Per-feature**: based on expected revenue attribution
- **Global daily**: alarm at 80%, hard cap at 100%, emergency at 110%

The `BudgetTracker` in the Code section is a starting point. For multi-instance production, replace the in-memory dict with Redis sorted sets.

### 7. Use Spot/Preemptible GPUs for Async Workloads — 50–80% Discount

For batch inference, report generation, offline evaluation, and background summarization tasks, preemptible instances cut GPU compute costs by 50–80%.

The engineering investment is modest (~2–3 days): implement a persistent request queue, SIGTERM handler, and warm-pool fallback. The payback is immediate.

Do NOT use spot instances for synchronous, latency-sensitive APIs unless you have sub-30-second failover to on-demand instances.

### 8. Trim Context Windows Aggressively — 15–30% Input Token Savings

The average production LLM application wastes 20–40% of context window tokens on:
- Stale conversation history that is no longer relevant
- Repeated boilerplate in few-shot examples
- Overly verbose system prompts
- Redundant RAG context chunks

Implement rolling window context management (keep last N turns) from day one. Add LLMLingua-style compression for RAG context when retrieved documents exceed 2,000 tokens.

### 9. Track p95/p99 Cost per Request — Not Just Average

The cost distribution for LLM applications is often heavy-tailed. An average of $0.005/request is reassuring until you discover the p99 is $0.85 because a code path is occasionally sending 50,000-token prompts. The `BudgetTracker.percentile_cost()` method above tracks this.

Alert on any request exceeding 5× the median input token count. That usually indicates a prompt bug, context accumulation issue, or injection attack.

### 10. Weekly Cost Review — 30 Minutes, Weekly

Schedule a 30-minute weekly cost review covering:
- Top 5 most expensive features (are they generating proportional revenue?)
- Anomalies: any feature that spiked >3× vs. prior week
- Cache hit rate trend (declining hit rate = query distribution shift)
- Escalation rate trend (rising escalation = model or data drift)

Document findings in a shared cost log. Cost regressions that are caught in the weekly review cost orders of magnitude less to fix than those caught in quarterly budget reviews.

### 11. Distillation for High-Volume Routes — 10–20× Long-Term Savings

For any single use case generating >$1,000/month in API costs, investigate fine-tuning a small model (7B–13B) on frontier model outputs. This is the highest-leverage long-term cost strategy.

Required steps:
1. Collect 20K–100K input-output pairs from your frontier model on your specific task
2. Fine-tune Llama 3.1 8B or Qwen 2.5 7B using SFT
3. Evaluate with automated LLM-as-judge to confirm >95% quality parity
4. Deploy the fine-tuned model; retire the frontier model API calls for this route

Maintenance: re-fine-tune every 3–6 months as the task distribution evolves.

### 12. Speculative Decoding for Latency + Throughput

Speculative decoding uses a small "draft" model to propose candidate tokens that the large "target" model verifies in a single batched forward pass. On tasks with predictable outputs (code, structured extraction, templated text), this achieves 2–4× throughput improvement — directly reducing self-hosted serving cost by 50–75%.

vLLM enables speculative decoding with `--speculative-model` flag. No code changes required in the application layer.

---

## Common Pitfalls & Debugging

### Pitfall 1: Optimizing Before Measuring

**Symptom**: A team spends two weeks building a model cascade and achieves 35% savings. But running a quick model swap (GPT-4o → GPT-4o-mini for 70% of requests) would have achieved 55% savings in two days.

**Fix**: Spend one day classifying 500 random production queries and measuring cheap model accuracy before writing any optimization code. This invariably reveals the highest-value intervention.

---

### Pitfall 2: Semantic Cache Threshold Too Low → Wrong Answers

**Symptom**: Cache hit rate is 65%, but users report incorrect responses. Investigation reveals "What is the return policy?" is hitting the cache for "What is the international return policy for electronics?" — different enough to require a different answer.

**Debug checklist:**
1. Sample 50 recent cache hits; manually verify each is semantically appropriate
2. If false positive rate > 3%, raise threshold by 0.02 increments
3. Add category-based blocklists: never cache queries containing PII signals ("my account", "my order", specific amounts)
4. Consider separate sub-caches for different query categories with different thresholds

---

### Pitfall 3: Cascade Quality Regression Undetected

**Symptom**: Cascade is running; escalation rate looks stable. A new product feature introduces query types where the cheap model confidently generates wrong answers. Quality regression goes undetected for weeks because no automated quality monitor exists.

**Fix**:
- Run your labeled eval set on a nightly cron job; alert if cheap-model accuracy drops >2%
- Monitor downstream proxy metrics (thumbs down, re-ask rate, support tickets) segmented by `model_used`
- Hold out 1% of traffic as always-large "shadow" baseline for continuous quality comparison

---

### Pitfall 4: Context Trimming Drops Critical Data

**Symptom**: Rolling window drops the user's account ID (mentioned in turn 1) before turn 15 where the agent needs it to process a refund.

**Fix**:
- Extract structured entities (IDs, amounts, preferences) from the first user message and inject them into the system prompt, which is never trimmed
- Mark messages as "pinned" if they contain critical structured data (implement a `pinned=True` flag in the `Message` class above)
- Use summarization with explicit entity preservation: "Summary: user wants refund for order #54321, amount $89.99, reason: defective"

---

### Pitfall 5: Quantization Silently Breaks Specific Tasks

**Symptom**: INT4 quantization looks fine on general chat. The refund calculation feature starts producing wrong dollar amounts. The error is subtle: the model rounds $23.47 to "$23" in its outputs.

**Debug**:
- Always run your full task-specific eval set before and after quantization, not just MMLU/HellaSwag
- Test specifically for: arithmetic, dates, proper nouns, units, specific numeric values
- If failures appear on specific task types, fall back to INT8 or BF16 only for those routes (route by query category before hitting the quantized model)

---

### Pitfall 6: Spot Instance Preemption Under Peak Load

**Symptom**: During Black Friday peak, the spot instance is preempted. Replacement takes 3 minutes to load the model. All requests queue, latency spikes to 60+ seconds, users see errors.

**Fix**:
- Always maintain at least 1 on-demand instance as a warm fallback
- Configure autoscaler to add on-demand capacity when spot availability drops below minimum
- Set client-side request timeout to 30 seconds with a clean error response
- Store in-progress request state in Redis so requests replay automatically on the new instance

---

### Pitfall 7: Token Count Underestimation → Budget Overruns

**Symptom**: Budget tracker shows $0.03/request based on developer estimates of ~500 tokens. Real bill is 3× higher. The system prompt that "should be 100 tokens" is actually 900 tokens due to dynamic content injection.

**Fix**:
- Log `usage.prompt_tokens` and `usage.completion_tokens` from every API response — never trust estimates
- Alert when any individual request exceeds 3× the rolling median input token count
- Use tiktoken (OpenAI) or the Anthropic count_tokens API to measure prompts in development before they reach production
- Set `max_tokens` on every API call to prevent runaway output generation

---

### Pitfall 8: Prefix Cache Invalidation From Dynamic System Prompts

**Symptom**: You implement Claude prefix caching. The system prompt starts with "Today is {current_date}. You are...". The cache never hits because the date changes daily, invalidating the prefix on every call.

**Fix**:
- Move all time-varying content (current date, session ID, user name) to the user message, after the static system prompt
- Canonical structure: `[static system instructions] → [static examples] → [rarely-changing config] → [user message with dynamic data]`
- The cacheable prefix must be byte-for-byte identical across all calls. Test by logging the exact prefix bytes and checking for hash collisions

---

## 2026 State of the Art

> All prices and performance numbers in this section are mid-2026 approximate snapshots. LLM pricing has historically trended down 40–60% per year. Verify all numbers before making infrastructure or budget decisions.

### Provider-Side Prefix Caching (Claude + OpenAI)

Both major providers have production-ready prefix caching with different economics:

**Anthropic Claude prompt caching** (mid-2026): Cache hits on input tokens billed at **10% of normal input price** (90% discount). Cache entries persist for 5 minutes with refresh-on-hit. Applications with large system prompts (>2K tokens) see 40–60% reduction in total input token spend from this alone. Requires explicit `cache_control` API parameter.

**OpenAI prompt caching** (mid-2026): Automatic for prompts ≥ 1,024 tokens. Cache hits billed at **50% of normal price** (50% discount). Zero code changes required — the cache is transparent. Lower discount than Claude but no explicit management.

For new projects: enable prefix caching on day one. It is the rarest optimization: high savings, zero quality impact, minimal engineering cost.

### FrugalGPT / RouteLLM Cascade Approaches

The FrugalGPT paper (Chen et al., 2023) formalized model cascades and demonstrated 60–80% cost savings with near-zero quality degradation on common benchmarks. As of mid-2026, several libraries implement this pattern in production:

- **RouteLLM** (LMSys): Open-source routing framework with multiple router architectures (matrix factorization, CAPO, similarity-based). Pre-trained routers available for GPT-4o vs GPT-4o-mini and similar pairs.
- **LiteLLM router**: Weighted routing with cost-based selection, built into the LiteLLM gateway.
- **Custom cascade with LLM-as-judge gate**: Often the highest-quality approach for domain-specific tasks.

The key insight from 2025–2026 research: pre-training a lightweight router (∼100M parameters) on human preference data significantly outperforms heuristic confidence scoring. Train the router jointly with the quality signal from your own production data.

### Speculative Decoding (Production-Ready in vLLM/SGLang)

Speculative decoding has matured from a research technique to a production staple in 2025–2026. Both vLLM (flag: `--speculative-model`) and SGLang (flag: `--speculative-algo`) support it out of the box. Typical results:

- **2–4× throughput improvement** for predictable-output tasks (code generation, structured extraction, templated text) (mid-2026 empirical range)
- **<1% quality change** on most tasks — occasional speculative drafts are rejected and the target model's output is used instead
- **Best with**: draft model that is 5–10× smaller than the target (e.g., 7B draft for 70B target)
- **Less effective for**: highly creative generation, very short outputs (<50 tokens), highly variable domains

The cost implication: 3× throughput at the same GPU cost = 3× lower cost per token on self-hosted infrastructure.

### Mixtral MoE Economics

Mixture of Experts (MoE) models like Mixtral 8×7B and Mixtral 8×22B route each token through only a subset of "expert" feed-forward layers, reducing active parameter count at inference time:

- **Mixtral 8×7B**: 46.7B total parameters but only 12.9B active per token. Memory requirement is large (93 GB for BF16) but compute requirement is that of a ~13B model. This is the key tradeoff: memory-expensive, compute-cheap.
- **Implication for costs**: For systems where compute (TFLOP/s) is the bottleneck, MoE models are cheaper per token. For systems where memory bandwidth is the bottleneck (most current systems), MoE is not necessarily cheaper than a dense model of the same active parameter count.
- **Self-hosted MoE**: requires either large single-GPU (H200) or tensor-parallel across 2+ GPUs due to memory footprint.

### H100/H200 Spot Markets (Mid-2026 Snapshot)

H100 and H200 spot instance availability has improved significantly in 2025–2026 as data center build-out has caught up with initial demand. Mid-2026 approximate spot discounts:

| GPU | On-demand $/hr | Spot $/hr (est.) | Discount |
|---|---|---|---|
| A100 80GB | $3.00 | $0.80–1.20 | 60–73% |
| H100 80GB | $5.50 | $1.50–2.50 | 55–73% |
| H200 141GB | $8.00 | $2.50–3.50 | 56–69% |

> Spot prices are highly variable by provider, region, and availability zone. These are illustrative mid-2026 estimates.

For high-throughput batch inference on H100/H200, spot instances combined with FP8 quantization represent the state-of-the-art cost-efficiency setup.

### Emerging: LLM Compiler and Kernel Optimization

Production serving stacks are increasingly using automated kernel compilation to squeeze the last 20–30% of GPU utilization:

- **FlashAttention-3** (2024–2025): 1.5–2× improvement over FA2 on H100/H200 by exploiting async execution and FP8 support
- **Torch.compile + Triton**: Applied to linear layers and attention, typically 10–20% throughput improvement on A100
- **Continuous batching with chunked prefill** (vLLM 0.4+): Interleaves prefill and decode operations for better GPU utilization, reducing p99 latency at high batch sizes

These are production-ready in vLLM and SGLang as of mid-2026 and require zero application-level changes.

---

## Hands-On Exercise

### Exercise 1: Cost Attribution Dashboard

**Objective**: Build a cost attribution report for a simulated production workload.

**Setup**: Run the `CostCalculator` demo with the following workload simulation:
- 1,000 requests distributed across 5 features: `chat` (40%), `search` (25%), `summary` (20%), `code` (10%), `analysis` (5%)
- 20 users with a power-law distribution (user_0 sends 10× more requests than user_19)
- Mix of models: 60% `gpt-4o-mini`, 30% `claude-3-haiku`, 10% `gpt-4o`
- 30% cache hit rate

**Tasks**:
1. Run the `CostCalculator` with this workload and print unit economics for 1,000 MAU
2. Identify which feature accounts for the highest total spend
3. Identify which user is the top spender and what fraction of total cost they represent
4. Calculate: what would monthly cost be if all requests used `gpt-4o-mini` instead of the current mix?
5. Calculate: what would monthly cost be with 50% cache hit rate instead of 30%?

**Expected output**: Unit economics report showing per-feature and per-user cost breakdown, with two "what-if" analyses showing savings from model switch and improved caching.

---

### Exercise 2: Break-Even Scenario Comparison

**Objective**: Apply the break-even framework to three different traffic scenarios.

**Setup**: You are evaluating whether to self-host Llama 3.1 70B (INT4, 1× A100) vs. continuing to use GPT-4o-mini via API.

Use these parameters:
- Self-host: 1× A100 at $3.00/hr, $1,500/month engineering overhead
- API: GPT-4o-mini at $0.15/1M in + $0.60/1M out; blended at ~$0.38/1M
- Average request: 800 input + 350 output = 1,150 tokens
- Target quality: Llama 3.1 70B INT4 achieves equivalent quality to GPT-4o-mini on your task (verify assumption)

**Tasks**:
1. Run `break_even_analysis()` with these parameters
2. Find the break-even request volume
3. Evaluate: at your current volume of 50,000 req/day, should you self-host?
4. What is the monthly dollar savings (or cost) at 50,000 req/day?
5. What happens to the break-even point if GPU costs drop 40% (H100 spot pricing)?

**Expected output**: Break-even table with clear winner at each volume level, and quantified answer to whether self-hosting makes sense at 50K req/day.

---

### Exercise 3: Optimize a Real Cost Scenario

**Scenario**: You run a customer support chatbot with these characteristics:
- 200,000 requests/day
- Current model: Claude 3.5 Sonnet exclusively
- Average: 1,200 input tokens (800 system prompt + 400 user), 350 output tokens
- No caching
- No routing
- Current monthly cost: calculate this first

**Optimization task**: Apply all relevant techniques and calculate the new monthly cost.

1. **Enable prefix caching**: System prompt = 800 tokens, cached at 10%. Recalculate cost.
2. **Add semantic caching**: Estimate 45% hit rate for customer support FAQ queries. Recalculate.
3. **Add model cascade**: Route 70% of queries to Claude 3 Haiku (simple FAQ), escalate 30% to Sonnet. The cascade always runs Haiku first. Recalculate.
4. **Combine all three**: Calculate the compound effect.
5. Summarize: what is the percentage reduction in monthly cost from the combination?

**Show your work**: Use the cost formulas from The Math section. Do not just run the code — derive the numbers algebraically, then verify with the `CostCalculator` code.

**Target**: You should reach >75% cost reduction from the starting point.

---

## Further Reading

1. **FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance** (Chen et al., 2023) — the foundational paper on model cascades and expected-cost routing. Introduces the FrugalGPT framework and demonstrates 60–80% cost savings. [arXiv:2305.05176](https://arxiv.org/abs/2305.05176)

2. **LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models** (Jiang et al., 2023) — token-level prompt compression achieving 3–5× compression with <5% quality loss. Practical for RAG-heavy applications. [arXiv:2310.05736](https://arxiv.org/abs/2310.05736)

3. **AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration** (Lin et al., 2023) — the leading INT4 quantization method for production LLM serving. Shows near-BF16 quality with 4× memory reduction. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)

4. **GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers** (Frantar et al., 2022) — foundational work on one-shot PTQ for GPT-style models. Still widely used. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)

5. **Efficient Memory Management for Large Language Model Serving with PagedAttention** (Kwon et al., 2023) — the vLLM paper. PagedAttention is the key technique enabling high concurrency and throughput in modern LLM serving. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)

6. **SpecInfer: Accelerating Generative LLM Serving with Speculative Inference and Token Tree Verification** (Miao et al., 2023) — production-scale speculative decoding. [arXiv:2305.09781](https://arxiv.org/abs/2305.09781)

7. **SparseGPT: Massive Language Models Can be Accurately Pruned in One Shot** (Frantar & Alistarh, 2023) — structured pruning for 30–50% parameter reduction with <5% quality loss. Extends quantization into compression territory. [arXiv:2301.00774](https://arxiv.org/abs/2301.00774)

8. **Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures** (Williams et al., 2009) — the foundational paper for the roofline performance model. Essential mental framework for understanding GPU utilization. [ACM CACM](https://dl.acm.org/doi/10.1145/1498765.1498785)

9. **RouteLLM: Learning to Route LLMs with Preference Data** (Ong et al., 2024) — open-source implementation of learned routers for cost-quality tradeoffs. Demonstrates that trained routers significantly outperform heuristic approaches. [arXiv:2406.18665](https://arxiv.org/abs/2406.18665)

10. **Anthropic Prompt Caching Documentation** — official guide for Claude's prefix caching API, including how to structure prompts for maximum cache utilization. [docs.anthropic.com/en/docs/build-with-claude/prompt-caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching)

---

## Related Topics

**Within Part 7:**
- [§7.1 Inference Optimization](01-inference-optimization.md) — KV cache, PagedAttention, continuous batching, speculative decoding, and serving runtimes (vLLM, TGI, SGLang). The inference infrastructure that makes self-hosting cost-competitive.
- [§7.2 Deployment Patterns](02-deployment-patterns.md) — API vs. self-host tradeoffs, the cost/latency/control triangle, serverless/dedicated/hybrid options. Directly related to break-even analysis.
- [§7.3 Observability & Monitoring](03-observability-monitoring.md) — cost dashboards and unit economics tracking are a subset of LLMOps observability. Covers the instrumentation layer cost optimization depends on.
- [§7.4 MLOps Fundamentals](04-mlops-fundamentals.md) — CI/CD pipelines for the evaluation infrastructure needed to safely implement model routing.
- [§7.5 Distributed Training](05-distributed-training.md) — relevant to fine-tuning/distillation workloads that reduce long-term serving costs.
- [§7.6 LLM Gateways, Proxies & Rate Limiting](06-llm-gateways-proxies-rate-limiting.md) — gateway-level cost controls, budget enforcement, and multi-provider routing. Implements many of the patterns from this chapter at the infrastructure level.
- [§7.7 Productionizing Pipelines](07-productionizing-pipelines.md) — reference architectures, async queues, and eval gates that contextualize where cost optimization fits in the full production stack.

**Cross-part links:**
- [§4.x KV Cache & Attention Efficiency](../part-4-transformers-llms/) — the memory mechanics driving LLM serving costs. Understanding KV cache is essential for quantizing and batching correctly.
- [§5.x Quantization](../part-5-training-alignment/) — deep dive into INT4/INT8/FP8 quantization methods including calibration, perplexity impact, and tooling (AutoAWQ, GPTQ, llm-compressor).
- [§6.x Prompt Engineering](../part-6-applied-llm-engineering/) — concise, well-structured prompts reduce token costs directly. Prompt caching benefit is maximized by structured prompts.
- [§6.x RAG & Retrieval](../part-6-applied-llm-engineering/) — RAG trades context-window tokens for retrieval infrastructure cost. Understanding the economics of each is required for right-sizing RAG context.
