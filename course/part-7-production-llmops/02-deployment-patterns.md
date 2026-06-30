# §7.2 Deployment Patterns

> [← Part 7 index](README.md) · [Course home](../README.md)

**TL;DR.** Choosing how to serve an LLM is the single highest-leverage infrastructure decision you will make. At low traffic, managed APIs (OpenAI, Anthropic, Google) win on economics: zero fixed cost, pay-per-token, and zero ops burden. Above a threshold — typically a few million tokens per day — self-hosting on dedicated or spot GPUs crosses into profitability. Between those extremes lies a rich design space: model routing cascades that send cheap requests to small models and escalate only when needed, prefix and semantic caching that amortise repeated context, streaming via server-sent events that cut perceived latency without reducing TTFT, disaggregated prefill/decode that saturates hardware more efficiently, and batching strategies that trade latency for throughput. This section gives you the formulas, the code, and the decision rules to make the right call for your traffic profile.

---

## Definition

### What Is a Deployment Pattern?

A **deployment pattern** is the combination of: (1) where the model weights live and execute (managed API vs. self-hosted cluster), (2) how requests are scheduled and batched, (3) how responses are streamed back to clients, (4) how caching reduces redundant computation, and (5) how traffic is routed across model variants or providers. Every production LLM system is a composition of these choices.

---

### API vs. Self-Host: When to Use Each

**Managed API** — You call an HTTPS endpoint. The provider owns the hardware, software, and operations. You pay per token consumed. Examples: OpenAI, Anthropic Claude API, Google Vertex AI, Mistral API, Cohere.

**Self-hosted** — You rent or own GPUs and run an inference server (vLLM, TGI, SGLang, llama.cpp, TensorRT-LLM). You pay for GPU time, networking, storage, and engineering time regardless of whether requests arrive.

#### Comparison Table (mid-2026 snapshots)

| Dimension | Managed API | Self-Hosted (dedicated) | Self-Hosted (spot/preemptible) |
|-----------|-------------|------------------------|-------------------------------|
| **Variable cost** | High — $0.50–$15 / M output tokens | Low once break-even passed | Very low — 60–80 % cheaper than on-demand |
| **Fixed cost** | $0 | High — $2–$8 / GPU-hr x 24 x 30 | Medium — spot interruptions add re-launch overhead |
| **Latency (TTFT)** | 200–800 ms (shared infra) | 30–200 ms (no queuing) | 30–200 ms but cold-start on spot preemption |
| **Throughput** | Limited by rate limits (TPM/RPM) | You control the hardware | Same as dedicated; interruptions cut effective capacity |
| **Control** | Low — model versions dictated by provider | Full — custom quantization, LoRA adapters, system prompt caching | Full |
| **Privacy / data residency** | Data leaves your VPC | Data stays on your hardware | Data stays on your hardware |
| **Ops burden** | Near zero | High — cluster, drivers, monitoring, autoscaling | Medium-High — adds spot management logic |
| **Model selection** | Provider catalogue only | Any open-weight model | Any open-weight model |
| **Startup time** | Immediate | Days–weeks to provision and tune | Hours–days + spot availability delay |
| **Best for** | Prototyping, bursty/unpredictable traffic, compliance-light workloads | High steady-state volume, data-sensitive workloads | Cost-sensitive batch jobs, training, eval pipelines |

---

### The Tradeoff Triangle: Latency / Cost / Throughput

The fundamental constraint in serving:

> **You can optimise for at most two of: low latency, low cost, and high throughput.**

- **Low latency + high throughput** = need more hardware (higher cost)
- **Low latency + low cost** = small batches, idle capacity (poor throughput)
- **High throughput + low cost** = large batches, long queue times (high latency)

This is not a soft guideline — it follows from the hardware arithmetic. A GPU can execute $B$ tokens in a forward pass in time $T_{forward}$; if you want latency $\leq L$, you can batch at most $B_{max} = L / T_{per\_token}$ tokens together. Cutting cost means reducing GPU count, which reduces parallelism and forces larger batches, which raises latency.

---

### Model Routing and Cascades

A **routing cascade** directs each request to the cheapest model that can handle it, escalating only when a cheaper model signals low confidence.

**Simple two-tier cascade:**
1. Route all requests to a small/fast/cheap model (e.g., Llama-3-8B or Claude Haiku).
2. If the model returns a low-confidence score or the response fails a quality classifier, re-route to a large/slow/expensive model (e.g., GPT-4o or Claude Opus).

**Smart routing heuristics:**
- **Query complexity classifier** — a tiny BERT-class model predicts whether the query needs a frontier model.
- **Confidence score thresholding** — use the model's log-probability or a verifier model.
- **Task-type routing** — code generation goes to a code-specialised model; translation to a translation-specialised model.
- **A/B routing** — split traffic across model versions to compare quality metrics at production scale.

**RouteLLM (2026)** is an open-source framework specifically for learned routing: it trains a small router on preference data so that for a given latency budget it minimises quality loss by deciding which fraction of queries need the big model.

---

### Caching Strategies

#### Exact-Match Cache
Store (hash(prompt), response) in Redis or a key-value store. Hit rate is low for generative workloads with even slight prompt variation. Most useful for FAQ bots or deterministic tool-use pipelines.

#### Semantic Cache
Embed the prompt; look up nearest-neighbour in a vector store; serve a cached response if similarity $> \theta$. Increases hit rate but risks serving a slightly wrong answer. Threshold $\theta \approx 0.95$ cosine similarity is a common starting point.

#### Prefix Cache (KV Cache Reuse)
Share the KV cache for a common prefix across many requests. Every LLM call recomputes key-value pairs for every token in the prompt; if thousands of requests share a long system prompt, a prefix cache computes the system prompt KV tensors once and reuses them. vLLM's `enable_prefix_caching=True` implements this. Effective prefix cache hit rate of 60–90 % has been reported for chatbot workloads with a fixed system prompt.

Savings formula for prefix caching:

$$\text{savings} = \frac{N_{prefix}}{N_{total}} \times \text{fraction\_shared} \times C_{prefill}$$

where $N_{prefix}$ is the average shared prefix length, $N_{total}$ is total prompt length, and $C_{prefill}$ is cost of the prefill pass.

#### Prompt Caching (Provider-Side)
Anthropic Claude and OpenAI both offer server-side prompt caching: tokens within a marked cache block are priced at ~10 % of normal input cost on a cache hit. Crucial for RAG systems that prepend large document contexts.

---

### Streaming: Server-Sent Events and Token Streaming

**Why stream?** A user waiting for a 500-token response at 50 tokens/sec waits 10 seconds for the first byte if responses are returned complete. With streaming, first tokens appear in 200–400 ms (TTFT), and the user perceives much lower latency even though total generation time is identical.

**Server-Sent Events (SSE)** is the standard transport. The server keeps an HTTP/1.1 connection open and pushes `data: {...}\n\n` frames as each token is generated. The client parses the stream incrementally.

**gRPC streaming** is used in high-performance internal deployments (lower framing overhead, bidirectional).

**Key metrics:**
- **TTFT (Time to First Token)** — from request to first generated token. Dominated by prefill time for long contexts.
- **TPOT (Time Per Output Token)** — inter-token latency during the decode phase.
- **E2E latency** = TTFT + (output\_tokens - 1) x TPOT

---

### Disaggregated Serving: Prefill-Decode Separation

Traditional LLM serving runs prefill and decode on the same GPU fleet. This is inefficient because:

- **Prefill** is compute-bound (large matrix multiplications over all prompt tokens in parallel).
- **Decode** is memory-bandwidth-bound (one token at a time, mostly reading KV cache).

**Disaggregated serving** assigns prefill requests to compute-optimised nodes (A100/H100) and decode to memory-bandwidth-optimised nodes (cheaper H200 or even L4). Tokens are transferred between stages over NVLink or InfiniBand after prefill completes. Systems: Mooncake (ByteDance, 2024), Splitwise (2024), and productised in vLLM >= 0.5.

Benefits: 1.5–3x throughput improvement at the same cost; better tail-latency because decode nodes are not stalled waiting for long prefills.

---

### Batching Strategies

#### Static Batching
Collect $B$ requests, run a single forward pass. Simple; poor GPU utilisation because short and long sequences are padded to the same length; high latency for requests that arrive just after a batch closes.

#### Dynamic Batching
Wait up to $T_{max}$ ms for the batch to fill to size $B$. A tunable tradeoff between latency and utilisation.

#### Continuous Batching (Iteration-Level Scheduling)
The dominant approach (vLLM, TGI, SGLang). At every decode step the scheduler can add newly completed prefill requests into the running decode batch. No request has to wait for an entire batch to finish. Increases GPU utilisation from ~40 % (static) to ~70–85 % under mixed load.

#### Chunked Prefill
Long prefill requests are split into chunks, interleaved with decode steps. Prevents a single long-context request from blocking the decode batch for hundreds of milliseconds.

---

## Intuition

Think of an LLM serving cluster as a restaurant kitchen:

- **Static batching** = the kitchen only accepts table orders at 7 pm and 9 pm. Everyone waits even if the kitchen is idle at 8 pm.
- **Dynamic batching** = the kitchen accepts orders every 5 minutes. Better, but a slow order still holds up the next group.
- **Continuous batching** = a sushi conveyor — new dishes are added to the belt constantly; finished dishes leave; throughput is maximised.
- **Disaggregated serving** = a prep kitchen (prefill, compute-heavy) feeds a plating kitchen (decode, latency-sensitive). Specialists do what they are best at.
- **Cascade routing** = the chef decides which orders need the head chef vs. the sous-chef. Most orders go to the sous-chef.
- **Prefix caching** = the prep kitchen makes a big batch of sauce (shared system prompt) once in the morning; every order reuses it.

**Why can't we just have infinite batch size?** Because KV cache memory is finite. Each token in the batch occupies `2 * layers * heads * head_dim * 2 bytes` (FP16 key + value). A 70B model on an 80 GB A100 leaves ~30 GB for KV cache, enough for roughly 8 000–16 000 concurrent tokens depending on configuration.

---

## The Math

### Cost Formulas

**API cost:**

$$C_{api} = T_{in} \cdot p_{in} + T_{out} \cdot p_{out}$$

where $T_{in}$, $T_{out}$ are monthly input and output tokens, $p_{in}$, $p_{out}$ are price per token ($/token).

**Self-hosted cost:**

$$C_{self} = G \cdot H \cdot r_{gpu}$$

where $G$ = number of GPUs, $H$ = hours per month (730 for 24/7), $r_{gpu}$ = hourly GPU rate (\$/hr).

**Per-request self-hosted cost:**

$$C_{self,req} = \frac{C_{self}}{N_{req}} = \frac{G \cdot H \cdot r_{gpu}}{N_{req}}$$

---

### Break-Even Formula

The monthly break-even number of requests $N^*$ satisfies:

$$C_{api}(N^*) = C_{self}(N^*)$$

$$N^* \cdot C_{api,req} = F + N^* \cdot C_{self,req}^{var}$$

$$N^*(C_{api,req} - C_{self,req}^{var}) = F$$

$$\boxed{N^* = \frac{F}{C_{api,req} - C_{self,req,var}}}$$

where:
- $F$ = fixed monthly cost of self-hosting (GPU rental, networking, engineering amortization)
- $C_{api,req}$ = cost per request through the managed API
- $C_{self,req,var}$ = variable cost per request when self-hosting (power, bandwidth; often near \$0 at scale)

---

### Worked Example: Llama-3-8B on A100 vs. GPT-4o API (mid-2026 prices)

**Assumptions:**
- Average request: 500 input tokens, 300 output tokens
- GPT-4o API price: $2.50 / M input tokens, $10.00 / M output tokens
- One A100 80 GB on-demand: $3.20/hr (Lambda Cloud, mid-2026)
- Llama-3-8B throughput: ~3 000 output tokens/sec per A100
- Engineering amortisation: $1 500 / month (0.5 SRE FTE fraction)

**Cost per API request (GPT-4o):**

$$C_{api,req} = \frac{500 \times 2.50 + 300 \times 10.00}{10^6} = \frac{1250 + 3000}{10^6} = \$0.00425$$

**Fixed monthly self-host cost (1x A100):**

$$F = 3.20 \times 730 + 1500 = \$2336 + \$1500 = \$3836 \text{ / month}$$

**Throughput-based capacity (1x A100):**

At 3 000 out-tokens/sec, average request of 300 output tokens takes 0.1 sec decode + ~0.08 sec prefill. Roughly 6 requests/sec sustained = ~15.6 M requests/month.

**Variable cost per self-hosted request (amortising GPU over requests):**

If GPU is saturated: $C_{self,req} = \$3836 / 15.6M = \$0.000246$ per request

**Break-even (requests/month):**

$$N^* = \frac{3836}{0.00425 - 0.000246} \approx \frac{3836}{0.004004} \approx 958{,}000 \text{ requests/month}$$

$$\approx 32{,}000 \text{ requests/day}$$

**Interpretation:** Below ~32 K requests/day, GPT-4o API is cheaper despite higher per-token price because the A100 fixed cost is not amortised. Above that threshold, self-hosting Llama-3-8B on one A100 is cheaper — and the gap widens rapidly.

At 5x traffic (160 K req/day):
- API cost: $5 \times 32000 \times 0.00425 \times 30 = \$20{,}400$/month
- Self-host: ~$\$3836 + \$0$ (GPU already provisioned) = $\$3836$/month — an **81 % saving**.

---

### Latency Decomposition

$$L_{e2e} = \underbrace{L_{net} + L_{queue}}_{\text{infrastructure}} + \underbrace{T_{TTFT}}_{\text{prefill}} + \underbrace{(T_{out} - 1) \cdot T_{TPOT}}_{\text{decode}}$$

**TTFT:**

$$T_{TTFT} = \frac{T_{in} \cdot d_{model}^2 \cdot N_{layers}}{FLOP_{GPU}} \cdot 2$$

(Two FLOPs per multiply-add; $d_{model}^2$ from attention projection; simplified — real formula includes MLP width.) For Llama-3-8B on A100: $T_{TTFT} \approx 30{-}80$ ms for 512-token prompts.

**TPOT (memory-bandwidth-bound decode):**

$$T_{TPOT} = \frac{2 \cdot P_{model}}{BW_{HBM} \cdot B_{batch}}$$

where $P_{model}$ is model parameter bytes (FP16), $BW_{HBM}$ is HBM bandwidth, $B_{batch}$ is batch size. At batch=1 on A100 (2 TB/s): $T_{TPOT} \approx 16$ ms/token for 8B model; at batch=16: $\approx 1$ ms/token.

---

### Amdahl's Law for Batching Speedup

Let fraction $f$ of total compute be parallelisable across batch dimension. Batching speedup:

$$S(B) = \frac{1}{(1 - f) + \frac{f}{B}}$$

For memory-bandwidth-bound decode: $f \approx 0.95$ (almost entirely parallelisable). At $B = 20$:

$$S(20) = \frac{1}{0.05 + \frac{0.95}{20}} = \frac{1}{0.05 + 0.0475} \approx 10.5\times$$

This means batching 20 requests together gives ~10x higher throughput than sequential serving, at the cost of higher per-request latency.

---

### Queueing Theory: M/M/1 Utilisation

Model the serving cluster as an M/M/1 queue (Poisson arrivals, exponential service time, single server):

$$\rho = \frac{\lambda}{\mu}$$

where $\lambda$ = arrival rate (requests/sec), $\mu$ = service rate (requests/sec).

**Mean queue length:**

$$L_q = \frac{\rho^2}{1 - \rho}$$

**Mean waiting time:**

$$W_q = \frac{\rho}{\mu(1 - \rho)}$$

At $\rho = 0.8$ (80 % utilisation): $W_q = \frac{0.8}{\mu \cdot 0.2} = \frac{4}{\mu}$ — four times the mean service time spent waiting.

At $\rho = 0.95$: $W_q = \frac{0.95}{\mu \cdot 0.05} = \frac{19}{\mu}$ — nineteen times the mean service time.

**Rule of thumb:** Keep GPU utilisation below 70–75 % to avoid catastrophic latency spikes at load peaks.

---

### Semantic Cache Benefit

Expected cost with semantic cache:

$$C_{with\_cache} = (1 - h) \cdot C_{no\_cache}$$

where $h$ is the cache hit rate. To achieve break-even ROI on cache infrastructure cost $C_{cache}$:

$$h > \frac{C_{cache}}{C_{no\_cache}}$$

If cache infra costs $\$200$/month and no-cache API spend is $\$2000$/month, you need $h > 10\%$ hit rate to justify the cache.

---

## Code

All code below runs with Python 3.10+ stdlib and numpy only.

```python
#!/usr/bin/env python3
"""
Section 7.2 Deployment Patterns — Runnable Python examples.

All examples use Python stdlib + numpy only.
Run: python 02-deployment-patterns.py
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

# ---------------------------------------------------------------------------
# 1. Cost Calculator: APIProvider vs SelfHosted
# ---------------------------------------------------------------------------

@dataclass
class APIProvider:
    """Cost model for a managed API provider."""
    name: str
    input_price_per_m_tokens: float   # $ per million input tokens
    output_price_per_m_tokens: float  # $ per million output tokens

    def cost_per_request(
        self,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Return cost in dollars for a single request."""
        return (
            input_tokens * self.input_price_per_m_tokens / 1_000_000
            + output_tokens * self.output_price_per_m_tokens / 1_000_000
        )

    def monthly_cost(
        self,
        monthly_requests: int,
        avg_input_tokens: int,
        avg_output_tokens: int,
    ) -> float:
        """Return total monthly cost in dollars."""
        return (
            monthly_requests
            * self.cost_per_request(avg_input_tokens, avg_output_tokens)
        )


@dataclass
class SelfHosted:
    """Cost model for a self-hosted GPU deployment."""
    name: str
    gpu_count: int
    gpu_hourly_rate: float            # $ per GPU per hour
    engineering_monthly: float        # amortised SRE / ML-eng cost
    throughput_tokens_per_sec: float  # sustained output tokens/sec across all GPUs
    avg_output_tokens_per_req: int    # to convert throughput -> requests

    @property
    def fixed_monthly_cost(self) -> float:
        gpu_hours = self.gpu_count * 730  # 730 hours/month
        return gpu_hours * self.gpu_hourly_rate + self.engineering_monthly

    def max_monthly_requests(self) -> int:
        """Theoretical request capacity if running 24/7 at full throughput."""
        seconds_per_month = 730 * 3600
        total_out_tokens = self.throughput_tokens_per_sec * seconds_per_month
        return int(total_out_tokens / self.avg_output_tokens_per_req)

    def monthly_cost(self, monthly_requests: int) -> float:
        """Fixed cost only (variable is near zero for GPU rental model)."""
        _ = monthly_requests  # no variable component at this granularity
        return self.fixed_monthly_cost

    def cost_per_request(self, monthly_requests: int) -> float:
        """Average cost per request given a monthly volume."""
        if monthly_requests == 0:
            return float("inf")
        return self.fixed_monthly_cost / monthly_requests


# ---------------------------------------------------------------------------
# 2. Break-even Analyzer
# ---------------------------------------------------------------------------

def break_even_analysis(
    api: APIProvider,
    self_hosted: SelfHosted,
    avg_input_tokens: int = 500,
    avg_output_tokens: int = 300,
    max_monthly_requests: int = 5_000_000,
    steps: int = 100,
) -> dict:
    """
    Compute break-even point and return chart-ready data.

    Returns a dict with keys:
        volumes         -- list of monthly request counts
        api_costs       -- list of monthly API costs ($)
        self_costs      -- list of monthly self-host costs ($)
        breakeven_n     -- break-even request count (None if never)
        breakeven_cost  -- cost at break-even ($)
        summary         -- human-readable summary string
    """
    api_cpr = api.cost_per_request(avg_input_tokens, avg_output_tokens)
    fixed = self_hosted.fixed_monthly_cost
    # Variable self-host cost per request (negligible for GPU rental)
    var_self = 0.0

    # Analytical break-even
    margin = api_cpr - var_self
    if margin <= 0:
        breakeven_n = None
        breakeven_cost = None
    else:
        breakeven_n = int(math.ceil(fixed / margin))
        breakeven_cost = api.monthly_cost(
            breakeven_n, avg_input_tokens, avg_output_tokens
        )

    volumes = [
        int(i * max_monthly_requests / steps)
        for i in range(steps + 1)
    ]
    api_costs = [
        api.monthly_cost(v, avg_input_tokens, avg_output_tokens)
        for v in volumes
    ]
    self_costs = [
        self_hosted.monthly_cost(v)
        for v in volumes
    ]

    if breakeven_n is not None:
        summary = (
            f"Break-even at {breakeven_n:,} requests/month "
            f"({breakeven_n // 30:,} req/day) "
            f"approx ${breakeven_cost:,.2f}/month. "
            f"At {max_monthly_requests:,} req/month: "
            f"API=${api_costs[-1]:,.0f}, "
            f"Self-host=${self_costs[-1]:,.0f} "
            f"({100*(1 - self_costs[-1]/api_costs[-1]):.0f}% saving)."
        )
    else:
        summary = "Self-hosting is never cheaper than the API at this cost structure."

    return {
        "volumes": volumes,
        "api_costs": api_costs,
        "self_costs": self_costs,
        "breakeven_n": breakeven_n,
        "breakeven_cost": breakeven_cost,
        "summary": summary,
    }


def print_break_even_table(result: dict, n_rows: int = 10) -> None:
    """Print a readable table from break_even_analysis output."""
    volumes = result["volumes"]
    api_costs = result["api_costs"]
    self_costs = result["self_costs"]
    step = max(1, len(volumes) // n_rows)

    print(f"\n{'Requests/mo':>14} {'API Cost':>12} {'Self-host':>12} {'Cheaper':>10}")
    print("-" * 52)
    for i in range(0, len(volumes), step):
        v = volumes[i]
        a = api_costs[i]
        s = self_costs[i]
        cheaper = "API" if a < s else "Self-host"
        print(f"{v:>14,} ${a:>11,.2f} ${s:>11,.2f} {cheaper:>10}")
    print()
    print(result["summary"])


# ---------------------------------------------------------------------------
# 3. Cascade Router
# ---------------------------------------------------------------------------

@dataclass
class ModelTier:
    name: str
    cost_per_request: float   # $ per call (flat rate for simplicity)
    avg_latency_ms: float
    confidence_threshold: float  # escalate if confidence < this

    def call(self, query: str) -> tuple[str, float]:
        """
        Mock a model call.  Returns (response_text, confidence_score).
        In production replace with a real LLM client call.
        """
        # Simulate: short/simple queries -> high confidence
        complexity = len(query.split()) / 20.0   # rough proxy
        noise = random.gauss(0, 0.1)
        confidence = max(0.0, min(1.0, 1.0 - 0.6 * complexity + noise))
        response = f"[{self.name}] response to: '{query[:40]}...'"
        time.sleep(self.avg_latency_ms / 1000 * 0.01)  # scaled for demo
        return response, confidence


@dataclass
class CascadeRouter:
    """
    Routes a request through tiers cheapest-first.
    Escalates to the next tier when confidence < threshold.
    """
    tiers: list[ModelTier]
    _stats: dict = field(default_factory=lambda: {
        "total": 0, "by_tier": {}
    })

    def route(self, query: str) -> dict:
        self._stats["total"] += 1
        calls = []
        response = ""
        confidence = 0.0
        for tier in self.tiers:
            response, confidence = tier.call(query)
            calls.append({
                "tier": tier.name,
                "confidence": round(confidence, 3),
                "cost": tier.cost_per_request,
                "latency_ms": tier.avg_latency_ms,
            })
            tier_key = tier.name
            self._stats["by_tier"][tier_key] = (
                self._stats["by_tier"].get(tier_key, 0) + 1
            )
            if confidence >= tier.confidence_threshold:
                # Good enough -- return this tier's response
                return {
                    "response": response,
                    "final_tier": tier.name,
                    "confidence": confidence,
                    "total_cost": sum(c["cost"] for c in calls),
                    "calls": calls,
                }
        # Fell through all tiers -- return last tier's response anyway
        return {
            "response": response,
            "final_tier": self.tiers[-1].name,
            "confidence": confidence,
            "total_cost": sum(c["cost"] for c in calls),
            "calls": calls,
        }

    def stats_report(self) -> str:
        total = self._stats["total"]
        lines = [f"CascadeRouter stats ({total} total requests):"]
        cumulative_cost = 0.0
        for tier in self.tiers:
            count = self._stats["by_tier"].get(tier.name, 0)
            pct = 100 * count / max(total, 1)
            tier_cost = count * tier.cost_per_request
            cumulative_cost += tier_cost
            lines.append(
                f"  {tier.name:<20} {count:>6} calls ({pct:5.1f}%)"
            )
        lines.append(f"  Estimated total cost: ${cumulative_cost:.4f}")
        if total > 0:
            lines.append(
                f"  Avg cost/request: ${cumulative_cost/total:.6f}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Streaming Response Handler Mock
# ---------------------------------------------------------------------------

def mock_token_stream(
    prompt: str,
    output_tokens: int = 50,
    ttft_ms: float = 200.0,
    tpot_ms: float = 20.0,
) -> Iterator[dict]:
    """
    Mock a streaming token response using server-sent event semantics.

    Yields dicts with keys: event, data, token_index, elapsed_ms
    In a real system you would call openai.ChatCompletion.create(stream=True)
    or anthropic.messages.stream().
    """
    start = time.monotonic()

    # Simulate TTFT (prefill delay)
    time.sleep(ttft_ms / 1000 * 0.01)  # scaled for demo

    words = (
        "The deployment pattern you choose depends on your traffic volume "
        "privacy requirements and latency budget. Start with a managed API "
        "and migrate to self-hosting when break-even analysis favors it."
    ).split()

    for i in range(min(output_tokens, len(words))):
        time.sleep(tpot_ms / 1000 * 0.01)  # scaled TPOT
        elapsed_ms = (time.monotonic() - start) * 1000
        yield {
            "event": "token",
            "data": {"token": words[i % len(words)] + " "},
            "token_index": i,
            "elapsed_ms": round(elapsed_ms, 1),
        }

    elapsed_ms = (time.monotonic() - start) * 1000
    yield {
        "event": "done",
        "data": {"finish_reason": "stop", "total_tokens": output_tokens},
        "token_index": output_tokens,
        "elapsed_ms": round(elapsed_ms, 1),
    }


class StreamingHandler:
    """
    Wraps a token stream, collecting metrics and assembling the full response.
    """

    def __init__(self, stream: Iterator[dict]):
        self._stream = stream
        self.tokens: list[str] = []
        self.ttft_ms: float | None = None
        self.tpot_ms_list: list[float] = []
        self.total_elapsed_ms: float = 0.0

    def consume(self, on_token=None) -> str:
        """
        Consume the stream.  Optionally call on_token(token_text) for each token.
        Returns the assembled full text.
        """
        prev_elapsed = 0.0
        for event in self._stream:
            if event["event"] == "token":
                tok = event["data"]["token"]
                elapsed = event["elapsed_ms"]
                if self.ttft_ms is None:
                    self.ttft_ms = elapsed
                else:
                    self.tpot_ms_list.append(elapsed - prev_elapsed)
                prev_elapsed = elapsed
                self.tokens.append(tok)
                if on_token:
                    on_token(tok)
            elif event["event"] == "done":
                self.total_elapsed_ms = event["elapsed_ms"]

        return "".join(self.tokens)

    def metrics(self) -> dict:
        avg_tpot = (
            float(np.mean(self.tpot_ms_list))
            if self.tpot_ms_list
            else 0.0
        )
        return {
            "ttft_ms": round(self.ttft_ms or 0, 1),
            "avg_tpot_ms": round(avg_tpot, 2),
            "total_tokens": len(self.tokens),
            "total_elapsed_ms": round(self.total_elapsed_ms, 1),
            "tokens_per_sec": round(
                len(self.tokens) / max(self.total_elapsed_ms / 1000, 1e-6), 1
            ),
        }


# ---------------------------------------------------------------------------
# 5. Deployment Config Generator
# ---------------------------------------------------------------------------

@dataclass
class DeploymentConfig:
    """Generate environment-specific deployment configurations."""
    model_id: str
    deployment_type: str   # "api" | "self_hosted_dedicated" | "self_hosted_spot"
    expected_qps: float    # requests per second
    p95_latency_budget_ms: float
    privacy_required: bool = False
    gpu_type: str = "a100-80gb"
    gpu_count: int = 1

    def generate(self) -> dict:
        """Return a deployment config dict (JSON-serialisable)."""
        base = {
            "model_id": self.model_id,
            "deployment_type": self.deployment_type,
            "expected_qps": self.expected_qps,
            "latency_budget_ms": self.p95_latency_budget_ms,
        }

        if self.deployment_type == "api":
            base.update({
                "provider_recommendation": self._pick_api_provider(),
                "streaming": self.p95_latency_budget_ms < 2000,
                "retry_policy": {"max_retries": 3, "backoff_factor": 1.5},
                "semantic_cache": self.expected_qps > 10,
                "prefix_cache": True,
            })
        else:
            # Self-hosted
            recommended_batch = self._recommend_batch_size()
            base.update({
                "gpu_type": self.gpu_type,
                "gpu_count": self.gpu_count,
                "serving_framework": "vllm",
                "tensor_parallel_size": self.gpu_count,
                "max_batch_size": recommended_batch,
                "continuous_batching": True,
                "prefix_caching": True,
                "spot_instance": self.deployment_type == "self_hosted_spot",
                "streaming": True,
                "quantization": "fp8" if self.gpu_count < 4 else "none",
                "disaggregated_serving": self.expected_qps > 50,
            })

        base["privacy_mode"] = self.privacy_required
        return base

    def _pick_api_provider(self) -> str:
        if self.p95_latency_budget_ms < 500:
            return "groq"          # fastest TTFTs mid-2026
        if self.privacy_required:
            return "azure_openai"  # VPC option available
        if self.expected_qps < 5:
            return "anthropic"     # generous free tier
        return "openai"

    def _recommend_batch_size(self) -> int:
        """
        Heuristic: keep P95 queueing latency under budget.
        M/M/1: W_q = rho / (mu * (1 - rho))
        Solve for batch size that keeps W_q < 0.3 * latency_budget.
        """
        mu = 1 / (self.p95_latency_budget_ms / 1000)  # service rate (req/s)
        # target <= 70% utilisation
        _ = min(self.expected_qps / (mu * 2), 0.7)
        # Larger QPS -> larger batch to maintain throughput
        batch = max(1, int(self.expected_qps / mu * 4))
        return min(batch, 256)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.generate(), indent=indent)


# ---------------------------------------------------------------------------
# Demo: Run all five examples
# ---------------------------------------------------------------------------

def run_demo():
    print("=" * 70)
    print("Section 7.2 Deployment Patterns -- Demo")
    print("=" * 70)

    # --- 1 & 2: Cost calculator + break-even ---
    print("\n[1] Cost Models (mid-2026 prices)")
    gpt4o = APIProvider(
        name="GPT-4o",
        input_price_per_m_tokens=2.50,
        output_price_per_m_tokens=10.00,
    )
    haiku = APIProvider(
        name="Claude Haiku 3.5",
        input_price_per_m_tokens=0.80,
        output_price_per_m_tokens=4.00,
    )
    llama_a100 = SelfHosted(
        name="Llama-3-8B on 1x A100",
        gpu_count=1,
        gpu_hourly_rate=3.20,
        engineering_monthly=1500.0,
        throughput_tokens_per_sec=3000,
        avg_output_tokens_per_req=300,
    )

    for provider in [gpt4o, haiku]:
        cpr = provider.cost_per_request(500, 300)
        print(f"  {provider.name}: ${cpr:.5f} / request (500in+300out tokens)")

    print(f"\n  {llama_a100.name}: fixed ${llama_a100.fixed_monthly_cost:,.0f}/mo")

    print("\n[2] Break-Even Analysis: GPT-4o vs Llama-3-8B self-hosted")
    result = break_even_analysis(
        api=gpt4o,
        self_hosted=llama_a100,
        avg_input_tokens=500,
        avg_output_tokens=300,
        max_monthly_requests=5_000_000,
    )
    print_break_even_table(result, n_rows=8)

    # --- 3: Cascade Router ---
    print("\n[3] Cascade Router Demo")
    random.seed(42)
    router = CascadeRouter(
        tiers=[
            ModelTier("llama-3-8b",  cost_per_request=0.0003, avg_latency_ms=80,  confidence_threshold=0.70),
            ModelTier("llama-3-70b", cost_per_request=0.0018, avg_latency_ms=300, confidence_threshold=0.60),
            ModelTier("gpt-4o",      cost_per_request=0.00425, avg_latency_ms=700, confidence_threshold=0.0),
        ]
    )

    queries = [
        "What is 2+2?",
        "Summarize the implications of Amdahl's law for distributed ML training at scale.",
        "Hi",
        "Explain the mathematical proof of P vs NP, covering all known complexity classes.",
        "Translate 'hello' to Spanish.",
        "Write a formal proof that there are infinitely many prime numbers using Euclid's method.",
    ]
    for q in queries:
        result_r = router.route(q)
        print(
            f"  [{result_r['final_tier']:>12}] conf={result_r['confidence']:.2f} "
            f"cost=${result_r['total_cost']:.5f}  Q: {q[:55]}"
        )

    print()
    print(router.stats_report())

    # --- 4: Streaming Handler ---
    print("\n[4] Streaming Response Handler Demo")
    stream = mock_token_stream(
        prompt="Explain deployment patterns",
        output_tokens=20,
        ttft_ms=180,
        tpot_ms=15,
    )
    handler = StreamingHandler(stream)
    tokens_seen: list[str] = []
    handler.consume(on_token=lambda t: tokens_seen.append(t))
    m = handler.metrics()
    print(f"  TTFT: {m['ttft_ms']} ms")
    print(f"  Avg TPOT: {m['avg_tpot_ms']} ms/token")
    print(f"  Tokens: {m['total_tokens']}  Total: {m['total_elapsed_ms']} ms")
    print(f"  First 10 tokens: {' '.join(tokens_seen[:10])}")

    # --- 5: Config Generator ---
    print("\n[5] Deployment Config Generator")
    configs = [
        DeploymentConfig(
            model_id="gpt-4o",
            deployment_type="api",
            expected_qps=2.0,
            p95_latency_budget_ms=2000,
            privacy_required=False,
        ),
        DeploymentConfig(
            model_id="llama-3-70b",
            deployment_type="self_hosted_dedicated",
            expected_qps=50.0,
            p95_latency_budget_ms=500,
            privacy_required=True,
            gpu_type="h100-80gb",
            gpu_count=4,
        ),
        DeploymentConfig(
            model_id="llama-3-8b",
            deployment_type="self_hosted_spot",
            expected_qps=5.0,
            p95_latency_budget_ms=5000,
            privacy_required=False,
            gpu_type="a100-80gb",
            gpu_count=1,
        ),
    ]
    for cfg in configs:
        print(f"\n  Config for {cfg.model_id} ({cfg.deployment_type}):")
        parsed = cfg.generate()
        for k, v in parsed.items():
            print(f"    {k}: {v}")


if __name__ == "__main__":
    run_demo()
```

---

## Diagrams

### Deployment Tradeoff Triangle

![Deployment Tradeoff Triangle](../../assets/part7-deployment-tradeoff-triangle.svg)

The triangle represents the three-way tradeoff between **low latency**, **low cost**, and **high throughput**. Any deployment configuration occupies a point on or inside the triangle. Moving toward one vertex moves you away from the other two. The goal of advanced deployment engineering (batching, caching, disaggregated serving) is to shift the entire feasible region outward — expanding what is achievable — rather than simply trading one dimension for another.

Key positions on the triangle:

- **Single request, no batching**: maximum possible latency reduction but terrible throughput and cost.
- **Large static batch**: maximum throughput and lowest per-token cost but unacceptable latency for interactive use.
- **Continuous batching with prefix cache**: best practical trade-off for mixed interactive + batch workloads — the closest achievable point to the centre of the triangle.

---

### API vs. Self-Host Break-Even

![API vs Self-Host Break-even](../../assets/part7-api-vs-selfhost-breakeven.svg)

The break-even chart plots monthly cost (y-axis) vs. monthly request volume (x-axis) for a managed API (linear slope from the origin: $C = N \times C_{api,req}$) and a self-hosted cluster (horizontal fixed cost $F$ plus negligible variable cost). The two lines cross at $N^* = F / C_{api,req}$. Below $N^*$ the API is cheaper; above $N^*$ self-hosting is cheaper and the saving grows linearly. The shaded region to the right of $N^*$ is the "self-host saving zone."

---

## Best Practices & How to Improve

1. **Baseline before optimising.** Instrument TTFT, TPOT, and throughput (tokens/sec) under realistic load before changing architecture. Without a baseline you cannot measure improvement. Add a Prometheus histogram for both TTFT and TPOT at P50/P95/P99.

2. **Enable prefix caching from day one.** For any workload with a fixed system prompt or repeated RAG context, prefix caching is free throughput. Enable `enable_prefix_caching=True` in vLLM; use the `cache_control` parameter in Anthropic and OpenAI APIs. Expect 30–80 % prefill cost reduction in chatbot workloads.

3. **Run your break-even calculation monthly.** Token prices and GPU prices change quarterly. A calculation that was accurate at launch may be off by 30 % six months later (prices have generally trended down 20–40 % per year). Automate cost tracking against actual API invoices.

4. **Use a two-tier cascade for latency-tolerant workloads.** Route ~70 % of traffic to a small fast model and escalate ~30 % to a frontier model. A well-tuned cascade can reduce API spend by 40–60 % with < 5 % quality degradation as measured by human preference evaluation.

5. **Keep GPU utilisation below 70–75 %.** M/M/1 queueing theory shows that latency spikes superlinearly above 75 % utilisation. Provision spare capacity or use autoscaling with a headroom target of 25–30 %.

6. **Use spot/preemptible GPUs for batch and eval workloads.** Batch inference jobs (nightly eval runs, dataset processing, RAG index refresh) are checkpointable and tolerant of interruption. Spot GPUs on Lambda, Vast.ai, or AWS EC2 Spot cost 60–80 % less than on-demand.

7. **Implement request-level timeout and circuit breakers.** LLM inference can stall on long contexts or model bugs. Set hard timeouts at the client (e.g., 30 seconds for interactive, 120 seconds for batch) and a circuit breaker that fails open to a fallback provider if the primary returns > 5 % error rate in a 60-second window.

8. **Profile and tune batch size for your latency SLO.** For a P95 latency target $L$, the maximum batch size that keeps queue wait under $0.3L$ can be computed via M/M/1 as shown in the math section. Run load tests at 1x, 2x, and 5x expected QPS.

9. **Cache semantic equivalents, not just exact matches.** Users rephrase the same question. A semantic cache with cosine similarity threshold 0.95 can double or triple cache hit rate vs. exact-match for FAQ-style query distributions. Monitor false positive rate (wrong cached answer served) by sampling cached hits with an LLM judge.

10. **Separate prefill and decode when TTFT SLA is tight.** For interactive chat where TTFT must be under 200 ms, prefill on a compute-dense node and immediately start streaming from a decode node. Disaggregated serving (Mooncake architecture) reduces TTFT variance by eliminating prefill-blocking on decode nodes.

11. **Test failover paths in production.** Implement active-active multi-provider routing and inject synthetic failures quarterly to verify that traffic seamlessly fails over to the backup provider without user-visible degradation.

12. **Version your prompts alongside your deployment configs.** A system prompt change can shift model behaviour as much as a model version change. Treat prompts as code: version-controlled, reviewed, and rolled out with canary deployments.

---

## Common Pitfalls & Debugging

### Pitfall 1: Ignoring fixed costs in break-even analysis

**Symptom:** Team switches to self-hosting at low traffic volume because per-token math looks favourable, then discovers monthly GPU bills exceed saved API costs.

**Root cause:** Engineering time (deployment, monitoring, on-call) was not included in fixed cost $F$.

**Fix:** Use $F = GPU\_cost + 0.5 \times SRE\_FTE\_monthly$. At a fully-loaded engineering cost of $\$15{,}000$/month, even 0.25 FTE adds $\$3{,}750$/month — roughly equal to a single A100's rental cost. Re-run break-even with realistic $F$.

---

### Pitfall 2: Treating TPOT as the dominant latency metric

**Symptom:** You optimise decode speed aggressively but users still complain about slow responses.

**Root cause:** For long-context workloads (RAG with 10 K-token contexts), TTFT dominates. A 10 K-token prefill at 80 ms/1 K tokens = 800 ms TTFT before the first token. Optimising TPOT from 20 ms to 15 ms saves only 250 ms on a 50-token response.

**Fix:** Profile TTFT vs. TPOT separately. For TTFT-dominated workloads: enable prefix caching, use chunked prefill, or run prefill on a faster GPU.

---

### Pitfall 3: Cache stampede on startup

**Symptom:** After a deployment restart or cache flush, latency spikes to 10x normal for several minutes, overwhelming the cluster.

**Root cause:** All in-flight requests simultaneously miss the (now empty) prefix cache, triggering full prefill for each. GPU memory fills with redundant KV tensors.

**Fix:** Implement cache warming: after startup, replay the top-N most common system prompts through the model to prime the prefix cache before opening the load balancer. Monitor cache hit rate as a health metric — alert if it drops below expected baseline.

---

### Pitfall 4: Cascade router stuck in escalation loop

**Symptom:** The cascade router escalates almost every request to the expensive tier, eliminating the expected cost saving.

**Root cause:** The small model's confidence score is poorly calibrated. Instruction-tuned models often output unnaturally high or low log-probabilities for short generations.

**Fix:** Calibrate confidence thresholds empirically on a held-out sample of your query distribution. Plot confidence score distribution from the small model; set the escalation threshold at the 70th percentile. Alternatively, use a separate lightweight quality classifier trained on preference labels rather than raw log-prob.

---

### Pitfall 5: Underestimating KV cache memory

**Symptom:** vLLM OOMs at lower-than-expected batch size; GPU memory appears fully used but throughput is low.

**Root cause:** KV cache memory is allocated proportionally to `max_model_len`. If `max_model_len=32768` (even if most requests are 512 tokens), vLLM reserves KV memory for 32 K tokens per sequence slot.

**Fix:** Set `max_model_len` to a realistic P99 of your actual context length distribution, not the model's theoretical maximum. Run `vllm serve --calculate-kv-cache-size` to see exact memory allocation before launch.

---

### Pitfall 6: Streaming with buffering proxies

**Symptom:** Users receive responses in large chunks rather than token-by-token despite streaming being enabled at the model server.

**Root cause:** An intermediate proxy (nginx, CloudFront, API gateway) buffers the HTTP response until a certain size or timeout threshold.

**Fix:** Set `X-Accel-Buffering: no` (nginx), disable CloudFront response buffering, and ensure the API gateway is configured with `minimumCompressionSize: 0` and chunked transfer encoding enabled. Test with `curl -N https://your-endpoint/stream` to confirm unbuffered delivery.

---

### Pitfall 7: Spot GPU interruptions corrupting in-flight requests

**Symptom:** Intermittent 50x errors in production correlate with spot preemption events; some responses are truncated.

**Root cause:** Spot GPU preemption terminates the inference process mid-generation without gracefully completing or failing the request.

**Fix:** Implement request-level checkpointing at the serving framework level (supported in newer vLLM versions). More practically: route interactive traffic to on-demand GPUs; use spot only for batch jobs with checkpoint-resume capability. Always set a 2-minute SIGTERM-to-SIGKILL grace period and drain in-flight requests before termination.

---

### Pitfall 8: Ignoring egress costs in self-host economics

**Symptom:** Self-hosting appears profitable on GPU cost alone, but total cloud bill is higher than expected.

**Root cause:** LLM responses can be large (thousands of tokens). At $0.09/GB egress from major cloud providers, a deployment generating 10 GB of response text/day incurs $0.90/day = $27/month — meaningful at scale.

**Fix:** Include egress in your cost model:

$$C_{egress} = N_{req} \times avg\_output\_tokens \times 4 \text{ bytes/token} \times r_{egress}$$

For 1 M requests/month x 300 tokens x 4 bytes x $0.09/GB = approximately $0.11/month — usually negligible. But at 100 M tokens output/month: ~$36/month. Compress responses where possible; prefer co-location of inference and application in the same cloud region.

---

## 2026 State of the Art

### Disaggregated Prefill/Decode in Production

Disaggregated serving has moved from research to production in 2025–2026. **Mooncake** (ByteDance, open-sourced late 2024) demonstrated 3–6x throughput improvement by routing prefill to high-FLOP nodes and decode to high-bandwidth nodes, with KV tensors transferred over NVLink/InfiniBand. As of mid-2026, vLLM 0.6+ includes built-in support for prefill-decode disaggregation via its `--disaggregated-prefill` flag. SGLang 0.4 supports a similar architecture. The main operational challenge is KV transfer latency: NVLink (600 GB/s) keeps transfer under 1 ms; PCIe-linked nodes add 5–20 ms per 1 K-token KV tensor.

### LLM Router Services (RouteLLM and Competitors)

**RouteLLM** (Lmsys, open-sourced 2024) trains a small binary classifier on Chatbot Arena preference data: given a query, predict whether it needs a "strong" model (GPT-4 class) or a "weak" model (Haiku class). In production benchmarks it achieves GPT-4-level win rates while routing 50–70 % of queries to cheaper models. By mid-2026 commercial equivalents exist: **Martian** (YC W24), **Unify.ai**, and LiteLLM's built-in router all offer confidence-based and cost-optimised routing out of the box.

**Portkey's gateway** and **BerriAI's LiteLLM** now support rule-based, latency-based, and ML-based routing between 100+ LLM providers with automatic fallback, budget enforcement, and per-tenant routing policies.

### Spot GPU Markets

The spot GPU market has matured significantly. As of mid-2026:

- **Lambda Cloud Spot**: H100 SXM5 at ~$1.80/hr (vs. $4.50 on-demand), available with < 5 min wait in most regions.
- **Vast.ai**: community marketplace; H100s available at $1.20–$2.50/hr with variable reliability. Best for batch jobs.
- **Crusoe Energy**: carbon-negative spot GPUs (stranded natural gas flare capture), H100s ~$2.10/hr.
- **CoreWeave Spot**: enterprise-grade, higher reliability, H100 NVL at $2.80/hr spot vs. $4.25 on-demand.
- **AWS p4d.24xlarge Spot**: 8x A100 80 GB at ~$8–12/hr (vs. $32 on-demand) — 60–75 % saving.

Recommendation: Use spot for any workload with checkpointing support. On-demand for real-time inference; spot for nightly evals, fine-tuning runs, and batch RAG indexing.

### Serverless GPU

**Modal**, **Replicate**, and **Baseten** (mid-2026) now offer cold-start times under 5 seconds for pre-warmed model containers, making serverless GPU viable for bursty interactive workloads that cannot justify a dedicated cluster. Pricing:

- **Modal H100**: ~$0.0027/GPU-sec = $9.72/GPU-hr — 2x on-demand but zero idle cost.
- **Replicate Llama-3-8B**: ~$0.005/M tokens for managed endpoint — competitive with major API providers.
- **Baseten Turbo**: custom inference kernels with 50 ms cold start on dedicated warm pool.

Serverless GPU excels for: MVPs, infrequent batch jobs, multi-tenant SaaS with very spiky per-tenant traffic, and A/B test traffic splitting between model versions.

### Hardware Trends Affecting Deployment Choices

- **NVIDIA H200 (HBM3e, 141 GB, 4.8 TB/s)**: 2x memory bandwidth vs. H100. Decode throughput roughly doubles; TPOT halves for memory-bound models. Now available on Lambda, CoreWeave, and AWS.
- **NVIDIA Blackwell GB200 NVL72**: 72x GB200 GPUs in a single NVLink domain. 1.4 PB/s total bandwidth. Changes economics for frontier model inference — fewer nodes, simpler topology.
- **AMD MI300X (192 GB HBM3, 5.2 TB/s)**: Competitive with H100 for memory-bandwidth-bound decode; notably cheaper on spot markets as of mid-2026 ($1.50/hr on Vast.ai). ROCm compatibility with vLLM/PyTorch has improved substantially; production-ready for most models.
- **Google TPU v6 (Trillium)**: Available via Vertex AI. Optimised for batch inference of Google models; latency competitive with H100 for Gemini-class models.

### Inference Compiler Advances

**TensorRT-LLM** (NVIDIA), **Torch Compile + CUDA Graphs**, and **FlashAttention-3** continue to push GPU utilisation. In mid-2026 benchmarks, TensorRT-LLM achieves 1.8–2.4x throughput vs. vanilla HuggingFace for production-quantised (FP8/INT8) models. Combined with prefix caching and continuous batching, effective tokens/sec/GPU has roughly doubled vs. 2023 baselines.

---

## Hands-On Exercise

### Exercise: Build and Benchmark a Two-Tier Deployment Decision System

This exercise walks you through the full deployment decision pipeline: cost modelling, break-even analysis, cascade routing simulation, and streaming metrics collection.

---

**Prerequisites:**
- Python 3.10+
- numpy (`pip install numpy`)
- (Optional) matplotlib for charts (`pip install matplotlib`)
- The code from the Code section above saved as `02-deployment-patterns.py`

---

**Step 1: Model Your Own Traffic**

Open a Python REPL and define your own API provider and self-hosted options based on your actual use case:

```python
from deployment_patterns import APIProvider, SelfHosted, break_even_analysis, print_break_even_table

# Replace with your actual usage numbers
my_api = APIProvider(
    name="Claude Haiku 3.5",
    input_price_per_m_tokens=0.80,
    output_price_per_m_tokens=4.00,
)

# Llama-3-70B on 2x H100 -- replace GPU count and rate with your quotes
my_self_host = SelfHosted(
    name="Llama-3-70B on 2x H100",
    gpu_count=2,
    gpu_hourly_rate=4.50,
    engineering_monthly=2000.0,
    throughput_tokens_per_sec=2200,
    avg_output_tokens_per_req=400,
)

result = break_even_analysis(
    api=my_api,
    self_hosted=my_self_host,
    avg_input_tokens=800,
    avg_output_tokens=400,
    max_monthly_requests=10_000_000,
)
print_break_even_table(result)
```

**Questions to answer:**
1. At what request volume does self-hosting break even?
2. What happens to the break-even point if GPU hourly rate drops 30 % (simulate a spot GPU)?
3. What happens if you add $3 000/month engineering cost?

---

**Step 2: Simulate a Cascade Router**

```python
import random
from deployment_patterns import ModelTier, CascadeRouter

random.seed(2026)

# Define your tiers
router = CascadeRouter(tiers=[
    ModelTier("haiku-3.5",  cost_per_request=0.0004, avg_latency_ms=100, confidence_threshold=0.72),
    ModelTier("sonnet-4.5", cost_per_request=0.0025, avg_latency_ms=350, confidence_threshold=0.65),
    ModelTier("opus-4",     cost_per_request=0.0150, avg_latency_ms=900, confidence_threshold=0.0),
])

# Build a synthetic query set that mimics a real distribution
simple_queries = [f"What is {i}+{i}?" for i in range(50)]
medium_queries = [
    f"Summarise the key points of machine learning concept number {i}."
    for i in range(30)
]
complex_queries = [
    f"Derive the mathematical proof for theorem {i} in functional analysis, "
    f"covering all edge cases and corollaries."
    for i in range(20)
]

all_queries = simple_queries + medium_queries + complex_queries
random.shuffle(all_queries)

for q in all_queries:
    router.route(q)

print(router.stats_report())
```

**Questions to answer:**
1. What fraction of requests reach the most expensive tier?
2. How does that fraction change if you lower the haiku confidence threshold from 0.72 to 0.60?
3. What is the average cost per request with and without the cascade (i.e., if all requests went to opus-4)?
4. Calculate the monthly cost saving at 1 M requests/month.

---

**Step 3: Measure Streaming Latency Profiles**

Simulate three different serving configurations and compare their latency profiles:

```python
import numpy as np
from deployment_patterns import mock_token_stream, StreamingHandler

configs = [
    {"name": "Small model (fast TPOT)",    "ttft_ms": 120, "tpot_ms": 12, "tokens": 100},
    {"name": "Large model (slow TPOT)",    "ttft_ms": 350, "tpot_ms": 35, "tokens": 100},
    {"name": "Large model + prefix cache", "ttft_ms": 80,  "tpot_ms": 35, "tokens": 100},
]

for cfg in configs:
    stream = mock_token_stream(
        prompt="test",
        output_tokens=cfg["tokens"],
        ttft_ms=cfg["ttft_ms"],
        tpot_ms=cfg["tpot_ms"],
    )
    handler = StreamingHandler(stream)
    handler.consume()
    m = handler.metrics()
    e2e = cfg["ttft_ms"] + (cfg["tokens"] - 1) * cfg["tpot_ms"]
    print(
        f"{cfg['name']:<35} TTFT={m['ttft_ms']:6.1f}ms "
        f"TPOT={m['avg_tpot_ms']:5.2f}ms  E2E~{e2e:.0f}ms"
    )
```

**Questions to answer:**
1. Which configuration has the lowest perceived latency for a streaming UI (TTFT matters most)?
2. Which has the lowest end-to-end latency?
3. How does prefix caching (simulated by lowering TTFT) change the ranking?

---

**Step 4: Generate and Compare Deployment Configs**

```python
from deployment_patterns import DeploymentConfig

scenarios = [
    # Startup: low traffic, no privacy concerns
    DeploymentConfig(
        model_id="gpt-4o-mini", deployment_type="api",
        expected_qps=0.5, p95_latency_budget_ms=3000
    ),
    # Scale-up: medium traffic, privacy required
    DeploymentConfig(
        model_id="llama-3-70b", deployment_type="self_hosted_dedicated",
        expected_qps=20, p95_latency_budget_ms=800,
        privacy_required=True, gpu_type="h100-80gb", gpu_count=2
    ),
    # Batch eval pipeline: cost-sensitive, tolerant of latency
    DeploymentConfig(
        model_id="llama-3-8b", deployment_type="self_hosted_spot",
        expected_qps=100, p95_latency_budget_ms=30000,
        gpu_type="a100-40gb", gpu_count=4
    ),
]

for s in scenarios:
    print(f"\n--- {s.model_id} ({s.deployment_type}) ---")
    cfg = s.generate()
    for k, v in cfg.items():
        print(f"  {k}: {v}")
```

**Deliverable:** Write a one-page decision memo for each of the three scenarios above, justifying your deployment choice with numbers from the break-even analysis and latency decomposition formulas.

---

**Stretch Goal: Plot the Break-Even Chart**

If you have matplotlib installed:

```python
import matplotlib.pyplot as plt

gpt4o = APIProvider(
    name="GPT-4o",
    input_price_per_m_tokens=2.50,
    output_price_per_m_tokens=10.00,
)
llama_a100 = SelfHosted(
    name="Llama-3-8B on 1x A100",
    gpu_count=1,
    gpu_hourly_rate=3.20,
    engineering_monthly=1500.0,
    throughput_tokens_per_sec=3000,
    avg_output_tokens_per_req=300,
)

result = break_even_analysis(gpt4o, llama_a100, max_monthly_requests=5_000_000)

fig, ax = plt.subplots(figsize=(10, 6))
volumes_m = [v / 1_000_000 for v in result["volumes"]]
ax.plot(volumes_m, result["api_costs"], label="GPT-4o API", color="blue", linewidth=2)
ax.plot(volumes_m, result["self_costs"], label="Llama-3-8B Self-hosted", color="orange", linewidth=2)

if result["breakeven_n"]:
    bev = result["breakeven_n"] / 1_000_000
    ax.axvline(bev, color="red", linestyle="--", label=f"Break-even @ {bev:.2f}M req/mo")

ax.set_xlabel("Monthly Requests (millions)")
ax.set_ylabel("Monthly Cost ($)")
ax.set_title("API vs. Self-Host Break-Even Analysis")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("breakeven_chart.png", dpi=150)
print("Chart saved to breakeven_chart.png")
```

---

## Further Reading

1. **"Orca: A Distributed Serving System for Transformer-Based Generative Models"** — Yu et al., OSDI 2022. The original continuous batching paper that underpins vLLM and TGI. [https://www.usenix.org/conference/osdi22/presentation/yu](https://www.usenix.org/conference/osdi22/presentation/yu)

2. **"Efficient Memory Management for Large Language Model Serving with PagedAttention"** — Kwon et al., SOSP 2023. Foundational vLLM paper; introduces paged KV cache management. [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

3. **"RouteLLM: Learning to Route LLMs with Preference Data"** — Ong et al., 2024. Trained routing between strong and weak LLMs using RLHF preference data. [https://arxiv.org/abs/2406.18665](https://arxiv.org/abs/2406.18665)

4. **"Splitwise: Efficient Generative LLM Inference Using Phase Splitting"** — Patel et al., ISCA 2024. One of the first rigorous analyses of prefill-decode disaggregation with real hardware measurements. [https://arxiv.org/abs/2311.18677](https://arxiv.org/abs/2311.18677)

5. **"Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving"** — Qin et al. (ByteDance), 2024. Production disaggregated serving system; demonstrates 3–6x throughput gain. [https://arxiv.org/abs/2407.00079](https://arxiv.org/abs/2407.00079)

6. **"vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention"** — vLLM Blog, 2023. Accessible introduction to vLLM's architecture and benchmark results. [https://blog.vllm.ai/2023/06/20/vllm.html](https://blog.vllm.ai/2023/06/20/vllm.html)

7. **"LLM Inference Performance Engineering"** — Databricks Engineering Blog, 2023. Practical analysis of throughput, latency, and cost tradeoffs with real numbers on Mosaic/DBRX. [https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices)

8. **"Serving LLMs in Production: Patterns and Pitfalls"** — Anyscale Blog, 2024. End-to-end guide covering continuous batching, caching, and GPU selection for production systems. [https://www.anyscale.com/blog/serving-llms-in-production](https://www.anyscale.com/blog/serving-llms-in-production)

9. **"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"** — Shah et al., 2024. Hardware-optimised attention kernel achieving near-theoretical peak FLOPs on H100. [https://arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)

10. **"The Economics of Self-Hosting LLMs"** — Weights and Biases Report, 2025. Empirical break-even analysis across 12 models and 6 cloud providers with updated mid-2025 pricing. [https://wandb.ai/site/reports/the-economics-of-self-hosting-llms](https://wandb.ai/site/reports/the-economics-of-self-hosting-llms)

---

## Related Topics

### Within Part 7

- [§7.1 Inference Optimization](01-inference-optimization.md) — KV cache, PagedAttention, speculative decoding, and continuous batching in depth. These are the mechanisms that make the deployment patterns in this section achievable.
- [§7.3 Observability & Monitoring](03-observability-monitoring.md) — Measuring TTFT, TPOT, cache hit rate, and routing decisions in production; LLM-as-judge for quality monitoring.
- [§7.6 LLM Gateways, Proxies & Rate Limiting](06-llm-gateways-proxies-rate-limiting.md) — LiteLLM, Portkey, and similar tools that implement multi-provider routing, fallback, and rate limiting on top of the deployment patterns described here.
- [§7.8 Cost Optimization](08-cost-optimization.md) — Deeper dive into caching ROI, quantisation for serving cost reduction, and unit economics at scale. Extends the break-even analysis with quantisation multipliers.

### Cross-Part Links

- [§4.x Transformer Architecture](../part-4-transformers-llms/README.md) — Understanding attention mechanisms and KV cache at the architecture level explains why prefill is compute-bound and decode is memory-bandwidth-bound.
- [§5.x Training & Alignment](../part-5-training-alignment/README.md) — Fine-tuning and RLHF decisions affect model size and inference cost; LoRA adapters change deployment topology (adapter merging vs. dynamic adapter loading).
- [§6.x Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — Prompt engineering, RAG, and tool use determine input token counts and output length distributions, directly affecting your break-even calculation and latency budget.
- [§1.x Foundations](../part-1-foundations/README.md) — Probability, linear algebra, and complexity theory underpin the queueing theory and Amdahl's law applied in this section.
- [§8.x Safety & Frontier](../part-8-safety-frontier/README.md) — Safety constraints (output filtering, refusal detection) add latency to the serving path; deployment patterns must account for guardrail overhead.

---

*Prices marked as mid-2026 snapshots. GPU and API prices change frequently — verify against provider pricing pages before making deployment decisions.*
