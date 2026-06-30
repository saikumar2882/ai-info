# §7.6 LLM Gateways, Proxies & Rate Limiting

> [← Part 7 index](README.md) · [Course home](../README.md)

**TL;DR.** An LLM gateway sits between your application code and the underlying model providers (OpenAI, Anthropic, Gemini, self-hosted vLLM, etc.), presenting a single unified API while handling every cross-cutting concern you would otherwise have to re-implement in every service: authentication, rate limiting, semantic caching, cost tracking, multi-provider failover, and observability. Getting the gateway right transforms LLMs from a research toy into a production service — it decouples your code from any single vendor, bounds your monthly bill, prevents individual users from starving each other, and gives you a single pane of glass for debugging. Rate limiting at the gateway is inherently token-based, not request-based, because LLM cost and latency scale with token count not call count. This chapter covers the full stack: from the four core rate-limiting algorithms and their formal mathematics, to runnable Python implementations of all classes, semantic caching with numpy, exponential backoff, circuit breakers, multi-provider failover, per-user budget enforcement, and the 2026 open-source/SaaS landscape.

---

## Definition

An **LLM Gateway** (also called an LLM Proxy or AI Gateway) is a network-layer or library-layer service that:

1. **Exposes** a stable, provider-agnostic API to callers — usually the OpenAI Chat Completions interface (`POST /v1/chat/completions`) because every major SDK already speaks it.
2. **Translates** outbound requests to whichever backend provider the router selects, normalising differences in authentication headers, request/response schemas, and streaming formats.
3. **Enforces** policy on every call: rate limits (request-per-second and token-per-day quotas), budget caps, content filters, and authentication.
4. **Augments** calls with caching (exact-match and semantic), request/response logging, cost attribution, and retry/fallback logic.

The gateway may run as an **in-process library** (LiteLLM SDK, used directly in Python) or as an **out-of-process proxy** (LiteLLM Proxy Server, Portkey, Helicone, OpenRouter), where every microservice makes HTTP calls to the gateway instead of directly to OpenAI.

### Key Components

| Component | Role |
|-----------|------|
| **Unified API layer** | Single OpenAI-compatible endpoint (`/v1/chat/completions`) regardless of backend |
| **Auth & key management** | Virtual API keys, key rotation, per-key scoping, audit logs |
| **Router** | Cost-based, performance-based, or availability-based model selection |
| **Rate limiter** | Request-based, token-based, per-user, per-key, per-model quotas |
| **Cache** | Exact-match (deterministic) and semantic (embedding-similarity) |
| **Circuit breaker** | Fail-fast when a provider is degraded; auto-recover |
| **Retry engine** | Exponential backoff with jitter on 429/503 responses |
| **Budget tracker** | Per-user, per-team, per-key dollar/token budgets with soft warnings and hard stops |
| **Observability** | Structured request/response logs, token usage, latency histograms |

### Major Tools (2026)

| Tool | Type | Providers | Notes |
|------|------|-----------|-------|
| **LiteLLM** | Open-source proxy + SDK | 100+ providers | Most widely adopted; YAML config; Python SDK |
| **Portkey** | SaaS + self-hostable | 200+ providers | Guardrails, semantic cache, prompt templates |
| **Helicone** | SaaS (proxy + analytics) | OpenAI, Anthropic, others | Strong observability focus |
| **OpenRouter** | SaaS | 100+ providers | Community-maintained model rankings; pay-per-use |
| **Custom FastAPI** | DIY | Any HTTP | Full control; use when compliance or data residency requires |

### Rate Limiting Types

**Request-based** — count HTTP calls per period. Simple to implement; ignores actual load.

**Token-based** — count input + output tokens per period. Accurately reflects LLM cost because every provider charges by token, not by request. A single 32k-context call costs as much as 160 standard calls.

**User-based** — per-authenticated-user quota. Prevents one user from exhausting shared capacity.

**Key-based** — per-API-key quota. One service account cannot impact another.

**Model-based** — per-model quota. GPT-4o and GPT-4o-mini have separate pools; routing from one to the other does not deplete the other's budget.

### Multi-Provider Failover

A **fallback chain** orders providers by preference:

```
primary (OpenAI gpt-4o) → secondary (Anthropic claude-sonnet) → tertiary (local llama-3)
```

A request falls through the chain when the current provider returns a retryable error (429, 503, 529) after exhausting its retry budget. The **circuit breaker** pattern prevents hammering a failing provider: once enough consecutive failures accumulate, the breaker opens and subsequent requests bypass that provider entirely until a cooldown elapses.

### Gateway Caching

**Exact-match cache** — hash the complete prompt (system + user messages). Identical prompts return the stored response instantly. Ideal for deterministic workflows (report generation with fixed templates, eval harnesses).

**Semantic cache** — embed the query into a vector space. If a cached entry has cosine similarity ≥ θ to the new query, return the cached response. Captures paraphrases like "What is the capital of France?" and "Tell me France's capital city." Hit rates of 30–70% have been reported on FAQ-style traffic.

### API Key Management

- Generate **virtual keys** (gateway-issued) that map to real provider keys. Rotate real keys without changing client configuration.
- Scope keys by model, team, or IP range.
- Write every key use to an audit log (key ID, timestamp, tokens, cost, success/fail).
- Set **per-key budgets**: daily/monthly USD limits tied to the virtual key, not the underlying real key.

### Budget & Cost Controls

- **Soft limit (warn)**: alert the user at 80% of budget. Continue the request.
- **Hard stop**: block the request when the estimated cost would exceed the remaining budget.
- **Per-period budgets**: reset daily or monthly.
- Pre-request estimation using tiktoken; post-request reconciliation with actual token counts from the provider response.

---

## Intuition

Think of the LLM gateway as simultaneously three things: a **traffic cop**, an **accountant**, and a **librarian**.

**Traffic cop.** Without a gateway, every service hits provider APIs directly. When OpenAI returns a 429, each service implements its own retry logic (usually wrong). When Anthropic is down, production grinds to a halt. The gateway centralises all traffic decisions: which model to use, when to retry, when to give up and route to the fallback, and how much traffic each team is allowed to send.

**Accountant.** LLM costs are opaque until your bill arrives at month-end. A single engineer experimenting with a 200k-token context window can consume $50 in an afternoon. The gateway enforces budgets pre-request, records actuals post-request, and surfaces per-user/per-team cost dashboards before surprises occur.

**Librarian.** Many LLM requests are near-duplicates. A customer support tool may receive "How do I reset my password?" phrased 50 different ways per day. The semantic cache recognises that all 50 phrasings have the same intent and returns the pre-computed answer without a provider call, reducing both latency and cost.

### Why Token-Based Limits Are Better Than Request-Based

Consider a gateway that allows 100 requests/minute per user. User A sends 100 requests of 200 tokens each (20,000 tokens total). User B sends 100 requests of 8,000 tokens each (800,000 tokens total). Both are "within limits" but User B is consuming 40× more compute and cost. Token-based limits expose the real load: give each user a budget of, say, 400,000 tokens/minute. User A is far under; User B hits the limit after 50 requests. This aligns rate limiting with actual resource consumption.

The airport analogy extends here: a single wide-body freighter consumes as much runway time as a dozen small propeller planes. The air-traffic controller measures runway occupancy time (tokens), not the number of aircraft (requests).

---

## The Math

### 7.6.1 Token Bucket

The token bucket is the canonical algorithm for **allowing bursts while bounding average throughput**.

**State variables:**

| Symbol | Meaning |
|--------|---------|
| $B$ | Bucket capacity (maximum tokens, integer $\geq 1$) |
| $r$ | Refill rate (tokens per second, real $> 0$) |
| $T_k$ | Wall-clock timestamp of the $k$-th event |
| $R_k$ | Remaining tokens in bucket just before event $k$ |
| $c_k$ | Token cost of request $k$ |

**Recurrence:**

$$
R_k = \min\!\left(B,\; R_{k-1} + r \cdot (T_k - T_{k-1})\right) - c_k \cdot \mathbf{1}[\text{allowed}_k]
$$

A request is **allowed** if and only if:

$$
R_{k-1} + r \cdot (T_k - T_{k-1}) \;\geq\; c_k
$$

**Steady-state throughput proof.** The bucket cannot accumulate tokens faster than $r$, so the long-run average allowed token rate is bounded by $r$:

$$
\text{Throughput}_\text{avg} \leq r \quad \text{(tokens per second)}
$$

**Average wait time for a rejected request.** If the bucket has $R < c$ tokens, the minimum retry wait is:

$$
\Delta t_\text{wait} = \frac{c - R}{r}
$$

This should be returned in the `Retry-After` header.

---

### 7.6.2 Leaky Bucket

The leaky bucket models a **finite queue** that drains at a constant rate $\mu$ (requests per second). Unlike the token bucket, it smooths output — no bursts reach the backend.

**Queue model.** Let $Q(t)$ be the queue length at time $t$, with capacity $Q_\text{max}$.

- Arriving request at time $t$: enqueue if $Q(t) < Q_\text{max}$; otherwise **reject** (overflow).
- The queue drains at rate $\mu$: one request dequeued every $1/\mu$ seconds.

**Output rate:**

$$
\lambda_\text{out}(t) = \min\!\left(\lambda_\text{in}(t),\; \mu\right)
$$

**Average queuing delay** (M/D/1 approximation, Poisson arrivals with rate $\lambda < \mu$):

$$
W = \frac{1}{\mu - \lambda} - \frac{1}{\mu} = \frac{\lambda}{\mu(\mu - \lambda)}
$$

---

### 7.6.3 Sliding Window Counter

The sliding window counter tracks how many requests fell inside the rolling window $[t - W, t]$ for window width $W$ seconds.

**Allow condition:**

$$
N(t) = \left|\{k : T_k \in [t - W,\; t]\}\right| < L
$$

**Sliding window approximation** (two-bucket approximation using previous and current window counts):

$$
\hat{N}(t) = N_\text{prev} \cdot \left(1 - \frac{t \bmod W}{W}\right) + N_\text{curr}
$$

This approximation avoids storing individual timestamps and is accurate to within ~0.1% for smooth traffic.

**Why it avoids the boundary burst problem.** With a fixed window, a user can send $L$ requests just before the window resets and $L$ more just after, achieving $2L$ requests in a short interval. The sliding window prevents this:

$$
N(t) \leq L \quad \forall\, t
$$

---

### 7.6.4 Fixed Window Counter

The simplest algorithm: a counter that resets every $T$ seconds.

$$
C(t) = C\!\left(\lfloor t / T \rfloor \cdot T\right) + 1
$$

**Boundary burst.** A user can send $L$ requests at $t = T - \epsilon$ (all allowed, counter $= L$), then $L$ more at $t = T + \epsilon$ (window resets, all allowed again). Net result: $2L$ requests in $2\epsilon$ seconds.

---

### 7.6.5 Token-Based Rate Limiting for LLMs

LLM pricing is proportional to tokens. A single GPT-4o call with 8,000 tokens costs 40× more than one with 200 tokens. Request-count limiting misses this entirely.

**Per-call cost:**

$$
\text{cost}_k = n_k^\text{in} \cdot p^\text{in} + n_k^\text{out} \cdot p^\text{out}
$$

where $n^\text{in}, n^\text{out}$ are input and output token counts, and $p^\text{in}, p^\text{out}$ are per-token prices in USD.

**Token budget enforcement.** Define a daily budget $B_\text{day}$ (USD or tokens). The running total:

$$
\Sigma_k = \sum_{j=1}^{k} \text{cost}_j \cdot \mathbf{1}[\text{same user, same day}]
$$

Block request $k$ if $\Sigma_{k-1} + \hat{\text{cost}}_k > B_\text{day}$.

**Pre-request token estimation** using tiktoken:

$$
\hat{n}^\text{in} = \left|\text{tiktoken\_encode}(\text{prompt})\right|
$$

---

### 7.6.6 Exponential Backoff with Jitter

**Delay formula (capped exponential with full jitter):**

$$
d_n = \text{Uniform}\!\left(0,\; \min\!\left(\text{cap},\; \text{base} \cdot 2^n\right)\right) \quad n = 0, 1, 2, \ldots
$$

**Expected delay at attempt $n$** (before cap):

$$
\mathbb{E}[d_n] = \frac{\text{base} \cdot 2^n}{2}
$$

**Total expected wait across $n$ retries** (geometric series, ignoring cap):

$$
\mathbb{E}[D_\text{total}] = \sum_{k=0}^{n-1} \frac{\text{base} \cdot 2^k}{2} = \frac{\text{base}}{2}(2^n - 1)
$$

For $n = 5$, base $= 0.5$ s: $\mathbb{E}[D_\text{total}] \approx 7.75$ s.

**Retry success probability.** If each attempt independently succeeds with probability $p$:

$$
P(\text{succeed within } n \text{ attempts}) = 1 - (1 - p)^n
$$

For $p = 0.7$: three retries give $P = 1 - 0.3^3 = 0.973$.

---

### 7.6.7 Circuit Breaker State Machine

The circuit breaker has three states:

$$
\text{State} \in \{\text{CLOSED},\ \text{OPEN},\ \text{HALF\_OPEN}\}
$$

Transition rules:

$$
\text{CLOSED} \xrightarrow{f \geq f_\text{max}} \text{OPEN} \xrightarrow{t \geq t_\text{cooldown}} \text{HALF\_OPEN} \xrightarrow{\text{success}} \text{CLOSED}
$$

$$
\text{HALF\_OPEN} \xrightarrow{\text{failure}} \text{OPEN}
$$

where $f$ is consecutive failure count and $f_\text{max}$ is the threshold.

---

### 7.6.8 Semantic Cache Hit Rate

**Cosine similarity:**

$$
\text{sim}(q_1, q_2) = \frac{q_1 \cdot q_2}{\|q_1\|\|q_2\|}
$$

**Hit condition:**

$$
\text{hit}(q_1, q_2) = \mathbf{1}\!\left[\text{sim}(q_1, q_2) \geq \theta\right]
$$

**Cost reduction from caching:**

$$
\text{cost}_\text{effective} = (1 - h) \cdot c_\text{api}
$$

where $h$ is hit rate and $c_\text{api}$ is the per-request API cost.

---

### 7.6.9 Expected Cost with Fallback Chain

Let $p_i$ be the availability of provider $i$ and $c_i$ its cost per call. The expected cost across a fallback chain of $n$ providers is:

$$
\mathbb{E}[\text{cost}] = p_1 c_1 + (1 - p_1) p_2 c_2 + (1 - p_1)(1 - p_2) p_3 c_3 + \cdots
$$

In compact form:

$$
\mathbb{E}[\text{cost}] = \sum_{i=1}^{n} c_i \cdot p_i \cdot \prod_{j=1}^{i-1}(1 - p_j)
$$

For a typical chain (OpenAI 99.5% uptime at $0.01/call, Anthropic 99.9% uptime at $0.015/call):

$$
\mathbb{E}[\text{cost}] \approx 0.995 \times 0.01 + 0.005 \times 0.999 \times 0.015 \approx \$0.01007
$$

The fallback adds ~0.07% cost overhead for near-zero additional downtime risk.

---

## Code

All examples below are **runnable with Python 3.10+ and numpy only** (no network calls, no provider SDKs). Copy any section and run it directly.

---

### 7.6.C1 — Token Bucket Rate Limiter (thread-safe)

```python
"""
Token Bucket Rate Limiter — stdlib only, thread-safe.

Allows bursts up to capacity, then refills at a constant rate.
Use this when you need to allow short bursts but bound average throughput.

Usage:
    bucket = TokenBucketRateLimiter(capacity=10, refill_rate=2.0)
    allowed = bucket.allow(cost=1)
    if not allowed:
        wait = bucket.wait_time(cost=1)
        print(f"Rate limited. Retry after {wait:.2f}s")
"""

import threading
import time


class TokenBucketRateLimiter:
    """
    Thread-safe token bucket.

    Parameters
    ----------
    capacity : float
        Maximum number of tokens the bucket can hold (the burst ceiling).
    refill_rate : float
        Tokens added per second. Long-run throughput is bounded by this value.
    initial_tokens : float | None
        Starting fill level. Defaults to full (capacity).
    """

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        initial_tokens: float | None = None,
    ) -> None:
        if capacity <= 0 or refill_rate <= 0:
            raise ValueError("capacity and refill_rate must be positive")
        self._capacity = capacity
        self._refill_rate = refill_rate
        self._tokens: float = capacity if initial_tokens is None else initial_tokens
        self._last_refill: float = time.monotonic()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _refill(self) -> None:
        """Compute tokens accrued since last event and add them (no lock assumed)."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        new_tokens = elapsed * self._refill_rate
        self._tokens = min(self._capacity, self._tokens + new_tokens)
        self._last_refill = now

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def allow(self, cost: float = 1.0) -> bool:
        """
        Attempt to consume `cost` tokens.

        Returns True if the request is permitted.
        """
        with self._lock:
            self._refill()
            if self._tokens >= cost:
                self._tokens -= cost
                return True
            return False

    def wait_time(self, cost: float = 1.0) -> float:
        """
        Seconds until `cost` tokens will be available (0 if already available).
        Suitable for use as a Retry-After header value.
        """
        with self._lock:
            self._refill()
            deficit = max(0.0, cost - self._tokens)
            return deficit / self._refill_rate

    @property
    def tokens(self) -> float:
        """Current token level (reads with lock for consistency)."""
        with self._lock:
            self._refill()
            return self._tokens


# ---- Demo ----
if __name__ == "__main__":
    # Bucket: 5 token capacity, refills at 2 tokens/second
    bucket = TokenBucketRateLimiter(capacity=5, refill_rate=2.0)

    print("=== Token Bucket Demo ===")
    print(f"Initial tokens: {bucket.tokens:.2f}")

    # Burst: fire 7 requests immediately
    for i in range(7):
        allowed = bucket.allow(cost=1)
        status = "ALLOW" if allowed else "REJECT (429)"
        print(f"  Request {i+1:2d}: {status:16s} | tokens_left={bucket.tokens:.2f}")

    wait = bucket.wait_time(cost=1)
    print(f"\nNext request must wait: {wait:.2f}s")

    print("\n[Sleeping 2 seconds to let bucket refill...]")
    time.sleep(2)
    print(f"Tokens after 2s sleep: {bucket.tokens:.2f}")  # should be ~4.0

    allowed = bucket.allow(cost=1)
    print(f"Request after sleep: {'ALLOW' if allowed else 'REJECT'}")
```

---

### 7.6.C2 — Leaky Bucket Rate Limiter

```python
"""
Leaky Bucket Rate Limiter — queue-based, processes at a fixed output rate.

Unlike the token bucket, the leaky bucket smooths bursts entirely:
the backend sees a perfectly uniform stream at rate mu requests/second.
Excess arrivals are either queued (if queue not full) or dropped.

Use this when your model server cannot handle bursts (e.g., a single GPU
running inference at exactly one request at a time).
"""

import threading
import time
from collections import deque


class LeakyBucketRateLimiter:
    """
    Leaky bucket rate limiter with a finite queue.

    Requests are enqueued and processed at a fixed drain rate mu.
    When the queue is full, new requests are rejected immediately.

    Parameters
    ----------
    drain_rate : float
        Requests processed per second (output rate).
    queue_capacity : int
        Maximum number of waiting requests. Excess requests are dropped.
    """

    def __init__(self, drain_rate: float, queue_capacity: int = 100) -> None:
        if drain_rate <= 0:
            raise ValueError("drain_rate must be positive")
        self._drain_rate = drain_rate           # requests per second
        self._drain_interval = 1.0 / drain_rate # seconds per request
        self._queue_capacity = queue_capacity
        self._queue: deque = deque()            # pending request timestamps
        self._last_drain: float = time.monotonic()
        self._lock = threading.Lock()

    def _drain(self) -> None:
        """
        Remove requests from the front of the queue that have been
        'processed' (i.e., their scheduled time has passed).
        Called under lock.
        """
        now = time.monotonic()
        elapsed = now - self._last_drain
        slots_freed = int(elapsed * self._drain_rate)
        if slots_freed > 0:
            # Remove that many requests from the front
            for _ in range(min(slots_freed, len(self._queue))):
                self._queue.popleft()
            self._last_drain += slots_freed * self._drain_interval

    def allow(self) -> tuple[bool, float]:
        """
        Attempt to enqueue a request.

        Returns
        -------
        (allowed, estimated_wait_seconds)
            allowed : True if enqueued (will be processed).
            estimated_wait_seconds : Approximate time until this request
                is processed (0 if rejected).
        """
        with self._lock:
            self._drain()
            if len(self._queue) >= self._queue_capacity:
                # Queue full — reject
                return False, 0.0
            # Enqueue: request will be processed after current queue drains
            position = len(self._queue)
            estimated_wait = (position + 1) * self._drain_interval
            self._queue.append(time.monotonic())
            return True, estimated_wait

    @property
    def queue_depth(self) -> int:
        """Current number of requests waiting in the queue."""
        with self._lock:
            self._drain()
            return len(self._queue)

    @property
    def utilisation(self) -> float:
        """Queue fill fraction (0.0–1.0)."""
        with self._lock:
            self._drain()
            return len(self._queue) / self._queue_capacity


# ---- Demo ----
if __name__ == "__main__":
    # Drain rate: 3 requests/second; queue capacity: 5
    lb = LeakyBucketRateLimiter(drain_rate=3.0, queue_capacity=5)

    print("=== Leaky Bucket Demo (3 req/s, queue=5) ===")

    # Fire 9 requests instantly (5 should queue, 4 should be rejected)
    for i in range(9):
        ok, wait = lb.allow()
        status = f"QUEUED (wait≈{wait:.2f}s)" if ok else "REJECTED (queue full)"
        print(f"  Request {i+1:2d}: {status}")

    print(f"\nQueue depth now: {lb.queue_depth}/{lb._queue_capacity}")

    # Wait for queue to drain
    print("\n[Sleeping 2 seconds for queue to drain...]")
    time.sleep(2)
    print(f"Queue depth after 2s: {lb.queue_depth}")

    # Now requests should be accepted again
    ok, wait = lb.allow()
    print(f"New request: {'QUEUED' if ok else 'REJECTED'}")
```

---

### 7.6.C3 — Sliding Window Counter (in-memory, no Redis)

```python
"""
Sliding Window Counter Rate Limiter — pure Python, no external dependencies.

Uses a sorted list of timestamps (bisect for O(log n) insertion/search).
In production, replace with a Redis ZSET for shared state across instances.

Limits: L requests per W seconds, per key.
"""

import bisect
import threading
import time
from collections import defaultdict


class SlidingWindowCounterRateLimiter:
    """
    In-memory sliding window rate limiter.

    Parameters
    ----------
    window_seconds : float
        Length of the rolling window (e.g., 60.0 for per-minute).
    limit : int
        Maximum requests allowed within the window per key.
    """

    def __init__(self, window_seconds: float, limit: int) -> None:
        if window_seconds <= 0 or limit <= 0:
            raise ValueError("window_seconds and limit must be positive")
        self._window = window_seconds
        self._limit = limit
        self._timestamps: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def allow(self, key: str, cost: int = 1) -> tuple[bool, int]:
        """
        Check whether `key` is within rate limit.

        Returns (allowed, current_count_in_window).
        """
        now = time.monotonic()
        cutoff = now - self._window

        with self._lock:
            ts = self._timestamps[key]

            # Prune timestamps outside the window
            prune_idx = bisect.bisect_left(ts, cutoff)
            if prune_idx > 0:
                del ts[:prune_idx]

            current_count = len(ts)

            if current_count + cost > self._limit:
                return False, current_count

            # Record new timestamps
            for _ in range(cost):
                bisect.insort(ts, now)

            return True, current_count + cost

    def remaining(self, key: str) -> int:
        """Requests remaining in the current window for `key`."""
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            ts = self._timestamps[key]
            prune_idx = bisect.bisect_left(ts, cutoff)
            current_count = len(ts) - prune_idx
            return max(0, self._limit - current_count)

    def reset_at(self, key: str) -> float:
        """Wall-clock seconds until the oldest in-window request expires."""
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            ts = self._timestamps[key]
            pruned = [t for t in ts if t >= cutoff]
            if not pruned:
                return 0.0
            return pruned[0] + self._window - now


# ---- Demo ----
if __name__ == "__main__":
    limiter = SlidingWindowCounterRateLimiter(window_seconds=5.0, limit=3)

    print("=== Sliding Window Demo (3 req / 5s) ===")
    for i in range(6):
        allowed, count = limiter.allow("user_alice")
        print(
            f"  Request {i+1}: {'ALLOW' if allowed else 'REJECT':6s} "
            f"| window count={count}"
        )

    print(f"\nRemaining capacity: {limiter.remaining('user_alice')}")
    print("(Sleeping 5s to let window expire...)")
    time.sleep(5)
    print(f"Remaining after 5s: {limiter.remaining('user_alice')}")
    allowed, count = limiter.allow("user_alice")
    print(f"Request after wait: {'ALLOW' if allowed else 'REJECT'} | count={count}")
```

---

### 7.6.C4 — Fixed Window Counter Rate Limiter

```python
"""
Fixed Window Counter Rate Limiter — simplest algorithm.

Illustrates the boundary burst problem and how to mitigate it.
"""

import math
import threading
import time
from collections import defaultdict


class FixedWindowCounterRateLimiter:
    """
    Fixed window counter rate limiter.

    Parameters
    ----------
    window_seconds : float
        Window size (e.g., 60.0 for per-minute limits).
    limit : int
        Max requests per window.
    """

    def __init__(self, window_seconds: float, limit: int) -> None:
        self._window = window_seconds
        self._limit = limit
        # key -> (window_id, count)
        self._windows: dict[str, tuple[int, int]] = defaultdict(lambda: (-1, 0))
        self._lock = threading.Lock()

    def _window_id(self, now: float) -> int:
        return int(math.floor(now / self._window))

    def allow(self, key: str, cost: int = 1) -> tuple[bool, int]:
        """Returns (allowed, count_in_current_window)."""
        now = time.monotonic()
        wid = self._window_id(now)

        with self._lock:
            prev_wid, prev_count = self._windows[key]

            if wid != prev_wid:
                count = 0
            else:
                count = prev_count

            if count + cost > self._limit:
                self._windows[key] = (wid, count)
                return False, count

            count += cost
            self._windows[key] = (wid, count)
            return True, count

    def seconds_until_reset(self) -> float:
        """Seconds remaining in the current window."""
        now = time.monotonic()
        wid = self._window_id(now)
        return (wid + 1) * self._window - now


# ---- Demo ----
if __name__ == "__main__":
    fw = FixedWindowCounterRateLimiter(window_seconds=2.0, limit=3)
    print("=== Fixed Window Demo (3 req / 2s) ===")
    for i in range(5):
        ok, count = fw.allow("user_bob")
        print(f"  Request {i+1}: {'ALLOW' if ok else 'REJECT':6s} | count={count}")
    print(f"\nReset in: {fw.seconds_until_reset():.2f}s")
```

---

### 7.6.C5 — LLM Token-Based Rate Limiter

```python
"""
LLM Token-Based Rate Limiter — limits by token budget per minute, not requests.

Uses tiktoken for accurate token counting, with a simple character-count
heuristic as a fallback when tiktoken is not installed.

This is the right primitive for LLM gateways: it aligns rate limiting
with the actual resource consumption (tokens) rather than HTTP call count.
"""

import threading
import time
import math
from collections import defaultdict
from typing import Sequence


def _count_tokens_heuristic(text: str) -> int:
    """Rough token count: 1 token ≈ 4 characters (OpenAI rule of thumb)."""
    return max(1, len(text) // 4)


def _count_message_tokens(messages: Sequence[dict], model: str = "gpt-4o") -> int:
    """
    Count tokens for a chat completions messages list.

    Tries tiktoken; falls back to the 4-chars-per-token heuristic.
    """
    try:
        import tiktoken  # type: ignore
        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")

        # Chat overhead: 4 tokens per message + 3 for reply primer
        tokens = 3
        for msg in messages:
            tokens += 4
            for key, val in msg.items():
                tokens += len(enc.encode(str(val)))
        return tokens

    except ImportError:
        # tiktoken not installed — use heuristic
        total = sum(len(m.get("content", "")) for m in messages)
        return _count_tokens_heuristic(total * "x")  # proxy


class LLMTokenRateLimiter:
    """
    Per-user token-budget rate limiter with a sliding window.

    Parameters
    ----------
    tokens_per_minute : int
        Maximum tokens (input + output) per user per 60-second window.
    model : str
        Model name passed to tiktoken for accurate encoding.
    """

    def __init__(
        self,
        tokens_per_minute: int = 40_000,
        model: str = "gpt-4o",
    ) -> None:
        self._tpm = tokens_per_minute
        self._model = model
        self._window = 60.0  # seconds
        # user_id -> list of (timestamp, token_count)
        self._usage: dict[str, list[tuple[float, int]]] = defaultdict(list)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> None:
        """Remove entries older than the window. Called under lock."""
        cutoff = now - self._window
        usage = self._usage[key]
        # Find first entry within window
        i = 0
        while i < len(usage) and usage[i][0] < cutoff:
            i += 1
        if i > 0:
            del usage[:i]

    def tokens_used(self, key: str) -> int:
        """Total tokens used in the current window for this key."""
        now = time.monotonic()
        with self._lock:
            self._prune(key, now)
            return sum(t for _, t in self._usage[key])

    def check_messages(
        self,
        user_id: str,
        messages: Sequence[dict],
        max_output_tokens: int = 512,
    ) -> tuple[bool, int, int]:
        """
        Pre-request check: estimate token cost and decide allow/reject.

        Parameters
        ----------
        user_id : str
            Identifier for per-user tracking.
        messages : list[dict]
            OpenAI-style chat messages.
        max_output_tokens : int
            Requested max_tokens from the API call (reserved as output budget).

        Returns
        -------
        (allowed, estimated_total_tokens, tokens_remaining)
        """
        input_tokens = _count_message_tokens(messages, self._model)
        estimated_total = input_tokens + max_output_tokens

        now = time.monotonic()
        with self._lock:
            self._prune(user_id, now)
            used = sum(t for _, t in self._usage[user_id])
            remaining = self._tpm - used

            if estimated_total > remaining:
                return False, estimated_total, remaining

            return True, estimated_total, remaining

    def record(self, user_id: str, actual_tokens: int) -> None:
        """
        Post-request: record actual tokens consumed.

        Parameters
        ----------
        user_id : str
        actual_tokens : int
            Sum of input and output tokens from the provider response.
        """
        now = time.monotonic()
        with self._lock:
            self._usage[user_id].append((now, actual_tokens))

    def wait_time(self, user_id: str, needed_tokens: int) -> float:
        """
        Seconds to wait until `needed_tokens` will be available for `user_id`.
        Returns 0.0 if already available.
        """
        now = time.monotonic()
        with self._lock:
            self._prune(user_id, now)
            used = sum(t for _, t in self._usage[user_id])
            if self._tpm - used >= needed_tokens:
                return 0.0
            # Find the earliest entry whose expiry frees enough tokens
            cumulative = used
            for ts, tok in sorted(self._usage[user_id]):
                cumulative -= tok
                if self._tpm - cumulative >= needed_tokens:
                    return max(0.0, ts + self._window - now)
        return self._window  # worst case: wait for full window to expire


# ---- Demo ----
if __name__ == "__main__":
    limiter = LLMTokenRateLimiter(tokens_per_minute=1000, model="gpt-4o")

    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Write a Python quicksort implementation."},
    ]

    print("=== LLM Token Rate Limiter Demo ===")
    print(f"Budget: 1000 tokens/minute")
    print()

    # Simulate 5 requests with varying sizes
    for i in range(5):
        output_budget = 200
        ok, est_tokens, remaining = limiter.check_messages(
            user_id="dev_user",
            messages=messages,
            max_output_tokens=output_budget,
        )
        if ok:
            # Simulate actual usage (slightly less than estimated)
            actual = est_tokens - 50
            limiter.record("dev_user", actual)
            print(f"  Request {i+1}: ALLOWED | est={est_tokens} actual={actual} "
                  f"remaining={remaining}")
        else:
            wait = limiter.wait_time("dev_user", est_tokens)
            print(f"  Request {i+1}: REJECTED (need {est_tokens} tokens, "
                  f"only {remaining} available; retry in {wait:.1f}s)")
```

---

### 7.6.C6 — Circuit Breaker

```python
"""
Circuit Breaker Pattern for LLM Provider Calls.

States:
  CLOSED    — normal operation; failures increment counter
  OPEN      — provider is disabled; calls fail immediately
  HALF_OPEN — cooldown elapsed; next call is a probe

Transitions:
  CLOSED  -> OPEN       when failure_count >= failure_threshold
  OPEN    -> HALF_OPEN  when cooldown_seconds have elapsed
  HALF_OPEN -> CLOSED   on success
  HALF_OPEN -> OPEN     on failure (restart cooldown)
"""

import threading
import time
from enum import Enum


class CircuitState(Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreakerOpenError(Exception):
    """Raised when a call is attempted while the circuit is OPEN."""
    def __init__(self, provider: str, retry_after: float):
        self.provider = provider
        self.retry_after = retry_after
        super().__init__(
            f"Circuit OPEN for provider '{provider}'. "
            f"Retry after {retry_after:.1f}s."
        )


class CircuitBreaker:
    """
    Circuit breaker for a single LLM provider.

    Parameters
    ----------
    provider_name : str
        Human-readable name (e.g. "openai", "anthropic").
    failure_threshold : int
        Consecutive failures required to open the circuit.
    cooldown_seconds : float
        Seconds to wait in OPEN state before probing (HALF_OPEN).
    success_threshold : int
        Consecutive successes in HALF_OPEN required to close.
    """

    def __init__(
        self,
        provider_name: str,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        success_threshold: int = 2,
    ) -> None:
        self._name = provider_name
        self._failure_threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._success_threshold = success_threshold

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            return self._get_state()

    def _get_state(self) -> CircuitState:
        """Return current state, transitioning OPEN->HALF_OPEN if cooldown elapsed."""
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and time.monotonic() - self._opened_at >= self._cooldown
        ):
            self._state = CircuitState.HALF_OPEN
            self._success_count = 0
        return self._state

    def allow_request(self) -> None:
        """
        Check whether a request should be allowed.

        Raises CircuitBreakerOpenError if the circuit is OPEN.
        Does nothing if CLOSED or HALF_OPEN (probe is allowed).
        """
        with self._lock:
            state = self._get_state()
            if state == CircuitState.OPEN:
                elapsed = time.monotonic() - (self._opened_at or 0)
                retry_after = max(0.0, self._cooldown - elapsed)
                raise CircuitBreakerOpenError(self._name, retry_after)

    def record_success(self) -> None:
        """Call after a successful provider response."""
        with self._lock:
            state = self._get_state()
            if state == CircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self._success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    self._success_count = 0
            elif state == CircuitState.CLOSED:
                # Reset consecutive failure count on any success
                self._failure_count = 0

    def record_failure(self) -> None:
        """Call after a failed provider response (including 429, 503)."""
        with self._lock:
            state = self._get_state()
            if state == CircuitState.HALF_OPEN:
                # Probe failed — reopen
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                self._failure_count = 1
            elif state == CircuitState.CLOSED:
                self._failure_count += 1
                if self._failure_count >= self._failure_threshold:
                    self._state = CircuitState.OPEN
                    self._opened_at = time.monotonic()

    def stats(self) -> dict:
        with self._lock:
            state = self._get_state()
            return {
                "provider": self._name,
                "state": state.value,
                "failure_count": self._failure_count,
                "success_count": self._success_count,
                "opened_at": self._opened_at,
            }


# ---- Demo ----
if __name__ == "__main__":
    cb = CircuitBreaker("openai", failure_threshold=3, cooldown_seconds=5.0)

    print("=== Circuit Breaker Demo ===")
    print(f"Initial state: {cb.state.value}")

    # Simulate 4 failures -> circuit opens
    for i in range(4):
        cb.record_failure()
        print(f"  After failure {i+1}: state={cb.state.value}")

    # Try to allow a request (should raise)
    try:
        cb.allow_request()
    except CircuitBreakerOpenError as e:
        print(f"\nBlocked: {e}")

    # Simulate cooldown
    print(f"\n[Sleeping 6 seconds for cooldown...]")
    time.sleep(6)
    print(f"State after cooldown: {cb.state.value}")  # HALF_OPEN

    # Allow a probe request
    try:
        cb.allow_request()
        print("Probe request allowed (HALF_OPEN)")
    except CircuitBreakerOpenError as e:
        print(f"Probe blocked: {e}")

    # Simulate 2 successes -> circuit closes
    cb.record_success()
    cb.record_success()
    print(f"State after 2 successes: {cb.state.value}")  # CLOSED
```

---

### 7.6.C7 — LLM Gateway with Multi-Provider Failover

```python
"""
LLM Gateway — orchestrates rate limiting, circuit breaking, caching,
exponential backoff, budget enforcement, and multi-provider failover.

All provider calls are simulated (no network access required).
This is a realistic skeleton of what LiteLLM Proxy implements internally.
"""

import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable


# ---------------------------------------------------------------------------
# Simulated provider responses
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    content: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    from_cache: bool = False

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ProviderError(Exception):
    """A retryable error from an LLM provider (429, 503, 529)."""
    def __init__(self, message: str, status_code: int = 429):
        self.status_code = status_code
        super().__init__(message)


# ---------------------------------------------------------------------------
# Simple exact-match cache
# ---------------------------------------------------------------------------

class ExactMatchCache:
    """Thread-safe exact-match cache keyed on (model, prompt_hash)."""

    def __init__(self, max_entries: int = 1000, ttl_seconds: float = 3600.0) -> None:
        self._store: dict[str, tuple[LLMResponse, float]] = {}
        self._max = max_entries
        self._ttl = ttl_seconds
        self._lock = threading.Lock()

    def _key(self, model: str, messages: list[dict]) -> str:
        import hashlib, json
        payload = json.dumps({"model": model, "messages": messages}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, model: str, messages: list[dict]) -> LLMResponse | None:
        k = self._key(model, messages)
        with self._lock:
            if k in self._store:
                resp, created_at = self._store[k]
                if time.time() - created_at <= self._ttl:
                    cached = LLMResponse(
                        content=resp.content,
                        model=resp.model,
                        provider=resp.provider,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        latency_ms=1.0,  # cache hit is fast
                        from_cache=True,
                    )
                    return cached
                else:
                    del self._store[k]
        return None

    def put(self, model: str, messages: list[dict], response: LLMResponse) -> None:
        k = self._key(model, messages)
        with self._lock:
            if len(self._store) >= self._max:
                # Evict oldest
                oldest = min(self._store, key=lambda x: self._store[x][1])
                del self._store[oldest]
            self._store[k] = (response, time.time())


# ---------------------------------------------------------------------------
# Provider definition
# ---------------------------------------------------------------------------

@dataclass
class ProviderSpec:
    name: str
    model: str
    # Simulate the actual call
    call_fn: Callable[[list[dict]], LLMResponse]
    failure_rate: float = 0.0  # probability of ProviderError
    avg_latency_ms: float = 500.0
    cost_per_1k_input: float = 0.0025
    cost_per_1k_output: float = 0.010


# ---------------------------------------------------------------------------
# LLMGateway
# ---------------------------------------------------------------------------

class LLMGateway:
    """
    Minimal LLM Gateway with:
      - Multi-provider fallback chain
      - Per-provider circuit breakers
      - Exponential backoff with jitter
      - Exact-match response cache
      - Per-user token budget enforcement

    Parameters
    ----------
    providers : list[ProviderSpec]
        Ordered fallback chain. First entry is the primary provider.
    max_retries_per_provider : int
        Retries per provider before falling back.
    backoff_base : float
        Base delay for exponential backoff (seconds).
    backoff_cap : float
        Maximum backoff delay (seconds).
    circuit_failure_threshold : int
        Consecutive failures to open a circuit breaker.
    circuit_cooldown_seconds : float
        Seconds to keep a circuit open before probing.
    cache_ttl_seconds : float
        TTL for exact-match cache entries.
    token_budget_per_user : int
        Max tokens per user per minute (0 = unlimited).
    """

    def __init__(
        self,
        providers: list[ProviderSpec],
        max_retries_per_provider: int = 2,
        backoff_base: float = 0.5,
        backoff_cap: float = 30.0,
        circuit_failure_threshold: int = 3,
        circuit_cooldown_seconds: float = 30.0,
        cache_ttl_seconds: float = 3600.0,
        token_budget_per_user: int = 0,
    ) -> None:
        self._providers = providers
        self._max_retries = max_retries_per_provider
        self._backoff_base = backoff_base
        self._backoff_cap = backoff_cap

        # One circuit breaker per provider
        self._breakers: dict[str, CircuitBreaker] = {
            p.name: CircuitBreaker(
                p.name,
                failure_threshold=circuit_failure_threshold,
                cooldown_seconds=circuit_cooldown_seconds,
            )
            for p in providers
        }

        self._cache = ExactMatchCache(ttl_seconds=cache_ttl_seconds)

        # Token rate limiter (0 = disabled)
        self._token_limiter: LLMTokenRateLimiter | None = (
            LLMTokenRateLimiter(tokens_per_minute=token_budget_per_user)
            if token_budget_per_user > 0
            else None
        )

        # Request/cost counters
        self._stats: dict = {
            "total_requests": 0,
            "cache_hits": 0,
            "provider_calls": 0,
            "fallbacks": 0,
            "rejections": 0,
            "total_cost_usd": 0.0,
        }
        self._stats_lock = threading.Lock()

    def _backoff_delay(self, attempt: int) -> float:
        ceiling = min(self._backoff_cap, self._backoff_base * math.pow(2, attempt))
        return random.uniform(0, ceiling)

    def _try_provider(
        self, provider: ProviderSpec, messages: list[dict]
    ) -> LLMResponse:
        """
        Attempt a call to a single provider with retries.
        Raises ProviderError after all retries are exhausted.
        """
        breaker = self._breakers[provider.name]
        last_exc: Exception | None = None

        for attempt in range(self._max_retries + 1):
            # Check circuit breaker first
            breaker.allow_request()  # raises CircuitBreakerOpenError if OPEN

            try:
                response = provider.call_fn(messages)
                breaker.record_success()
                return response
            except ProviderError as exc:
                last_exc = exc
                breaker.record_failure()
                if attempt < self._max_retries:
                    delay = self._backoff_delay(attempt)
                    time.sleep(delay)

        raise last_exc  # type: ignore

    def complete(
        self,
        messages: list[dict],
        user_id: str = "anonymous",
        model_hint: str = "gpt-4o",
    ) -> LLMResponse:
        """
        Process a chat completion request through the full gateway stack.

        Parameters
        ----------
        messages : list[dict]
            OpenAI-style messages.
        user_id : str
            For per-user rate limiting and budget enforcement.
        model_hint : str
            Preferred model (gateway may route elsewhere on failure).

        Returns
        -------
        LLMResponse
        """
        with self._stats_lock:
            self._stats["total_requests"] += 1

        # 1. Check exact-match cache
        cached = self._cache.get(model_hint, messages)
        if cached:
            with self._stats_lock:
                self._stats["cache_hits"] += 1
            return cached

        # 2. Token budget pre-check
        if self._token_limiter is not None:
            ok, est_tokens, remaining = self._token_limiter.check_messages(
                user_id, messages
            )
            if not ok:
                with self._stats_lock:
                    self._stats["rejections"] += 1
                wait = self._token_limiter.wait_time(user_id, est_tokens)
                raise PermissionError(
                    f"Token budget exceeded for user '{user_id}'. "
                    f"Retry after {wait:.1f}s."
                )

        # 3. Try each provider in fallback order
        last_error: Exception | None = None
        for idx, provider in enumerate(self._providers):
            if idx > 0:
                with self._stats_lock:
                    self._stats["fallbacks"] += 1
            try:
                with self._stats_lock:
                    self._stats["provider_calls"] += 1
                response = self._try_provider(provider, messages)

                # 4. Record token usage
                if self._token_limiter is not None:
                    self._token_limiter.record(user_id, response.total_tokens)

                # 5. Update cost stats
                cost = (
                    response.input_tokens * provider.cost_per_1k_input / 1000
                    + response.output_tokens * provider.cost_per_1k_output / 1000
                )
                with self._stats_lock:
                    self._stats["total_cost_usd"] += cost

                # 6. Cache successful response
                self._cache.put(model_hint, messages, response)

                return response

            except (ProviderError, CircuitBreakerOpenError) as exc:
                last_error = exc
                continue  # try next provider

        # All providers failed
        raise RuntimeError(
            f"All {len(self._providers)} providers failed. Last error: {last_error}"
        )

    @property
    def stats(self) -> dict:
        with self._stats_lock:
            return dict(self._stats)

    def circuit_states(self) -> dict[str, str]:
        return {name: cb.state.value for name, cb in self._breakers.items()}
```

---

### 7.6.C8 — Semantic Cache (numpy cosine similarity)

```python
"""
Semantic Cache — stores (embedding, response) pairs and returns a cached
response when a new query's embedding is cosine-similar above threshold θ.

In production:
  - Embeddings come from an embedding model (e.g. text-embedding-3-small).
  - Store in a vector database (Qdrant, Pinecone, pgvector) for scale.
  - Here we use numpy for a fully self-contained demo.
"""

import time
from dataclasses import dataclass, field
import numpy as np


@dataclass
class CacheEntry:
    embedding: np.ndarray       # shape (D,)
    response: str
    prompt: str
    created_at: float = field(default_factory=time.time)
    hit_count: int = 0


class SemanticCache:
    """
    In-memory semantic cache using cosine similarity.

    Parameters
    ----------
    threshold : float
        Minimum cosine similarity to count as a hit (0.0–1.0).
        Typical production values: 0.92–0.96.
    max_entries : int
        LRU/FIFO cap. Oldest entries evicted when full.
    ttl_seconds : float | None
        If set, entries expire after this many seconds.
    """

    def __init__(
        self,
        threshold: float = 0.95,
        max_entries: int = 10_000,
        ttl_seconds: float | None = 3600.0,
    ) -> None:
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._entries: list[CacheEntry] = []
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two 1-D float vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def _is_expired(self, entry: CacheEntry) -> bool:
        if self.ttl_seconds is None:
            return False
        return (time.time() - entry.created_at) > self.ttl_seconds

    def lookup(self, query_embedding: np.ndarray) -> str | None:
        """
        Find the best-matching cached entry.

        Returns cached response string or None on miss.
        """
        best_sim = -1.0
        best_entry: CacheEntry | None = None

        for entry in self._entries:
            if self._is_expired(entry):
                continue
            sim = self._cosine_similarity(query_embedding, entry.embedding)
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.threshold:
            best_entry.hit_count += 1
            self._hits += 1
            return best_entry.response

        self._misses += 1
        return None

    def store(
        self,
        query_embedding: np.ndarray,
        prompt: str,
        response: str,
    ) -> None:
        """Add a new entry to the cache, evicting oldest if at capacity."""
        if len(self._entries) >= self.max_entries:
            self._entries.pop(0)

        self._entries.append(
            CacheEntry(
                embedding=query_embedding.copy(),
                response=response,
                prompt=prompt,
            )
        )

    @property
    def hit_rate(self) -> float:
        total = self._hits + self._misses
        return self._hits / total if total > 0 else 0.0

    @property
    def stats(self) -> dict:
        return {
            "entries": len(self._entries),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{self.hit_rate:.1%}",
        }


# ---- Demo ----
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    DIM = 64  # Toy embedding dimension (production: 1536 for ada-002)

    cache = SemanticCache(threshold=0.95, max_entries=100)

    prompts = [
        "What is the capital of France?",
        "Explain gradient descent in simple terms.",
        "Write a Python function to reverse a string.",
        "What are the benefits of rate limiting?",
        "How does a transformer attention mechanism work?",
    ]

    base_embeddings = [rng.standard_normal(DIM) for _ in prompts]

    print("=== Semantic Cache Demo ===")
    print(f"Threshold: {cache.threshold}")

    # Populate cache
    for prompt, emb in zip(prompts, base_embeddings):
        norm_emb = emb / np.linalg.norm(emb)
        fake_response = f"[Cached answer for: {prompt[:40]}...]"
        cache.store(norm_emb, prompt, fake_response)

    print(f"Stored {len(cache._entries)} entries.\n")

    # Test 1: Exact-duplicate query -> should hit
    test_emb = base_embeddings[1] / np.linalg.norm(base_embeddings[1])
    result = cache.lookup(test_emb)
    print(f"Exact duplicate lookup: {'HIT' if result else 'MISS'}")
    if result:
        print(f"  -> {result}")

    # Test 2: Slightly perturbed embedding -> should still hit
    noise = rng.standard_normal(DIM) * 0.02
    perturbed = base_embeddings[1] + noise
    perturbed /= np.linalg.norm(perturbed)
    result = cache.lookup(perturbed)
    print(f"\nSlightly perturbed query: {'HIT' if result else 'MISS'}")

    # Test 3: Completely different query -> should miss
    random_emb = rng.standard_normal(DIM)
    random_emb /= np.linalg.norm(random_emb)
    result = cache.lookup(random_emb)
    print(f"Random (unrelated) query: {'HIT' if result else 'MISS'}")

    print(f"\nCache stats: {cache.stats}")
```

---

### 7.6.C9 — Budget Tracker (per-user daily cost enforcement)

```python
"""
Budget Tracker — tracks cumulative LLM spending per user per day.

Supports:
  - Pre-request budget check (using estimated token counts)
  - Post-request cost recording
  - Daily reset (UTC)
  - Alert thresholds (warn at 80%, block at 100%)

In production, persist state to Redis or a database.
"""

import time
from dataclasses import dataclass, field
from typing import NamedTuple


class ModelPricing(NamedTuple):
    """Prices in USD per 1,000 tokens."""
    input_per_1k: float
    output_per_1k: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_per_1k / 1000
            + output_tokens * self.output_per_1k / 1000
        )


# 2026 approximate pricing snapshot (verify at provider dashboards)
PRICING_REGISTRY: dict[str, ModelPricing] = {
    "gpt-4o":                ModelPricing(input_per_1k=0.0025, output_per_1k=0.010),
    "gpt-4o-mini":           ModelPricing(input_per_1k=0.00015, output_per_1k=0.0006),
    "claude-3-5-sonnet":     ModelPricing(input_per_1k=0.003, output_per_1k=0.015),
    "claude-3-haiku":        ModelPricing(input_per_1k=0.00025, output_per_1k=0.00125),
    "gemini-1.5-pro":        ModelPricing(input_per_1k=0.00125, output_per_1k=0.005),
    "gemini-2.0-flash":      ModelPricing(input_per_1k=0.0001, output_per_1k=0.0004),
}


@dataclass
class UserBudget:
    user_id: str
    daily_limit_usd: float
    spent_today_usd: float = 0.0
    day_epoch: int = field(default_factory=lambda: int(time.time() // 86400))
    total_lifetime_usd: float = 0.0
    alert_sent_80pct: bool = False

    def _maybe_reset(self) -> None:
        today = int(time.time() // 86400)
        if today != self.day_epoch:
            self.spent_today_usd = 0.0
            self.day_epoch = today
            self.alert_sent_80pct = False

    @property
    def remaining_usd(self) -> float:
        self._maybe_reset()
        return max(0.0, self.daily_limit_usd - self.spent_today_usd)

    @property
    def utilisation(self) -> float:
        self._maybe_reset()
        return self.spent_today_usd / self.daily_limit_usd if self.daily_limit_usd else 0.0


class BudgetTracker:
    """
    Per-user daily budget enforcement.

    Parameters
    ----------
    default_daily_limit_usd : float
        Default budget for new users with no explicit limit.
    """

    def __init__(self, default_daily_limit_usd: float = 1.0) -> None:
        self._default_limit = default_daily_limit_usd
        self._budgets: dict[str, UserBudget] = {}

    def _get_or_create(self, user_id: str) -> UserBudget:
        if user_id not in self._budgets:
            self._budgets[user_id] = UserBudget(
                user_id=user_id,
                daily_limit_usd=self._default_limit,
            )
        return self._budgets[user_id]

    def set_limit(self, user_id: str, daily_usd: float) -> None:
        """Override the daily limit for a specific user."""
        budget = self._get_or_create(user_id)
        budget.daily_limit_usd = daily_usd

    def check(
        self,
        user_id: str,
        model: str,
        estimated_input_tokens: int,
        estimated_output_tokens: int = 256,
    ) -> tuple[bool, str]:
        """
        Pre-request budget check.

        Returns (allowed, reason_or_warning).
        """
        budget = self._get_or_create(user_id)
        budget._maybe_reset()

        pricing = PRICING_REGISTRY.get(model)
        if pricing is None:
            return True, f"WARN: unknown model '{model}', skipping cost check"

        estimated_cost = pricing.cost(estimated_input_tokens, estimated_output_tokens)

        if estimated_cost > budget.remaining_usd:
            return False, (
                f"Budget exceeded: user={user_id} "
                f"remaining=${budget.remaining_usd:.4f} "
                f"needed≈${estimated_cost:.4f}"
            )

        # Soft alert at 80%
        projected = (budget.spent_today_usd + estimated_cost) / budget.daily_limit_usd
        if projected >= 0.8 and not budget.alert_sent_80pct:
            budget.alert_sent_80pct = True
            return True, (
                f"ALERT: {user_id} will reach 80% of daily budget "
                f"(${budget.daily_limit_usd:.2f}) after this request"
            )

        return True, "ok"

    def record(
        self,
        user_id: str,
        model: str,
        actual_input_tokens: int,
        actual_output_tokens: int,
    ) -> float:
        """Post-request cost recording. Returns actual cost incurred."""
        budget = self._get_or_create(user_id)
        pricing = PRICING_REGISTRY.get(model)
        if pricing is None:
            return 0.0

        cost = pricing.cost(actual_input_tokens, actual_output_tokens)
        budget.spent_today_usd += cost
        budget.total_lifetime_usd += cost
        return cost

    def summary(self, user_id: str) -> dict:
        budget = self._get_or_create(user_id)
        budget._maybe_reset()
        return {
            "user_id": user_id,
            "daily_limit_usd": budget.daily_limit_usd,
            "spent_today_usd": round(budget.spent_today_usd, 6),
            "remaining_usd": round(budget.remaining_usd, 6),
            "utilisation_pct": f"{budget.utilisation:.1%}",
            "lifetime_usd": round(budget.total_lifetime_usd, 6),
        }


# ---- Demo ----
if __name__ == "__main__":
    tracker = BudgetTracker(default_daily_limit_usd=0.05)
    tracker.set_limit("alice", daily_usd=0.05)
    tracker.set_limit("bob", daily_usd=100.0)

    model = "gpt-4o"
    print("=== Budget Tracker Demo ===")

    for i in range(10):
        ok, msg = tracker.check("alice", model, 2000, 500)
        if not ok:
            print(f"  Alice call {i+1}: BLOCKED — {msg}")
            break
        if msg != "ok":
            print(f"  Alice call {i+1}: ALLOWED (warning: {msg})")
        else:
            print(f"  Alice call {i+1}: ALLOWED")
        cost = tracker.record("alice", model,
                              actual_input_tokens=2100,
                              actual_output_tokens=480)
        print(f"    Cost: ${cost:.5f}")

    print(f"\nAlice summary: {tracker.summary('alice')}")
    print(f"Bob   summary: {tracker.summary('bob')}")
```

---

### 7.6.C10 — Complete Integration: main() Demonstration

```python
"""
Complete gateway integration demo — runs all components together.

Simulates a realistic gateway session:
  1. Multiple users sending messages.
  2. Primary provider (mock OpenAI) fails intermittently.
  3. Fallback to secondary provider (mock Anthropic).
  4. Cache hits on repeated prompts.
  5. Budget enforcement blocking a high-spend user.
  6. Circuit breaker opening after repeated failures.

No external dependencies beyond numpy.
Run with: python gateway_demo.py
"""

import math
import random
import time
import threading
from dataclasses import dataclass, field
import numpy as np

# ------ Re-use classes defined in earlier sections ------
# (In a real project these would be imported from their modules.)

# TokenBucketRateLimiter, LeakyBucketRateLimiter,
# SlidingWindowCounterRateLimiter, FixedWindowCounterRateLimiter,
# LLMTokenRateLimiter, CircuitBreaker, CircuitBreakerOpenError,
# LLMGateway, ExactMatchCache, SemanticCache, BudgetTracker,
# ProviderSpec, ProviderError, LLMResponse
# ... (assume all are defined above in the same file)


# ---------------------------------------------------------------------------
# Mock provider implementations
# ---------------------------------------------------------------------------

class MockProvider:
    """Simulated LLM provider with configurable failure and latency."""

    def __init__(
        self,
        name: str,
        model: str,
        failure_rate: float = 0.0,
        latency_ms: float = 200.0,
    ) -> None:
        self.name = name
        self.model = model
        self.failure_rate = failure_rate
        self.latency_ms = latency_ms
        self.call_count = 0
        self._lock = threading.Lock()

    def __call__(self, messages: list[dict]) -> "LLMResponse":
        with self._lock:
            self.call_count += 1
            call_num = self.call_count

        # Simulate latency
        time.sleep(self.latency_ms / 1000.0)

        # Simulate failure
        if random.random() < self.failure_rate:
            raise ProviderError(
                f"{self.name}: 429 Rate limit exceeded (simulated)",
                status_code=429,
            )

        # Simulate response
        user_msg = messages[-1].get("content", "") if messages else ""
        return LLMResponse(
            content=f"[{self.name}] Response to: '{user_msg[:40]}...'",
            model=self.model,
            provider=self.name,
            input_tokens=random.randint(50, 300),
            output_tokens=random.randint(100, 500),
            latency_ms=self.latency_ms,
        )


# ---------------------------------------------------------------------------
# Standalone component demos (no full gateway needed)
# ---------------------------------------------------------------------------

def demo_rate_limiters() -> None:
    """Side-by-side comparison of the four rate limiter algorithms."""
    print("=" * 60)
    print("RATE LIMITER COMPARISON")
    print("=" * 60)

    # --- Token Bucket ---
    print("\n[Token Bucket] capacity=5, rate=2.0 tok/s")
    tb = TokenBucketRateLimiter(capacity=5, refill_rate=2.0)
    results = [tb.allow(cost=1) for _ in range(7)]
    allowed_count = sum(results)
    print(f"  7 immediate requests: {allowed_count} ALLOWED, "
          f"{7 - allowed_count} REJECTED")

    # --- Leaky Bucket ---
    print("\n[Leaky Bucket] drain_rate=3/s, queue=4")
    lb = LeakyBucketRateLimiter(drain_rate=3.0, queue_capacity=4)
    results = [lb.allow()[0] for _ in range(7)]
    allowed_count = sum(results)
    print(f"  7 immediate requests: {allowed_count} QUEUED, "
          f"{7 - allowed_count} REJECTED (queue full)")

    # --- Sliding Window ---
    print("\n[Sliding Window] limit=3/5s")
    sw = SlidingWindowCounterRateLimiter(window_seconds=5.0, limit=3)
    results = [sw.allow("user", 1)[0] for _ in range(5)]
    allowed_count = sum(results)
    print(f"  5 immediate requests: {allowed_count} ALLOWED, "
          f"{5 - allowed_count} REJECTED")

    # --- Fixed Window ---
    print("\n[Fixed Window] limit=3/2s")
    fw = FixedWindowCounterRateLimiter(window_seconds=2.0, limit=3)
    results = [fw.allow("user")[0] for _ in range(5)]
    allowed_count = sum(results)
    print(f"  5 immediate requests: {allowed_count} ALLOWED, "
          f"{5 - allowed_count} REJECTED")


def demo_circuit_breaker() -> None:
    """Circuit breaker state transitions."""
    print("\n" + "=" * 60)
    print("CIRCUIT BREAKER DEMO")
    print("=" * 60)

    cb = CircuitBreaker(
        "mock_openai",
        failure_threshold=3,
        cooldown_seconds=2.0,  # short for demo
    )
    print(f"\nInitial state: {cb.state.value}")

    # Trip the breaker
    for i in range(3):
        cb.record_failure()
    print(f"After 3 failures: {cb.state.value}")  # OPEN

    # Verify blocking
    try:
        cb.allow_request()
    except CircuitBreakerOpenError as e:
        print(f"Blocked by open circuit: {e}")

    # Wait for cooldown
    print("Waiting 2.5s for cooldown...")
    time.sleep(2.5)
    print(f"After cooldown: {cb.state.value}")  # HALF_OPEN

    # Probe succeeds -> closes
    cb.allow_request()  # should not raise
    cb.record_success()
    cb.record_success()
    print(f"After 2 probe successes: {cb.state.value}")  # CLOSED


def demo_semantic_cache() -> None:
    """Semantic cache hit rate at different similarity thresholds."""
    print("\n" + "=" * 60)
    print("SEMANTIC CACHE HIT RATE vs. THRESHOLD")
    print("=" * 60)

    rng = np.random.default_rng(0)
    DIM = 128
    NUM_CACHED = 20
    NUM_QUERIES = 100
    NOISE_STD = 0.05  # paraphrase noise level

    # Create base embeddings (normalised)
    bases = rng.standard_normal((NUM_CACHED, DIM))
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)

    # Create query embeddings: 50% are paraphrases (noisy copies of bases)
    # 50% are unrelated
    queries = []
    labels = []  # True = should hit cache
    for _ in range(NUM_QUERIES // 2):
        idx = rng.integers(0, NUM_CACHED)
        q = bases[idx] + rng.standard_normal(DIM) * NOISE_STD
        q /= np.linalg.norm(q)
        queries.append(q)
        labels.append(True)
    for _ in range(NUM_QUERIES // 2):
        q = rng.standard_normal(DIM)
        q /= np.linalg.norm(q)
        queries.append(q)
        labels.append(False)

    print(f"\n{'Threshold':>12}  {'Hit Rate':>10}  {'FP Rate':>10}  "
          f"{'Cost Savings':>12}")
    print("-" * 52)

    for threshold in [0.80, 0.85, 0.90, 0.92, 0.95, 0.97]:
        cache = SemanticCache(threshold=threshold)

        # Populate cache
        for i, base in enumerate(bases):
            cache.store(base, f"prompt_{i}", f"response_{i}")

        # Query
        tp = fp = tn = fn = 0
        for q, should_hit in zip(queries, labels):
            result = cache.lookup(q)
            if result is not None:
                if should_hit:
                    tp += 1
                else:
                    fp += 1
            else:
                if should_hit:
                    fn += 1
                else:
                    tn += 1

        hit_rate = (tp + fp) / NUM_QUERIES
        fp_rate = fp / (NUM_QUERIES // 2) if NUM_QUERIES // 2 > 0 else 0
        cost_savings = hit_rate * 100

        print(f"  {threshold:>10.2f}  {hit_rate:>9.1%}  {fp_rate:>9.1%}  "
              f"{cost_savings:>10.1f}%")


def demo_budget_enforcement() -> None:
    """Budget enforcement with soft warning and hard stop."""
    print("\n" + "=" * 60)
    print("BUDGET ENFORCEMENT DEMO")
    print("=" * 60)

    tracker = BudgetTracker(default_daily_limit_usd=0.10)
    tracker.set_limit("alice", 0.10)

    print(f"\nAlice daily budget: $0.10")
    print(f"Model: gpt-4o (input=$0.0025/1k, output=$0.010/1k)")
    print()

    for i in range(12):
        ok, msg = tracker.check("alice", "gpt-4o",
                                estimated_input_tokens=1500,
                                estimated_output_tokens=400)
        status = "BLOCKED" if not ok else "ALLOWED"
        flag = ""
        if "ALERT" in msg:
            flag = " [80% WARNING]"
        elif not ok:
            flag = " [HARD STOP]"

        print(f"  Call {i+1:2d}: {status}{flag}")
        if not ok:
            break
        cost = tracker.record("alice", "gpt-4o",
                              actual_input_tokens=1600,
                              actual_output_tokens=350)
    print(f"\n  {tracker.summary('alice')}")


def demo_token_rate_limiter() -> None:
    """Token-based rate limiter vs. request-based comparison."""
    print("\n" + "=" * 60)
    print("TOKEN RATE LIMITER DEMO")
    print("=" * 60)

    limiter = LLMTokenRateLimiter(tokens_per_minute=2000)

    messages_small = [{"role": "user", "content": "Hello!"}]
    messages_large = [
        {"role": "system", "content": "You are an expert at writing detailed analysis."},
        {"role": "user", "content": "Write a comprehensive 2000-word analysis of transformer architecture."},
    ]

    print("\nSending 5 small requests (est. ~50 tokens each), then 1 large (est. ~1800 tokens):")
    for i in range(5):
        ok, est, rem = limiter.check_messages("user1", messages_small, max_output_tokens=30)
        if ok:
            limiter.record("user1", est)
            print(f"  Small req {i+1}: ALLOWED | est={est} remaining={rem}")
        else:
            print(f"  Small req {i+1}: REJECTED (remaining={rem})")

    ok, est, rem = limiter.check_messages("user1", messages_large, max_output_tokens=800)
    if ok:
        limiter.record("user1", est)
        print(f"  Large req: ALLOWED | est={est} remaining={rem}")
    else:
        wait = limiter.wait_time("user1", est)
        print(f"  Large req: REJECTED (need={est}, remaining={rem}, "
              f"retry in {wait:.1f}s)")


def demo_full_gateway() -> None:
    """Full gateway with primary/fallback providers and circuit breaker."""
    print("\n" + "=" * 60)
    print("FULL GATEWAY DEMO (primary=OpenAI 40% fail, fallback=Anthropic)")
    print("=" * 60)

    # Create mock providers
    mock_openai = MockProvider("openai", "gpt-4o", failure_rate=0.40, latency_ms=50)
    mock_anthropic = MockProvider("anthropic", "claude-3-5-sonnet",
                                  failure_rate=0.0, latency_ms=80)

    providers = [
        ProviderSpec(
            name="openai",
            model="gpt-4o",
            call_fn=mock_openai,
            failure_rate=mock_openai.failure_rate,
            avg_latency_ms=mock_openai.latency_ms,
        ),
        ProviderSpec(
            name="anthropic",
            model="claude-3-5-sonnet",
            call_fn=mock_anthropic,
            failure_rate=mock_anthropic.failure_rate,
            avg_latency_ms=mock_anthropic.latency_ms,
        ),
    ]

    gateway = LLMGateway(
        providers=providers,
        max_retries_per_provider=1,
        backoff_base=0.01,  # Short for demo
        backoff_cap=0.1,
        circuit_failure_threshold=5,
        circuit_cooldown_seconds=10.0,
        cache_ttl_seconds=60.0,
        token_budget_per_user=10_000,
    )

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ]

    print(f"\nSending 10 requests...")
    successes = 0
    failures = 0

    for i in range(10):
        try:
            resp = gateway.complete(messages, user_id="test_user")
            provider_label = f"[cache]" if resp.from_cache else f"[{resp.provider}]"
            print(f"  Req {i+1:2d}: SUCCESS {provider_label} "
                  f"tokens={resp.total_tokens}")
            successes += 1
        except Exception as e:
            print(f"  Req {i+1:2d}: FAILED — {e}")
            failures += 1

    print(f"\nResults: {successes} succeeded, {failures} failed")
    print(f"Gateway stats: {gateway.stats}")
    print(f"Circuit states: {gateway.circuit_states()}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    random.seed(42)
    np.random.seed(42)

    demo_rate_limiters()
    demo_circuit_breaker()
    demo_semantic_cache()
    demo_budget_enforcement()
    demo_token_rate_limiter()
    demo_full_gateway()

    print("\n" + "=" * 60)
    print("All gateway demos completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
```

---

### 7.6.C11 — Exponential Backoff Retry Decorator

```python
"""
Exponential backoff with full jitter — decorator for any callable
that may raise a retryable exception (429, 529, connection error).

Formula: delay(n) = Uniform(0, min(cap, base * 2^n))
"""

import functools
import math
import random
import time
from typing import Callable, Type


class RateLimitError(Exception):
    """Simulates a provider 429."""


class OverloadError(Exception):
    """Simulates a provider 529/503."""


def retry_with_backoff(
    max_retries: int = 5,
    base: float = 0.5,
    cap: float = 60.0,
    retryable: tuple[Type[Exception], ...] = (RateLimitError, OverloadError),
    on_retry: Callable[[int, float, Exception], None] | None = None,
) -> Callable:
    """
    Decorator factory for exponential backoff with full jitter.

    Parameters
    ----------
    max_retries : int
        Maximum retry attempts (not counting the initial attempt).
    base : float
        Base delay in seconds (before doubling).
    cap : float
        Maximum delay cap in seconds.
    retryable : tuple[Exception, ...]
        Exception types that trigger a retry.
    on_retry : callable | None
        Optional callback(attempt, delay, exc) for logging/metrics.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exc: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retryable as exc:
                    last_exc = exc
                    if attempt == max_retries:
                        raise
                    ceiling = min(cap, base * math.pow(2, attempt))
                    delay = random.uniform(0, ceiling)
                    if on_retry:
                        on_retry(attempt, delay, exc)
                    time.sleep(delay)
            raise last_exc  # type: ignore

        return wrapper

    return decorator


# ---- Demo ----
if __name__ == "__main__":
    _call_count = 0

    def log_retry(attempt: int, delay: float, exc: Exception) -> None:
        print(f"  Retry {attempt + 1}: sleeping {delay:.3f}s after {type(exc).__name__}")

    @retry_with_backoff(
        max_retries=5,
        base=0.05,
        cap=1.0,
        retryable=(RateLimitError,),
        on_retry=log_retry,
    )
    def flaky_llm_call(prompt: str) -> str:
        global _call_count
        _call_count += 1
        if _call_count <= 3:
            raise RateLimitError(f"429 Too Many Requests (attempt {_call_count})")
        return f"Response to: {prompt!r}"

    print("=== Exponential Backoff Demo ===")
    try:
        result = flaky_llm_call("What is 2+2?")
        print(f"Success on attempt {_call_count}: {result}")
    except Exception as e:
        print(f"Failed after all retries: {e}")
```

---

### 7.6.C12 — LiteLLM Proxy Configuration (YAML reference)

This is a complete `litellm_config.yaml` for a multi-provider gateway with fallback, rate limiting, and caching. Drop it alongside the LiteLLM proxy and start with `litellm --config litellm_config.yaml --port 8000`.

```yaml
# litellm_config.yaml — production-ready LiteLLM proxy configuration
# Start: litellm --config litellm_config.yaml --port 8000

model_list:
  # Primary: OpenAI GPT-4o
  - model_name: gpt-4o
    litellm_params:
      model: openai/gpt-4o
      api_key: os.environ/OPENAI_API_KEY
      rpm: 500           # requests per minute
      tpm: 400000        # tokens per minute

  # Fallback for gpt-4o: Anthropic Claude
  - model_name: gpt-4o
    litellm_params:
      model: anthropic/claude-3-5-sonnet-20241022
      api_key: os.environ/ANTHROPIC_API_KEY
      rpm: 200
      tpm: 200000

  # Budget-aware small model
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/OPENAI_API_KEY
      rpm: 2000
      tpm: 2000000

  # Self-hosted vLLM (OpenAI-compatible endpoint)
  - model_name: llama-3-70b
    litellm_params:
      model: openai/meta-llama/Meta-Llama-3-70B-Instruct
      api_base: http://vllm-server:8080/v1
      api_key: none

router_settings:
  routing_strategy: usage-based-routing   # balance by current usage
  enable_pre_call_checks: true

  num_retries: 3
  retry_after: 1.0

  # Circuit breaker: disable a provider for 60s after 3 consecutive failures
  allowed_fails: 3
  cooldown_time: 60

litellm_settings:
  cache: true
  cache_params:
    type: redis
    host: os.environ/REDIS_HOST
    port: 6379
    password: os.environ/REDIS_PASSWORD
    ttl: 3600
    similarity_threshold: 0.95
    supported_call_types:
      - acompletion
      - completion

  success_callback: ["langfuse"]
  failure_callback: ["langfuse"]
  drop_params: true
  request_timeout: 30

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  database_url: os.environ/DATABASE_URL
  max_budget: 100.0     # USD per user per month
  budget_duration: 30d
```

---

## Diagrams

### Gateway Architecture

![LLM Gateway Architecture](../../assets/part7-llm-gateway-architecture.svg)

*The gateway sits between client applications and LLM providers. Every inbound request passes through the auth, rate limiting, cache lookup, budget check, and router layers. On a cache miss, the router selects a healthy provider, applies retry/circuit-breaker logic, and returns the response — which is stored in the cache for future use.*

### Rate Limiting Algorithms Comparison

![Rate Limiting Algorithms](../../assets/part7-rate-limit-algorithms.svg)

*Timeline comparison of the four algorithms. Token bucket allows an initial burst up to capacity before settling to the refill rate. Leaky bucket enforces a perfectly smooth output. Sliding window has no boundary spikes. Fixed window shows the 2L-requests-in-ε-seconds boundary burst problem.*

---

## Best Practices & How to Improve

### Algorithm Selection Guide

| Use Case | Best Algorithm | Why |
|----------|---------------|-----|
| Interactive chat (OpenAI-facing) | Token Bucket | Allows bursts for conversational UX; bounds average token cost |
| Batch inference jobs | Leaky Bucket | Smooth output protects a single-GPU model server |
| Shared API key across teams | Sliding Window | Precise per-team quotas, no boundary exploits |
| Simple per-minute caps | Fixed Window | Dead simple; acceptable if traffic is uniform |
| Per-user LLM budgets | Token-based sliding window | Aligns with provider billing; prevents one user from bankrupting the account |

### 12 Actionable Best Practices

1. **Rate limit on tokens, not requests.** One 32k-context call costs 160× a standard call. Request-based limits are the wrong unit for LLMs. Switch to token-based limiters for every user-facing path.

2. **Pre-count tokens before the call.** Use tiktoken (OpenAI) or the provider's token counter endpoint before forwarding the request. Block or queue the request if the token count would exceed the budget. Post-hoc enforcement misses the cost.

3. **Set per-user and per-key budgets, not just global budgets.** A global $1,000/day limit is useless if one user with a long context can consume it in an hour. Per-user daily limits (with self-service top-up flows) distribute access fairly.

4. **Return `Retry-After` on every 429.** Clients should never use random guessing for retry timing. Compute the exact wait from `(cost - remaining_tokens) / refill_rate` and return it in the response header.

5. **Use full jitter, not fixed or exponential-only backoff.** Fixed-delay retries cause thundering herd. Exponential-only (no jitter) still clusters retries at the ceilings. Full jitter (`Uniform(0, min(cap, base * 2^n))`) is provably optimal for load distribution.

6. **Cache at the right level.** Exact-match cache for deterministic prompts (evaluation harnesses, templated reports). Semantic cache for user-facing chat with paraphrase tolerance of ~5%. Do not semantic-cache prompts that include PII or time-sensitive data.

7. **Calibrate semantic cache thresholds empirically.** A threshold of 0.95 gives low false-positive rates (~1%) on most English text with `text-embedding-3-small` (1536 dims). Thresholds below 0.90 produce unacceptably high false positives where a cached answer about France is returned for a question about Germany.

8. **Implement circuit breakers per provider, not globally.** A global circuit breaker that disables all providers on one provider's failure defeats the purpose of having a fallback chain. Break per-provider, route around the open circuit.

9. **Monitor circuit breaker state as a KPI.** Sustained OPEN state indicates a systemic provider problem. Page on it immediately — it means production is silently using a more expensive or slower fallback, or failing entirely.

10. **Rotate virtual keys, not real keys.** Issue clients virtual keys (gateway-scoped). When rotating or revoking access, invalidate the virtual key rather than rotating the real provider key (which requires updating every deployment). Real keys should be rotated on a schedule (quarterly) independent of virtual key churn.

11. **Record cost with every request, not just totals.** Store per-request cost records (user, model, input_tokens, output_tokens, cost_usd, timestamp) to a database. Aggregate daily totals are useful for billing; per-request records are necessary for debugging cost spikes.

12. **Test the fallback chain explicitly.** In a staging environment, deliberately fail the primary provider (inject 429s) and verify that requests reach the secondary. Many teams discover their fallback chain is misconfigured only when the primary fails in production.

### Additional Improvement Strategies

- **Prompt compression at the gateway level.** Before forwarding, the gateway can run LLMLingua or similar to compress prompts that exceed a token threshold, reducing cost without requiring application changes.
- **Dynamic routing based on real-time provider latency.** Maintain rolling P95 latency per provider; prefer the currently fastest provider when latency is the primary SLO.
- **Streaming-aware rate limiting.** Streaming responses emit tokens over time. Reserve the full `max_tokens` budget at call start, then reconcile with actual token count on stream completion.
- **Graceful degradation modes.** When all providers are rate-limited, return a cached "we're experiencing high demand" response rather than a 429 to the end user.

---

## Common Pitfalls & Debugging

### Pitfall 1: Counting Requests Instead of Tokens

**Symptom:** Budget overruns despite rate limits appearing to hold. One user sends a handful of requests but burns $50.

**Root cause:** The rate limiter counts HTTP calls. A single call with `max_tokens=8192` on a 32k context costs $0.40 on GPT-4o; 125 of those exceed a $50 budget while staying under a "500 requests/day" limit.

**Fix:** Switch to `LLMTokenRateLimiter`. Use tiktoken to count input tokens pre-call. Reserve `max_tokens` as the output budget.

---

### Pitfall 2: Not Handling 529 (Anthropic Overloaded)

**Symptom:** Exponential backoff decorator handles 429 but not Anthropic's 529 "API overloaded" status. Retries always fail on Anthropic when it's under load.

**Root cause:** The retry decorator only catches `RateLimitError` (429). Anthropic returns 529 for transient overload, which is a different exception type.

**Fix:** Add `OverloadError` to the `retryable` tuple in `retry_with_backoff`. Treat 529 and 503 identically to 429 for retry purposes.

---

### Pitfall 3: Circuit Breaker Too Aggressive

**Symptom:** The gateway circuit trips on a 2-second provider hiccup. For the next 60 seconds, all requests use the (slower, more expensive) fallback, even though the primary recovered after 5 seconds.

**Root cause:** `failure_threshold = 1` with `cooldown_seconds = 60`. A single transient failure opens the circuit for a full minute.

**Fix:** Set `failure_threshold` to 3–5 consecutive failures (not total failures in a window). Use a shorter cooldown (10–30 seconds) with `success_threshold = 2` in HALF_OPEN to require two successful probes before fully closing.

---

### Pitfall 4: Semantic Cache Returning Wrong Answers

**Symptom:** Users report receiving answers that don't match their question. "What's the weather in Paris?" returns a cached answer about Paris's historical monuments.

**Root cause:** Semantic cache threshold too low (e.g., 0.80). High-dimensional embeddings for semantically different questions can still have cosine similarity of 0.82–0.88.

**Fix:** Raise the threshold to 0.92–0.96 for production chat. Run an offline evaluation: generate a test set of (prompt, paraphrase) pairs and (prompt, different_question) pairs. Find the threshold where false positives are below 0.5%.

---

### Pitfall 5: Thundering Herd on Retry

**Symptom:** After a 30-second provider outage, 500 clients all wake up at the same time, retry simultaneously, and immediately re-trigger the rate limit.

**Root cause:** Fixed-delay or deterministic exponential backoff without jitter.

**Fix:** Use full jitter (`random.uniform(0, ceiling)`). Also consider **decorrelated jitter**: `delay = min(cap, random.uniform(base, prev_delay * 3))`.

---

### Pitfall 6: Budget Tracker State Lost on Restart

**Symptom:** After a gateway restart, all user budgets reset to zero. A user who spent $90 of their $100 daily limit this morning can spend another $100 in the afternoon.

**Root cause:** Budget state stored only in-memory.

**Fix:** Persist budget state to Redis or a PostgreSQL table. On startup, load today's spending from the persistent store. Use an atomic Redis `INCRBY` for each token spend record to avoid race conditions with concurrent gateway instances.

---

### Pitfall 7: Virtual Key Scoping Too Broad

**Symptom:** A virtual key issued to a data science team for GPT-4 experimentation is used in a product feature, consuming production budget and exposing production API keys to the experiment team.

**Root cause:** No model or team scope on the virtual key.

**Fix:** Scope virtual keys: `allowed_models: ["gpt-4o-mini"]`, `max_budget: 20`, `allowed_ip_ranges: ["10.0.1.0/24"]`. Audit key usage weekly.

---

### Pitfall 8: Ignoring Streaming Token Counts

**Symptom:** Cost tracking under-counts by 20–40% for streaming workloads. Token budget enforcement does not block users who are over-budget mid-stream.

**Root cause:** Streaming responses don't return `usage` metadata until the stream ends (or not at all with some providers). The gateway records `output_tokens = 0` for partial streams.

**Fix:** Count output tokens as the stream is consumed (count SSE data chunks). For SSE streams from OpenAI/Anthropic, each `data:` chunk contains delta content — count its tokens in real time using tiktoken. Reconcile with the final `usage` field when the stream closes.

---

## 2026 State of the Art

### Provider Landscape

**OpenAI (2026, paid Tier 2):**

| Model | RPM | TPM |
|-------|-----|-----|
| gpt-4o | 5,000 | 800,000 |
| gpt-4o-mini | 10,000 | 10,000,000 |
| o3 | 500 | 200,000 |

**Anthropic (2026, Tier 1):**

| Model | RPM | TPM |
|-------|-----|-----|
| claude-opus-4 | 4,000 | 400,000 |
| claude-sonnet-4-5 | 4,000 | 400,000 |
| claude-haiku-3-5 | 4,000 | 400,000 |

*(Verify at docs.anthropic.com/en/api/rate-limits. Anthropic limits are significantly lower than OpenAI for most tiers.)*

**Google Gemini (2026, paid tier):**

| Model | RPM | TPD |
|-------|-----|-----|
| Gemini 1.5 Pro | 1,000 | 4,000,000,000 |
| Gemini 2.0 Flash | 2,000 | Unlimited |

### Tool Ecosystem

**LiteLLM 1.x (2026).**
Now the de facto standard open-source gateway. Key 2026 additions: built-in prompt caching coordination (structures prompts to maximise Anthropic/OpenAI prefix cache hits), native support for model-graded output caching (cache and reuse outputs tagged as high-confidence), and a Kubernetes-native Helm chart with autoscaling based on token throughput.

**Portkey (2026).**
Adds "guardrails as middleware": PII detection, toxicity filtering, and output schema validation run inline in the gateway on every request. The guardrail results appear as structured metadata in the logs. Also introduced multi-modal routing: images and audio are token-counted and budgeted correctly.

**OpenRouter (2026).**
Community-maintained real-time model rankings that feed into the router. Tracks price-per-output-token, latency, and "quality score" (a composite of MT-Bench-style benchmarks) so the gateway can route to the highest-quality model within a price envelope. Now supports 200+ providers including open-weight models running on inference providers (Fireworks, Together, Groq).

**Helicone (2026).**
Focused on observability. Every request gets a session ID, span IDs for sub-agent calls, and automatic cost attribution by product area (via headers). Adds anomaly detection: flags unusual cost spikes (>3σ from the user's rolling baseline) with a Slack/PagerDuty alert.

### Emerging Patterns (2026)

**1. Gateway-native prompt caching coordination.** Gateways now actively structure prompts to maximise provider-side prefix caching (Anthropic caches up to 90% of a cached prefix for 5 minutes). The gateway rewrites system prompts to front-load stable content, shifting variable content to the end of the message list.

**2. Agentic traffic shaping.** LLM agent frameworks (LangGraph, Autogen, CrewAI) generate bursts of parallel sub-agent calls. 2026 gateways add agent-aware rate limiting: all calls sharing a trace ID pool their budget across the entire agent run, not per-call.

**3. Cost-quality routing at inference time.** Rather than routing based on model metadata alone, gateways sample the small model's response, estimate confidence (logprob entropy or self-consistency), and route to the large model only if confidence is below a threshold. Reported cost savings: 40–60% at equivalent quality on classification/extraction tasks.

**4. Real-time provider health scoring.** Instead of binary circuit breakers, gateways maintain a continuous health score per provider (error rate + P99 latency + token throughput, weighted and updated every 30 seconds). Routing weights track the scores continuously.

**5. Semantic cache federation.** Multiple teams share a single semantic cache across API keys. A question answered for the support team is available to the engineering team's chatbot, reducing per-team cache warm-up time. Requires access controls (no PII cross-contamination) and namespace partitioning.

**6. Token-based billing everywhere.** By 2026, every major provider bills on tokens, not requests. This has driven universal adoption of token-based rate limiting. Tools that still count requests are considered legacy.

---

## Hands-On Exercise

### Exercise 1 — Token Bucket Sizing

Design a token bucket for a team of 20 concurrent users sharing an OpenAI Tier 2 account (GPT-4o: 80,000 TPM, 500 RPM per the 2026 defaults).

**Tasks:**
1. Calculate the per-user refill rate `r` (tokens/second) if the 80,000 TPM limit is divided equally.
2. Choose a burst capacity `B` appropriate for interactive chat (prompts of 200–2,000 tokens, responses up to 1,000 tokens).
3. Modify `TokenBucketRateLimiter` to accept `cost` in tokens rather than 1 per request.
4. Simulate 1,000 requests with Poisson-distributed inter-arrival times (mean 0.3 s) and token costs drawn from `LogNormal(μ=6.5, σ=0.8)` (~400–2,000 tokens/request). Measure the rejection rate.
5. **Bonus:** Add a `Retry-After` header value to the rejection response using `wait_time()`.

**Expected answer for step 1:** 80,000 TPM / 20 users = 4,000 TPM/user = 4,000/60 ≈ 66.7 tokens/second per user.

---

### Exercise 2 — Multi-Provider Failover

Build a minimal gateway function using the classes from this chapter.

**Tasks:**
1. Define two mock providers: `mock_openai` (fails with `ProviderError` 30% of the time, takes 50 ms otherwise) and `mock_anthropic` (always succeeds, takes 80 ms).
2. Wire them into `LLMGateway` with OpenAI as primary and Anthropic as fallback.
3. Run 100 simulated requests and report: (a) fraction that required fallback, (b) average end-to-end latency, (c) fraction that failed entirely.
4. **Bonus:** Set `circuit_failure_threshold=5` and observe the circuit state after 20 consecutive OpenAI failures. Confirm requests route directly to Anthropic (bypassing OpenAI) while the circuit is OPEN.

---

### Exercise 3 — Semantic Cache Calibration

Using the `SemanticCache` class from §7.6.C8:

1. Generate 500 synthetic queries: 50 base questions, each paraphrased 10 times (add `rng.standard_normal(DIM) * 0.05` noise to simulate paraphrase embeddings, `DIM=128`).
2. Populate the cache with the 50 base embeddings.
3. Query the cache with all 500 variants and record hit rates at thresholds θ ∈ {0.80, 0.85, 0.90, 0.92, 0.95, 0.97}.
4. What threshold minimises false positives (hits between different base questions) while keeping paraphrase hit rate above 70%?
5. **Bonus:** Estimate monthly cost savings assuming average query cost = $0.002 and 1,000 queries/day.

---

### Exercise 4 — Budget Enforcement Under Load

Using `BudgetTracker`:

1. Set Alice's daily budget to $1.00 and Bob's to $10.00.
2. Simulate both users making concurrent requests using `threading.Thread`. Alice sends requests with 1,500 input / 400 output tokens (gpt-4o); Bob sends requests with 200 input / 100 output tokens (gpt-4o-mini).
3. Run until both hit their limits. Count how many requests each user completed.
4. Verify that the budget tracker correctly blocks the next request after the limit is reached, even mid-burst.
5. **Bonus:** Extend `BudgetTracker` to persist state to a JSON file and restore it on construction.

---

## Further Reading

1. **"An Analysis of Rate Limiting Algorithms"** — Ayyer, N. (2021). Comprehensive treatment of token bucket, leaky bucket, GCRA, and sliding window; includes formal proofs. https://www.sysdig.com/blog/rate-limiting/

2. **"Exponential Backoff And Jitter"** — Brooker, M. (2015). AWS Architecture Blog. The canonical reference for full jitter vs. decorrelated jitter vs. truncated binary exponential backoff. https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/

3. **LiteLLM Documentation** — BerriAI (2024–2026). Comprehensive proxy configuration guide including rate limiting, caching, and budget management. https://docs.litellm.ai/

4. **"Semantic Caching for Efficient LLM Applications"** — Bang, Y. et al. (2024). Empirical study of semantic caching in production including threshold calibration and hit rate vs. quality trade-offs. https://arxiv.org/abs/2402.09979

5. **"Circuit Breaker Pattern"** — Fowler, M. (2014). martinfowler.com/bliki/CircuitBreaker.html. Original articulation of the pattern; applies directly to LLM provider clients.

6. **"Towards Cost-Efficient LLM Serving with Multi-Instance Serving"** — Chen, Z. et al. (2024). Covers router design for cost-quality trade-offs at inference time. https://arxiv.org/abs/2401.11514

7. **OpenAI Rate Limits Documentation** — (2025). https://platform.openai.com/docs/guides/rate-limits

8. **Anthropic Rate Limits Documentation** — (2025). https://docs.anthropic.com/en/api/rate-limits

9. **"Prompt Cache: Modular Attention Reuse for X-length Contexts"** — Gim, I. et al. (2023). Academic basis for provider-side prefix caching. https://arxiv.org/abs/2311.04934

10. **"Efficient Memory Management for Large Language Model Serving with PagedAttention"** — Kwon, W. et al. (SOSP 2023). vLLM's core paper; essential background for self-hosted gateway backends. https://dl.acm.org/doi/10.1145/3600006.3613165

11. **LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models** — Jiang, H. et al. (EMNLP 2023). Gateway-level prompt compression before forwarding to provider. https://arxiv.org/abs/2310.05736

12. **Portkey Gateway Documentation** — (2025). https://docs.portkey.ai/. Covers guardrails middleware, multi-modal routing, and cost attribution.

---

## Related Topics

- [§7.1 LLM Observability & Logging](03-observability-monitoring.md) — Structured logging for every gateway request; trace IDs that span client → gateway → provider.
- [§7.2 Deployment Patterns](02-deployment-patterns.md) — Gateway A/B routing for model experiments.
- [§7.3 Inference Optimization](01-inference-optimization.md) — vLLM continuous batching and prefix caching at the model-server level.
- [§7.5 Distributed Training](05-distributed-training.md) — Context for why token limits exist: GPU memory constraints during serving.
- [§7.8 Cost Optimization](08-cost-optimization.md) — Macro cost controls; token budget strategies at the gateway complement application-level cost engineering.
- [§6.3 Tool Use & Function Calling](../part-6-applied-llm-engineering/04-agents-tool-use.md) — Agentic workloads that generate high-frequency gateway traffic; agentic rate limiting.
- [§6.7 RAG Architecture](../part-6-applied-llm-engineering/03-rag.md) — Embedding-based semantic cache builds on the same vector similarity infrastructure as RAG retrieval.
- [§8.2 LLM Security & Prompt Injection](../part-8-safety-frontier/02-responsible-ai-security.md) — Content filtering at the gateway layer; prompt injection via cached responses.
