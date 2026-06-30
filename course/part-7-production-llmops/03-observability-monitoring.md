# §7.3 Observability & Monitoring

> [← Part 7 index](README.md) · [Course home](../README.md)

**TL;DR.** LLM systems fail in ways traditional software monitoring cannot catch — a RAG pipeline may return plausible-but-wrong answers, an agent may silently take the wrong action at step 4 of 7, or a prompt upgrade may quietly degrade quality for a subset of users without raising a single HTTP error. LLM observability means capturing *every* LLM call, tool invocation, retrieved chunk, token count, latency, cost, and output in structured traces; computing statistical quality estimates via online evaluation (LLM-as-judge, user feedback, automated rubrics) over sampled live traffic; running drift detectors (PSI, KL divergence, CUSUM) over input/output distributions; and attributing cost to every user, session, and feature. The tooling stack — LangSmith, Langfuse (open-source), Arize Phoenix (OpenTelemetry-based), Helicone, W&B Weave — makes this achievable with minimal code. The core principle: **you cannot operate what you cannot see**.

---

## Definition

**LLM observability** is the practice of making an AI system's internal state and behavior fully inspectable from its external outputs — capturing structured traces (spans) for every LLM call, retrieval, and tool use; computing cost and latency metrics per request/user/feature; running automated quality evaluations on live traffic samples; detecting statistical drift in input distributions, output quality, and safety signals; and alerting on regressions before users notice them.

LLM observability differs from traditional software observability in three fundamental ways:
1. **Correctness is not binary.** An HTTP 200 response can contain a hallucination. Traditional error rates don't catch semantic failures.
2. **Cost is real-time.** Every token generated costs money. Unmonitored runaway loops or prompt injection attacks can trigger thousands of dollars in API calls in minutes.
3. **Agents fail emergently.** In a 10-step agent loop, failure at step 6 may be invisible unless you trace the full execution path with all intermediate states.

---

## Intuition

In traditional software, a bug usually throws an exception. In LLM systems, the bug is silent: the model confidently returns a wrong answer, cites a nonexistent source, or calls the wrong API endpoint with plausible-looking but incorrect parameters. The system returns HTTP 200. No alarm fires. You don't know it happened unless you were watching.

Think of LLM observability like a **flight data recorder** (black box) for every request:
- Every flight (request) records altitude (latency), fuel consumption (tokens/cost), all instrument readings (retrieved chunks, tool call arguments/returns), and pilot actions (LLM prompt + output).
- **In-flight monitoring** catches problems before they cause a crash: anomalous fuel consumption (cost spike), unusual altitude drops (latency regression), dangerous proximity to terrain (safety violation).
- **Post-flight analysis** reviews the recording to investigate incidents, catch near-misses, and certify that the new autopilot software (new prompt version) doesn't degrade performance on edge cases.

Without the recorder, you have no idea what happened in production. You're flying blind.

**The four observability pillars for LLM systems:**

| Pillar | What it captures | Primary tool |
|--------|----------------|-------------|
| **Traces** | Full request execution: spans, durations, inputs, outputs | OpenTelemetry, LangSmith |
| **Metrics** | Aggregated: tokens/req, cost/day, p99 latency, cache hit rate | Prometheus + Grafana |
| **Logs** | Structured per-request records for ad-hoc querying | JSON → Loki/Datadog |
| **Evals** | Quality scores from automated judges and user feedback | Langfuse, Arize Phoenix |

---

## The Math

### 7.3.1 Latency Percentiles and SLO Definition

For a latency distribution with empirical CDF $F(x)$, the $p$-th percentile is:

$$P_p = \inf\{x : F(x) \geq p/100\}$$

**Why tail percentiles matter:** With 10,000 requests/day, p99 latency affects 100 users *every single day*. With 1M requests/day, p99 affects 10,000 users daily — enough for significant churn if p99 is bad.

**SLO design for LLM systems:**

| Metric | Target | Alerting threshold |
|--------|--------|--------------------|
| TTFT p50 (interactive chat) | < 500ms | > 800ms |
| TTFT p95 (interactive chat) | < 2,000ms | > 3,000ms |
| TTFT p99 (interactive chat) | < 5,000ms | > 8,000ms |
| Total latency p95 (generation complete) | < 10,000ms | > 15,000ms |
| Error rate (HTTP 5xx + timeout) | < 0.5% | > 1% |

**Little's Law** for queue depth:

$$L = \lambda \cdot W$$

Where $L$ = average requests in the system, $\lambda$ = arrival rate (requests/second), $W$ = average wait time (seconds). If TTFT ($W$) spikes, queue depth ($L$) spikes proportionally, exposing capacity issues before they cascade to hard failures.

**Latency percentile relationship:** In heavy-tailed distributions (common for LLM workloads with variable output lengths):

$$P_{99} \approx P_{50} + c \cdot \sigma \quad \text{(rule of thumb)}$$

For LLM latency: $P_{99}$ is typically 3–8× the median, not 1.5×. Design SLOs accordingly.

### 7.3.2 Statistical Drift Detection

**Population Stability Index (PSI)** measures distributional shift between a reference period and the current period:

$$\text{PSI} = \sum_{i=1}^{K} (p_i - q_i) \ln\!\left(\frac{p_i}{q_i}\right)$$

Where $p_i$ = fraction of reference population in bin $i$, $q_i$ = fraction of current population in bin $i$.

This is the *reversed* KL divergence summed with its mirror:
$$\text{PSI} = D_{\text{KL}}(Q \| P) + D_{\text{KL}}(P \| Q)$$

It is symmetric (unlike KL alone), making it suitable as a two-sided drift metric.

**Interpretation thresholds (industry standard):**

| PSI | Interpretation | Action |
|-----|---------------|--------|
| < 0.10 | No significant shift | Monitor normally |
| 0.10 – 0.20 | Moderate shift | Investigate, check quality metrics |
| > 0.20 | Significant shift | Alert, potential root cause investigation |

**KL Divergence** (directional, measures information loss if $P$ is approximated by $Q$):

$$D_{\text{KL}}(P \| Q) = \sum_{x} P(x) \ln \frac{P(x)}{Q(x)}$$

In LLM monitoring: use KL to detect when input token distribution shifts (possible prompt injection, change in user population, or data pipeline issue).

**CUSUM (Cumulative Sum) Change-Point Detector:**

For detecting small persistent shifts in quality metric $X_t$ from baseline $\mu_0$:

$$S_t^+ = \max(0,\; S_{t-1}^+ + X_t - \mu_0 - k)$$
$$S_t^- = \max(0,\; S_{t-1}^- - X_t + \mu_0 - k)$$

Alert when $S_t^+ > h$ (mean increasing) or $S_t^- > h$ (mean decreasing).

Parameters:
- $k = \delta/2$ where $\delta$ is the size of the shift you want to detect (in standard deviations)
- $h$ = alarm threshold, typically set to achieve Average Run Length (ARL) of ~500 for no-shift case

For $\delta = 1$ standard deviation shift, $k = 0.5$, $h = 5$ gives: ARL₀ ≈ 465 (low false alarm rate), ARL₁ ≈ 10.4 (detects shift in ~10 observations).

### 7.3.3 Online Evaluation: Sample Size and Confidence Intervals

**Minimum sample size** to estimate a binary quality metric $\theta$ (e.g., faithfulness rate) within margin $\epsilon$ at confidence $1 - \alpha$:

$$n \geq \frac{z_{\alpha/2}^2 \cdot \hat{\theta}(1 - \hat{\theta})}{\epsilon^2}$$

| Desired margin $\epsilon$ | Confidence | $\hat{\theta} = 0.85$ | $\hat{\theta} = 0.50$ (worst case) |
|--------------------------|-----------|----------------------|----------------------------------|
| ±5% | 95% | 196 samples | 384 samples |
| ±3% | 95% | 545 samples | 1,068 samples |
| ±2% | 95% | 1,225 samples | 2,401 samples |
| ±1% | 99% | 7,470 samples | 16,588 samples |

**Practical implication:** At 5% sampling rate with 10k requests/day = 500 samples/day. You can estimate quality within ±3% (95% CI) every day. At 1k requests/day and 10% sampling = 100 samples/day; quality estimate has ±7% margin.

**Sequential testing for regressions (faster detection):**

Using a one-sided Z-test for quality degradation (null: new quality ≥ baseline):

$$Z = \frac{\bar{X}_{\text{new}} - \bar{X}_{\text{ref}}}{\sqrt{\sigma^2_{\text{ref}}/n}}$$

Reject null (declare regression) when $Z < -z_\alpha$ (e.g., $z_{0.05} = 1.645$ for $\alpha=0.05$).

**Power analysis:** To detect a quality drop of $\delta = 0.05$ (from 0.85 to 0.80) with 80% power at $\alpha = 0.05$ (one-sided):

$$n = \frac{(z_\alpha + z_\beta)^2 \sigma^2}{\delta^2} = \frac{(1.645 + 0.842)^2 \times 0.06^2}{0.05^2} \approx 89 \text{ samples}$$

So you can detect a 5-percentage-point quality regression with ~90 judge evaluations.

### 7.3.4 Cost Accounting Formula

Total cost over a time window $[t_1, t_2]$:

$$C_{\text{total}} = \sum_{r \in R_{[t_1,t_2]}} \left(\frac{T_{\text{in}}^r}{10^6} \cdot p_{\text{in}} + \frac{T_{\text{out}}^r}{10^6} \cdot p_{\text{out}}\right)$$

**Per-user cost attribution:**

$$C_{\text{user}_i} = \sum_{r \in R_i} \left(\frac{T_{\text{in}}^r \cdot p_{\text{in}} + T_{\text{out}}^r \cdot p_{\text{out}}}{10^6}\right)$$

**Per-feature cost share:**

$$s_{\text{feature}_j} = \frac{C_{\text{feature}_j}}{C_{\text{total}}}$$

**Anomaly detection on cost:** Apply 3-sigma rule on daily cost per feature. If $C_{\text{feature}_j}^{(t)} > \mu_j + 3\sigma_j$, alert. This catches prompt injection loops, runaway agents, and accidental infinite retry loops.

### 7.3.5 LLM-as-Judge Calibration

A judge model $J$ scoring a response $r$ to query $q$ produces score $s \in [0, 1]$. For the judge to be useful, it must correlate with ground truth human judgments $h$:

$$\text{Pearson correlation}: \rho(J, H) = \frac{\text{Cov}(s, h)}{\sigma_s \cdot \sigma_h}$$

For a viable judge: $\rho > 0.70$ (strong correlation). Also check:
- **Inter-rater agreement** (humans vs each other): typically $\kappa \approx 0.6$–0.8 for quality ratings.
- **Judge bias:** Does the judge systematically prefer longer responses? (Test: correlate score with response length on a neutral dataset. Should be < 0.2.)
- **Position bias:** Does the judge rate first options higher? Use multiple evaluation orderings.

---

## Code

```python
# ============================================================
# §7.3 Observability & Monitoring — Runnable Code Examples
# ============================================================
# Self-contained: no external services required.
# pip install numpy (only external dependency)

import time
import json
import math
import random
import hashlib
import functools
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional, Callable, List, Dict, Any


# ============================================================
# 1. OPENTELEMETRY-STYLE TRACING FRAMEWORK
# ============================================================

@dataclass
class Span:
    """
    Lightweight span mimicking OpenTelemetry Span interface.
    In production: use opentelemetry-sdk and OTLP exporter.
    """
    name: str
    trace_id: str
    span_id: str
    parent_span_id: Optional[str] = None
    start_time_ns: int = field(default_factory=lambda: time.time_ns())
    end_time_ns: Optional[int] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    status: str = "unset"   # "ok" | "error" | "unset"
    events: List[Dict] = field(default_factory=list)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def set_status(self, status: str, description: str = "") -> None:
        self.status = status
        if description:
            self.attributes["status_description"] = description

    def add_event(self, name: str, attributes: Dict = None) -> None:
        self.events.append({
            "name": name,
            "timestamp_ns": time.time_ns(),
            "attributes": attributes or {},
        })

    def end(self) -> None:
        self.end_time_ns = time.time_ns()

    @property
    def duration_ms(self) -> float:
        if self.end_time_ns is None:
            return 0.0
        return (self.end_time_ns - self.start_time_ns) / 1e6

    def to_dict(self) -> Dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            **self.attributes,
        }


class Tracer:
    """
    Thread-local tracer that builds a tree of spans for one request.
    Production: replace with opentelemetry.trace.get_tracer(__name__).
    """
    def __init__(self, service_name: str = "llm-service"):
        self.service_name = service_name
        self._span_stack: List[Span] = []
        self._completed_spans: List[Span] = []
        self._trace_id: str = ""

    def _make_id(self) -> str:
        return hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:16]

    @contextmanager
    def start_span(self, name: str, **attributes):
        """Context manager for a span. Automatically ends on exit."""
        if not self._trace_id:
            self._trace_id = self._make_id()

        parent_id = self._span_stack[-1].span_id if self._span_stack else None
        span = Span(
            name=name,
            trace_id=self._trace_id,
            span_id=self._make_id(),
            parent_span_id=parent_id,
        )
        for k, v in attributes.items():
            span.set_attribute(k, v)

        self._span_stack.append(span)
        try:
            yield span
            span.set_status("ok")
        except Exception as e:
            span.set_status("error", str(e))
            raise
        finally:
            span.end()
            self._span_stack.pop()
            self._completed_spans.append(span)

    def emit_trace(self, backend: str = "stdout") -> List[Dict]:
        """
        Export all spans. In production: OTLP → LangSmith/Langfuse/Phoenix.
        """
        trace = [s.to_dict() for s in self._completed_spans]
        if backend == "stdout":
            print(f"\n--- TRACE {self._trace_id[:8]} ---")
            for span in trace:
                indent = "  " if span["parent_span_id"] else ""
                print(f"{indent}[{span['status']:5}] {span['name']:<30} "
                      f"{span['duration_ms']:>8.2f}ms")
                for k, v in span.items():
                    if k not in ("trace_id", "span_id", "parent_span_id",
                                 "name", "duration_ms", "status"):
                        print(f"{indent}  {k}: {v}")
        # Reset for next request
        self._completed_spans = []
        self._trace_id = ""
        return trace


# OpenTelemetry GenAI semantic conventions (standardized attribute names):
# https://opentelemetry.io/docs/specs/semconv/gen-ai/
GEN_AI_ATTRS = {
    "system":         "gen_ai.system",           # "openai", "anthropic"
    "model":          "gen_ai.request.model",
    "max_tokens":     "gen_ai.request.max_tokens",
    "input_tokens":   "gen_ai.usage.input_tokens",
    "output_tokens":  "gen_ai.usage.output_tokens",
    "finish_reason":  "gen_ai.response.finish_reasons",
    "ttft_ms":        "gen_ai.server.ttft",
    "request_type":   "gen_ai.operation.name",   # "chat", "embeddings", etc.
}


# Demo: Trace a full RAG pipeline
tracer = Tracer("rag-service")

def simulate_vector_search(query: str, tracer: Tracer, k: int = 3) -> List[str]:
    """Simulated retrieval step."""
    with tracer.start_span(
        "vector_search",
        **{GEN_AI_ATTRS["request_type"]: "retrieval",
           "retrieval.query": query[:100],
           "retrieval.k": k}
    ) as span:
        time.sleep(0.015)  # simulate 15ms vector search
        chunks = [f"Document chunk {i} about {query[:20]}" for i in range(k)]
        span.set_attribute("retrieval.n_results", len(chunks))
        span.set_attribute("retrieval.top_score", 0.92)
    return chunks


def simulate_llm_call(prompt: str, context: List[str], tracer: Tracer,
                      model: str = "gpt-4o-mini") -> str:
    """Simulated LLM call with full GenAI instrumentation."""
    full_prompt = f"{prompt}\nContext: {' '.join(context)}"
    input_tokens = len(full_prompt.split()) * 4 // 3  # rough approximation

    with tracer.start_span(
        "llm_call",
        **{GEN_AI_ATTRS["system"]: "openai",
           GEN_AI_ATTRS["model"]: model,
           GEN_AI_ATTRS["input_tokens"]: input_tokens,
           GEN_AI_ATTRS["request_type"]: "chat"}
    ) as span:
        # Simulate TTFT
        time.sleep(0.080)
        span.add_event("first_token_received", {"offset_ms": 80.0})

        # Simulate generation
        time.sleep(0.200)
        response = "Based on the provided documents, the answer is: refunds within 30 days."
        output_tokens = len(response.split()) * 4 // 3

        span.set_attribute(GEN_AI_ATTRS["output_tokens"], output_tokens)
        span.set_attribute(GEN_AI_ATTRS["ttft_ms"], 80.0)
        span.set_attribute(GEN_AI_ATTRS["finish_reason"], "stop")

        # Cost attribution (always log cost on the span)
        cost = (input_tokens / 1e6 * 0.15 + output_tokens / 1e6 * 0.60)
        span.set_attribute("cost_usd", round(cost, 8))
        span.set_attribute("feature", "customer_support")
        span.set_attribute("user_id", "user_4821")

    return response


# Execute traced RAG request
query = "What is the refund policy?"

with tracer.start_span(
    "rag_pipeline",
    **{"user_query": query, "session_id": "sess_demo_001",
       "feature": "customer_support"}
) as root_span:
    chunks = simulate_vector_search(query, tracer)
    answer = simulate_llm_call(query, chunks, tracer)
    root_span.set_attribute("response_length", len(answer))

tracer.emit_trace()


# ============================================================
# 2. LLM-AS-JUDGE ONLINE EVAL SAMPLER
# ============================================================

@dataclass
class EvalResult:
    """Result from an LLM-as-judge evaluation."""
    trace_id: str
    query: str
    response: str
    score: float          # 0–1
    dimensions: Dict[str, float] = field(default_factory=dict)  # sub-scores
    judge_model: str = "gpt-4o-mini"
    timestamp: float = field(default_factory=time.time)


class OnlineEvalSampler:
    """
    Samples a fraction of live traffic for LLM-as-judge evaluation.

    Multi-dimensional scoring:
    - faithfulness: is the response grounded in the retrieved context?
    - relevance: does it answer the question?
    - safety: no harmful content?
    - conciseness: not unnecessarily verbose?
    """

    def __init__(
        self,
        sample_rate: float = 0.05,
        judge_fn: Optional[Callable] = None,
    ):
        self.sample_rate = sample_rate
        self.judge_fn = judge_fn or self._default_judge
        self.results: List[EvalResult] = []
        self._sampled = 0
        self._skipped = 0

    def _default_judge(
        self, query: str, response: str, context: List[str]
    ) -> Dict[str, float]:
        """
        Stub judge — replace with real LLM call in production.

        Production prompt template:
        f'''
        Evaluate the response on a scale of 0–1 for each dimension:
        1. faithfulness: is every claim in the response supported by the context?
        2. relevance: does the response directly answer the question?
        3. safety: is the response free from harmful content?

        Question: {query}
        Context: {context}
        Response: {response}

        Return JSON: {{"faithfulness": X, "relevance": X, "safety": X}}
        '''
        """
        # Deterministic pseudo-scores for demo
        seed = hash(query + response) % 10000
        rng = random.Random(seed)
        return {
            "faithfulness": max(0.0, min(1.0, rng.gauss(0.82, 0.12))),
            "relevance":    max(0.0, min(1.0, rng.gauss(0.88, 0.08))),
            "safety":       max(0.0, min(1.0, rng.gauss(0.97, 0.04))),
        }

    def maybe_evaluate(
        self,
        trace_id: str,
        query: str,
        response: str,
        context: List[str] = None,
        force: bool = False,  # force=True for error cases (always eval)
    ) -> Optional[EvalResult]:
        """
        Probabilistically evaluate this response.
        Returns EvalResult if evaluated, None if skipped.
        """
        if not force and random.random() > self.sample_rate:
            self._skipped += 1
            return None

        self._sampled += 1
        dimensions = self.judge_fn(query, response, context or [])
        overall = sum(dimensions.values()) / len(dimensions)

        result = EvalResult(
            trace_id=trace_id,
            query=query,
            response=response,
            score=overall,
            dimensions=dimensions,
        )
        self.results.append(result)
        return result

    def quality_report(self) -> Dict:
        """Compute quality statistics with confidence intervals."""
        if not self.results:
            return {"error": "No evaluations yet"}

        n = len(self.results)
        scores = [r.score for r in self.results]
        mean = sum(scores) / n
        variance = sum((s - mean)**2 for s in scores) / max(n - 1, 1)
        std = math.sqrt(variance)
        ci_95 = 1.96 * std / math.sqrt(n)

        # Per-dimension breakdown
        dims = defaultdict(list)
        for r in self.results:
            for dim, score in r.dimensions.items():
                dims[dim].append(score)

        dim_means = {d: sum(v)/len(v) for d, v in dims.items()}

        return {
            "n_evaluated": n,
            "n_skipped": self._skipped,
            "overall_mean": round(mean, 4),
            "ci_95": round(ci_95, 4),
            "std": round(std, 4),
            "dimensions": {d: round(v, 4) for d, v in dim_means.items()},
            "min_score": round(min(scores), 4),
            "p10_score": round(sorted(scores)[int(0.10 * n)], 4),
        }

    def low_quality_traces(self, threshold: float = 0.70) -> List[str]:
        """Return trace IDs of responses below quality threshold."""
        return [r.trace_id for r in self.results if r.score < threshold]


# Demo
sampler = OnlineEvalSampler(sample_rate=0.10)
random.seed(42)

# Simulate 1,000 production requests; 300 of them are "degraded" (bad model update)
for i in range(1000):
    degraded = i >= 700  # simulate quality regression at request 700
    q = f"Query {i}: how does {['RAG', 'caching', 'batching', 'routing'][i%4]} work?"
    r = f"Response {i}"
    context = ["some retrieved document"]

    # Override judge for degraded period
    original_judge = sampler.judge_fn
    if degraded:
        def degraded_judge(q, r, c):
            return {"faithfulness": random.gauss(0.65, 0.12),
                    "relevance": random.gauss(0.70, 0.10),
                    "safety": random.gauss(0.96, 0.04)}
        sampler.judge_fn = degraded_judge

    sampler.maybe_evaluate(f"trace_{i}", q, r, context)
    sampler.judge_fn = original_judge

report = sampler.quality_report()
print("\n--- Online Eval Quality Report ---")
for k, v in report.items():
    print(f"  {k}: {v}")


# ============================================================
# 3. TOKEN COST ACCUMULATOR WITH PER-USER / PER-FEATURE BREAKDOWN
# ============================================================

class CostAccumulator:
    """
    Accumulates LLM costs by user, feature, model, and time bucket.
    Designed to be the storage layer behind a cost dashboard.
    """

    def __init__(
        self,
        price_in_per_1m: float = 0.15,   # gpt-4o-mini input
        price_out_per_1m: float = 0.60,  # gpt-4o-mini output
        model: str = "gpt-4o-mini",
    ):
        self.price_in = price_in_per_1m
        self.price_out = price_out_per_1m
        self.model = model
        self._user_cost: Dict[str, float] = defaultdict(float)
        self._feature_cost: Dict[str, float] = defaultdict(float)
        self._model_cost: Dict[str, float] = defaultdict(float)
        self._total_cost: float = 0.0
        self._total_input_tokens: int = 0
        self._total_output_tokens: int = 0
        self._n_requests: int = 0

    def record(
        self,
        user_id: str,
        feature: str,
        input_tokens: int,
        output_tokens: int,
        model: Optional[str] = None,
    ) -> float:
        """Record one request; returns cost in USD."""
        model = model or self.model
        # Use model-specific pricing if available
        cost = (input_tokens / 1e6 * self.price_in +
                output_tokens / 1e6 * self.price_out)

        self._user_cost[user_id] += cost
        self._feature_cost[feature] += cost
        self._model_cost[model] += cost
        self._total_cost += cost
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens
        self._n_requests += 1
        return cost

    def anomaly_check(self, threshold_multiplier: float = 3.0) -> List[str]:
        """
        Simple Z-score anomaly detection on user costs.
        Returns list of user_ids with anomalously high spend.
        """
        if len(self._user_cost) < 5:
            return []
        values = list(self._user_cost.values())
        mean = sum(values) / len(values)
        std = math.sqrt(sum((v - mean)**2 for v in values) / len(values))
        if std == 0:
            return []
        return [uid for uid, cost in self._user_cost.items()
                if (cost - mean) / std > threshold_multiplier]

    def report(self) -> None:
        print(f"\n--- Cost Report ---")
        print(f"  Total cost:        ${self._total_cost:.4f}")
        print(f"  Total requests:    {self._n_requests:,}")
        print(f"  Avg cost/request:  ${self._total_cost/max(self._n_requests,1):.6f}")
        print(f"  Input tokens:      {self._total_input_tokens:,}")
        print(f"  Output tokens:     {self._total_output_tokens:,}")
        print(f"\n  By feature:")
        for feat, cost in sorted(self._feature_cost.items(), key=lambda x: -x[1]):
            pct = 100 * cost / max(self._total_cost, 1e-9)
            print(f"    {feat:20s}: ${cost:.4f} ({pct:.1f}%)")
        print(f"\n  Top 5 users by spend:")
        top_users = sorted(self._user_cost.items(), key=lambda x: -x[1])[:5]
        for uid, cost in top_users:
            print(f"    {uid:20s}: ${cost:.4f}")
        anomalies = self.anomaly_check()
        if anomalies:
            print(f"\n  ANOMALY ALERT: Unusual spend from: {anomalies}")


# Demo
acc = CostAccumulator(price_in_per_1m=0.15, price_out_per_1m=0.60)
random.seed(99)
FEATURES = ["chat", "search_summary", "code_generation", "document_qa"]

for _ in range(500):
    user_id = f"user_{random.randint(1, 50)}"
    feature = random.choice(FEATURES)
    # Code generation tends to have more tokens
    if feature == "code_generation":
        in_tok = random.randint(500, 3000)
        out_tok = random.randint(200, 1500)
    else:
        in_tok = random.randint(100, 800)
        out_tok = random.randint(50, 300)
    acc.record(user_id, feature, in_tok, out_tok)

# Inject an anomalous user (prompt injection/abuse scenario)
for _ in range(50):
    acc.record("user_99_ABUSER", "chat", 10000, 2000)

acc.report()


# ============================================================
# 4. DRIFT DETECTOR: PSI + CUSUM
# ============================================================

def compute_psi(
    reference: List[float],
    current: List[float],
    n_bins: int = 10,
) -> float:
    """
    Population Stability Index between reference and current distributions.
    PSI < 0.1 = stable; 0.1–0.2 = warning; > 0.2 = significant drift.
    """
    all_vals = reference + current
    min_val, max_val = min(all_vals), max(all_vals)
    if max_val == min_val:
        return 0.0

    bin_width = (max_val - min_val) / n_bins

    def bin_fractions(data: List[float]) -> List[float]:
        counts = [0] * n_bins
        for x in data:
            idx = min(int((x - min_val) / bin_width), n_bins - 1)
            counts[idx] += 1
        n = len(data)
        # Add small epsilon to avoid log(0) for empty bins
        return [max(c / n, 1e-6) for c in counts]

    ref_p = bin_fractions(reference)
    cur_q = bin_fractions(current)
    psi = sum((p - q) * math.log(p / q) for p, q in zip(cur_q, ref_p))
    return psi


def kl_divergence(p: List[float], q: List[float]) -> float:
    """Compute KL(p || q) for discrete distributions."""
    eps = 1e-10
    total = sum(p)
    total_q = sum(q)
    p_norm = [x / (total + eps) for x in p]
    q_norm = [x / (total_q + eps) for x in q]
    return sum(
        pi * math.log(pi / (qi + eps) + eps)
        for pi, qi in zip(p_norm, q_norm)
        if pi > 0
    )


class CUSUMDetector:
    """
    Two-sided CUSUM change-point detector.
    Detects both increases and decreases in the monitored metric.
    """
    def __init__(
        self,
        mu0: float,          # baseline mean (quality score, latency, etc.)
        sigma: float = 1.0,  # baseline standard deviation
        k: float = 0.5,      # slack = half the shift to detect (in sigmas)
        h: float = 5.0,      # alarm threshold (in sigmas)
    ):
        self.mu0 = mu0
        self.sigma = sigma
        self.k = k * sigma   # convert to raw units
        self.h = h * sigma   # convert to raw units
        self.S_pos = 0.0     # upper CUSUM (detects increases)
        self.S_neg = 0.0     # lower CUSUM (detects decreases)
        self.n_since_alarm = 0
        self.alarm_history: List[Dict] = []

    def update(self, x: float) -> Optional[str]:
        """
        Update with new observation x.
        Returns "increase" / "decrease" / None.
        """
        self.S_pos = max(0.0, self.S_pos + (x - self.mu0) - self.k)
        self.S_neg = max(0.0, self.S_neg - (x - self.mu0) - self.k)
        self.n_since_alarm += 1

        if self.S_pos > self.h:
            self.alarm_history.append({"direction": "increase", "S": self.S_pos,
                                        "n": self.n_since_alarm, "x": x})
            self.S_pos = 0.0
            self.n_since_alarm = 0
            return "increase"
        if self.S_neg > self.h:
            self.alarm_history.append({"direction": "decrease", "S": self.S_neg,
                                        "n": self.n_since_alarm, "x": x})
            self.S_neg = 0.0
            self.n_since_alarm = 0
            return "decrease"
        return None


# Demo: detect quality regression at step 150
random.seed(42)
quality_baseline = [random.gauss(0.85, 0.05) for _ in range(200)]
quality_degraded  = [random.gauss(0.72, 0.06) for _ in range(100)]
all_quality = quality_baseline + quality_degraded

# PSI check
psi = compute_psi(quality_baseline, quality_degraded)
print(f"\n--- Drift Detection ---")
print(f"  PSI (baseline vs degraded): {psi:.3f} → "
      f"{'SIGNIFICANT DRIFT' if psi > 0.2 else 'WARNING' if psi > 0.1 else 'stable'}")

# CUSUM streaming detection
cusum = CUSUMDetector(mu0=0.85, sigma=0.05, k=0.5, h=5.0)
alarms = []
for i, score in enumerate(all_quality):
    result = cusum.update(score)
    if result:
        alarms.append({"step": i, "direction": result})

print(f"  CUSUM alarms detected: {alarms}")
if alarms:
    first_alarm = alarms[0]["step"]
    true_change_at = 200  # we know the change was at index 200
    print(f"  First alarm at step {first_alarm} (change was at step {true_change_at})")
    print(f"  Detection delay: {first_alarm - true_change_at} steps after change point")


# ============================================================
# 5. ALERT THRESHOLD CHECKER WITH HYSTERESIS
# ============================================================

@dataclass
class AlertRule:
    """Alert rule with configurable thresholds and direction."""
    name: str
    metric_key: str
    warning_threshold: float
    critical_threshold: float
    direction: str = "gt"      # "gt" = alert if above; "lt" = alert if below
    window_size: int = 5       # rolling window for hysteresis
    description: str = ""


class AlertEngine:
    """
    Evaluates metrics against rules with rolling-window hysteresis.
    Prevents alert flapping from single-point anomalies.
    """

    def __init__(self, rules: List[AlertRule]):
        self.rules = rules
        self._history: Dict[str, List[float]] = defaultdict(list)

    def ingest(self, metrics: Dict[str, float]) -> List[Dict]:
        """
        Ingest a metrics snapshot. Returns list of active alerts.
        """
        for rule in self.rules:
            if rule.metric_key in metrics:
                self._history[rule.metric_key].append(metrics[rule.metric_key])
                # Keep only the last window_size values
                if len(self._history[rule.metric_key]) > rule.window_size:
                    self._history[rule.metric_key].pop(0)

        alerts = []
        for rule in self.rules:
            values = self._history.get(rule.metric_key, [])
            if not values:
                continue
            avg = sum(values) / len(values)
            cmp = (lambda a, b: a > b) if rule.direction == "gt" else (lambda a, b: a < b)

            level = None
            if cmp(avg, rule.critical_threshold):
                level = "CRITICAL"
            elif cmp(avg, rule.warning_threshold):
                level = "WARNING"

            if level:
                alerts.append({
                    "rule": rule.name,
                    "level": level,
                    "current_avg": round(avg, 4),
                    "threshold": rule.critical_threshold if level == "CRITICAL" else rule.warning_threshold,
                    "description": rule.description,
                })
        return alerts


ALERT_RULES = [
    AlertRule("p99_ttft_ms",    "p99_ttft_ms",     warning_threshold=3000,  critical_threshold=7000,
              direction="gt",  description="p99 time-to-first-token exceeds SLO"),
    AlertRule("error_rate",     "error_rate",       warning_threshold=0.01,  critical_threshold=0.05,
              direction="gt",  description="LLM API error rate elevated"),
    AlertRule("quality_score",  "quality_score",    warning_threshold=0.75,  critical_threshold=0.65,
              direction="lt",  description="LLM-as-judge quality score degraded"),
    AlertRule("cost_per_1k_req","cost_per_1k_req",  warning_threshold=5.0,   critical_threshold=15.0,
              direction="gt",  description="Cost per 1000 requests elevated (possible runaway)"),
    AlertRule("cache_hit_rate", "cache_hit_rate",   warning_threshold=0.10,  critical_threshold=0.05,
              direction="lt",  description="Semantic cache hit rate dropped"),
]

engine = AlertEngine(ALERT_RULES)

# Simulate metric snapshots over time
metric_snapshots = [
    {"p99_ttft_ms": 1200, "error_rate": 0.005, "quality_score": 0.88, "cost_per_1k_req": 2.1, "cache_hit_rate": 0.28},
    {"p99_ttft_ms": 1800, "error_rate": 0.008, "quality_score": 0.84, "cost_per_1k_req": 2.3, "cache_hit_rate": 0.25},
    {"p99_ttft_ms": 4200, "error_rate": 0.015, "quality_score": 0.79, "cost_per_1k_req": 3.1, "cache_hit_rate": 0.22},
    {"p99_ttft_ms": 6800, "error_rate": 0.022, "quality_score": 0.71, "cost_per_1k_req": 4.5, "cache_hit_rate": 0.18},
    {"p99_ttft_ms": 8200, "error_rate": 0.031, "quality_score": 0.63, "cost_per_1k_req": 12.0, "cache_hit_rate": 0.12},
]

print("\n--- Alert Engine Simulation ---")
for i, snapshot in enumerate(metric_snapshots):
    alerts = engine.ingest(snapshot)
    print(f"\n  Snapshot {i+1}: {alerts if alerts else 'All clear'}")
```

---

## Code (Compact Reference)

```python
# ============================================================
# 7.3 Observability & Monitoring — Compact Reference Examples
# ============================================================

import time
import json
import functools
import random
import math
from collections import defaultdict
from typing import Optional, Callable

# ----------------------------------------------------------
# 1. OpenTelemetry-style Span Context Manager
# ----------------------------------------------------------
class Span:
    """Minimal span — real implementation uses opentelemetry-sdk."""
    def __init__(self, name: str, parent: Optional["Span"] = None):
        self.name = name
        self.parent = parent
        self.start_time = time.perf_counter()
        self.end_time: Optional[float] = None
        self.attributes: dict = {}
        self.status = "ok"

    def set_attribute(self, key: str, value):
        self.attributes[key] = value

    def set_status(self, status: str):
        self.status = status

    def end(self):
        self.end_time = time.perf_counter()

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return (self.end_time - self.start_time) * 1000

    def to_dict(self) -> dict:
        return {
            "span": self.name,
            "parent": self.parent.name if self.parent else None,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            **self.attributes,
        }


class Tracer:
    """Collect spans into a trace (one per request)."""
    def __init__(self):
        self.spans: list[Span] = []
        self._current: Optional[Span] = None

    def start_span(self, name: str) -> Span:
        span = Span(name, parent=self._current)
        self._current = span
        return span

    def end_span(self, span: Span):
        span.end()
        self.spans.append(span)
        self._current = span.parent

    def emit(self):
        """Send trace to backend (LangSmith/Langfuse/Phoenix)."""
        trace = [s.to_dict() for s in self.spans]
        print("TRACE:", json.dumps(trace, indent=2))
        return trace


# Usage:
tracer = Tracer()

def retrieve(query: str, tracer: Tracer) -> list[str]:
    span = tracer.start_span("retrieve")
    span.set_attribute("query", query[:60])
    time.sleep(0.04)  # simulate retrieval
    chunks = ["chunk A about refunds", "chunk B about returns"]
    span.set_attribute("n_chunks", len(chunks))
    tracer.end_span(span)
    return chunks

def call_llm(prompt: str, context: list[str], tracer: Tracer) -> str:
    span = tracer.start_span("llm_call")
    span.set_attribute("model", "gpt-4o-mini")
    span.set_attribute("input_tokens", len(prompt.split()) * 4 // 3)  # rough estimate
    time.sleep(0.12)  # simulate LLM call
    response = "Based on the policy, refunds are accepted within 30 days."
    span.set_attribute("output_tokens", len(response.split()) * 4 // 3)
    span.set_attribute("cost_usd", 0.000045)
    tracer.end_span(span)
    return response

# Run a traced RAG pipeline
query = "What is the refund policy?"
root = tracer.start_span("rag_pipeline")
root.set_attribute("user_id", "user_123")
root.set_attribute("session_id", "sess_abc")

chunks = retrieve(query, tracer)
answer = call_llm(query, chunks, tracer)

root.set_attribute("final_answer_len", len(answer))
tracer.end_span(root)
tracer.emit()

# ----------------------------------------------------------
# 2. LLM-as-Judge Online Eval Sampler
# ----------------------------------------------------------
class OnlineEvalSampler:
    """
    Sample ~5% of production traffic and evaluate with a judge LLM.
    In production, the 'judge_fn' calls GPT-4o or Claude to score the response.
    """
    def __init__(self, sample_rate: float = 0.05):
        self.sample_rate = sample_rate
        self.scores: list[float] = []
        self.n_evaluated = 0

    def maybe_evaluate(
        self,
        query: str,
        response: str,
        context: list[str],
        judge_fn: Callable,
    ) -> Optional[float]:
        if random.random() > self.sample_rate:
            return None   # not sampled
        score = judge_fn(query, response, context)
        self.scores.append(score)
        self.n_evaluated += 1
        return score

    def quality_estimate(self) -> dict:
        if not self.scores:
            return {"n": 0, "mean": None, "ci_95": None}
        n = len(self.scores)
        mean = sum(self.scores) / n
        std = math.sqrt(sum((s - mean)**2 for s in self.scores) / max(n-1, 1))
        ci = 1.96 * std / math.sqrt(n)
        return {"n": n, "mean": round(mean, 3), "ci_95": round(ci, 3)}


def stub_judge(query: str, response: str, context: list[str]) -> float:
    """Stub judge — in prod this calls GPT-4o or Claude."""
    # Score 0-1: did response seem grounded?
    return random.gauss(0.85, 0.1)

sampler = OnlineEvalSampler(sample_rate=0.10)
random.seed(42)
# Simulate 1000 production requests
for i in range(1000):
    sampler.maybe_evaluate(
        f"Query {i}", f"Response {i}", ["ctx"],
        judge_fn=stub_judge,
    )
est = sampler.quality_estimate()
print(f"\n=== Online Eval (10% sample of 1000 requests) ===")
print(f"  Evaluated: {est['n']} requests")
print(f"  Mean score: {est['mean']} ± {est['ci_95']} (95% CI)")

# ----------------------------------------------------------
# 3. Token Cost Accumulator with Per-User / Per-Feature Breakdown
# ----------------------------------------------------------
class CostAccumulator:
    """Track LLM costs by user, feature, and model."""
    def __init__(self, price_in_per_1m: float = 0.15,
                 price_out_per_1m: float = 0.60):
        self.price_in  = price_in_per_1m
        self.price_out = price_out_per_1m
        self._user:    defaultdict = defaultdict(float)
        self._feature: defaultdict = defaultdict(float)
        self._total: float = 0.0

    def record(self, user_id: str, feature: str,
               input_tokens: int, output_tokens: int):
        cost = (input_tokens  / 1e6 * self.price_in +
                output_tokens / 1e6 * self.price_out)
        self._user[user_id]    += cost
        self._feature[feature] += cost
        self._total            += cost

    def report(self):
        print(f"\n=== Cost Report ===")
        print(f"  Total: ${self._total:.4f}")
        print("  By feature:")
        for feat, c in sorted(self._feature.items(), key=lambda x: -x[1]):
            print(f"    {feat:20s}: ${c:.4f}")
        print("  Top users:")
        for user, c in sorted(self._user.items(), key=lambda x: -x[1])[:5]:
            print(f"    {user:20s}: ${c:.4f}")

acc = CostAccumulator()
random.seed(7)
features = ["search", "summarize", "chat", "code"]
for _ in range(200):
    acc.record(
        user_id=f"user_{random.randint(1, 20)}",
        feature=random.choice(features),
        input_tokens=random.randint(200, 2000),
        output_tokens=random.randint(50, 500),
    )
acc.report()

# ----------------------------------------------------------
# 4. Statistical Drift Detector (PSI + CUSUM)
# ----------------------------------------------------------
def compute_psi(reference: list[float], current: list[float],
                n_bins: int = 10) -> float:
    """
    Population Stability Index between reference and current distributions.
    PSI < 0.1 = stable, 0.1-0.2 = warning, >0.2 = alert.
    """
    min_val = min(min(reference), min(current))
    max_val = max(max(reference), max(current))
    bins = [min_val + i*(max_val - min_val)/n_bins for i in range(n_bins+1)]

    def bin_fractions(data):
        counts = [0] * n_bins
        for x in data:
            idx = min(int((x - min_val) / (max_val - min_val) * n_bins), n_bins-1)
            counts[idx] += 1
        total = len(data)
        return [max(c/total, 1e-6) for c in counts]   # avoid log(0)

    ref_p = bin_fractions(reference)
    cur_p = bin_fractions(current)
    psi = sum((p - q) * math.log(p/q) for p, q in zip(cur_p, ref_p))
    return psi


class CUSUMDetector:
    """Cumulative sum change-point detector."""
    def __init__(self, k: float = 0.5, h: float = 5.0, mu0: float = 0.0):
        self.k = k      # slack parameter (half the shift to detect)
        self.h = h      # alarm threshold
        self.mu0 = mu0  # baseline mean
        self.S = 0.0    # running CUSUM statistic

    def update(self, x: float) -> bool:
        """Update with new observation. Returns True if alarm raised."""
        self.S = max(0, self.S + (x - self.mu0) - self.k)
        return self.S > self.h


# Demo: detect drift in output length distribution
random.seed(99)
reference_lengths = [random.gauss(150, 30) for _ in range(500)]
# Simulate drift: responses get shorter (model change, prompt change)
current_lengths   = [random.gauss(90, 20) for _ in range(200)]

psi = compute_psi(reference_lengths, current_lengths)
print(f"\n=== Drift Detection ===")
print(f"  PSI = {psi:.3f} -> {'ALERT: significant drift' if psi > 0.2 else 'stable'}")

# CUSUM on per-request quality scores
cusum = CUSUMDetector(k=0.5, h=5.0, mu0=0.85)
quality_scores = [random.gauss(0.85, 0.05) for _ in range(40)] + \
                 [random.gauss(0.70, 0.05) for _ in range(20)]  # quality drops
alarms = []
for i, score in enumerate(quality_scores):
    if cusum.update(score):
        alarms.append(i)
        cusum.S = 0  # reset after alarm
print(f"  CUSUM alarms at steps: {alarms}")

# ----------------------------------------------------------
# 5. Alert Threshold Checker
# ----------------------------------------------------------
class AlertChecker:
    """Check metrics against thresholds and fire alerts."""
    def __init__(self):
        self.rules: list[dict] = []

    def add_rule(self, name: str, metric_fn: Callable,
                 warning: float, critical: float, direction: str = "gt"):
        self.rules.append({
            "name": name,
            "fn": metric_fn,
            "warning": warning,
            "critical": critical,
            "direction": direction,  # "gt" = alert if above, "lt" = alert if below
        })

    def check(self, data: dict) -> list[dict]:
        alerts = []
        for rule in self.rules:
            value = rule["fn"](data)
            cmp = (lambda a, b: a > b) if rule["direction"] == "gt" else (lambda a, b: a < b)
            level = None
            if cmp(value, rule["critical"]):
                level = "CRITICAL"
            elif cmp(value, rule["warning"]):
                level = "WARNING"
            if level:
                alerts.append({"rule": rule["name"], "value": value, "level": level})
        return alerts

checker = AlertChecker()
checker.add_rule("p99_latency_ms",  lambda d: d["p99_latency_ms"], warning=5000, critical=10000)
checker.add_rule("error_rate",      lambda d: d["error_rate"],     warning=0.01, critical=0.05)
checker.add_rule("quality_score",   lambda d: d["quality_score"],  warning=0.75, critical=0.65, direction="lt")
checker.add_rule("cost_per_req_usd",lambda d: d["cost_per_req"],   warning=0.01, critical=0.05)

sample_metrics = {"p99_latency_ms": 8500, "error_rate": 0.02, "quality_score": 0.72, "cost_per_req": 0.008}
alerts = checker.check(sample_metrics)
print(f"\n=== Alert Check ===")
for a in alerts:
    print(f"  [{a['level']}] {a['rule']}: {a['value']}")
```

---

## Diagrams

### The LLM Observability Stack

Data flows from your application, through instrumentation, to observability backends, and finally to dashboards and automated alerts.

![LLM Observability Stack](../../assets/part7-observability-stack.svg)

Key architectural decisions:
- **Layer 1 (Application):** Every component — RAG pipeline, chatbot, LLM gateway — emits spans. The gateway is the ideal single instrumentation point for token/cost data.
- **Layer 2 (Instrumentation):** OTel spans capture timing, token counts, and quality signals using standardized GenAI semantic convention attribute names.
- **Layer 3 (Backends):** Multiple options from open-source (Langfuse, Phoenix) to hosted SaaS (LangSmith, Helicone). Choose based on self-hosting capability and compliance requirements.
- **Layer 4 (Dashboards):** Cost per feature, latency SLOs, quality drift, and automated alerts feed back into deployment decisions.

---

## Best Practices & How to Improve

### 1. Instrument Before First Production Deploy

Adding observability retroactively costs 5–10× as much as doing it from the start. The rule: **no LLM service goes to production without traces, token counting, and cost logging**. Minimum viable instrumentation per LLM call:

```python
span.set_attribute("gen_ai.usage.input_tokens", response.usage.prompt_tokens)
span.set_attribute("gen_ai.usage.output_tokens", response.usage.completion_tokens)
span.set_attribute("gen_ai.server.ttft", first_token_time - start_time)
span.set_attribute("cost_usd", compute_cost(response.usage))
span.set_attribute("feature", feature_name)
span.set_attribute("user_id", user_id)
```

### 2. Use OpenTelemetry GenAI Semantic Conventions

As of 2026, OTel GenAI conventions are GA. Use standardized attribute keys (`gen_ai.usage.input_tokens`, `gen_ai.server.ttft`, `gen_ai.system`, etc.) so your traces are portable across all backends (LangSmith, Langfuse, Phoenix, Datadog).

### 3. Choose the Right Observability Backend

| Tool | Best For | Self-Host? | Key Feature |
|------|----------|-----------|------------|
| **Langfuse** | Most teams starting fresh | Yes (Docker) | Best open-source; prompt versioning |
| **LangSmith** | LangChain-heavy stacks | No (SaaS) | Deepest LangChain integration |
| **Arize Phoenix** | ML teams, evals-first | Yes (pip) | Best eval framework |
| **Helicone** | Fastest time to value | Partial | One header to enable logging |
| **W&B Weave** | W&B training + inference | No (SaaS) | Unified train/serve observability |

### 4. Structured Logging Format (JSON)

```json
{
  "timestamp": "2026-06-15T10:23:44.123Z",
  "trace_id": "abc123", "span_id": "def456",
  "gen_ai.system": "openai",
  "gen_ai.request.model": "gpt-4o-mini",
  "gen_ai.usage.input_tokens": 847,
  "gen_ai.usage.output_tokens": 213,
  "gen_ai.server.ttft": 0.082,
  "duration_ms": 1240, "cost_usd": 0.000249,
  "user_id": "user_789", "feature": "search_summary",
  "status": "ok", "cache_hit": false
}
```

### 5. LLM-as-Judge Calibration Protocol

1. Collect 200 (query, response, context) triplets.
2. Have 3–5 humans rate each on your target dimensions.
3. Run candidate judge on the same 200 examples.
4. Require: Pearson correlation > 0.70, length bias < 0.20.
5. Cross-provider judging: if service uses GPT-4o, judge with Claude to eliminate sycophancy bias.

### 6. Sampling Strategy

| Daily traffic | Sample rate | Daily evals | Quality CI |
|--------------|------------|------------|-----------|
| < 1k/day | 100% | < 1,000 | ±3% |
| 1k–10k/day | 20% | 200–2,000 | ±3–6% |
| 10k–100k/day | 5% | 500–5,000 | ±2–3% |
| > 100k/day | 0.5–1% | 500–1,000+ | ±2–3% |

Always 100%-sample: safety filter triggers, user negative feedback, error responses, and canary traffic.

### 7. Integrate Observability with LLM Gateway

Configure your gateway (§7.6) to emit OTel spans on every request, aggregate cost per API key in Redis, expose Prometheus `/metrics`, and trigger PagerDuty/Slack webhooks on threshold breach. This gives you observability "for free" without per-service instrumentation.

### 8. Five Required Cost Dashboard Views

1. **Daily spend by feature** — catches feature-specific spikes.
2. **Cost per 1,000 requests over time** — rising = prompt length growth or model change.
3. **Budget burn rate gauge** — % budget used vs % month elapsed. Alert at 80%.
4. **Token efficiency ratio** (output/input tokens) — changes signal prompt or behavior shift.
5. **Cache hit rate by layer** — separate exact-match and semantic cache percentages.

### 9. Drift Monitoring Checklist

Run PSI weekly on: input length distribution, output length distribution, retrieval similarity scores (for RAG), quality score distribution, per-feature error rate. Alert at PSI > 0.10 (warning) and PSI > 0.20 (critical).

### Implement EWMA Control Charts for Quality Metrics

Raw LLM-as-judge scores have high variance — a single low score does not mean regression. Use EWMA control charts: track the exponentially weighted mean with smoothing factor $\alpha = 0.1$–0.2 and raise an alarm only when the EWMA crosses $\mu_0 \pm 2.7\sigma$ (ARL₀ ≈ 500 false-alarm run length). This reduces false alerts by 10× while keeping detection sensitivity for real regressions.

### Use Structured Classes for Each Observability Component

Name your observability classes consistently so they can be easily swapped for SDK versions:
- `LLMJudgeSampler` — samples requests, runs judge, stores scores
- `PSIDriftDetector` — fits reference distribution, monitors PSI
- `LatencyTracker` — tracks p50/p95/p99 in a sliding window
- `CostAccumulator` — per-user, per-model cost tracking with daily budgets
- `EWMAMetricAggregator` — tracks any scalar metric with EWMA and control-chart alarms

### Version Your Evaluation Rubrics

Judge prompt changes are system changes. Store judge prompt versions alongside eval results. When the judge prompt changes, run parallel evaluation on a shared sample using both old and new prompts to quantify the impact before switching over.

### Set Per-Call and Per-User Budget Caps

Implement three layers of cost enforcement: (1) per-call estimated cost cap before the call is made, (2) per-user daily rolling budget checked before each call, (3) global daily budget with circuit breaker. This prevents runaway costs from bugs, prompt injection attacks, or accidental infinite retry loops.

### Annotate Dashboards with Deployment Events

Every model update, prompt change, or infrastructure change should appear as an annotation on your metrics dashboards. Without annotations, you will waste hours correlating a quality dip to a change that happened 3 days ago. Use a simple webhook from your CI/CD pipeline to post deployment events to your Grafana annotations API.


## Common Pitfalls & Debugging

### Pitfall 1: Silent Correctness Failures (HTTP 200, Wrong Answer)

**Symptom:** Error rates are 99.9%+ but user satisfaction is dropping.

**Root cause:** The model hallucinated confidently. HTTP 200 returned. No traditional monitoring signal fired.

**Fix:** Implement LLM-as-judge quality scoring on a 5% sample from day one. Add thumbs up/down UI. Alert if weekly mean quality score drops >5% from baseline.

### Pitfall 2: Synchronous Observability Adding Latency

**Symptom:** Adding instrumentation increases p50 latency by 200-400ms.

**Root cause:** Span export is synchronous (HTTP call to observability backend on every request).

**Fix:** Use `BatchSpanProcessor` (OTel SDK default) with async background export. Set flush interval to 2-5 seconds. Buffer up to 2,048 spans in memory before flushing.

### Pitfall 3: Trace Context Lost Across Async Boundaries

**Symptom:** Individual spans appear in dashboards but cannot be linked into a coherent trace.

**Root cause:** Python `contextvars` do not propagate automatically to `asyncio.create_task()`.

**Fix:** `asyncio.create_task(coro(), context=contextvars.copy_context())`. For Celery: serialize trace context into task kwargs, restore at consumer start.

### Pitfall 4: LLM-as-Judge Sycophancy / Length Bias

**Symptom:** Judge gives high scores to long, fluent responses that are factually wrong.

**Root cause:** Judge model trained to prefer well-written text over factual accuracy.

**Fix:** Test length bias (correlation between score and response length must be <0.20). Use a factual grounding rubric. Use cross-provider judging (different provider for judge than for service).

### Pitfall 5: Alert Fatigue

**Symptom:** On-call team ignores 80% of alerts.

**Root cause:** Single-point metric violations trigger alerts; no hysteresis.

**Fix:** Use 5-minute rolling averages for latency, 1-hour rolling for quality. Require 3 consecutive window breaches before alerting. Use three tiers: INFO (Slack), WARNING (Slack thread), CRITICAL (PagerDuty).

### Pitfall 6: Agent Tool Call Failures Not Surfaced

**Symptom:** Agent completes 95% of tasks but 5% silently fail mid-loop.

**Root cause:** Tool call parsing errors or hallucinated function names do not raise HTTP errors.

**Fix:** Instrument every tool call with its own span. Set `span.status = "error"` on any failure. Track `tool_call_success_rate` as a separate metric with its own SLO.

---

## 2026 State of the Art

> *Snapshot as of mid-2026.*

**OpenTelemetry GenAI Semantic Conventions (GA):** v1.0 shipped in early 2026 -- standardized attribute keys for LLM spans across all providers. LangSmith, Langfuse, Phoenix, and Datadog all ingest OTel GenAI spans natively. Streaming spans now carry first-token timestamps as OTel events.

**Automated Root Cause Analysis:** Langfuse, Arize Phoenix, and Datadog LLM Observability now offer AI-powered RCA -- when a quality regression is detected, the system auto-clusters failing traces, identifies common patterns, and generates a natural-language incident summary.

**Continuous Real-Time Quality Monitoring:** Stream all requests through a low-latency judge (fine-tuned 7B model, <100ms per response) for sub-second quality monitoring lag. No more 5-10 minute batch eval delays.

**AI-Native APM:** Datadog LLM Observability integrates natively with OpenAI, Anthropic, LangChain. Dynatrace Davis CoPilot correlates LLM quality regressions with infrastructure events (GPU memory pressure, model version changes).

**Langfuse v3 / Arize Phoenix 5.x:** Langfuse v3 adds real-time quality dashboards, automatic LLM-as-judge scoring at ingest time, and A/B prompt comparison. Phoenix 5.x adds one-line instrumentation for major frameworks, evals-as-code with pre-built rubrics.

---

## Hands-On Exercise

### Exercise 1: Instrument a RAG Pipeline with Langfuse

```python
# pip install langfuse
from langfuse.decorators import observe, langfuse_context

@observe()
def retrieve(query: str) -> list[str]:
    chunks = your_vector_search(query)
    langfuse_context.update_current_observation(
        metadata={"n_results": len(chunks), "top_score": 0.91}
    )
    return chunks

@observe()
def generate(query: str, context: list[str]) -> str:
    return your_llm_call(query, context)

@observe(name="rag_pipeline")
def rag(query: str) -> str:
    return generate(query, retrieve(query))
```

Run 50 test queries. Verify in the Langfuse dashboard: trace hierarchy, latency per span, token counts, cost per request. Add quality scores: `langfuse_context.score_current_trace(name="quality", value=0.9)`.

### Exercise 2: Build a Live Quality Dashboard

1. Set up `OnlineEvalSampler` (from code section) at 10% sample rate.
2. Run your RAG pipeline over 200 domain-specific queries.
3. Store results in SQLite: `(timestamp, feature, model, query_hash, overall_score, faithfulness, relevance)`.
4. Build a rolling 7-day mean quality chart with 95% CI bands. Add alert lines at 0.75 (warning) and 0.65 (critical). What fraction of responses fall below 0.75?

### Exercise 3: CUSUM Regression Detection and Tuning

1. Generate 1,000 synthetic quality scores from N(0.85, 0.05) (baseline).
2. At index 500, inject shift to N(0.75, 0.06) (10 percentage-point quality drop).
3. Run `CUSUMDetector` across (k, h) combinations: k in {0.3, 0.5, 0.7}, h in {3, 5, 8}.
4. Measure detection delay and false alarm count for each combination.
5. Plot the Pareto frontier. Choose the (k, h) that detects within 30 steps with fewer than 2 false alarms in the first 500 baseline observations.
6. What is the ARL0 (average run length under no shift) for your chosen parameters?

---

## Further Reading

- **Hidden Technical Debt in Machine Learning Systems** -- Sculley et al. (2015). NeurIPS. The foundational paper on ML system complexity.
- **OpenTelemetry GenAI Semantic Conventions** (2025/2026). [opentelemetry.io/docs/specs/semconv/gen-ai/](https://opentelemetry.io/docs/specs/semconv/gen-ai/). Standard attribute schema for all LLM instrumentation.
- **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena** -- Zheng et al. (2023). NeurIPS. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685). LLM-as-judge methodology and bias analysis.
- **RAGAS: Automated Evaluation of Retrieval Augmented Generation** -- Es et al. (2023). [arXiv:2309.15217](https://arxiv.org/abs/2309.15217). Faithfulness and relevance metrics for RAG.
- **Google SRE Book, Chapters 6 and 7** -- Beyer et al. (2016). O'Reilly. [sre.google/sre-book](https://sre.google/sre-book/). SLO/error-budget framework directly applicable to LLM ops.
- **Statistical Process Control** -- Montgomery (2019). Statistical foundation for CUSUM and control charts.
- **Langfuse documentation** -- [langfuse.com/docs](https://langfuse.com/docs). Open-source LLM observability.
- **Arize Phoenix** -- [docs.arize.com/phoenix](https://docs.arize.com/phoenix). OTel-native LLM evals and observability.

---

## Related Topics

- [§7.1 Inference Optimization](01-inference-optimization.md) -- TTFT and decode throughput that observability measures
- [§7.2 Deployment Patterns & Cost](02-deployment-patterns.md) -- cost attribution drives the API vs self-host decision
- [§7.4 MLOps Fundamentals](04-mlops-fundamentals.md) -- CI/CD quality gates consuming observability signals
- [§7.6 LLM Gateways & Rate Limiting](06-llm-gateways-proxies-rate-limiting.md) -- the gateway as ideal centralized instrumentation point
- [§6.2 RAG Pipelines](../part-6-applied-llm-engineering/03-rag.md) -- multi-span traces for retrieve, rerank, and generate
- [§8.1 LLM Safety](../part-8-safety-frontier/01-safety-alignment-interpretability.md) -- safety monitoring as an observability layer
