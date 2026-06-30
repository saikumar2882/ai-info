# 4.7 Model Families & the mid-2026 Landscape

> [← Part 4 index](README.md) · [Course home](../README.md)

> ⚠️ **Snapshot warning.** Model versions and benchmarks change within weeks. Treat all version numbers and benchmark scores here as a mid-2026 snapshot. Always verify against primary sources: lab blogs, model cards, [LMArena](https://lmarena.ai), [Artificial Analysis](https://artificialanalysis.ai).

**TL;DR.** As of mid-2026, the LLM landscape divides into closed frontier API models (OpenAI GPT-5 family, Anthropic Claude 4.x, Google Gemini 3) and an increasingly capable open-weight ecosystem (Meta Llama 4, DeepSeek-V3/R1, Qwen 3, Mistral). Architecture has converged on Mixture-of-Experts at the frontier, reasoning models (RL-trained) for hard tasks, and native multimodality. Choosing a model is an engineering decision — route by task complexity, latency budget, cost, data-governance requirements, and your own evaluation on representative inputs.

---

## Definition

A **model family** is the collection of related large language model variants released by a single organization, sharing an underlying architecture and training approach but differing in parameter count, speed, cost, and context length. As of mid-2026, model families span closed API-only models (where weights are never released), open-weight downloadable models (weights available under various licenses), and specialized fine-tunes (code, vision, reasoning, RAG-optimized variants). Each family typically offers a tiered lineup: a flagship capability model, a balanced mid-tier, and a fast/cheap small model.

---

## Intuition

Think of model families like automobile manufacturers. Toyota has the Corolla (economy, reliable, cheap to run), the Camry (balanced), and the Lexus flagship (premium performance). Similarly, Anthropic has Haiku (fast, cheap), Sonnet (balanced), and Opus (highest capability). The engineering question is never "which brand is best" but rather "what is the right vehicle for this trip" — a cross-country move needs the truck (Opus for a complex multi-step agentic task), not the sports car (o3 reasoning mode for a simple question).

The key dimensions to reason about:

```
                      HIGH QUALITY
                           ▲
                    Opus 4 │ GPT-5
                    Claude  │
              Gemini 3 Pro  │
                            │
LOW COST ◄──────────────────┼──────────────────► HIGH COST
                            │
              Haiku │ Flash │ Mini
                    │       │
                           ▼
                       LOW QUALITY
```

Every engineering choice lives somewhere on this Pareto frontier. The goal is to find the cheapest model that meets your quality bar for a given task.

---

## The Math

### Scaling Laws

The Chinchilla scaling laws (Hoffmann et al., 2022) describe how loss scales with model size $N$ (parameters) and training data $D$ (tokens):

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

Where:
- $E$ is the irreducible entropy of the data distribution (theoretical minimum loss)
- $A, B$ are fitted constants
- $\alpha \approx 0.34$, $\beta \approx 0.28$ (empirically fitted)
- $N$ = number of non-embedding parameters
- $D$ = number of training tokens

**Chinchilla-optimal training:** For a fixed compute budget $C \approx 6ND$ FLOPs, the optimal allocation is:

$$
N_{\text{opt}} \propto C^{0.5}, \quad D_{\text{opt}} \propto C^{0.5}
$$

Which yields the famous rule of thumb: train for approximately $D \approx 20 \cdot N$ tokens for compute-optimal training. However, since inference is repeated billions of times while training happens once, it is often worth **over-training** smaller models well beyond Chinchilla-optimal — training a 7B model on 1T tokens instead of 140B tokens produces a cheaper-to-serve model with similar quality.

### Inference Cost Scaling

For a dense Transformer, the dominant inference cost is matrix multiplications in attention and FFN layers:

$$
\text{FLOPs per token} \approx 2N
$$

(Two FLOPs per parameter per token — one multiply, one add.) For a Mixture-of-Experts model:

$$
\text{FLOPs per token} \approx 2 N_{\text{active}}
$$

Where $N_{\text{active}}$ is the number of **active** parameters (those in the selected expert layers), not total parameters. This is why MoE models like Llama 4 Maverick (17B active / 400B total) have the inference cost of a 17B model while potentially holding knowledge of a 400B model.

**Practical cost formula (API pricing):**

$$
\text{Cost} = n_{\text{input}} \cdot p_{\text{in}} + n_{\text{output}} \cdot p_{\text{out}}
$$

Where $p_{\text{in}}, p_{\text{out}}$ are dollars per million tokens for input and output respectively. Output tokens cost roughly 3–5× more than input tokens because each one requires a full forward pass.

### Attention Context Cost

Standard attention has quadratic memory and compute in sequence length $n$:

$$
\text{Attention FLOPs} = O(n^2 \cdot d)
$$

$$
\text{KV cache memory} = 2 \cdot n \cdot d_{\text{model}} \cdot n_{\text{layers}} \cdot \text{bytes\_per\_element}
$$

For a 70B model with $d_{\text{model}} = 8192$, $n_{\text{layers}} = 80$, at 1M context in fp16:

$$
\text{KV memory} \approx 2 \times 10^6 \times 8192 \times 80 \times 2 \approx 2.6 \text{ TB}
$$

This is why long-context models use GQA (fewer KV heads), sliding window attention, or SSM/linear-attention hybrids to make 1M+ context tractable.

### LMArena Elo (Bradley-Terry Model)

LMArena's crowdsourced rankings use the Bradley-Terry model. Given two models $A$ and $B$ with Elo-like strength scores $R_A$ and $R_B$:

$$
P(A \text{ beats } B) = \frac{e^{R_A}}{e^{R_A} + e^{R_B}} = \frac{1}{1 + e^{R_B - R_A}}
$$

This is equivalent to a logistic regression over win/loss outcomes. The Elo update after a match where $A$ beats $B$:

$$
R_A \leftarrow R_A + K \cdot (1 - P(A \text{ beats } B))
$$
$$
R_B \leftarrow R_B - K \cdot (1 - P(A \text{ beats } B))
$$

Where $K$ is a learning rate constant. The key insight: a 100-point Elo gap means the stronger model wins ~64% of head-to-head comparisons. A 200-point gap means ~76% win rate.

---

## Code

```python
"""
model_router.py — Production model routing with cost tracking and retry logic.

This module demonstrates how to:
1. Build a cost/capability lookup table for mid-2026 model families
2. Route requests to the appropriate model based on task type and budget
3. Handle rate limits and retries with exponential backoff
4. Compare models programmatically

All prices are mid-2026 snapshots in USD per million tokens.
ALWAYS verify current prices at each provider's pricing page before production use.
"""

from __future__ import annotations

import time
import random
import logging
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class TaskType(Enum):
    """Coarse task categories that drive model selection."""
    CLASSIFICATION = "classification"      # Low complexity, high volume
    SUMMARIZATION = "summarization"        # Medium complexity
    RAG_ANSWER = "rag_answer"              # Needs grounding/citation
    CODE_GENERATION = "code_generation"   # Medium-high complexity
    AGENTIC = "agentic"                    # Multi-step, tool use
    REASONING = "reasoning"               # Math, logic, hard problems
    LONG_CONTEXT = "long_context"         # >32K tokens
    MULTILINGUAL = "multilingual"         # Non-English primary
    ON_DEVICE = "on_device"               # No API; local inference


@dataclass
class ModelSpec:
    """Specification for a single model variant."""
    model_id: str                      # API model identifier
    provider: str                      # "openai", "anthropic", "google", etc.
    family: str                        # "gpt-5", "claude-4", "llama-4", etc.
    tier: str                          # "flagship", "balanced", "fast"
    context_window: int                # Maximum tokens (input + output)
    price_per_m_input: float           # USD per million input tokens
    price_per_m_output: float          # USD per million output tokens
    open_weight: bool                  # True if weights are downloadable
    license: str                       # "proprietary", "llama", "mit", "apache2"
    notes: str = ""
    # Benchmark scores (mid-2026 snapshots, treat as approximate)
    swe_bench_verified: Optional[float] = None   # % on SWE-bench Verified
    mmlu_pro: Optional[float] = None             # MMLU-Pro accuracy
    lmarena_elo: Optional[int] = None            # LMArena Elo score


# ---------------------------------------------------------------------------
# Mid-2026 model registry (SNAPSHOT — verify before use in production)
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, ModelSpec] = {
    # -----------------------------------------------------------------------
    # OpenAI
    # -----------------------------------------------------------------------
    "gpt-5": ModelSpec(
        model_id="gpt-5",
        provider="openai",
        family="gpt-5",
        tier="flagship",
        context_window=128_000,
        price_per_m_input=10.0,
        price_per_m_output=30.0,
        open_weight=False,
        license="proprietary",
        notes="Unified fast+thinking system with internal routing",
        swe_bench_verified=72.0,   # approximate
        lmarena_elo=1380,
    ),
    "gpt-5-mini": ModelSpec(
        model_id="gpt-5-mini",
        provider="openai",
        family="gpt-5",
        tier="fast",
        context_window=128_000,
        price_per_m_input=0.40,
        price_per_m_output=1.60,
        open_weight=False,
        license="proprietary",
        notes="Optimized for high-volume, low-latency tasks",
    ),
    "o3": ModelSpec(
        model_id="o3",
        provider="openai",
        family="o-series",
        tier="reasoning",
        context_window=200_000,
        price_per_m_input=15.0,
        price_per_m_output=60.0,
        open_weight=False,
        license="proprietary",
        notes="RL-trained extended thinking; use for hard math/coding only",
        swe_bench_verified=71.7,
    ),
    # -----------------------------------------------------------------------
    # Anthropic
    # -----------------------------------------------------------------------
    "claude-opus-4-5": ModelSpec(
        model_id="claude-opus-4-5",
        provider="anthropic",
        family="claude-4",
        tier="flagship",
        context_window=200_000,
        price_per_m_input=5.0,
        price_per_m_output=25.0,
        open_weight=False,
        license="proprietary",
        notes="First model to surpass 80% on SWE-bench Verified (80.9%). "
              "Hybrid reasoning, ASL-3 safety. Strong agentic tasks.",
        swe_bench_verified=80.9,
        lmarena_elo=1370,
    ),
    "claude-sonnet-4": ModelSpec(
        model_id="claude-sonnet-4",
        provider="anthropic",
        family="claude-4",
        tier="balanced",
        context_window=200_000,
        price_per_m_input=1.50,
        price_per_m_output=7.50,
        open_weight=False,
        license="proprietary",
        notes="Best cost/quality ratio for most production tasks",
    ),
    "claude-haiku-4": ModelSpec(
        model_id="claude-haiku-4",
        provider="anthropic",
        family="claude-4",
        tier="fast",
        context_window=200_000,
        price_per_m_input=0.10,
        price_per_m_output=0.50,
        open_weight=False,
        license="proprietary",
        notes="Fastest, cheapest; classification, routing, extraction",
    ),
    # -----------------------------------------------------------------------
    # Google
    # -----------------------------------------------------------------------
    "gemini-3-pro": ModelSpec(
        model_id="gemini-2.0-pro",  # API ID may differ — check docs
        provider="google",
        family="gemini-3",
        tier="flagship",
        context_window=1_000_000,
        price_per_m_input=3.50,
        price_per_m_output=10.50,
        open_weight=False,
        license="proprietary",
        notes="Native multimodal (image/video/audio), 1M token context",
        swe_bench_verified=65.0,
    ),
    "gemini-3-flash": ModelSpec(
        model_id="gemini-2.0-flash",
        provider="google",
        family="gemini-3",
        tier="fast",
        context_window=1_000_000,
        price_per_m_input=0.10,
        price_per_m_output=0.40,
        open_weight=False,
        license="proprietary",
        notes="Very fast, still 1M context; great for long-context cheap tasks",
    ),
    # -----------------------------------------------------------------------
    # Meta Llama 4 (open-weight)
    # -----------------------------------------------------------------------
    "llama-4-scout": ModelSpec(
        model_id="meta-llama/Llama-4-Scout-17B-16E",
        provider="meta",
        family="llama-4",
        tier="efficient",
        context_window=10_000_000,
        price_per_m_input=0.0,   # self-hosted; cloud APIs vary
        price_per_m_output=0.0,
        open_weight=True,
        license="llama4",
        notes="17B active / 109B total, 128 experts, 10M token context, "
              "fits 1×H100 at int4. Natively multimodal.",
    ),
    "llama-4-maverick": ModelSpec(
        model_id="meta-llama/Llama-4-Maverick-17B-128E",
        provider="meta",
        family="llama-4",
        tier="flagship-open",
        context_window=1_000_000,
        price_per_m_input=0.0,
        price_per_m_output=0.0,
        open_weight=True,
        license="llama4",
        notes="17B active / 400B total, 128 experts. Rivals GPT-4-class.",
    ),
    # -----------------------------------------------------------------------
    # DeepSeek (open-weight, MIT)
    # -----------------------------------------------------------------------
    "deepseek-v3": ModelSpec(
        model_id="deepseek-ai/DeepSeek-V3",
        provider="deepseek",
        family="deepseek",
        tier="flagship-open",
        context_window=128_000,
        price_per_m_input=0.0,
        price_per_m_output=0.0,
        open_weight=True,
        license="mit",
        notes="671B total / 37B active MoE. MIT license. Training cost ~$5.5M. "
              "MLA for KV cache compression.",
    ),
    "deepseek-r1": ModelSpec(
        model_id="deepseek-ai/DeepSeek-R1",
        provider="deepseek",
        family="deepseek",
        tier="reasoning-open",
        context_window=128_000,
        price_per_m_input=0.0,
        price_per_m_output=0.0,
        open_weight=True,
        license="mit",
        notes="RL-trained reasoning model. Matches o1 on math/coding. MIT license.",
    ),
    # -----------------------------------------------------------------------
    # Mistral (open-weight)
    # -----------------------------------------------------------------------
    "mixtral-8x22b": ModelSpec(
        model_id="mistralai/Mixtral-8x22B-Instruct-v0.1",
        provider="mistral",
        family="mixtral",
        tier="balanced-open",
        context_window=65_536,
        price_per_m_input=0.0,
        price_per_m_output=0.0,
        open_weight=True,
        license="apache2",
        notes="GQA + MoE. Strong European data governance.",
    ),
    # -----------------------------------------------------------------------
    # Qwen (open-weight)
    # -----------------------------------------------------------------------
    "qwen3-235b-moe": ModelSpec(
        model_id="Qwen/Qwen3-235B-A22B",
        provider="alibaba",
        family="qwen3",
        tier="flagship-open",
        context_window=128_000,
        price_per_m_input=0.0,
        price_per_m_output=0.0,
        open_weight=True,
        license="apache2",
        notes="235B total / 22B active MoE. Best multilingual open model.",
    ),
    "qwen3-0.5b": ModelSpec(
        model_id="Qwen/Qwen3-0.5B",
        provider="alibaba",
        family="qwen3",
        tier="on-device",
        context_window=32_768,
        price_per_m_input=0.0,
        price_per_m_output=0.0,
        open_weight=True,
        license="apache2",
        notes="On-device; fits on phones/edge hardware",
    ),
    # -----------------------------------------------------------------------
    # Phi-4 (Microsoft, open-weight)
    # -----------------------------------------------------------------------
    "phi-4": ModelSpec(
        model_id="microsoft/phi-4",
        provider="microsoft",
        family="phi",
        tier="efficient",
        context_window=16_384,
        price_per_m_input=0.0,
        price_per_m_output=0.0,
        open_weight=True,
        license="mit",
        notes="<14B params but punches above weight on reasoning. Good for edge.",
    ),
    # -----------------------------------------------------------------------
    # Gemma 3 (Google, open-weight)
    # -----------------------------------------------------------------------
    "gemma3-27b": ModelSpec(
        model_id="google/gemma-3-27b-it",
        provider="google",
        family="gemma3",
        tier="balanced-open",
        context_window=128_000,
        price_per_m_input=0.0,
        price_per_m_output=0.0,
        open_weight=True,
        license="apache2",
        notes="Efficient, Apache 2.0. Good baseline for fine-tuning.",
    ),
    # -----------------------------------------------------------------------
    # Cohere Command R+
    # -----------------------------------------------------------------------
    "command-r-plus": ModelSpec(
        model_id="command-r-plus",
        provider="cohere",
        family="command-r",
        tier="rag-specialized",
        context_window=128_000,
        price_per_m_input=2.50,
        price_per_m_output=10.0,
        open_weight=False,
        license="proprietary",
        notes="RAG-optimized with citation grounding. Best for retrieval tasks.",
    ),
}


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------

# Maps task types to ordered list of preferred model IDs
TASK_ROUTING: dict[TaskType, list[str]] = {
    TaskType.CLASSIFICATION:   ["claude-haiku-4", "gpt-5-mini", "gemini-3-flash"],
    TaskType.SUMMARIZATION:    ["claude-sonnet-4", "gpt-5-mini", "gemini-3-flash"],
    TaskType.RAG_ANSWER:       ["command-r-plus", "claude-sonnet-4", "gemini-3-flash"],
    TaskType.CODE_GENERATION:  ["claude-opus-4-5", "gpt-5", "deepseek-r1"],
    TaskType.AGENTIC:          ["claude-opus-4-5", "gpt-5", "llama-4-maverick"],
    TaskType.REASONING:        ["o3", "deepseek-r1", "claude-opus-4-5"],
    TaskType.LONG_CONTEXT:     ["llama-4-scout", "gemini-3-pro", "gemini-3-flash"],
    TaskType.MULTILINGUAL:     ["qwen3-235b-moe", "gemini-3-pro", "claude-sonnet-4"],
    TaskType.ON_DEVICE:        ["qwen3-0.5b", "phi-4", "gemma3-27b"],
}


def route_model(
    task: TaskType,
    max_cost_per_m_output: float = 30.0,
    require_open_weight: bool = False,
    min_context_window: int = 0,
) -> Optional[ModelSpec]:
    """
    Select the best model for a task given budget and constraints.

    Args:
        task: The type of task to perform.
        max_cost_per_m_output: Maximum acceptable output price (USD per million tokens).
        require_open_weight: If True, only return open-weight models.
        min_context_window: Minimum required context window in tokens.

    Returns:
        The best matching ModelSpec, or None if no model meets constraints.

    Example:
        >>> spec = route_model(TaskType.AGENTIC, max_cost_per_m_output=10.0)
        >>> print(spec.model_id)
        claude-sonnet-4
    """
    candidates = TASK_ROUTING.get(task, [])

    for model_id in candidates:
        spec = MODEL_REGISTRY.get(model_id)
        if spec is None:
            continue
        if require_open_weight and not spec.open_weight:
            continue
        if spec.price_per_m_output > max_cost_per_m_output:
            continue
        if spec.context_window < min_context_window:
            continue
        return spec

    logger.warning("No model found for task=%s with given constraints", task)
    return None


def estimate_cost(
    model_id: str,
    n_input_tokens: int,
    n_output_tokens: int,
) -> float:
    """
    Estimate the dollar cost of a single API call.

    Args:
        model_id: Key in MODEL_REGISTRY.
        n_input_tokens: Number of input/prompt tokens.
        n_output_tokens: Number of generated output tokens.

    Returns:
        Estimated cost in USD.
    """
    spec = MODEL_REGISTRY.get(model_id)
    if spec is None:
        raise ValueError(f"Unknown model: {model_id!r}")

    cost = (
        (n_input_tokens / 1_000_000) * spec.price_per_m_input
        + (n_output_tokens / 1_000_000) * spec.price_per_m_output
    )
    return cost


# ---------------------------------------------------------------------------
# Retry logic with exponential backoff
# ---------------------------------------------------------------------------

class RateLimitError(Exception):
    """Raised when the API returns a 429 or rate-limit response."""


def call_with_retry(
    api_fn,
    *args,
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    **kwargs,
):
    """
    Call an API function with exponential backoff on rate limit errors.

    The delay schedule is:
        delay_i = min(base_delay * 2^i, max_delay) + uniform(0, base_delay) * jitter

    Args:
        api_fn: Callable that may raise RateLimitError.
        max_retries: Maximum number of retry attempts.
        base_delay: Initial delay in seconds.
        max_delay: Cap on delay in seconds.
        jitter: Add random jitter to avoid thundering-herd.
        *args, **kwargs: Passed to api_fn.

    Returns:
        The return value of api_fn on success.

    Raises:
        RateLimitError: If all retries are exhausted.
        Any other exception from api_fn is re-raised immediately.
    """
    for attempt in range(max_retries + 1):
        try:
            return api_fn(*args, **kwargs)
        except RateLimitError as exc:
            if attempt == max_retries:
                logger.error("Rate limit: exhausted %d retries", max_retries)
                raise
            delay = min(base_delay * (2 ** attempt), max_delay)
            if jitter:
                delay += random.uniform(0, base_delay)
            logger.warning(
                "Rate limit hit (attempt %d/%d), retrying in %.1fs",
                attempt + 1, max_retries, delay,
            )
            time.sleep(delay)


# ---------------------------------------------------------------------------
# Benchmark comparison table
# ---------------------------------------------------------------------------

def print_benchmark_table(
    model_ids: list[str] | None = None,
    sort_by: str = "lmarena_elo",
) -> None:
    """
    Print a formatted comparison table of model benchmarks and costs.

    Args:
        model_ids: List of model IDs to include. If None, includes all models
                   that have benchmark data.
        sort_by: Attribute of ModelSpec to sort by (descending).
    """
    if model_ids is None:
        models = [
            s for s in MODEL_REGISTRY.values()
            if getattr(s, sort_by, None) is not None
        ]
    else:
        models = [MODEL_REGISTRY[mid] for mid in model_ids if mid in MODEL_REGISTRY]

    # Sort descending by sort_by field (None treated as -inf)
    models.sort(key=lambda s: getattr(s, sort_by) or -1, reverse=True)

    # Header
    header = (
        f"{'Model':<35} {'Provider':<12} {'OW':>3} "
        f"{'$/M in':>7} {'$/M out':>8} "
        f"{'SWE-bench':>10} {'LMArena':>8} {'CTX (K)':>8}"
    )
    print(header)
    print("-" * len(header))

    for s in models:
        ow = "Y" if s.open_weight else "N"
        swe = f"{s.swe_bench_verified:.1f}%" if s.swe_bench_verified else "—"
        elo = str(s.lmarena_elo) if s.lmarena_elo else "—"
        ctx = f"{s.context_window // 1000}K"
        pin = f"${s.price_per_m_input:.2f}" if s.price_per_m_input > 0 else "self"
        pout = f"${s.price_per_m_output:.2f}" if s.price_per_m_output > 0 else "self"
        print(
            f"{s.model_id:<35} {s.provider:<12} {ow:>3} "
            f"{pin:>7} {pout:>8} "
            f"{swe:>10} {elo:>8} {ctx:>8}"
        )


# ---------------------------------------------------------------------------
# Pareto frontier analysis
# ---------------------------------------------------------------------------

def find_pareto_frontier(
    model_ids: list[str],
    quality_attr: str = "lmarena_elo",
    cost_attr: str = "price_per_m_output",
) -> list[ModelSpec]:
    """
    Find the Pareto-optimal set of models (maximize quality, minimize cost).

    A model is Pareto-optimal if no other model is both cheaper AND better quality.

    Args:
        model_ids: Models to consider.
        quality_attr: Higher is better (e.g., lmarena_elo).
        cost_attr: Lower is better (e.g., price_per_m_output).

    Returns:
        List of Pareto-optimal ModelSpec objects, sorted by cost ascending.
    """
    candidates = []
    for mid in model_ids:
        s = MODEL_REGISTRY.get(mid)
        if s is None:
            continue
        q = getattr(s, quality_attr, None)
        c = getattr(s, cost_attr, None)
        if q is not None and c is not None:
            candidates.append((c, q, s))

    # Sort by cost ascending
    candidates.sort(key=lambda x: x[0])

    pareto = []
    best_quality = -float("inf")
    for cost, quality, spec in candidates:
        if quality > best_quality:
            pareto.append(spec)
            best_quality = quality

    return pareto


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Model Registry Benchmark Table ===\n")
    print_benchmark_table()

    print("\n=== Pareto Frontier (quality vs. output cost) ===\n")
    frontier = find_pareto_frontier(
        list(MODEL_REGISTRY.keys()),
        quality_attr="lmarena_elo",
        cost_attr="price_per_m_output",
    )
    for s in frontier:
        print(f"  {s.model_id:<35}  elo={s.lmarena_elo}  ${s.price_per_m_output:.2f}/M out")

    print("\n=== Task Routing Examples ===\n")
    for task in TaskType:
        spec = route_model(task)
        if spec:
            print(f"  {task.value:<20} → {spec.model_id}")

    print("\n=== Cost Estimates ===\n")
    # 1000 input tokens, 500 output tokens
    for mid in ["claude-opus-4-5", "claude-sonnet-4", "claude-haiku-4"]:
        c = estimate_cost(mid, n_input_tokens=1000, n_output_tokens=500)
        print(f"  {mid:<30}  ${c:.6f} per call (1K in, 500 out)")
```

---

## Diagrams

![LLM Families Overview — closed vs open-weight, capability tiers](../../assets/llm_overview.svg)

The diagram (when rendered) shows:
- **Y-axis**: Approximate capability (LMArena Elo)
- **X-axis**: Cost per million output tokens (log scale)
- **Closed models** (filled circles): GPT-5, Claude Opus, Gemini 3 Pro in the upper right; Haiku/Flash/Mini in the lower left
- **Open-weight models** (hollow circles): Llama 4 Maverick, DeepSeek-V3, Qwen 3 MoE clustered in the middle
- **Pareto frontier**: A curve through the cheapest model at each quality level

---

## Engineer's Model Routing Guide

| Use Case | Recommended | Why |
|---|---|---|
| Best coding / agentic tasks | Claude Opus 4.5, GPT-5 | Highest SWE-bench scores; best tool-use reliability |
| Long context (>100K tokens) | Llama 4 Scout, Gemini 3 Pro | 1M–10M token context windows |
| Self-hosted / data control | Llama 4 Maverick, DeepSeek-V3, Qwen 3 MoE | Open weights under permissive licenses |
| Cost-sensitive production (classification, routing) | Claude Haiku, GPT-5-mini, Gemini Flash | <$0.50/M output; sub-100ms latency |
| Hard reasoning / math | GPT-5 thinking mode, DeepSeek-R1, o3 | RL-trained extended thinking |
| Multilingual (non-English primary) | Qwen 3, Gemini 3 | Broadest language coverage |
| On-device / edge | Phi-4, Gemma 3 2B, Qwen 3 0.5B | <14B params; runs on consumer hardware |
| RAG with citation grounding | Command R+, Gemini 3 Flash | Built-in grounding and citation format |
| European data residency | Mistral Large 2 (EU cloud), Gemini 3 (EU region) | GDPR-compliant hosting options |

---

## Best Practices & How to Improve

**1. Benchmark routing, not brand loyalty.**
Use [LMArena](https://lmarena.ai) for subjective quality/preference comparisons and [Artificial Analysis](https://artificialanalysis.ai) for objective speed, throughput, and cost metrics. Neither alone is sufficient. LMArena measures what humans prefer; Artificial Analysis measures what is fast and cheap. You need both axes.

**2. Build a cost-tiered routing layer.**
A common production pattern is three tiers:
- **Tier 1 (classification/routing):** Haiku / GPT-5-mini / Gemini Flash — $0.10–$0.40/M input. Use for intent detection, triage, format classification.
- **Tier 2 (generation):** Sonnet / GPT-5 / Gemini Pro — $1.50–$10/M input. Use for drafting, Q&A, summarization.
- **Tier 3 (hard tasks):** Opus / GPT-5 reasoning / o3 — $5–$60/M input. Only escalate when Tier 2 fails or the task type demands it (agentic, novel code, hard reasoning).

Tier 1 handles 60–80% of traffic at <5% of cost. Route aggressively.

**3. Avoid vendor lock-in with an abstraction layer.**
Use [LiteLLM](https://github.com/BerriAI/litellm) or a similar abstraction to keep your application code model-agnostic:
```python
import litellm
response = litellm.completion(
    model="anthropic/claude-haiku-4",  # or "openai/gpt-5-mini"
    messages=[{"role": "user", "content": "Hello"}]
)
```
Switching providers then requires only changing the model string, not rewriting API calls.

**4. Evaluate on YOUR data, not public benchmarks.**
Public benchmarks (MMLU, SWE-bench, HumanEval) measure performance on fixed test sets that frontier labs actively optimize against. Your task may involve a domain, style, or failure mode not covered. Always hold out a test set from your production distribution and run evals before deploying any new model version.

**5. Respect latency budgets.**
- Claude Haiku / GPT-5-mini: first-token latency ~300–600ms
- Claude Sonnet / Gemini Flash: ~500ms–1.5s
- Claude Opus / GPT-5 flagship: ~1–5s
- o3 / Reasoning modes: ~10–120s (full thinking)

Reasoning models can spend 10–120 seconds generating internal chain-of-thought before their first output token. Never use them in user-facing synchronous flows without a streaming UI.

**6. Context window cost is not free.**
Models charge for the full context on every call. A 200K-token context call costs as much as 200K input tokens even if your prompt is only 1K tokens and you're using a cached system prompt. Use prompt caching (Anthropic's cache-control, OpenAI's prompt caching) to amortize costs for repeated system prompts.

**7. For MoE models, watch KV cache memory.**
MoE models like Llama 4 Scout are cheap per FLOPs but have large total weight footprints. When self-hosting, ensure you have enough GPU memory for the full weight tensor even though only a fraction is active per token.

---

## Common Pitfalls & Debugging

**Pitfall 1: Trusting a single benchmark.**
SWE-bench Verified tests software engineering on GitHub issues. HumanEval tests code completion. MMLU tests multiple-choice knowledge. A model that scores highest on SWE-bench may not be best for your document summarization pipeline. Always run task-specific evals on your data.

**Pitfall 2: Forgetting that context costs accumulate.**
If you load a 100K-token document into every call and you make 10,000 calls per day, that is 1 billion input tokens per day at prompt prices — even if your question is 10 tokens. Solution: use RAG to retrieve only the relevant chunks, or use prompt caching so repeated prefixes are charged at the discounted cache read rate.

**Pitfall 3: Using reasoning models for simple tasks.**
DeepSeek-R1 and o3 with extended thinking can take 30–120 seconds and cost 10–50× more than a standard model call for simple tasks. They are intended for problems where a standard model demonstrably fails. Use a cheaper model first; escalate only on failure.

**Pitfall 4: Model version drift.**
`gpt-4o` pointed to different model versions over time without notice. Always pin to specific versioned model IDs in production (e.g., `gpt-4o-2024-08-06`) and have a testing pipeline to verify behavior before updating the pin.

**Pitfall 5: Ignoring output format reliability.**
Different models have different reliability for structured output (JSON mode, tool calls, XML schemas). Claude tends to be more reliable for long-form structured output; GPT-5 has native function-calling. Test your schema compliance rate across providers before committing.

**Pitfall 6: Over-estimating open-weight parity.**
Open-weight models have caught up dramatically but still typically trail frontier closed models by 5–15 Elo points on broad benchmarks, and more on hard agentic tasks. For internal tooling and cost-sensitive pipelines they are excellent. For customer-facing high-stakes tasks, verify the gap on your eval set.

---

## 2026 State of the Art

**MoE is the dominant frontier architecture.** GPT-5, Llama 4, Mixtral, DeepSeek-V3, and Qwen 3 MoE all use Mixture-of-Experts to decouple parameter count (knowledge capacity) from inference FLOPs (cost). A 400B MoE model with 17B active parameters costs less to run than a 30B dense model while potentially retaining more world knowledge.

**Reasoning models (RL-trained) are the default for hard tasks.** The o-series, DeepSeek-R1, and Claude's hybrid reasoning mode all use reinforcement learning to train extended chain-of-thought. This has become the standard approach for math olympiad problems, competitive programming, and novel software engineering tasks. The key tradeoff: much higher quality on hard tasks, much higher latency and cost.

**Native multimodality is standard.** Llama 4, Gemini 3, and GPT-5 handle image, video, and audio natively within the same model. Vision-language models (CLIP + LLM) are giving way to end-to-end trained architectures.

**Context windows at 1M–10M tokens.** The "retrieve vs. stuff-in-context" tradeoff has shifted. For many workloads it is now viable to put an entire codebase or document library directly into context. The economics depend heavily on caching and your provider's long-context pricing.

**Open-weight models have closed the capability gap.** DeepSeek-V3's MIT-licensed 671B MoE, trained for ~$5.5M, performs comparably to models that cost hundreds of millions to train. This has accelerated the democratization of LLM capability and changed the competitive dynamics of the industry.

**Inference efficiency dominates research.** Speculative decoding, continuous batching, PagedAttention (vLLM), and quantization (GPTQ, AWQ, GGUF) are mature production techniques. The next frontier is hardware co-design (custom attention kernels for specific GPU architectures) and further MoE routing optimization.

---

## Hands-On Exercise

**Exercise 1 — Build a model router (core skill).**
Extend the `route_model` function above to support:
- A "fallback chain": if the primary model returns an error, try the next in the preference list
- A "complexity estimator": a simple heuristic (prompt length, presence of code, number of reasoning steps requested) that maps to TaskType automatically
- Cost logging: after each call, log the actual token counts and dollar cost to a SQLite database

**Exercise 2 — Head-to-head comparison (3 models).**
Run the same 10 prompts (a mix of creative, factual, coding, and reasoning tasks) through three models — e.g., GPT-4o-mini via OpenAI API, Claude Haiku via Anthropic API, and a local Llama 3 via [Ollama](https://ollama.ai). For each:
- Record: first-token latency, total latency, input tokens, output tokens, dollar cost
- Score output quality on a 1–5 scale manually (or use a larger model as a judge)
- Plot quality vs. cost on a scatter plot

**Exercise 3 — Pareto frontier visualization.**
Scrape or download the latest data from [Artificial Analysis](https://artificialanalysis.ai) (they provide a public JSON endpoint). Build a matplotlib scatter plot with:
- X-axis: output price ($/M tokens, log scale)
- Y-axis: quality index or LMArena Elo
- Each model as a labeled point
- A line connecting the Pareto-optimal models
- Color coding by provider family

---

## Further Reading

- Hoffmann et al. 2022 — "Training Compute-Optimal Large Language Models (Chinchilla)" — [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- DeepSeek-AI 2024 — "DeepSeek-V3 Technical Report" — [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI 2025 — "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning" — [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- Meta AI 2025 — "Llama 4 Technical Report" — [ai.meta.com/research/publications/](https://ai.meta.com/research/publications/)
- Kaplan et al. 2020 (OpenAI) — "Scaling Laws for Neural Language Models" — [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) (original scaling laws)
- [LMArena](https://lmarena.ai) — crowdsourced Elo rankings updated continuously
- [Artificial Analysis](https://artificialanalysis.ai) — independent, reproducible benchmarking of speed, throughput, cost, and quality
- Each lab's model cards: [platform.openai.com](https://platform.openai.com), [docs.anthropic.com](https://docs.anthropic.com), [ai.google.dev](https://ai.google.dev)

---

## Related Topics

- [← 4.6 Modern Architectural Improvements](06-modern-architectural-improvements.md) — GQA, FlashAttention, RMSNorm, SwiGLU, MoE
- [→ 4.8 State-Space Models & Mamba](08-state-space-models-mamba.md) — O(n) alternatives to attention
- [Part 5 — Training & Alignment](../part-5-training-alignment/README.md) — how these models are trained and fine-tuned
- [Part 6 — Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — RAG, agents, tool use in production
- [Part 7 — Production LLMOps](../part-7-production-llmops/README.md) — deployment, monitoring, cost management
