# 5.1 Pretraining & Scaling Laws

> [← Part 5 index](README.md) · [Course home](../README.md)

**TL;DR.** Pretraining is the phase where a Transformer consumes hundreds of billions to trillions of tokens from raw internet text, books, code, and math and learns to predict the next token — acquiring world knowledge, syntax, and emergent reasoning as a byproduct. The quality and quantity of both model parameters $N$ and training tokens $D$ jointly determine the final loss, and the Chinchilla scaling laws give the precise power-law that lets practitioners derive the compute-optimal ($N^*, D^*$) pair for any fixed FLOP budget $C$. Post-Chinchilla practice has shifted toward deliberate "overtraining" — running beyond the compute-optimal point to produce smaller, cheaper-to-serve models — creating a new generation of inference-cost-aware recipes exemplified by Llama 3 (8B/70B on ~15T tokens). Data curation, not just scale, is increasingly the dominant lever as practitioners exhaust naturally occurring high-quality text.

---

## Definition

**Pretraining** is the process of minimising the autoregressive language-modelling objective over a large corpus $\mathcal{D}$ of token sequences:

$$\mathcal{L}_{\text{LM}}(\theta) = -\frac{1}{|\mathcal{D}|} \sum_{(x_1, \ldots, x_T) \in \mathcal{D}} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_1, \ldots, x_{t-1})$$

The result is a *foundation model* or *base model* — a general-purpose distribution over token sequences that has no explicit notion of instructions or conversation, but encodes a rich prior over language and knowledge that can be adapted cheaply via fine-tuning.

**Scaling laws** are empirical power-law relationships between model size $N$ (number of non-embedding parameters), training tokens $D$, compute budget $C$ (FLOPs), and the resulting validation cross-entropy loss $L$. They enable practitioners to predict in advance the loss achievable at a given budget, and to allocate that budget optimally.

---

## Intuition

Imagine filling a library. The *size of the library* (number of shelves, i.e., parameters) determines how much knowledge it can hold. The *number of books you read* (training tokens) determines how well those shelves are filled. If you build an enormous library but only read a handful of books, most shelves sit empty — the model is *undertrained*. If you read millions of books but have only a broom cupboard, you are forced to compress and forget — the model is *undercapacitated*.

Scaling laws say there is a sweet spot: for every dollar of compute, there is an optimal (library size, number of books) pairing. Chinchilla's key insight was that the 2020 Kaplan models were mostly *undertrained* — they scaled parameters faster than tokens, leaving capacity on the table. Chinchilla showed that the ratio should be roughly **20 tokens per parameter**.

The post-2022 twist is *inference-aware* training: serving a large model at production scale is expensive. So you deliberately train a *smaller* model on *far more* tokens than Chinchilla recommends — accepting a slightly worse loss for the pleasure of a model that fits in one GPU rack and answers queries 5× cheaper. Llama 3 (8B) trained on 15T tokens is the canonical example: ~1,875 tokens/param, 94× the Chinchilla ratio.

---

## The Math

### 5.1.1 Pretraining Objective

For a sequence $\mathbf{x} = (x_1, x_2, \ldots, x_T)$ with each $x_t \in \mathcal{V}$ (vocabulary), the model parameterised by $\theta$ defines:

$$p_\theta(\mathbf{x}) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})$$

The per-token cross-entropy loss for a single sequence is:

$$\ell(\mathbf{x}; \theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

Over a dataset of $M$ sequences:

$$\mathcal{L}(\theta) = \frac{1}{M} \sum_{i=1}^{M} \ell(\mathbf{x}^{(i)}; \theta)$$

The lower bound on $\mathcal{L}$ is the *entropy* of the true data distribution $\mathcal{H}[p_{\text{data}}]$, which is the irreducible loss $E$. A perfect model would achieve exactly $E$; real models add two reducible components: one from finite parameter count, one from finite data.

### 5.1.2 Kaplan et al. 2020 Power Laws

Kaplan et al. identified separate power laws holding all other variables fixed:

**Parameters only** (with unlimited data):

$$L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N}, \quad \alpha_N \approx 0.076, \quad N_c \approx 8.8 \times 10^{13}$$

**Tokens only** (with an arbitrarily large model):

$$L(D) = \left(\frac{D_c}{D}\right)^{\alpha_D}, \quad \alpha_D \approx 0.095, \quad D_c \approx 5.4 \times 10^{13}$$

**Compute** $C \approx 6ND$ (FLOPs for dense Transformer forward + backward, ignoring attention's $O(T^2)$ term):

$$L(C) = \left(\frac{C_c}{C}\right)^{\alpha_C}, \quad \alpha_C \approx 0.050$$

The Kaplan conclusion: given a fixed compute budget, *scale parameters faster than data* — a ratio of roughly $N \propto C^{0.73}$ was suggested.

### 5.1.3 Chinchilla 2022 — Full Derivation

Hoffmann et al. proposed the joint loss model:

$$\boxed{L(N, D) = \frac{A}{N^\alpha} + \frac{B}{D^\beta} + E}$$

where:

| Symbol | Meaning | Chinchilla fit value |
|--------|---------|---------------------|
| $N$ | Number of non-embedding parameters | — |
| $D$ | Training tokens | — |
| $A$ | Coefficient for parameter term | $406.4$ |
| $\alpha$ | Exponent for parameter term | $0.3406$ |
| $B$ | Coefficient for data term | $410.7$ |
| $\beta$ | Exponent for data term | $0.2849$ |
| $E$ | Irreducible entropy of the data | $1.693$ (nats) |

The $E$ term is the theoretical minimum loss achievable with any model on this corpus.

**Compute budget constraint.** For a dense Transformer, the dominant FLOPs per training step are:

$$C \approx 6ND$$

(factor 2 for forward, factor 4 for backward — each weight touched once in forward, twice in backward due to input gradient and weight gradient; the 6 comes from the matrix-multiply structure). This ignores attention's $O(T^2 d)$ cost, which is dominated by $O(Nd)$ for long sequences.

**Optimisation.** We minimise $L(N, D)$ subject to $C = 6ND$:

Form the Lagrangian:

$$\mathcal{F}(N, D, \lambda) = \frac{A}{N^\alpha} + \frac{B}{D^\beta} + E + \lambda(6ND - C)$$

First-order conditions:

$$\frac{\partial \mathcal{F}}{\partial N} = -\frac{A \alpha}{N^{\alpha+1}} + 6\lambda D = 0 \tag{1}$$

$$\frac{\partial \mathcal{F}}{\partial D} = -\frac{B \beta}{D^{\beta+1}} + 6\lambda N = 0 \tag{2}$$

Divide (1) by (2):

$$\frac{A \alpha}{N^{\alpha+1}} \cdot \frac{D^{\beta+1}}{B \beta} = \frac{D}{N}$$

$$\frac{A \alpha}{B \beta} \cdot \frac{D^{\beta}}{N^{\alpha}} = 1$$

$$D^{\beta} = \frac{B \beta}{A \alpha} N^{\alpha}$$

$$D = \left(\frac{B \beta}{A \alpha}\right)^{1/\beta} N^{\alpha/\beta}$$

Substituting the Chinchilla constants:

$$\frac{B\beta}{A\alpha} = \frac{410.7 \times 0.2849}{406.4 \times 0.3406} \approx 0.849$$

$$D^* \approx 0.849^{1/0.2849} \cdot N^{0.3406/0.2849} \approx 0.849^{3.51} \cdot N^{1.196}$$

For the simplified rule of thumb (linearising around the regime of practical models):

$$\boxed{D^* \approx 20 \cdot N^*}$$

This "20 tokens per parameter" is a linearisation valid for models between 1B and 500B parameters. The exact ratio shifts slightly: at 1B parameters it is ~18; at 70B it is ~22; the nonlinearity $N^{1.196}$ means larger models benefit from proportionally more data.

**Solving for $N^*$ and $D^*$ given $C$:**

Using $D^* \approx 20 N^*$ and $C = 6 N^* D^*$:

$$C = 6 N^* \cdot 20 N^* = 120 (N^*)^2$$

$$N^* = \sqrt{\frac{C}{120}}$$

$$D^* = 20 \sqrt{\frac{C}{120}} = \frac{20}{\sqrt{120}} \sqrt{C} \approx 1.826 \sqrt{C}$$

**Example.** Training a GPT-3 class model at $C = 3.1 \times 10^{23}$ FLOPs:

$$N^* = \sqrt{\frac{3.1 \times 10^{23}}{120}} \approx \sqrt{2.58 \times 10^{21}} \approx 1.6 \times 10^{10} = 16 \text{ B params}$$

$$D^* = 20 \times 16 \text{ B} = 320 \text{ B tokens}$$

The actual GPT-3 was 175B params trained on ~300B tokens — ~10× too many parameters for the compute spent, in Chinchilla's accounting.

### 5.1.4 FLOPs and Dollar Estimates

Dense Transformer FLOPs for training:

$$C_{\text{train}} \approx 6 N D$$

Example for a 70B parameter model trained on 1.4T tokens (Chinchilla-optimal):

$$C = 6 \times 7 \times 10^{10} \times 1.4 \times 10^{12} = 5.88 \times 10^{23} \text{ FLOPs}$$

At mid-2026 H100 SXM pricing (~$2.50/GPU-hour, ~2 PFLOP/s MFU-adjusted):

$$\text{GPU-hours} = \frac{5.88 \times 10^{23}}{2 \times 10^{15} \times 3600} \approx 81{,}667 \text{ GPU-hours}$$

$$\text{Cost} \approx 81{,}667 \times 2.50 \approx \$204{,}000$$

*Note: these are simplified estimates. Real runs use large clusters with scheduling overhead, checkpointing waste, and recomputation. A full Chinchilla-optimal 70B run with modern infrastructure costs approximately $1–2M (mid-2026 snapshot) when accounting for cluster rental, storage, and engineering time.*

For Llama 3 style overtraining (70B × 15T tokens):

$$C = 6 \times 7 \times 10^{10} \times 1.5 \times 10^{13} \approx 6.3 \times 10^{24} \text{ FLOPs}$$

Approximately 10× the Chinchilla-optimal run, corresponding to ~$2M in raw compute at H100 prices.

---

## Code

```python
"""
Chinchilla scaling laws: compute optimal N and D, estimate FLOPs and costs.
All estimates are mid-2026 snapshots and should be treated as approximations.
"""

import math
from dataclasses import dataclass
from typing import Optional


# ─── Chinchilla constants (Hoffmann et al. 2022, Table A1) ───────────────────
A = 406.4       # coefficient for parameter-count term
ALPHA = 0.3406  # exponent for parameter-count term
B = 410.7       # coefficient for data-count term
BETA = 0.2849   # exponent for data-count term
E = 1.693       # irreducible entropy in nats (floor for this corpus)

# ─── Hardware constants (mid-2026 snapshot) ──────────────────────────────────
H100_PEAK_FLOPS = 2e15          # ~2 PFLOP/s at BF16 (practical MFU-adjusted)
H100_PRICE_PER_HOUR = 2.50      # USD per GPU-hour (cloud spot, mid-2026)


@dataclass
class ScalingResult:
    n_params: float       # optimal number of parameters
    n_tokens: float       # optimal number of training tokens
    total_flops: float    # total training FLOPs (C = 6ND)
    gpu_hours: float      # wall-clock GPU-hours at H100 MFU
    cost_usd: float       # rough dollar estimate
    predicted_loss: float # predicted cross-entropy loss (nats)
    tokens_per_param: float


def chinchilla_loss(n_params: float, n_tokens: float) -> float:
    """
    Chinchilla joint loss model.
    L(N, D) = A / N^alpha  +  B / D^beta  +  E

    Args:
        n_params: number of non-embedding parameters
        n_tokens: number of training tokens

    Returns:
        predicted cross-entropy loss in nats
    """
    return A / (n_params ** ALPHA) + B / (n_tokens ** BETA) + E


def chinchilla_optimal(compute_budget_flops: float) -> ScalingResult:
    """
    Derive compute-optimal (N*, D*) for a given FLOPs budget.

    Uses the closed-form solution from dL/dN = dL/dD with C = 6ND:
        N* = sqrt(C / (6 * G))
        D* = sqrt(C * G / 6)
    where G = (B*beta)/(A*alpha) is the ratio that balances the two terms.

    Args:
        compute_budget_flops: total training FLOPs (C)

    Returns:
        ScalingResult with N*, D*, cost, and predicted loss
    """
    C = compute_budget_flops

    # G = (B*beta) / (A*alpha) — balance ratio
    G = (B * BETA) / (A * ALPHA)

    # From the Lagrange solution:
    #   D* = G^(1/beta) * N^(alpha/beta)
    #   Combined with C = 6*N*D => N* = (C / (6 * G^(1/beta)))^(beta/(alpha+beta))
    exponent = BETA / (ALPHA + BETA)
    n_star = (C / (6 * G ** (1 / BETA))) ** exponent
    d_star = C / (6 * n_star)

    # Alternatively, the simplified linear approximation:
    # n_simple = math.sqrt(C / 120)
    # d_simple = 20 * n_simple

    loss = chinchilla_loss(n_star, d_star)
    gpu_hours = C / (H100_PEAK_FLOPS * 3600)
    cost = gpu_hours * H100_PRICE_PER_HOUR

    return ScalingResult(
        n_params=n_star,
        n_tokens=d_star,
        total_flops=C,
        gpu_hours=gpu_hours,
        cost_usd=cost,
        predicted_loss=loss,
        tokens_per_param=d_star / n_star,
    )


def training_flops(n_params: float, n_tokens: float) -> float:
    """
    Estimate total training FLOPs for a dense Transformer.

    The 6ND approximation:
      - Forward pass:  ~2ND  (each param multiplied once per token)
      - Backward pass: ~4ND  (input gradient + weight gradient)
      Total: ~6ND

    This ignores the O(T^2 * d) attention term, which dominates only
    for sequences much longer than ~2048 tokens.

    Args:
        n_params: non-embedding parameters
        n_tokens: training tokens

    Returns:
        approximate training FLOPs
    """
    return 6 * n_params * n_tokens


def budget_grid(
    min_flops: float = 1e21,
    max_flops: float = 1e25,
    steps: int = 8,
) -> None:
    """
    Print a table of Chinchilla-optimal runs across a FLOP budget range.
    """
    print(f"{'FLOPs':>12}  {'N* (B)':>10}  {'D* (B tok)':>12}  {'tok/param':>10}  "
          f"{'Loss':>7}  {'GPU-hrs':>10}  {'Cost ($K)':>10}")
    print("-" * 80)

    for i in range(steps):
        # Logarithmically spaced budgets
        exponent = math.log10(min_flops) + i * (
            math.log10(max_flops) - math.log10(min_flops)
        ) / (steps - 1)
        flops = 10 ** exponent

        r = chinchilla_optimal(flops)
        print(
            f"{flops:>12.2e}  "
            f"{r.n_params/1e9:>10.2f}  "
            f"{r.n_tokens/1e9:>12.2f}  "
            f"{r.tokens_per_param:>10.1f}  "
            f"{r.predicted_loss:>7.3f}  "
            f"{r.gpu_hours:>10,.0f}  "
            f"{r.cost_usd/1e3:>10.1f}"
        )


def inference_aware_optimal(
    compute_budget_flops: float,
    inference_queries_per_day: float,
    inference_cost_per_flop: float = H100_PRICE_PER_HOUR / (H100_PEAK_FLOPS * 3600),
    days_in_production: float = 365,
) -> dict:
    """
    Compute the inference-cost-aware optimal model size.

    The total cost is:
        Cost_total = Cost_train + Cost_inference
                   = (C_train / (H100_FLOPS * 3600)) * price_per_hour
                     + queries_per_day * days * (2*N) * inference_cost_per_flop

    For each inference query on a model of size N, FLOPs ~ 2N (forward pass only).
    The optimal N_inf balances larger-model training cost against cheaper inference
    from a smaller model.

    This is a simplified model; real tradeoffs also include memory bandwidth
    (smaller models are memory-bandwidth-bound, not compute-bound).

    Args:
        compute_budget_flops: total training budget
        inference_queries_per_day: expected daily query volume
        inference_cost_per_flop: cost per FLOP in USD
        days_in_production: expected deployment lifetime

    Returns:
        dict with chinchilla_optimal, recommended_n, tokens_for_recommended_n
    """
    chin = chinchilla_optimal(compute_budget_flops)

    # Total inference FLOPs over lifetime for a model of size N
    total_inference_queries = inference_queries_per_day * days_in_production
    # Each query: ~2N FLOPs (one forward pass, ignoring KV cache)
    # We pick the N that minimises total cost, but here we demonstrate
    # the intuition: smaller N => cheaper inference => worth overtraining.
    # A full optimisation requires specifying a functional form for loss(N, D|C).

    # For the simplified case, derive overtrain ratio:
    # If we fix N < N_chinchilla, we use more tokens D = C / (6N).
    # The loss increases, but inference is cheaper.
    n_options = [chin.n_params * ratio for ratio in [1.0, 0.5, 0.25, 0.1]]
    results = []
    for n in n_options:
        d = compute_budget_flops / (6 * n)  # all remaining compute goes to tokens
        loss = chinchilla_loss(n, d)
        train_cost = (compute_budget_flops / (H100_PEAK_FLOPS * 3600)) * H100_PRICE_PER_HOUR
        inference_flops_total = total_inference_queries * 2 * n
        infer_cost = inference_flops_total * inference_cost_per_flop
        results.append({
            "n_params_B": n / 1e9,
            "n_tokens_B": d / 1e9,
            "tokens_per_param": d / n,
            "loss": loss,
            "train_cost_k": train_cost / 1e3,
            "infer_cost_k": infer_cost / 1e3,
            "total_cost_k": (train_cost + infer_cost) / 1e3,
        })
    return {"chinchilla_optimal_B": chin.n_params / 1e9, "scenarios": results}


# ─── Demo ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 80)
    print("CHINCHILLA SCALING LAW TABLE (Chinchilla-optimal N* and D* per budget)")
    print("=" * 80)
    budget_grid()

    print()
    print("=" * 80)
    print("SPECIFIC EXAMPLES")
    print("=" * 80)

    examples = {
        "GPT-2 (1.5B)":       (1.5e9,  300e9),
        "GPT-3 (175B)":       (175e9,  300e9),
        "Chinchilla (70B)":   (70e9,   1.4e12),
        "Llama 3 8B (15T)":   (8e9,    15e12),
        "Llama 3 70B (15T)":  (70e9,   15e12),
    }

    print(f"\n{'Model':25}  {'FLOPs':>14}  {'tok/param':>10}  {'Loss (nats)':>12}")
    print("-" * 68)
    for name, (n, d) in examples.items():
        c = training_flops(n, d)
        loss = chinchilla_loss(n, d)
        print(f"{name:25}  {c:>14.2e}  {d/n:>10.1f}  {loss:>12.4f}")

    print()
    print("=" * 80)
    print("INFERENCE-AWARE COST ANALYSIS (1B queries/day, 365 days production)")
    print("  Budget: 6.3e24 FLOPs (~Llama 3 70B scale)")
    print("=" * 80)
    result = inference_aware_optimal(
        compute_budget_flops=6.3e24,
        inference_queries_per_day=1e9,
    )
    print(f"Chinchilla-optimal N: {result['chinchilla_optimal_B']:.1f}B params")
    print()
    print(f"{'N (B)':>8}  {'D (B tok)':>12}  {'tok/p':>7}  {'Loss':>7}  "
          f"{'Train$K':>9}  {'Infer$K':>9}  {'Total$K':>9}")
    print("-" * 75)
    for s in result["scenarios"]:
        print(
            f"{s['n_params_B']:>8.1f}  {s['n_tokens_B']:>12.0f}  "
            f"{s['tokens_per_param']:>7.0f}  {s['loss']:>7.4f}  "
            f"{s['train_cost_k']:>9.0f}  {s['infer_cost_k']:>9.0f}  "
            f"{s['total_cost_k']:>9.0f}"
        )
```

---

## Diagrams

![Chinchilla Scaling Laws](../../assets/part5-scaling-laws.svg)

*The curve shows iso-loss contours in (N, D) space. The Chinchilla-optimal frontier runs diagonally where $\partial L / \partial N = \partial L / \partial D$ holds. Kaplan 2020 models sit left of the frontier (too many params, too few tokens). Llama 3 and Mistral-class models sit below the frontier (deliberate overtraining for inference efficiency).*

---

## Best Practices & How to Improve

### Data Curation Pipeline

The most important insight from 2024–2026 is that **data quality dominates** at scales beyond a few trillion tokens. The following pipeline is standard:

**1. Source Collection**
- Web crawl (CommonCrawl FineWeb, C4, RefinedWeb): ~60–70% of tokens
- Code (GitHub, The Stack v2, StarCoder): ~10–20% — code dramatically improves reasoning
- Books (Books3, Project Gutenberg, OpenLibrary): ~5–10%
- Wikipedia + Wikidata: ~1–3%
- Scientific/math text (arXiv, PubMed, AMPS, Proof-Pile): ~3–8%
- Synthetic data (Phi-style, Nemotron, OpenHermes): growing rapidly, now ~5–20%

**2. Deduplication**
- Exact deduplication: MD5/SHA hashing of paragraphs and documents
- Near-deduplication: MinHash LSH with Jaccard threshold ~0.8; remove documents with >80% n-gram overlap
- Deduplication is *critical*: models memorise repeated training examples (Carlini et al. 2021), wasting capacity and creating privacy risks; deduplicating a 10T-token web corpus can reduce it to ~3T unique tokens

**3. Quality Filtering**
- **Perplexity filtering**: train a small (e.g., 50M) fastText or n-gram LM on Wikipedia; remove documents with high perplexity relative to the reference (likely gibberish, non-English noise, spam)
- **Classifier-based filtering**: train a binary classifier (clean Wikipedia/books = positive, random CommonCrawl = negative); filter to top 10–20% by predicted quality score (used in FineWeb, Gopher, Llama 3 data stack)
- **Rule-based heuristics**: remove documents with < 100 words, > 70% special characters, repeating n-grams (template/boilerplate), JavaScript/CSS remnants in HTML scrapes

**4. Toxicity and PII Removal**
- Toxicity: Perspective API, NSFW classifiers, keyword blocklists; particularly important for web crawl data
- PII: regex for emails, phone numbers, SSNs, credit card patterns; heuristic name + address detection; differential privacy techniques at training time for residual leakage

**5. Language Balancing**
- Naive web crawl is ~50% English; multilingual models need careful upsampling of low-resource languages
- Typical approach: sample each language at $p_l \propto f_l^{0.7}$ where $f_l$ is its natural frequency; the sublinear exponent boosts rare languages

**6. Synthetic Data**
- **Phi paradigm**: generate "textbook-quality" explanations of concepts using a teacher LLM; dramatically improves sample efficiency — Phi-1 achieved code benchmark parity with much larger models on 7B tokens
- **Nemotron 4**: 98% synthetic data pipeline; shows synthetic data can match internet-scale real data at 15T+ token scale
- **Self-play / iterative synthesis**: use current model to generate responses, filter by quality/novelty, add to next training run

**7. Curriculum Ordering**
- Earlier epochs emphasise high-quality, diverse data (Wikipedia, books, code)
- Later epochs ("cooling down" or "annealing") mix in domain-specific data and high-quality instruction data
- Repeat high-quality sources multiple times: FineWeb-Edu shows 3–4 epochs of educational text improves benchmarks substantially

### Scaling Strategy

**Compute-Optimal vs Inference-Optimal**

| Goal | Recommended Strategy | Example |
|------|---------------------|---------|
| Best model at a fixed FLOP budget | Chinchilla-optimal: $D^* \approx 20N^*$ | Research lab, one-off training |
| Best serving cost (high query volume) | Overtrain small model: $D \gg 20N$ | Production API, consumer device |
| Best model within memory budget | Chinchilla-optimal for target N, then overtrain | Cloud inference with fixed GPU pool |
| Data-limited setting | Scale model, use all available data, add synthetic | Domain-specific models |

**SCALING LLMs**: Scaling parameters beyond 100B brings diminishing returns on perplexity per FLOP but emergent capabilities on specific tasks (in-context learning, chain-of-thought) that smaller models cannot match. Post-2024 scaling wisdom: invest in MoE architectures (Mixtral, GPT-4 style) to scale parameter count cheaply, or in inference-time compute (chain-of-thought, test-time training) rather than base pretraining FLOPs.

**DECREASING TRAINING COST**:
- Use mixed precision (BF16 weights, FP32 master weights, BF16 activations)
- Flash Attention v2/v3 reduces memory bandwidth pressure on attention layers by 4–8×
- Gradient checkpointing trades compute for memory; recompute activations during backward pass
- Sequence packing: pack multiple short documents into one sequence to eliminate padding FLOPs
- Use 3D parallelism: tensor parallelism within a node (fast NVLink), pipeline parallelism across nodes, data parallelism across replicas
- ZeRO optimizer (DeepSpeed Stage 2/3) shards optimizer states and gradients across data-parallel ranks, reducing per-GPU memory ~8× for Stage 3

**IMPROVING LLM OUTPUT QUALITY**:
- Chinchilla-optimal training is necessary but not sufficient; post-training (SFT + RLHF/DPO) dominates quality for instruction-following
- Data diversity matters more than volume past a threshold — 100 diverse examples > 10,000 near-duplicate examples
- Math and code corpora disproportionately improve multi-step reasoning; aim for ≥10% code even in general-purpose models
- Long-context pretraining (RoPE extension, position interpolation) during the final 5–10% of training significantly improves long-document handling

### Decision Rules: Pretrain vs Fine-Tune

| Situation | Recommendation |
|-----------|---------------|
| New domain, limited budget ($<100K) | Fine-tune existing base (LoRA/QLoRA on Llama 3) |
| New domain, sufficient data (>100B tokens), large budget | Continued pretraining (domain-adaptive pretraining) on new corpus |
| Existing domain, need instruction-following | SFT on high-quality instruction dataset |
| Existing domain, need reasoning | SFT + RLHF/DPO or GRPO |
| Truly novel modality (protein sequences, genomics, novel language) | Full pretraining from scratch |
| Catastrophic forgetting concern | Replay: mix 5–10% original pretraining data into fine-tuning |

---

## Common Pitfalls & Debugging

**1. Loss spike mid-training**
- Cause: bad batch (corrupt document, all-zero tokens, arithmetic overflow in data pipeline)
- Fix: gradient clipping (clip_grad_norm to 1.0); checkpointing every 1000 steps to enable rollback; data validation pass before training

**2. Loss not decreasing after warmup**
- Cause: learning rate too low/high; batch size too small; data pipeline bottleneck (GPU waiting for data)
- Fix: profile DataLoader throughput; check GPU utilisation (should be >80%); verify learning rate schedule

**3. Divergence at large batch size**
- Cause: linear LR scaling rule breaks down; effective gradient noise decreases with batch size
- Fix: use square-root scaling $\eta \propto \sqrt{B}$ or tune LR directly; add longer warmup

**4. Train/eval perplexity gap**
- Cause: data contamination (eval data present in training set); deduplication failure
- Fix: always dedup training data against eval/test benchmarks; track n-gram overlap explicitly

**5. Benchmark inflation**
- Cause: contamination of popular benchmarks (MMLU, HellaSwag) in web crawl data
- Fix: time-based data filtering (remove documents dated after benchmark creation); test on held-out benchmarks

**6. Undertrained model (Kaplan regime)**
- Symptoms: very high loss despite large N; adding more data gives large improvements
- Fix: increase training tokens; check Chinchilla-optimal ratio; if data-limited, use synthetic data or repeated epochs with augmentation

**7. Gradient accumulation mismatch**
- Cause: effective batch size B = micro_batch × grad_accum_steps × dp_replicas; LR tuned for wrong effective B
- Fix: always compute and log effective batch size; keep LR paired with specific effective B

**8. Tokenizer mismatch on evaluation**
- Cause: comparing perplexity across models with different vocabularies is invalid
- Fix: compare bits-per-byte (BPB) or per-character perplexity; always specify tokenizer alongside loss numbers

---

## 2026 State of the Art

*All figures are mid-2026 snapshots.*

| Model | Params | Training Tokens | tok/param ratio | Notes |
|-------|--------|----------------|-----------------|-------|
| Chinchilla | 70B | 1.4T | 20 | Landmark "optimal" model |
| Llama 2 70B | 70B | 2T | 29 | Moderate overtraining |
| Llama 3 8B | 8B | 15T | 1,875 | Aggressive overtrain for inference |
| Llama 3 70B | 70B | 15T | 214 | Moderate overtrain |
| Mistral 7B | 7B | ~1T | ~143 | Efficient architecture + overtraining |
| Phi-3 mini (3.8B) | 3.8B | 3.3T | 868 | Synthetic-data-heavy, high tok/param |
| Qwen 2.5 72B | 72B | 18T | 250 | Strong multilingual + math |
| DeepSeek-V3 | 671B (MoE) | 14.8T | ~22 active | 37B active params; MoE changes accounting |

**Key 2026 trends:**
- The "Chinchilla-optimal" rule is now treated as a *lower bound* on training tokens for production models; most releases train 5–100× more tokens than Chinchilla recommends
- **Inference-time compute** (chain-of-thought, self-consistency, search) is increasingly complementary to pretraining scale; o3/o4-class models dedicate significant compute to generation rather than just training
- **Synthetic data pipelines** (Nemotron, Phi, Qwen-Math) now match or exceed internet-scraped data quality for specific domains (math, code, science)
- **Data efficiency** is the new arms race: FineWeb-Edu's educational classifier boosted math benchmarks by ~5 points without changing model architecture
- Multimodal pretraining (interleaved text+image, video) is standard; compute accounting must include both modalities
- Post-training (SFT + RLHF + GRPO) now contributes as much to benchmark performance as pretraining scale for tasks like MATH and AIME

---

## Hands-On Exercise

**Exercise 1 — Chinchilla Budget Planner**
You have a compute budget of $50,000 and access to H100 GPUs at $2.50/hour. Using the `chinchilla_optimal` function from the code section: (a) compute the maximum FLOPs you can afford, (b) derive the optimal N* and D*, (c) determine whether you are better off training this Chinchilla-optimal model or training a 1B-parameter model on 4× more tokens. Justify your answer using the `chinchilla_loss` function and the inference-cost analysis.

**Exercise 2 — Data Pipeline Audit**
Download 1,000 documents from the Common Crawl November 2024 snapshot. Implement a MinHash deduplication step (using the `datasketch` Python library) with Jaccard threshold 0.8, a perplexity filter using `sentencepiece` + n-gram LM trained on 10,000 Wikipedia paragraphs, and a basic PII regex pass. Report: (a) what fraction of documents were removed at each stage, (b) the before/after token counts.

**Exercise 3 — Scaling Law Verification**
Using nanoGPT or a minimal Transformer from scratch, train five models of sizes {1M, 3M, 10M, 30M, 100M} parameters on the same data (e.g., TinyStories or FineWeb-Edu 10B). Hold the compute budget fixed at 6e18 FLOPs across all runs by varying training steps. Plot the resulting validation loss vs. N. Do the results match the Chinchilla power-law exponent $\alpha \approx 0.34$? What happens to the loss if you fix N=10M and vary D from 1× to 10× the Chinchilla-optimal token count?

---

## Further Reading

- **Kaplan et al. (2020)** "Scaling Laws for Neural Language Models." arXiv:2001.08361. The original power-law paper; showed loss scales predictably with N, D, and C.
- **Hoffmann et al. (2022)** "Training Compute-Optimal Large Language Models (Chinchilla)." arXiv:2203.15556. The definitive derivation of $L(N,D)$ and the 20-tokens-per-parameter rule.
- **Touvron et al. (2023)** "Llama 2: Open Foundation and Fine-Tuned Chat Models." arXiv:2307.09288. First large-scale exploration of overtraining for inference efficiency.
- **Dubey et al. (2024)** "The Llama 3 Herd of Models." arXiv:2407.21783. Documents the 15T-token recipe; inference-aware overtraining at scale.
- **Penedo et al. (2024)** "The FineWeb Datasets: Decanting the Web for the Best Text Data at Scale." arXiv:2406.17557. Best publicly available data curation pipeline and analysis.
- **Gunasekar et al. (2023)** "Textbooks Are All You Need (Phi-1)." arXiv:2306.11644. Synthetic "textbook-quality" data for dramatic sample efficiency gains.
- **Bi et al. (2024)** "DeepSeek LLM: Scaling Open-Source Language Models with Longtermism." arXiv:2401.02954. Empirical re-fit of Chinchilla constants for modern tokenisers and architectures.

---

## Related Topics

- [Part 4: Transformers & LLMs](../part-4-transformers-llms/README.md) — architecture and attention mechanism that pretraining trains
- [5.2 Parameter-Efficient Fine-Tuning (LoRA & QLoRA)](02-peft-lora-qlora.md) — how to adapt a pretrained model cheaply
- [5.3 Supervised Fine-Tuning](03-supervised-fine-tuning.md) — instruction tuning on top of a pretrained base
