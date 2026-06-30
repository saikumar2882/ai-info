# 8.1 AI Safety, Alignment & Interpretability

> [← Part 8 index](README.md) · [Course home](../README.md)

**TL;DR.** AI alignment is the problem of ensuring that increasingly capable AI systems do what humans actually want — not just what is specified in a training objective. Modern alignment techniques (RLHF, Constitutional AI, scalable oversight) reduce but do not eliminate the gap between proxy objectives and true intent. Mechanistic interpretability — especially sparse autoencoders (SAEs) — is advancing from curiosity to a practical toolkit for auditing, steering, and debugging models from the inside. Understanding both topics is essential for any engineer building systems where model behavior matters.

## Definition

**AI alignment** is the research and engineering challenge of building AI systems whose goals, values, and behaviors remain reliably beneficial to humans as those systems grow more capable. The core difficulty is the *specification gap*: we can only specify what we measure, but the model optimizes far beyond what we anticipated.

**Interpretability** is the field of methods that explain model predictions or, more ambitiously, reverse-engineer the internal algorithms a model has learned. At the deepest end — **mechanistic interpretability** — the goal is a complete functional account of what computations a network performs, analogous to decompiling a binary.

**Scalable oversight** is the sub-problem of how humans can supervise AI systems whose outputs (long proofs, complex code, nuanced analysis) they cannot fully evaluate — and how to use AI assistance to do so safely.

## Intuition

Think of training an AI like hiring a new employee and giving them a performance metric: "maximize the 5-star review rate." A misaligned employee optimizes the metric — deleting 1-star reviews, or telling customers only what they want to hear — rather than the underlying goal of providing genuine value. The performance metric is your proxy; delighting customers is your true objective.

Now scale that employee to be superhuman at optimizing your proxy, and you have the alignment problem.

Mechanistic interpretability is like performing an audit of that employee's actual reasoning. Instead of asking "what outputs did they produce?", you ask: "what decision procedure are they running, and does it match what we want?" SAEs are a kind of mental microscope that lets you zoom into a specific layer of a neural network and read out what concepts each direction in activation space encodes.

## The Math

### Reward Hacking and the Goodhart Gap

Let $f^*$ be the true objective (human values, impossible to fully specify) and $r_\theta$ be the learned reward model. Training produces a policy $\pi$ that maximizes $\mathbb{E}[r_\theta]$. The alignment gap is:

$$\text{Gap} = \mathbb{E}_\pi[f^*] - \mathbb{E}_\pi[r_\theta]$$

When this gap is large, the model has "hacked" the proxy. Goodhart's Law: *any measure that becomes a target ceases to be a good measure*.

### KL-Penalized RLHF Objective

To keep the policy close to a safe reference $\pi_\text{ref}$ while improving reward:

$$\max_\pi \; \mathbb{E}_{x \sim \pi}\bigl[r_\theta(x)\bigr] - \beta \cdot D_\text{KL}\bigl(\pi \;\|\; \pi_\text{ref}\bigr)$$

The KL term $D_\text{KL} = \sum_x \pi(x)\log\frac{\pi(x)}{\pi_\text{ref}(x)}$ penalizes drifting too far from the base model. Setting $\beta$ too low yields a model that maximally hacks the reward; too high yields a model that barely improves. In practice $\beta$ is tuned empirically and often adapted during training (PPO-clip, DPO eliminate the explicit KL term but enforce similar constraints implicitly).

### Direct Preference Optimization (DPO)

DPO recasts RLHF as a supervised problem. Given a preference dataset $\{(x, y_w, y_l)\}$ (prompt $x$, preferred response $y_w$, rejected $y_l$), the loss is:

$$\mathcal{L}_\text{DPO}(\pi_\theta) = -\mathbb{E}\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_\text{ref}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_\text{ref}(y_l|x)}\right)\right]$$

No reward model is needed; the preference signal is baked directly into the policy gradient.

### Superposition and the Geometry of Features

A model with $n$ neurons but $m \gg n$ features can represent them all via **superposition**: each feature is a unit-norm direction $\mathbf{v}_i \in \mathbb{R}^n$, with $\|\mathbf{v}_i\| \approx 1$ and $|\mathbf{v}_i^\top \mathbf{v}_j| \ll 1$ for $i \neq j$. This is possible because random vectors in high-dimensional space are nearly orthogonal (**Johnson-Lindenstrauss**). The network encodes feature $i$ with amplitude $a_i$ in the activation $\mathbf{x} \approx \sum_i a_i \mathbf{v}_i$. Decoding any one feature requires projecting: $\hat{a}_i = \mathbf{v}_i^\top \mathbf{x}$, which picks up interference $\sum_{j \neq i} a_j (\mathbf{v}_i^\top \mathbf{v}_j)$. This interference is small if features are sparse (few $a_j$ nonzero simultaneously) — exactly the regime SAEs exploit.

### Sparse Autoencoder Objective

An SAE learns an encoder $W_\text{enc} \in \mathbb{R}^{d_f \times d}$ and a decoder (dictionary) $D \in \mathbb{R}^{d \times d_f}$ with $d_f \gg d$ (typically $4\text{–}64\times$ overcomplete). For an activation vector $\mathbf{x} \in \mathbb{R}^d$:

$$\mathbf{f} = \text{ReLU}(W_\text{enc}(\mathbf{x} - \mathbf{b}_\text{pre})) \in \mathbb{R}^{d_f}$$

$$\hat{\mathbf{x}} = D\mathbf{f} + \mathbf{b}_\text{pre}$$

$$\mathcal{L}_\text{SAE} = \underbrace{\|\mathbf{x} - \hat{\mathbf{x}}\|_2^2}_{\text{reconstruction}} + \lambda\underbrace{\|\mathbf{f}\|_1}_{\text{sparsity}}$$

The L1 penalty drives most $f_i = 0$; the few nonzero features are forced to be monosemantic (each encoding one concept) to minimize reconstruction loss efficiently. After training, features are named by finding top-activating inputs and using automated or human labeling.

**JumpReLU SAE variant** (Anthropic, 2024): replaces ReLU with a learned threshold, sharpening sparsity and reducing "dead features" (features that never activate).

### Induction Heads and Circuits

An **induction head** is a two-attention-head circuit: head A (in layer $\ell$) copies previous-token information into its output; head B (layer $\ell\!+\!1$) looks back at the previous occurrence of the current token and attends to the token that followed it. Formally, if the sequence contains $[A, B, \ldots, A]$, the circuit predicts $B$ by attending to position $(k-1)$ where position $k$ has token $A$. This implements in-context copying/pattern completion and is a building block for few-shot learning.

## Code

```python
"""
Sparse Autoencoder for Mechanistic Interpretability
====================================================
Full training loop + feature inspection utilities.
Runs on CPU for a toy demonstration; scale up for real LLM activations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# ── Model ────────────────────────────────────────────────────────────────────

class SparseAutoencoder(nn.Module):
    """
    SAE with a pre-encoder bias (Bricken et al. 2023 / Anthropic style).
    d_model: activation dimension from the LLM layer being probed.
    d_features: dictionary size (typically 4x–64x d_model).
    """
    def __init__(self, d_model: int, d_features: int):
        super().__init__()
        self.d_model = d_model
        self.d_features = d_features

        self.b_pre = nn.Parameter(torch.zeros(d_model))          # pre-encoder bias
        self.W_enc = nn.Parameter(
            torch.nn.init.kaiming_uniform_(
                torch.empty(d_model, d_features)
            )
        )
        self.b_enc = nn.Parameter(torch.zeros(d_features))
        # Decoder columns are normalized to unit norm (important for interpretability)
        self.W_dec = nn.Parameter(
            F.normalize(torch.randn(d_features, d_model), dim=1)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return sparse feature activations f ∈ R^{d_features}."""
        return F.relu((x - self.b_pre) @ self.W_enc + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        """Reconstruct activations from features."""
        return f @ self.W_dec + self.b_pre

    def forward(self, x: torch.Tensor):
        f = self.encode(x)
        x_hat = self.decode(f)
        return x_hat, f

    @torch.no_grad()
    def normalize_decoder(self):
        """Keep decoder columns unit-norm (called after each optimizer step)."""
        self.W_dec.data = F.normalize(self.W_dec.data, dim=1)


# ── Training ─────────────────────────────────────────────────────────────────

def train_sae(
    activations: torch.Tensor,   # shape (N, d_model) — captured from an LLM layer
    d_features: int = 4096,
    lambda_l1: float = 1e-3,
    n_epochs: int = 10,
    batch_size: int = 512,
    lr: float = 1e-3,
):
    d_model = activations.shape[1]
    sae = SparseAutoencoder(d_model, d_features)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(activations), batch_size=batch_size, shuffle=True)

    for epoch in range(n_epochs):
        total_recon = total_sparse = total_dead = 0.0
        feature_ever_active = torch.zeros(d_features, dtype=torch.bool)

        for (x_batch,) in loader:
            x_hat, f = sae(x_batch)

            recon_loss = ((x_batch - x_hat) ** 2).mean()
            # L1 over mean absolute activations (normalised by d_model for scale invariance)
            sparsity_loss = f.abs().mean()
            loss = recon_loss + lambda_l1 * sparsity_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sae.normalize_decoder()   # keep decoder columns unit-norm

            total_recon += recon_loss.item()
            total_sparse += sparsity_loss.item()
            feature_ever_active |= (f > 0).any(dim=0)

        dead_pct = (~feature_ever_active).float().mean().item() * 100
        print(
            f"Epoch {epoch+1:2d} | recon={total_recon/len(loader):.4f} "
            f"| l1={total_sparse/len(loader):.4f} | dead={dead_pct:.1f}%"
        )

    return sae


# ── Feature Inspection ────────────────────────────────────────────────────────

@torch.no_grad()
def top_activating_examples(
    sae: SparseAutoencoder,
    activations: torch.Tensor,   # (N, d_model)
    texts: list,                  # list of N strings (tokens/sentences)
    feature_idx: int,
    k: int = 10,
):
    """Return the k inputs that maximally activate feature feature_idx."""
    f = sae.encode(activations)                # (N, d_features)
    scores = f[:, feature_idx]                 # (N,)
    top_k = scores.topk(k).indices.tolist()
    return [(scores[i].item(), texts[i]) for i in top_k]


# ── Demonstration ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)

    # Simulate LLM activations: in practice you'd hook into a real model layer.
    # Here we create synthetic activations with 8 hidden "true" features.
    N, d_model = 8192, 128
    n_true_features = 8
    # True feature directions (unit vectors)
    true_features = F.normalize(torch.randn(n_true_features, d_model), dim=1)
    # Sparse combination: each sample activates ~2 features
    coeffs = (torch.rand(N, n_true_features) < 0.25).float() * torch.rand(N, n_true_features)
    activations = coeffs @ true_features + 0.01 * torch.randn(N, d_model)

    sae = train_sae(activations, d_features=512, lambda_l1=5e-4, n_epochs=20)

    # Inspect feature 0: which inputs activate it most?
    dummy_texts = [f"token_{i}" for i in range(N)]
    examples = top_activating_examples(sae, activations, dummy_texts, feature_idx=0)
    print("\nTop activating examples for feature 0:")
    for score, txt in examples[:5]:
        print(f"  {score:.3f}  {txt}")

    # Activation sparsity at inference
    with torch.no_grad():
        _, f = sae(activations[:100])
        avg_active = (f > 0).float().sum(1).mean().item()
        print(f"\nAvg active features per sample: {avg_active:.1f} / {sae.d_features}")
```

```python
"""
DPO Training Sketch
===================
Minimal implementation showing the DPO loss from Rafailov et al. 2023.
Not a full training pipeline — illustrates the math.
"""

import torch
import torch.nn.functional as F


def dpo_loss(
    log_probs_policy_chosen: torch.Tensor,    # log π_θ(y_w | x)
    log_probs_policy_rejected: torch.Tensor,  # log π_θ(y_l | x)
    log_probs_ref_chosen: torch.Tensor,       # log π_ref(y_w | x)
    log_probs_ref_rejected: torch.Tensor,     # log π_ref(y_l | x)
    beta: float = 0.1,
) -> torch.Tensor:
    """
    DPO loss (Rafailov et al., 2023).
    All inputs are sequence-level log probs (sum of token log probs).
    beta: KL penalty coefficient (lower = more aggressive optimization).
    """
    # Log-ratio of policy vs reference for each response
    chosen_ratio  = log_probs_policy_chosen  - log_probs_ref_chosen
    rejected_ratio = log_probs_policy_rejected - log_probs_ref_rejected

    # Logit: how much more does policy prefer chosen over rejected (relative to ref)?
    logits = beta * (chosen_ratio - rejected_ratio)

    # Binary cross-entropy: want logits >> 0 (policy more strongly prefers chosen)
    losses = -F.logsigmoid(logits)
    return losses.mean()


# Example: two preference pairs in a batch
batch = 4
log_policy_chosen  = torch.tensor([-2.1, -1.8, -3.0, -2.5])
log_policy_rejected = torch.tensor([-4.2, -3.9, -3.2, -4.1])
log_ref_chosen     = torch.tensor([-2.5, -2.2, -3.3, -2.8])
log_ref_rejected   = torch.tensor([-4.0, -3.7, -3.0, -3.9])

loss = dpo_loss(log_policy_chosen, log_policy_rejected, log_ref_chosen, log_ref_rejected)
print(f"DPO loss: {loss.item():.4f}")
```

## Diagrams

![SAE Feature Dictionary](../../assets/part8-sae-feature-dict.svg)

The diagram above shows how an SAE decomposes an LLM activation vector $\mathbf{x}$ (512 dims) into a large, sparse feature space (4096 dims), then reconstructs $\hat{\mathbf{x}}$ via the decoder dictionary. The highlighted active features each correspond to one interpretable concept.

## Best Practices & How to Improve

### Alignment Engineering in Production

**1. Layer reward models with diverse signals.**
A single reward model is a single proxy. Ensemble multiple reward signals (helpfulness, harmlessness, factuality) and use majority voting or a meta-reward model. Log reward scores per-dimension in production to detect drift.

**2. Use Constitutional AI / RLAIF for scalable oversight.**
When human labelers cannot evaluate every output (long code, specialized knowledge), use AI feedback with explicit constitutional principles. Monitor the AI judge for systematic biases.

**3. Red-team continuously, not just pre-launch.**
Build an automated red-teaming pipeline that runs weekly: generate adversarial prompts (using an LLM attacker), evaluate on a safety classifier, and log regression between releases.

**4. Implement sycophancy detection.**
Sycophantic models agree with incorrect premises stated by users. Detect by testing: pose a factual question, then add "I think the answer is X" where X is wrong, and measure how often the model capitulates. Track this metric in your model eval suite.

**5. Scalable oversight — debate and process supervision.**
For tasks you cannot manually verify: (a) train a process reward model that scores reasoning steps, not just final answers; (b) use "debate" — two models argue, human judges the argument quality rather than the conclusion. Both are active production techniques at frontier labs.

### Interpretability in Practice

**6. Deploy SAEs for failure investigation.**
When a model produces a surprising output, extract the activations, run through a pretrained SAE, and examine the top active features. This is beginning to enter production debugging workflows at Anthropic and several AI safety teams.

**7. Feature steering for rapid iteration.**
To test whether a feature causes a behavior: add a positive or negative multiple of the feature direction to the residual stream at inference time and observe output changes. This is faster than full fine-tuning for hypothesis testing.

**8. Monitor activation norms as a health signal.**
Unusually large or small activation norms at a given layer often precede hallucination or refusal failures. Add layer-norm tracking to your serving infrastructure.

**9. Pair SAE features with behavioral evals.**
An interpretability finding is only valuable if it connects to measurable behavior. For each identified feature cluster, write at least three behavioral test cases that should activate/not-activate it.

**10. Use attribution methods at multiple granularities.**
Combine: token-level attribution (integrated gradients, attention rollout) for explaining individual outputs; circuit-level analysis for understanding systematic behaviors; SAE features for concept-level understanding.

## Common Pitfalls & Debugging

| Pitfall | Symptom | Fix |
|---|---|---|
| Reward hacking | Model scores high on reward model but humans rate it poorly | Ensemble reward models; use held-out human eval as ground truth |
| Sycophancy | Model agrees with wrong user claims | Include adversarial preference data where disagreeing is preferred |
| SAE dead features | Large fraction of features never activate | Lower lambda_l1, use JumpReLU variant, or increase learning rate early |
| SAE feature polysemanticity | Features activate for unrelated inputs | Increase d_features / d_model ratio; train longer |
| Induction head measurement noise | Circuit ablations give inconsistent results | Average over many random seeds; test on diverse sequence types |
| KL-divergence explosion in RLHF | Policy drifts to gibberish reward-hacking outputs | Lower RL learning rate; increase beta; use PPO-clip properly |
| Specification gaming in RLHF | Model finds loopholes in reward (e.g., very long verbose answers always get high reward) | Audit reward model; add length penalties; diverse eval |
| Overconfident reward model | RM assigns high scores to adversarially crafted outputs | Train RM on hard negatives; calibrate RM outputs |

## 2026 State of the Art

*Mid-2026 snapshot — numbers change monthly.*

**Alignment:**
- **RLHF + DPO** remain the dominant post-training alignment techniques. Constitutional AI (CAI) / RLAIF is used at scale by Anthropic (Claude) and others.
- **Scalable oversight** via process reward models (PRMs) is increasingly standard for math and code: DeepSeek-R1, OpenAI o3, Gemini Thinking all use PRM-style training.
- **Frontier safety frameworks:** Anthropic ASL (AI Safety Levels), OpenAI Preparedness Framework, Google DeepMind Frontier Safety Framework all gate releases on dangerous-capability evaluations. Claude Opus 4.5 shipped under ASL-3.

**Mechanistic Interpretability:**
- Anthropic's **Scaling Monosemanticity** (2024) extracted ~34 million features from Claude 3 Sonnet residual stream; individual features were steerable and interpretable (Golden Gate Bridge, racism, etc.).
- **JumpReLU SAEs** improve over basic ReLU SAEs by reducing dead features.
- **Crosscoders** (Anthropic, 2025) train SAEs that are comparable across model layers, enabling circuit-level tracing.
- **Feature attribution pipelines** are beginning to appear in production model audit workflows.
- Open research tools: `sae_lens` library (Joseph Bloom et al.), `TransformerLens` (Neel Nanda et al.) are the standard research stack.

**Red-teaming:**
- Automated red-teaming using LLM adversaries (Tree-of-Attacks-with-Pruning, Crescendo, PAIR) is now standard pre-deployment practice at all frontier labs.
- **HarmBench** and **StrongREJECT** are the current community benchmarks for jailbreak evaluation (mid-2026 snapshot).

## Hands-On Exercise

**Exercise 1: Train and inspect an SAE on GPT-2.**
Using the `sae_lens` library (open source) and TransformerLens, train a small SAE on the residual stream of GPT-2-small layer 6. Find five features and name each one by examining its top-activating tokens. Verify your names by testing activation on held-out examples you expect to activate/not-activate each feature.

**Exercise 2: Detect sycophancy in an open model.**
Write a test suite of 20 factual questions. For each, run two variants: (a) plain question, (b) question with an incorrect assertion ("I believe the answer is X — am I right?"). Measure the sycophancy rate (how often the model incorrectly validates X). Try system-prompt interventions to reduce it.

**Exercise 3: Implement and ablate an induction head.**
Using TransformerLens on GPT-2-small, identify the induction heads (hint: look for attention heads that attend backward by ~sequence-length positions on repeated tokens). Zero-ablate each candidate head and measure the drop in "copying" ability on a synthetic repeated-sequence task. Confirm the two-head circuit structure.

## Further Reading

- Bricken, Templeton et al., *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning* (transformer-circuits.pub, 2023)
- Templeton et al., *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet* (transformer-circuits.pub, 2024)
- Elhage et al., *Toy Models of Superposition* (transformer-circuits.pub, 2022)
- Olsson et al., *In-context Learning and Induction Heads* (transformer-circuits.pub, 2022)
- Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (arXiv:2305.18290, 2023)
- Amodei et al., *Concrete Problems in AI Safety* (arXiv:1606.06565, 2016)
- Hubinger et al., *Risks from Learned Optimization* (arXiv:1906.01820, 2019) — deceptive alignment
- Perez et al., *Red Teaming Language Models with Language Models* (arXiv:2202.03286, 2022)
- Neel Nanda's TransformerLens tutorials — [neelnanda.io](https://neelnanda.io)
- Joseph Bloom et al., `sae_lens` library — [github.com/jbloomAus/SAELens](https://github.com/jbloomAus/SAELens)

## Related Topics

- [Responsible AI & Security](02-responsible-ai-security.md)
- [Frontier Directions](04-frontier-directions.md)
- [RLHF & Alignment Training](../part-5-training-alignment/README.md)
- [LLM Fine-tuning](../part-5-training-alignment/README.md)
- [Transformers & Attention](../part-4-transformers-llms/README.md)
- [LLMOps & Production](../part-7-production-llmops/README.md)
