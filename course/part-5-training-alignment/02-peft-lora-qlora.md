# 5.2 Parameter-Efficient Fine-Tuning (LoRA & QLoRA)

> [← Part 5 index](README.md) · [Course home](../README.md)

**TL;DR.** Full fine-tuning a 70B-parameter model requires storing weights, gradients, and Adam optimizer states totalling roughly 840 GB in BF16/FP32, far exceeding any single GPU. Low-Rank Adaptation (LoRA) sidesteps this by freezing the original weight matrix $W_0$ and learning only a low-rank decomposition $\Delta W = BA$ with $r \ll \min(d, k)$, reducing trainable parameters by 99%+ while matching or exceeding full fine-tuning on most tasks. QLoRA extends this by 4-bit NF4 quantization of the frozen base model, enabling 65B-parameter fine-tuning on a single 48 GB GPU. Both techniques rest on the "intrinsic dimensionality" hypothesis: the gradient subspace relevant for task adaptation is low-dimensional, so full-rank updates waste compute and memory on directions the task does not require.

---

## Definition

**Parameter-Efficient Fine-Tuning (PEFT)** is the family of methods that adapt a pretrained model to a new task by updating only a small subset of parameters — or a small number of newly introduced parameters — while keeping the vast majority of the pretrained weights frozen.

**LoRA (Low-Rank Adaptation)** specifically adds a trainable low-rank factorisation $\Delta W = \frac{\alpha}{r} BA$ to selected linear layers, where $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, and $r \ll \min(d, k)$.

**QLoRA** combines LoRA with 4-bit NF4 quantization of the frozen base weights, double quantization of quantization constants, and paged AdamW to manage memory spikes during gradient accumulation.

---

## Intuition

Think of a pretrained LLM as an expert consultant who already knows everything about language. You want this consultant to specialize in your niche — say, medical billing codes. Full fine-tuning is like putting the consultant through a complete re-education: expensive, slow, and risky (they might forget their prior knowledge). LoRA is like giving the consultant a small, targeted memo: "When you see insurance claim language, apply these specific adjustments." The memo is tiny (the low-rank matrices $A$ and $B$) and can be applied on top of the consultant's existing knowledge without erasing it.

The rank $r$ is the size of the memo. A memo with $r = 4$ says "there are 4 independent dimensions of adaptation needed." For most fine-tuning tasks, the number of genuinely new directions is small — the model already knows language, syntax, and facts; it just needs a small directional nudge toward the new task's style, format, or domain vocabulary.

The "intrinsic dimensionality" argument (Li et al. 2018, Aghajanyan et al. 2020) is the theoretical foundation: when fine-tuning NLP models, the effective dimensionality of the task-relevant gradient subspace is often in the range 10–1000, far below the millions of weight dimensions. LoRA exploits this by constraining updates to live in an $r$-dimensional subspace.

---

## The Math

### 5.2.1 Memory Cost of Full Fine-Tuning

For a model with $N$ parameters in BF16 (2 bytes per parameter), the Adam optimizer requires FP32 first and second moment estimates:

| Component | Bytes per parameter | 7B total | 13B total | 70B total |
|-----------|--------------------|---------:|----------:|----------:|
| Model weights (BF16) | 2 | 14 GB | 26 GB | 140 GB |
| Gradients (BF16) | 2 | 14 GB | 26 GB | 140 GB |
| Adam $m$ (FP32) | 4 | 28 GB | 52 GB | 280 GB |
| Adam $v$ (FP32) | 4 | 28 GB | 52 GB | 280 GB |
| **Total** | **12** | **84 GB** | **156 GB** | **840 GB** |

*All VRAM figures are mid-2026 snapshots. Activation memory adds further overhead depending on batch size and sequence length.*

A single H100 SXM has 80 GB of HBM3. Full fine-tuning of 70B requires ~840 GB — a minimum of 11 H100s using ZeRO-3 sharding, or ~$3,000/hour of cloud GPU at mid-2026 spot prices.

### 5.2.2 LoRA Forward Pass

Consider a linear layer:

$$h = W_0 x + b$$

where $W_0 \in \mathbb{R}^{d \times k}$ is the frozen pretrained weight, $x \in \mathbb{R}^k$ is the input, and $h \in \mathbb{R}^d$ is the output.

LoRA modifies this to:

$$\boxed{h = W_0 x + \frac{\alpha}{r} B A x}$$

where:

- $A \in \mathbb{R}^{r \times k}$ is initialized from $\mathcal{N}(0, \sigma^2)$ (random Gaussian, typically $\sigma = 1/\sqrt{k}$ Kaiming-style)
- $B \in \mathbb{R}^{d \times r}$ is initialized to $\mathbf{0}$
- $r$ is the rank (hyperparameter, typically 4–64)
- $\alpha$ is a scaling hyperparameter (commonly set to $r$ or $2r$)

The zero initialization of $B$ ensures that at the start of training, $\Delta W = BA = \mathbf{0}$, so the model begins in exactly the same state as the pretrained model. This is crucial: random initialization of both $A$ and $B$ would immediately break the pretrained representations.

**Why $B$ is zero and $A$ is random (not vice versa):** If $B = 0$, then $BA = 0$ regardless of $A$, giving a clean zero initialization. If we instead set $A = 0$ and $B$ random, the gradient $\partial L / \partial A = B^\top \partial L / \partial (BA)$ starts nonzero, but $B$ has no signal to guide it initially. The $B = 0$ convention is standard and ensures the base model's output is preserved exactly at step 0.

**Memory-efficient forward pass.** The key implementation insight is never materializing the full $d \times k$ matrix $\Delta W$. Instead, compute in two steps:

$$h_{\text{LoRA}} = B \underbrace{(Ax)}_{\in \mathbb{R}^r}$$

The intermediate vector $Ax$ has dimension $r \ll d$, so the two matrix-vector products cost $O(rk + dr)$ rather than $O(dk)$ for a full update.

### 5.2.3 Parameter Count Comparison

**Full fine-tuning** of a single weight matrix:

$$|\theta_{\text{full}}| = d \times k$$

**LoRA** of the same matrix at rank $r$:

$$|\theta_{\text{LoRA}}| = r \times k + d \times r = r(d + k)$$

**Compression ratio:**

$$\rho = \frac{r(d+k)}{dk} = \frac{r}{d} + \frac{r}{k} \approx \frac{2r}{d} \quad \text{(when } d \approx k\text{)}$$

For a typical attention projection with $d = k = 4096$ (Llama 7B's hidden dimension) and $r = 8$:

$$|\theta_{\text{full}}| = 4096 \times 4096 = 16{,}777{,}216$$

$$|\theta_{\text{LoRA}}| = 8 \times (4096 + 4096) = 65{,}536$$

$$\rho = \frac{65{,}536}{16{,}777{,}216} \approx 0.0039 \approx 0.39\%$$

For a full Llama 3 8B model with LoRA applied to all Q, K, V, O, gate, up, down projections at rank 8:

| Model | Total params | LoRA trainable (r=8, all 7 proj) | Compression |
|-------|-------------|----------------------------------|-------------|
| Llama 3 8B | 8.0B | ~21M | 0.26% |
| Llama 3 13B | 13.0B | ~34M | 0.26% |
| Llama 3 70B | 70.0B | ~161M | 0.23% |

### 5.2.4 Gradient Flow Through LoRA

During backpropagation, the loss gradients flow through the LoRA path:

$$\frac{\partial \mathcal{L}}{\partial A} = \frac{\alpha}{r} B^\top \frac{\partial \mathcal{L}}{\partial h} x^\top \in \mathbb{R}^{r \times k}$$

$$\frac{\partial \mathcal{L}}{\partial B} = \frac{\alpha}{r} \frac{\partial \mathcal{L}}{\partial h} (Ax)^\top \in \mathbb{R}^{d \times r}$$

Since $W_0$ is frozen, $\partial \mathcal{L} / \partial W_0 = 0$ — no gradient is computed or stored for the frozen weights. This is the primary source of memory savings: we eliminate gradient storage for $\sim 99.7\%$ of parameters.

The gradient with respect to $x$ (required to propagate gradients to earlier layers) passes through both paths:

$$\frac{\partial \mathcal{L}}{\partial x} = W_0^\top \frac{\partial \mathcal{L}}{\partial h} + \frac{\alpha}{r} A^\top B^\top \frac{\partial \mathcal{L}}{\partial h}$$

Note that $W_0^\top \frac{\partial \mathcal{L}}{\partial h}$ must be computed even though $W_0$ is frozen — we need this to propagate gradients backward through the network. Only the *update* to $W_0$ is suppressed, not the computation through it.

### 5.2.5 Merge and Unload

After training, the LoRA adapter can be fused into the base weights with zero inference overhead:

$$W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$$

This is an exact algebraic identity: the merged weight matrix produces *identical* outputs to the LoRA forward pass for all inputs. Merging is irreversible (the original $W_0$ is overwritten), but enables serving at full speed without any LoRA overhead.

Alternatively, adapters can remain separate for multi-task serving: load one base model, swap adapters between tasks at request time (sub-millisecond adapter swap in modern frameworks like LoRAX and vLLM).

### 5.2.6 QLoRA: 4-Bit NF4 Quantization

QLoRA introduces three interlocking innovations:

**NF4 (NormalFloat4) quantization.** The frozen base weights are quantized to 4 bits using a data-type optimized for normally distributed weights. Standard neural network weights after pretraining follow approximately $w \sim \mathcal{N}(0, \sigma^2)$ per layer. NF4 places the 16 quantization levels ($2^4 = 16$) at the quantiles of the standard normal distribution:

$$q_i = \Phi^{-1}\!\left(\frac{i + 0.5}{16}\right), \quad i = 0, 1, \ldots, 15$$

where $\Phi^{-1}$ is the inverse normal CDF (quantile function). This is information-theoretically optimal for normally distributed data — the quantization levels are spaced to minimize expected squared error under the normal distribution.

Compare NF4 to uniform INT4, which places levels at equal spacing $[-7.5, -6.5, \ldots, 6.5, 7.5]$: for a normal distribution, most weight values fall near zero and are poorly resolved by the uniform grid. NF4 places more levels near zero, where the distribution has its peak density.

Empirically:
$$\text{MSE}_{\text{NF4}} < \text{MSE}_{\text{INT4}} < \text{MSE}_{\text{FP4}}$$

The quantization is applied blockwise (block size 64 by default):

$$W^{(4\text{bit})}_{\text{block}} = \text{round}\!\left(\frac{W_{\text{block}}}{\sigma_{\text{block}}} \cdot 7.5\right), \quad \sigma_{\text{block}} = \text{absmax}(W_{\text{block}})$$

**Double quantization (DQ).** The per-block scaling constants $\sigma_{\text{block}}$ are themselves quantized to 8-bit floats (FP8), stored in blocks of 256. This reduces the overhead of storing quantization constants from $32 / 64 = 0.5$ bits/param to $8 / 256 \approx 0.031$ bits/param — a ~16× reduction in constant overhead. Total NF4 + DQ memory is approximately $4.127$ bits per parameter.

**Paged optimizers.** AdamW maintains FP32 $m$ and $v$ states for the LoRA parameters. During gradient accumulation over long sequences, these can cause memory spikes that exceed GPU HBM. QLoRA uses NVIDIA unified memory (via `bitsandbytes`) to page these optimizer states to CPU RAM when needed, preventing out-of-memory crashes without sacrificing correctness.

**QLoRA memory formula (mid-2026 snapshot):**

$$\text{Memory}_{\text{QLoRA}} \approx \underbrace{\frac{N_{\text{base}} \times 4.127}{8}}_{\text{NF4+DQ base}} + \underbrace{N_{\text{LoRA}} \times 12}_{\text{LoRA: BF16 weights + BF16 grads + FP32 m + FP32 v}}$$

For a 70B base with 161M LoRA params at rank 8:

$$\text{Memory} \approx \frac{70 \times 10^9 \times 4.127}{8 \times 10^9} + \frac{161 \times 10^6 \times 12}{10^9} \approx 36.1 \text{ GB} + 1.9 \text{ GB} \approx 38 \text{ GB}$$

This fits comfortably on a single H100 (80 GB), or two A6000s (48 GB each) with pipeline parallelism.

### 5.2.7 Extensions to LoRA

**DoRA (Weight-Decomposed Low-Rank Adaptation, Liu et al. 2024).** DoRA decomposes $W$ into a magnitude and direction:

$$W = \underbrace{m}_{\in \mathbb{R}^{1 \times k}} \cdot \underbrace{\frac{V}{\|V\|_c}}_{\text{unit column norm}}$$

where $m$ is the per-column magnitude vector and $V / \|V\|_c$ is the weight matrix with columns normalized to unit norm. DoRA then applies LoRA to the direction $V$:

$$W' = (m + \Delta m) \cdot \frac{V + \Delta V}{\|V + \Delta V\|_c}$$

The key insight: full fine-tuning typically modifies both magnitude and direction of weights, but standard LoRA only changes direction (since the scaling $\alpha/r$ acts as a magnitude shift). DoRA explicitly learns magnitude changes, recovering degrees of freedom that LoRA lacks. Empirically, DoRA achieves better benchmark performance at the same rank.

**rsLoRA (Rank-Stabilized LoRA, Kalajdzievski 2023).** Standard LoRA uses $\alpha/r$ scaling. As $r$ increases, the effective contribution of the adapter decreases (since random $BA$ has Frobenius norm scaling as $O(\sqrt{r})$, and dividing by $r$ gives $O(1/\sqrt{r})$ effective scale). rsLoRA replaces $\alpha/r$ with:

$$h_{\text{rsLoRA}} = W_0 x + \frac{\alpha}{\sqrt{r}} BAx$$

This stabilizes the variance of the adapter's contribution across ranks, making hyperparameter transfer (e.g., the optimal learning rate) consistent when ablating over $r$.

**LoftQ (Low-Rank plus Quantization init, Li et al. 2023).** Rather than initialising $A$ randomly and $B$ as zero, LoftQ decomposes the *quantization error*:

$$\epsilon = W_0 - Q(W_0)$$

via a truncated SVD: $\epsilon \approx U_r \Sigma_r V_r^\top$. Then:

$$B_{\text{init}} = U_r \Sigma_r^{1/2}, \quad A_{\text{init}} = \Sigma_r^{1/2} V_r^\top$$

So $B_{\text{init}} A_{\text{init}} \approx \epsilon = W_0 - Q(W_0)$, meaning the combined NF4 base plus LoRA adapter immediately approximates $W_0$ much more closely than NF4 alone. LoftQ typically gives faster convergence and higher final quality for QLoRA runs.

---

## Code

```python
"""
LoRA and QLoRA: manual math, PEFT library integration, training, and analysis.

Requirements:
    pip install transformers peft bitsandbytes accelerate datasets trl torch

All memory/cost figures are mid-2026 snapshots.
"""

import math
import numpy as np
import torch
import torch.nn as nn
from typing import Optional


# ════════════════════════════════════════════════════════════════════════════
# PART 1: Manual LoRA in NumPy — the math, unobscured by framework abstractions
# ════════════════════════════════════════════════════════════════════════════

class ManualLoRALayer:
    """
    Pure NumPy implementation of a LoRA-augmented linear layer.
    Forward: h = (W0 + alpha/r * B @ A) @ x
    Demonstrates initialization, forward pass, gradient shapes, and merge.
    """

    def __init__(self, d_out: int, d_in: int, rank: int, alpha: float, seed: int = 42):
        rng = np.random.default_rng(seed)

        # ── Frozen pretrained weight ──────────────────────────────────────
        # In a real pretrained model this would be loaded from a checkpoint.
        # We simulate with a small-std Gaussian (mimics typical pretrained weights).
        self.W0 = (rng.standard_normal((d_out, d_in)) * 0.02).astype(np.float32)

        # ── LoRA A: random initialization ──────────────────────────────────
        # Kaiming-uniform-style: std = 1/sqrt(d_in)
        std_a = 1.0 / math.sqrt(d_in)
        self.A = (rng.standard_normal((rank, d_in)) * std_a).astype(np.float32)

        # ── LoRA B: ZERO initialization ────────────────────────────────────
        # At step 0: B @ A = 0, so h = W0 @ x (identical to pretrained model)
        self.B = np.zeros((d_out, rank), dtype=np.float32)

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Cache for backward pass
        self._last_x: Optional[np.ndarray] = None
        self._last_Ax: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        h = W0 @ x  +  (alpha/r) * B @ (A @ x)

        We never materialize delta_W = (alpha/r)*B@A (shape d×k).
        Instead: compute A@x first (shape r), then B@(A@x) (shape d).
        Cost: O(r*k + d*r)  vs  O(d*k) for full update materialization.
        """
        Ax = self.A @ x           # (r,) — cheap projection to rank subspace
        lora_out = self.B @ Ax    # (d,) — project back to output space
        base_out = self.W0 @ x    # (d,) — frozen pretrained path
        # Cache for backward
        self._last_x = x.copy()
        self._last_Ax = Ax.copy()
        return base_out + self.scaling * lora_out

    def backward(self, grad_h: np.ndarray) -> dict:
        """
        Compute gradients for A and B.
        grad_h: gradient of loss w.r.t. output h, shape (d,)

        Returns dict of gradients and gradient w.r.t. input x.
        """
        assert self._last_x is not None, "Call forward() before backward()"

        # dL/dB = scaling * grad_h @ (A @ x)^T = scaling * grad_h * Ax^T
        # shape: (d,) outer (r,) => (d, r)
        grad_B = self.scaling * np.outer(grad_h, self._last_Ax)

        # dL/dA = scaling * B^T @ grad_h @ x^T
        # shape: (r, d) @ (d,) => (r,) outer (k,) => (r, k)
        BT_grad_h = self.B.T @ grad_h   # (r,)
        grad_A = self.scaling * np.outer(BT_grad_h, self._last_x)

        # dL/dx passes through both paths:
        # Frozen W0 path: W0^T @ grad_h  (needed for earlier layers)
        # LoRA path:      (alpha/r) * A^T @ B^T @ grad_h
        grad_x = (self.W0.T @ grad_h) + self.scaling * (self.A.T @ BT_grad_h)

        return {"grad_A": grad_A, "grad_B": grad_B, "grad_x": grad_x}

    def merge(self) -> np.ndarray:
        """
        W_merged = W0 + (alpha/r) * B @ A
        After merging, no LoRA overhead at inference. Result is identical to forward().
        """
        return self.W0 + self.scaling * (self.B @ self.A)

    def trainable_params(self) -> int:
        return self.A.size + self.B.size

    def compression_ratio(self) -> float:
        return self.trainable_params() / self.W0.size


def demo_lora_math():
    """Verify LoRA math: zero init, forward equivalence, merge equivalence."""
    print("=" * 64)
    print("LoRA Math Verification (NumPy)")
    print("=" * 64)

    d_out, d_in = 4096, 4096   # Llama-style hidden dim
    rank, alpha = 8, 16.0

    layer = ManualLoRALayer(d_out, d_in, rank, alpha)
    x = np.random.randn(d_in).astype(np.float32)

    print(f"A shape: {layer.A.shape},  B shape: {layer.B.shape}")
    print(f"Trainable params:  {layer.trainable_params():,}")
    print(f"Frozen params:     {layer.W0.size:,}")
    print(f"Compression ratio: {layer.compression_ratio()*100:.3f}%")

    # At init, B=0 => LoRA output == base model output
    h_base = layer.W0 @ x
    h_lora = layer.forward(x)
    print(f"\nAt init, |lora - base| max: {np.max(np.abs(h_lora - h_base)):.2e}  (should be ~0)")

    # After one step, B changes
    layer.B = np.random.randn(d_out, rank).astype(np.float32) * 0.01
    h_after = layer.forward(x)
    print(f"After step, |lora - base| max: {np.max(np.abs(h_after - h_base)):.4f}")

    # Merge: merged output should exactly equal LoRA output
    W_merged = layer.merge()
    h_merged = W_merged @ x
    print(f"Merge error: {np.max(np.abs(h_merged - h_after)):.2e}  (should be ~0)")

    # Gradient shapes
    grads = layer.backward(np.random.randn(d_out).astype(np.float32))
    print(f"\nGrad_A shape: {grads['grad_A'].shape}  (should be {rank}x{d_in})")
    print(f"Grad_B shape: {grads['grad_B'].shape}  (should be {d_out}x{rank})")
    print(f"Grad_x shape: {grads['grad_x'].shape}  (should be ({d_in},))")


# ════════════════════════════════════════════════════════════════════════════
# PART 2: PEFT library — LoRA on GPT-2 (runnable on CPU for demonstration)
# ════════════════════════════════════════════════════════════════════════════

def print_trainable_parameters(model) -> None:
    """Show number and fraction of trainable parameters. Call after get_peft_model()."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    frozen = total - trainable
    print(f"  Trainable: {trainable:>15,}  ({100*trainable/total:.4f}%)")
    print(f"  Frozen:    {frozen:>15,}  ({100*frozen/total:.4f}%)")
    print(f"  Total:     {total:>15,}")


def lora_on_gpt2():
    """
    Demonstrate LoRA on GPT-2 with the PEFT library.
    Runs on CPU with no GPU required — for understanding the API.
    For production, replace gpt2 with meta-llama/Meta-Llama-3-8B or similar.
    """
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from torch.optim import AdamW

    MODEL_ID = "gpt2"
    print(f"\nLoading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token   # GPT-2 has no pad token; use EOS

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)

    # ── Configure LoRA ─────────────────────────────────────────────────────
    # GPT-2's attention projection is c_attn (combined QKV) and c_proj (output).
    # For Llama/Mistral: ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,                        # rank: 4-16 for most tasks
        lora_alpha=16,              # effective scale = alpha/r = 2.0
        lora_dropout=0.05,          # dropout on LoRA layers (regularization)
        target_modules=["c_attn"],  # GPT-2: combined Q+K+V projection
        bias="none",                # do NOT train bias terms
        use_rslora=False,           # set True to use alpha/sqrt(r) scaling
        init_lora_weights="gaussian",  # A: Gaussian, B: zeros
    )

    model = get_peft_model(base_model, lora_config)
    print("\nAfter applying LoRA:")
    print_trainable_parameters(model)
    # Expected: ~0.24% trainable for GPT-2 r=8

    # ── Single training step ───────────────────────────────────────────────
    text = "The transformer architecture revolutionized natural language processing by"
    inputs = tokenizer(text, return_tensors="pt")
    labels = inputs["input_ids"].clone()   # next-token prediction: labels = input_ids

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=2e-4,       # LoRA LR: 1e-4 to 3e-4 (higher than full FT's 1e-5)
    )

    model.train()
    outputs = model(**inputs, labels=labels)
    loss = outputs.loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    print(f"\nTraining loss after 1 step: {loss.item():.4f}")

    # ── Save adapter (tiny file, not the full model) ───────────────────────
    model.save_pretrained("./lora_gpt2_adapter")
    tokenizer.save_pretrained("./lora_gpt2_adapter")
    # File saved: ~1-5 MB vs 490 MB for full GPT-2

    # ── Load adapter back ──────────────────────────────────────────────────
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    loaded_model = PeftModel.from_pretrained(base, "./lora_gpt2_adapter")
    print("Adapter loaded successfully")

    # ── Merge for zero-overhead inference ─────────────────────────────────
    merged = loaded_model.merge_and_unload()
    print(f"Merged model type: {type(merged).__name__}")
    # Result: standard GPT2LMHeadModel, no PEFT overhead


# ════════════════════════════════════════════════════════════════════════════
# PART 3: QLoRA configuration for large models (GPU required)
# ════════════════════════════════════════════════════════════════════════════

def qlora_config_template(model_name: str = "meta-llama/Meta-Llama-3-8B"):
    """
    Template for QLoRA fine-tuning of large models.
    Requires: 1x GPU with >= 12 GB VRAM for 7B, >= 40 GB for 70B.
    All memory estimates are mid-2026 snapshots.
    """
    # These imports are shown for documentation; comment out if running on CPU
    # from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    # from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

    # 4-bit quantization config (NF4 + double quantization)
    bnb_config_template = {
        "load_in_4bit": True,
        # bnb_4bit_quant_type: "nf4" is optimal for normally-distributed weights.
        # "fp4" is an alternative but NF4 is strictly better for typical LLM weights.
        "bnb_4bit_quant_type": "nf4",
        # Compute in BF16 after dequantization (NOT FP16 — avoids NaN on Ampere GPUs)
        "bnb_4bit_compute_dtype": "bfloat16",
        # Double quantization: quantize the per-block scaling constants to 8-bit.
        # Saves ~0.37 bits/param, nearly free quality cost.
        "bnb_4bit_use_double_quant": True,
    }

    lora_config_template = {
        "r": 64,                    # QLoRA paper used r=64 for best quality
        "lora_alpha": 16,           # effective scale = 16/64 = 0.25
        # All 7 projections: attention (q,k,v,o) + SwiGLU FFN (gate,up,down)
        # Including FFN layers typically adds 1-3% quality vs attention-only
        "target_modules": [
            "q_proj", "k_proj", "v_proj", "o_proj",    # attention
            "gate_proj", "up_proj", "down_proj",         # feed-forward
        ],
        "lora_dropout": 0.05,
        "bias": "none",
        "use_rslora": True,         # rank-stabilized: alpha/sqrt(r) scaling
        # LoftQ init: decomposes quantization error via SVD for better starting point
        # Better than random init especially at low rank or 4-bit quantization
        "init_lora_weights": "loftq",
    }

    training_hyperparams = {
        # Learning rate: 1e-4 to 3e-4 for LoRA (10-30x higher than full FT)
        # The alpha/r or alpha/sqrt(r) scaling modulates the effective step size
        "learning_rate": 2e-4,
        "num_train_epochs": 3,           # 1-3 for most instruction tuning tasks
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 4, # effective batch = 4*4 = 16
        "warmup_ratio": 0.03,            # 3% of total steps for linear warmup
        "lr_scheduler_type": "cosine",   # cosine decay after warmup
        "optim": "paged_adamw_32bit",    # paged: handle memory spikes gracefully
        "bf16": True,                    # BF16 compute (A100/H100); use fp16 on V100
        "gradient_checkpointing": True,  # recompute activations: saves ~40% VRAM
        "max_seq_length": 2048,
        "packing": True,                 # pack short sequences: 20-40% GPU util gain
    }

    print("QLoRA configuration template:")
    print("\nBitsAndBytes config:")
    for k, v in bnb_config_template.items():
        print(f"  {k}: {v}")
    print("\nLoRA config:")
    for k, v in lora_config_template.items():
        print(f"  {k}: {v}")
    print("\nTraining hyperparams:")
    for k, v in training_hyperparams.items():
        print(f"  {k}: {v}")


# ════════════════════════════════════════════════════════════════════════════
# PART 4: Memory and cost comparison table
# ════════════════════════════════════════════════════════════════════════════

def memory_comparison_table():
    """
    Print a detailed memory comparison for different fine-tuning approaches.
    All figures are mid-2026 snapshots, simplified model (exclude activation memory).
    """
    # Hidden dimension per model size (approximate for Llama-style architecture)
    h_dim = {7: 4096, 13: 5120, 70: 8192}
    n_layers = {7: 32, 13: 40, 70: 80}
    # 7 target modules per layer: q, k, v, o, gate, up, down
    n_target_modules = 7

    H100_PRICE_PER_HOUR = 2.50    # USD/GPU-hour, mid-2026 spot

    print("\nGPU Memory Comparison by Fine-Tuning Method (mid-2026 snapshot)")
    print("=" * 100)
    print(f"{'Config':35} {'N(B)':>5} {'Train params':>14} {'VRAM (train)':>14} "
          f"{'Min H100s':>10} {'$/hr':>8}")
    print("-" * 100)

    rows = [
        # (model_B, method, rank)
        (7,  "Full FT (BF16 + Adam FP32)",  None),
        (7,  "LoRA r=8  (BF16 base)",       8),
        (7,  "LoRA r=16 (BF16 base)",       16),
        (7,  "QLoRA r=16 (NF4 base)",       16),
        (7,  "QLoRA r=64 (NF4 base)",       64),
        (13, "Full FT (BF16 + Adam FP32)",  None),
        (13, "LoRA r=16 (BF16 base)",       16),
        (13, "QLoRA r=64 (NF4 base)",       64),
        (70, "Full FT (BF16 + Adam FP32)",  None),
        (70, "LoRA r=16 (BF16 base)",       16),
        (70, "QLoRA r=16 (NF4 base)",       16),
        (70, "QLoRA r=64 (NF4 base)",       64),
    ]

    prev_model = None
    for model_b, method, rank in rows:
        if prev_model != model_b:
            print()
            prev_model = model_b

        n = model_b * 1e9
        h = h_dim[model_b]
        nl = n_layers[model_b]

        if rank is not None:
            trainable = nl * n_target_modules * rank * (h + h)
        else:
            trainable = n

        if "Full" in method:
            mem = n * 12 / 1e9   # 2(weights) + 2(grads) + 4(m) + 4(v) = 12 bytes/param
        elif "QLoRA" in method:
            # NF4+DQ base: ~0.516 bytes/param (4.127 bits); LoRA params: 12 bytes
            mem = n * 0.516 / 1e9 + trainable * 12 / 1e9
        else:  # LoRA on BF16 base
            # Frozen BF16: 2 bytes/param; LoRA params: 12 bytes/param
            mem = n * 2 / 1e9 + trainable * 12 / 1e9

        min_gpus = max(1, math.ceil(mem / 80))
        cost_per_hr = min_gpus * H100_PRICE_PER_HOUR

        print(
            f"  {model_b}B {method:30} {model_b:>5}B "
            f"{trainable/1e6:>10.1f}M "
            f"{mem:>10.1f} GB "
            f"{min_gpus:>8}x H100 "
            f"${cost_per_hr:>6.2f}"
        )


# ════════════════════════════════════════════════════════════════════════════
# PART 5: Rank selection guide
# ════════════════════════════════════════════════════════════════════════════

RANK_GUIDE = [
    (4,   "Simple style transfer, classification, same-domain formatting",
           "Fastest; often underfit on knowledge-intensive tasks"),
    (8,   "General instruction following, chat tuning",
           "Solid default for most SFT tasks; ~256x compression for 4k hidden dim"),
    (16,  "Moderate domain shift, code/math specialization",
           "Good quality/cost balance; recommended for most production fine-tunes"),
    (32,  "Significant domain shift, new technical vocabulary",
           "Near full-FT quality on most benchmarks; use rsLoRA to stabilize"),
    (64,  "Large domain shift, complex reasoning tasks, QLoRA default",
           "QLoRA paper recommendation; LoftQ init strongly recommended"),
    (128, "Extreme domain shift, new language variant, research ablations",
           "Rarely needed; verify full FT wouldn't be cheaper"),
]

TARGET_MODULE_GUIDE = {
    "Llama 2/3, Mistral, Qwen 2.5, Gemma 2":
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "GPT-2 family":
        ["c_attn", "c_proj", "c_fc"],
    "Falcon":
        ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    "Minimum (attention only, lowest memory)":
        ["q_proj", "v_proj"],
    "Maximum (all linear layers)":
        "target_modules='all-linear'  (peft auto-discovers all nn.Linear layers)",
}


if __name__ == "__main__":
    demo_lora_math()

    print("\n")
    print("Rank selection guide:")
    print(f"{'Rank':>6}  {'Task type':40}  {'Notes':50}")
    print("-" * 100)
    for r, task, note in RANK_GUIDE:
        print(f"  r={r:<4}  {task:40}  {note}")

    print("\n")
    print("Target module guide:")
    for arch, modules in TARGET_MODULE_GUIDE.items():
        print(f"  {arch}:")
        print(f"    {modules}")

    print("\n")
    qlora_config_template()

    print("\n")
    memory_comparison_table()
```

---

## Diagrams

![LoRA decomposition](../../assets/part5-lora-decomposition.svg)

*The frozen weight $W_0$ (left path) carries pretrained knowledge. The LoRA path (right) first projects the input from dimension $k$ down to rank $r$ via $A$, then back up to $d$ via $B$. The sum $h = W_0 x + \frac{\alpha}{r} BAx$ combines both. After training, the two paths merge into a single updated matrix $W_0 + \frac{\alpha}{r} BA$ with zero inference overhead.*

---

## Best Practices & How to Improve

### Rank and Alpha Selection

Rank is the single most impactful LoRA hyperparameter and the primary quality/cost lever. The general guidance:

| Rank $r$ | Trainable % (7B, all 7 proj) | Use case | Recommended scaling |
|----------|------------------------------|----------|---------------------|
| 4 | 0.10% | Simple classification, formatting | Standard $\alpha/r$ |
| 8 | 0.21% | General instruction following | Standard $\alpha/r$ |
| 16 | 0.42% | Code, math, moderate domain shift | rsLoRA preferred |
| 32 | 0.83% | Significant domain shift | rsLoRA required |
| 64 | 1.66% | Large domain shift, QLoRA default | rsLoRA + LoftQ |
| 128 | 3.33% | Research ablations | rsLoRA + LoftQ |

For most production instruction-tuning tasks, `r=16, alpha=32, use_rslora=True` is a well-calibrated starting point. A quick rank ablation (train for 100 steps at each rank, evaluate on a small held-out set) almost always pays off before committing to a full run.

**DECREASING TRAINING/INFERENCE COST**:
- Use QLoRA (`load_in_4bit=True, bnb_4bit_quant_type="nf4"`) by default when GPU memory is the bottleneck — the overhead is ~5% forward pass latency but 4–8× memory reduction
- Enable `packing=True` in SFTTrainer: packs multiple short examples into one sequence, eliminating padding FLOPs and improving GPU utilization by 20–40% on typical instruction datasets
- Enable Flash Attention 2: `attn_implementation="flash_attention_2"` in `from_pretrained`; reduces attention memory from $O(T^2)$ to $O(T)$ and speeds up training ~2× for sequences >512 tokens
- After training, always `merge_and_unload()` before serving: eliminates the $2 \times r$ extra matrix-multiply per attention layer at inference time
- Use Unsloth (open-source, MIT) for 2–5× faster training and 30% less VRAM via fused triton kernels — drop-in replacement for TRL/PEFT

**IMPROVING LLM OUTPUT QUALITY**:
- Apply LoRA to all 7 projections (q, k, v, o, gate, up, down) rather than just q+v: including FFN layers improves factual recall and reasoning, at only ~3× more LoRA parameters
- Use LoftQ initialization (`init_lora_weights="loftq"`) for QLoRA runs: bootstraps adapters from the quantization residual, converging faster and to a better optimum
- Apply NEFTune noise regularization (`neftune_noise_alpha=5` in SFTTrainer): adds uniform noise to embedding inputs during training; consistently improves instruction-following quality, especially on AlpacaEval and MT-Bench
- Use DoRA (`use_dora=True` in LoraConfig when available) for quality-sensitive tasks: the magnitude-direction decomposition typically adds 1–3 benchmark points over standard LoRA at the same rank, with comparable memory

**SCALING LLMs**:
- LoRA enables teams without multi-million-dollar compute budgets to specialize models up to 70B parameters on a single server — this democratization is one of the most important practical trends in applied LLM work since 2023
- Multi-adapter serving (LoRA multiplexing) enables one production serving cluster to host hundreds of task-specific adaptations of the same base model, each consuming only ~50–200 MB of additional memory per adapter: frameworks like vLLM, LoRAX, and S-LoRA implement this with sub-millisecond adapter swap latency
- Continual learning via sequential LoRA: because the base model is frozen, adapting to a new task does not catastrophically forget the base model's general capabilities — the frozen weights preserve general language understanding while adapters capture task-specific adjustments

### Target Module Selection Guide

| Layer | Recommendation | Rationale |
|-------|---------------|-----------|
| `q_proj`, `v_proj` | Always include | Attention patterns are the primary mechanism for task adaptation |
| `k_proj` | Usually include | Query-key alignment; adds modest quality improvement |
| `o_proj` | Usually include | Output projection from attention to residual stream |
| `gate_proj`, `up_proj` | Include for knowledge tasks | SwiGLU FFN stores factual associations; critical for domain knowledge |
| `down_proj` | Include for best quality | Projects FFN output back to hidden dim; skip only for severe memory constraints |
| `embed_tokens` | Skip unless new vocabulary | Embedding layer; rarely needed for standard fine-tuning |
| Layer norms | Never | LoRA on layer norms adds noise without benefit |

---

## Common Pitfalls & Debugging

**1. `print_trainable_parameters()` shows 0% trainable**
- Cause: `target_modules` names do not match the model's actual layer names
- Fix: run `[n for n, _ in model.named_modules()]` to discover exact layer names; they vary between model families

**2. Out-of-memory despite QLoRA**
- Cause: gradient checkpointing not enabled; activation memory spikes at long sequences
- Fix: call `prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)`; reduce `max_seq_length`; use `packing=True`

**3. NaN loss with QLoRA**
- Cause: BF16 overflow in layer norms operating on 4-bit dequantized inputs
- Fix: `prepare_model_for_kbit_training` casts norms to FP32; ensure this is called *before* `get_peft_model`; never use `fp16=True` with QLoRA on Ampere GPUs

**4. Loss does not decrease**
- Cause: learning rate too low; effective LR from $\alpha/r$ scaling is much smaller than the nominal LR
- Fix: LoRA learning rates should be 1e-4 to 3e-4 (10–100× higher than full FT's 1e-5 to 1e-4); check that `requires_grad=True` on A and B tensors

**5. Loss spikes at high rank with standard LoRA**
- Cause: $\alpha/r$ scaling means the effective gradient scale decreases with $r$; as you increase $r$, the nominal LR becomes effectively smaller, not larger
- Fix: use rsLoRA (`use_rslora=True`) which uses $\alpha/\sqrt{r}$ — gradient scale is now consistent across ranks

**6. Merged model gives different outputs than adapter model**
- Cause: expected for quantized models — NF4 dequantization introduces rounding; the merge is exact only for BF16 base
- Fix: if quality matters, merge from BF16 base, not NF4; the difference is typically < 0.01 perplexity but can matter for safety-critical applications

**7. Inference latency higher than expected after loading adapter**
- Cause: adapter was not merged; the additional $A$ and $B$ multiplications add ~2× attention layer cost per LoRA layer
- Fix: call `model.merge_and_unload()` before production deployment

**8. Adapter-loaded model does not reproduce fine-tuned behaviour**
- Cause: `task_type` mismatch between training and loading `LoraConfig`; or tokenizer padding mismatch
- Fix: always save the adapter config alongside the tokenizer; specify `task_type` explicitly in `LoraConfig`

---

## 2026 State of the Art

*All figures are mid-2026 snapshots.*

| Method | Quant | Trainable params | Min GPU for 70B | Typical quality vs full FT |
|--------|-------|-----------------|-----------------|---------------------------|
| Full fine-tuning | BF16 | 100% | 11× H100 (ZeRO-3) | Baseline |
| LoRA r=16 | BF16 | ~0.4% | 3× H100 | -0.5 to +1 point (most benchmarks) |
| LoRA r=64 | BF16 | ~1.6% | 6× H100 | Near-identical |
| QLoRA r=16 | NF4 | ~0.4% | 1× H100 (80GB) | -1 to -2 points |
| QLoRA r=64 | NF4 | ~1.6% | 1× H100 (80GB) | -0.5 to -1 point |
| DoRA r=16 | BF16 | ~0.4% + magnitudes | 3× H100 | +1 to +2 over standard LoRA |
| GaLore | BF16 | ~100% (projected) | 2× H100 | Near full FT quality |

**Key 2026 trends:**
- **QLoRA is the default** for any fine-tuning where GPU memory is the binding constraint; virtually all open-source fine-tuning frameworks (Axolotl, LLaMA-Factory, Unsloth) default to QLoRA for models >7B
- **rsLoRA + LoftQ + DoRA** is the emerging "best practice stack" for quality-critical fine-tuning — each independently adds ~1 quality point for free
- **Multi-adapter serving** is mature and in production at multiple major LLM providers; vLLM's LoRA support allows dynamically loading/unloading adapters per request with latency overhead < 1ms
- **2-bit quantization** (AQLM, QuIP#, HQQ at 2-bit) is approaching NF4 quality, enabling 70B models on a single consumer GPU (24 GB)
- At mid-2026, a full QLoRA fine-tuning run for a 70B model on a custom 50k-example instruction dataset takes approximately 8–16 hours on 2× H100, costing $40–$80 in GPU rental — accessible to individual practitioners

---

## Hands-On Exercise

**Exercise 1 — Rank ablation study**
Fine-tune Llama 3 8B (or Mistral 7B) on 10,000 examples from `HuggingFaceH4/ultrachat_200k` using QLoRA at ranks $r \in \{4, 8, 16, 32, 64\}$. Hold everything constant (same LR, epochs, target modules). Evaluate each adapter on: (a) MT-Bench average score (using LLM-as-judge with `lm-evaluation-harness`), (b) training loss at convergence, (c) adapter file size in MB. Plot quality vs. rank and quality vs. adapter size. At what rank do you observe diminishing returns? Does switching from standard to rsLoRA change the optimal rank?

**Exercise 2 — Manual gradient verification**
Extend the `ManualLoRALayer` class to train on a synthetic regression task (input: 100-dim Gaussian, output: scalar; label: linear function of input). Implement SGD on $A$ and $B$ only, keeping $W_0$ frozen. Verify: (a) the gradient shapes match the derivations, (b) the loss decreases monotonically, (c) after 1000 steps, the LoRA adapter approximates the task's linear function (the residual $f_{\text{target}} - W_0$ should be low-rank). What is the minimum rank needed to capture a rank-4 function?

**Exercise 3 — Multi-adapter serving**
Load Llama 3 8B once in memory using the PEFT library. Train two separate adapters: one on `sahil2801/CodeAlpaca-20k` (code generation) and one on `yahma/alpaca-cleaned` (general instruction following). Implement a simple classifier that routes requests to the appropriate adapter based on the presence of code keywords in the prompt. Measure: (a) inference latency with and without adapter switching, (b) performance degradation when the wrong adapter is applied, (c) whether the base model's general capabilities are preserved on MMLU after loading each adapter.

---

## Further Reading

- **Hu et al. (2021)** "LoRA: Low-Rank Adaptation of Large Language Models." arXiv:2106.09685. Original formulation; validates on GPT-2 and GPT-3 fine-tuning benchmarks.
- **Dettmers et al. (2023)** "QLoRA: Efficient Finetuning of Quantized LLMs." arXiv:2305.14314. NF4, double quantization, paged optimizers; 65B fine-tuning on a single GPU.
- **Liu et al. (2024)** "DoRA: Weight-Decomposed Low-Rank Adaptation." arXiv:2402.09353. Magnitude-direction decomposition; consistently improves over LoRA at the same rank.
- **Kalajdzievski (2023)** "A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA." arXiv:2312.03732. rsLoRA: $\alpha/\sqrt{r}$ for consistent training across ranks.
- **Li et al. (2023)** "LoftQ: LoRA-Fine-Tuning-Aware Quantization for Large Language Models." arXiv:2310.08659. SVD initialization from quantization residual.
- **Li et al. (2018)** "Measuring the Intrinsic Dimension of Objective Landscapes." arXiv:1804.08838. Theoretical foundation for why low-rank adaptation works.
- **Aghajanyan et al. (2020)** "Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning." arXiv:2012.13255. Empirical validation across GLUE/SuperGLUE tasks.
- **Zhao et al. (2024)** "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection." arXiv:2403.03507. Full-parameter updates at LoRA memory cost.

---

## Related Topics

- [5.1 Pretraining & Scaling Laws](01-pretraining-scaling-laws.md) — the base model that LoRA adapts; scaling decisions affect the optimal adapter strategy
- [5.3 Supervised Fine-Tuning](03-supervised-fine-tuning.md) — instruction tuning is the primary use case for LoRA and QLoRA in practice
- [5.4 Alignment: RLHF, DPO & GRPO](04-alignment-rlhf-dpo-grpo.md) — LoRA is the standard adapter for reward model training and DPO policy fine-tuning
- [5.6 Quantization & Distillation](06-quantization-distillation.md) — NF4, INT4, and quantization techniques underlying QLoRA
