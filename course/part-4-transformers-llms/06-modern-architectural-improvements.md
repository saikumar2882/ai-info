# 4.6 Modern Architectural Improvements

> [← Part 4 index](README.md) · [Course home](../README.md)

**TL;DR.** The 2017 vanilla Transformer has been systematically optimized over seven years into the architecture underlying 2025–2026 frontier LLMs. Five interlocking improvements dominate modern designs: Grouped-Query Attention (GQA) slashes KV-cache memory by 8× or more; FlashAttention rewrites the attention kernel to avoid materializing the O(n²) attention matrix in slow HBM memory; RMSNorm drops the mean-centering step of LayerNorm for a 20% speedup with no quality loss; SwiGLU replaces the standard GELU FFN with a gated variant that consistently outperforms it at equal compute; and Mixture-of-Experts (MoE) scales total parameters without scaling active compute per token. Every frontier model (Llama 4, GPT-4o, Gemini 1.5, DeepSeek-V3, Qwen 3) uses all five.

---

## Definition

Modern Transformer architectural improvements are a set of targeted modifications to the original "Attention Is All You Need" architecture that improve computational efficiency, memory footprint, training stability, or model quality — typically without changing the fundamental attention-based computation graph. They operate at four levels:

1. **Attention mechanism efficiency** — GQA and FlashAttention reduce the KV-cache memory footprint and attention kernel HBM bandwidth, respectively.
2. **Normalization** — RMSNorm replaces LayerNorm, removing the mean-centering step and the bias parameter for a leaner, faster norm.
3. **Feed-forward activation** — SwiGLU replaces the standard GELU two-matrix FFN with a gated three-matrix variant that empirically produces lower perplexity at matched compute.
4. **Parameter scaling** — Mixture-of-Experts replaces the dense FFN with a collection of expert FFNs and a learned router, decoupling total parameter count from active compute per token.

Together, they form the engineering stack that made 70B+ parameter dense models and 600B+ MoE models practically trainable and deployable on current GPU hardware. None of these changes is individually revolutionary; their combined effect is.

---

## Intuition

The original Transformer was like a proof-of-concept sports car — it demonstrated the concept worked, but it burned fuel (memory and compute) wildly. Modern LLMs are Formula 1 cars: same basic engine (self-attention + FFN), but with radically improved engineering throughout.

**FlashAttention** is like redesigning fuel injection. The vanilla attention kernel constantly reads and writes the full $n \times n$ attention score matrix to slow HBM (GPU main memory), just as an inefficient engine wastes fuel pumping it back and forth. FlashAttention instead feeds the GPU SRAM perfectly sized work units — tiles of Q, K, V that fit in the fast on-chip cache — so the slow memory bus is barely touched. The engine runs the same cycle; the fuel delivery is transformed.

**GQA** is like rethinking the transmission. In a car with 64 drivers (query heads) and 64 gear sets (KV heads), each driver needs their own gear set sitting in the trunk (KV cache). GQA says: give 8 drivers a shared gear set. Instead of 64 gear sets consuming the trunk, you only need 8. The 64 drivers still independently choose their own gear ratios (queries), but they draw from a shared transmission (KV). Memory consumption falls 8×.

**RMSNorm and SwiGLU** are aerodynamics — less drag, same speed. RMSNorm removes the mean-centering arithmetic from LayerNorm (about 20% fewer operations) without any detectable quality change. SwiGLU replaces the GELU activation in the FFN with a gated variant that consistently achieves lower perplexity at the same parameter budget. Neither is a dramatic architectural overhaul; each is a measured improvement that compounds across 80+ layers.

**MoE** is a turbo that only kicks in when needed. A dense model activates all its parameters for every single token — the word "the" and the phrase "derive the Fourier transform" both run through the same 28 billion parameters. MoE replaces the FFN with a bank of specialized expert networks and routes each token only to the 2 or 8 experts most relevant to it. Total capacity grows to hundreds of billions of parameters; cost per token stays fixed.

---

## The Math

### 4.6.1 Multi-Query Attention (MQA) and Grouped-Query Attention (GQA)

#### Standard Multi-Head Attention

Standard Multi-Head Attention (MHA) with $H$ heads projects queries, keys, and values into $H$ independent subspaces:

$$Q_i = x W_i^Q, \quad K_i = x W_i^K, \quad V_i = x W_i^V$$

where $W_i^Q, W_i^K, W_i^V \in \mathbb{R}^{d \times d_k}$ and $d_k = d / H$.

$$\text{head}_i = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i$$

$$\text{MHA}(x) = \text{Concat}(\text{head}_1, \ldots, \text{head}_H) W^O$$

During autoregressive inference, the keys and values for all previous positions must be stored for each layer. This is the **KV cache**:

$$\text{KV cache per layer per token} = 2 \times H \times d_k \text{ values}$$

$$\text{Total KV cache} = 2 \times L \times H \times d_k \times T \text{ values}$$

where $L$ = number of layers, $T$ = sequence length so far.

#### Multi-Query Attention (MQA)

Shazeer (2019) proposed sharing a single $K$ and $V$ projection across all $H$ query heads:

$$\text{MQA}(Q_i, K, V) = \text{softmax}\!\left(\frac{Q_i K^\top}{\sqrt{d_k}}\right) V, \quad i = 1, \ldots, H$$

Here $W^K \in \mathbb{R}^{d \times d_k}$ and $W^V \in \mathbb{R}^{d \times d_k}$ are shared (not replicated $H$ times). The KV cache shrinks by a factor of $H$. The quality penalty is measurable but small; the memory savings are massive.

#### Grouped-Query Attention (GQA)

Ainslie et al. (2023) found an intermediate that recovers most of MQA's memory savings while largely recovering MHA's quality: partition the $H$ query heads into $G$ groups, where $G$ divides $H$. Each group shares one K/V head:

$$\text{GQA}_g(Q_{g,j}, K_g, V_g) = \text{softmax}\!\left(\frac{Q_{g,j} K_g^\top}{\sqrt{d_k}}\right) V_g$$

where $g = 1, \ldots, G$ indexes the group and $j = 1, \ldots, H/G$ indexes the query head within the group.

The KV cache is $H/G$ times smaller than MHA. The memory formula in bytes is:

$$\text{KV cache} = 2 \times L \times G \times T \times d_k \times b$$

where $b$ = bytes per element (2 for fp16/bf16, 4 for fp32).

#### Concrete Example: Llama 3 70B

Llama 3 70B has $L = 80$ layers, $H = 64$ query heads, $G = 8$ KV heads, $d_k = 128$, stored in bf16:

$$\text{KV cache at } T = 4096 = 2 \times 80 \times 8 \times 4096 \times 128 \times 2 = 1{,}342{,}177{,}280 \approx 1.25 \text{ GB}$$

The hypothetical MHA equivalent ($G = 64$) would require:

$$1.25 \times 8 = 10 \text{ GB}$$

At $T = 32{,}768$ tokens, MHA would require 80 GB — the entire memory of an A100 — just for the KV cache, leaving nothing for model weights or activations. GQA makes long-context inference feasible.

---

### 4.6.2 FlashAttention

#### The Memory Problem with Standard Attention

Standard attention requires materializing the full $n \times n$ attention score matrix $S = QK^\top / \sqrt{d_k}$ in HBM (the GPU's main DRAM):

- Memory: $O(n^2)$ for $S$, $O(n^2)$ for $P = \text{softmax}(S)$, $O(nd)$ for output
- HBM read/writes: proportional to $n^2$ — the bottleneck is memory bandwidth, not arithmetic

For $n = 32{,}768$ and $d = 128$, the attention matrix $S$ alone occupies $32768^2 \times 2 = 2.1$ GB. Writing and re-reading this from HBM on every forward pass is extremely wasteful when GPU SRAM (L2 / shared memory, $\approx$ 20–40 MB on an A100) sits mostly idle.

#### The FlashAttention Insight

Dao et al. (2022) observed that attention can be computed in tiles that fit entirely in SRAM, avoiding the $O(n^2)$ HBM write entirely. The key algorithmic tool is the **online softmax** trick (Milakov & Gimelshein, 2018).

Recall that computing $\text{softmax}(\mathbf{s})$ naively requires two passes: one to find $\max_i s_i$ (for numerical stability), and one to compute $e^{s_i - \max} / \sum_j e^{s_j - \max}$. The online trick fuses these into a single pass by maintaining running statistics.

For the $j$-th block of keys/values:

$$m_j = \max(m_{j-1},\ \max_i S_{ij})$$

$$\ell_j = e^{m_{j-1} - m_j} \ell_{j-1} + \sum_i e^{S_{ij} - m_j}$$

$$O_j = \frac{e^{m_{j-1} - m_j} \ell_{j-1} O_{j-1} + \sum_i e^{S_{ij} - m_j} V_i}{\ell_j}$$

This allows processing K/V blocks sequentially — keeping only the running max $m_j$, sum $\ell_j$, and partial output $O_j$ in SRAM — without ever storing the full $n \times n$ matrix.

#### IO Complexity

Standard attention HBM read/writes: $O(n^2 d)$

$$\text{FlashAttention HBM reads/writes} = O\!\left(\frac{n^2 d^2}{M}\right)$$

where $M$ = SRAM size. For $M = 20$ MB, $d = 128$, and $n = 8192$, FlashAttention performs roughly $\frac{20 \times 10^6}{128^2} \approx 1220$ times fewer HBM accesses per unit of compute than standard attention. The result is a 2–4× end-to-end speedup on A100 GPUs for typical transformer training workloads.

#### Backward Pass

Standard backpropagation through attention stores $P$ (the $n \times n$ softmax output) in the forward pass for reuse in the backward pass. This requires $O(n^2)$ memory just for activations.

FlashAttention instead **recomputes** attention from $Q, K, V$ in the backward pass using the same tiled approach. The softmax normalization statistics $(m, \ell)$ computed in the forward pass are stored (just $O(n)$), and attention is recomputed from scratch during the backward pass. This trades a small amount of redundant compute for a dramatic reduction in activation memory.

#### FlashAttention-2 and FlashAttention-3

FlashAttention-2 (Dao, 2023) introduced:
- Parallelism over query blocks in addition to KV blocks — allows better GPU utilization when sequence length exceeds the number of thread blocks
- Fewer non-matrix-multiply FLOPs (non-matmul ops are less efficiently accelerated on tensor cores)
- Achieves approximately 72% of theoretical A100 MFU vs ~50% for FlashAttention-1

FlashAttention-3 (Shah et al., 2024) targets the H100 Hopper architecture:
- Asynchronous memory copy using Hopper's tensor memory accelerator (TMA)
- Warp specialization: separate warp groups for data movement vs computation, reducing pipeline stalls
- FP8 support for even higher throughput
- Achieves approximately 75% of theoretical H100 FLOP/s

---

### 4.6.3 RMSNorm

#### Standard LayerNorm

Layer Normalization (Ba et al., 2016) normalizes each token's hidden state independently across the feature dimension. For $\mathbf{x} \in \mathbb{R}^d$:

$$\text{LayerNorm}(\mathbf{x}) = \frac{\mathbf{x} - \mu}{\sigma} \odot \boldsymbol{\gamma} + \boldsymbol{\beta}$$

where:

$$\mu = \frac{1}{d}\sum_{i=1}^d x_i, \qquad \sigma = \sqrt{\frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2 + \epsilon}$$

and $\boldsymbol{\gamma}, \boldsymbol{\beta} \in \mathbb{R}^d$ are learned scale and shift (bias) parameters.

#### RMSNorm

Root Mean Square Layer Normalization (Zhang & Sennrich, 2019) removes the mean-centering step. It normalizes only by the RMS of the activations:

$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \boldsymbol{\gamma}$$

$$\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}$$

The learnable parameters are only $\boldsymbol{\gamma} \in \mathbb{R}^d$ — no bias $\boldsymbol{\beta}$.

#### Why It Works

The theoretical justification is that the mean-centering step in LayerNorm is unnecessary when activations are already approximately zero-mean. Attention and FFN activations in a well-initialized transformer tend to be zero-mean by construction (the projection weights are zero-mean initialized, and the nonlinearities used in modern LLMs are approximately odd functions near zero).

Dropping mean-centering eliminates:
- One pass over $d$ values to compute $\mu$
- One subtraction of $\mu$ from all $d$ values
- The bias vector $\boldsymbol{\beta}$ (halving the number of norm parameters)

This amounts to approximately 20% fewer floating-point operations per normalization call. Multiplied across all attention and FFN layers, it is a measurable training throughput gain.

Empirical results from multiple independent works (Llama, PaLM, DeepSeek) confirm similar or slightly better perplexity vs LayerNorm at matched compute.

#### Pre-norm vs Post-norm Placement

The original Transformer used **post-norm** (LayerNorm after the residual addition). Modern LLMs universally use **pre-norm** (RMSNorm before the sub-layer, not after):

$$\text{Pre-norm attention block:} \quad \mathbf{h} = \mathbf{x} + \text{Attention}(\text{RMSNorm}(\mathbf{x}))$$

$$\text{Pre-norm FFN block:} \quad \mathbf{y} = \mathbf{h} + \text{FFN}(\text{RMSNorm}(\mathbf{h}))$$

Pre-norm improves training stability at large scale because the residual stream $\mathbf{x}$ passes through unchanged — gradients flow directly through the skip connection without being modulated by the norm. Post-norm can cause gradient magnitude to decrease sharply through depth, requiring careful learning rate warmup schedules. Pre-norm is more forgiving.

---

### 4.6.4 SwiGLU

#### Standard FFN with GELU

The standard Transformer FFN applies a GELU activation after a linear expansion:

$$\text{FFN}_{\text{GELU}}(\mathbf{x}) = W_2 \cdot \text{GELU}(W_1 \mathbf{x})$$

Two weight matrices: $W_1 \in \mathbb{R}^{d \times d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$. Standard choice: $d_{\text{ff}} = 4d$. Total parameters: $2 \times d \times 4d = 8d^2$.

#### Gated Linear Units (GLU)

Dauphin et al. (2017) proposed Gated Linear Units, which use a sigmoid gate to control information flow:

$$\text{GLU}(\mathbf{x}) = (W_1 \mathbf{x}) \odot \sigma(W_2 \mathbf{x})$$

The sigmoid gate $\sigma(W_2 \mathbf{x})$ learns a soft binary mask over features: values near 1 pass through, values near 0 are suppressed. This gives the network a way to learn feature selection, not just feature transformation.

#### SwiGLU

Shazeer (2020) replaced the sigmoid gate with Swish (also called SiLU) and added a third independent projection:

$$\text{SwiGLU}(\mathbf{x}) = W_2 \cdot \big(\text{Swish}(W_1 \mathbf{x}) \odot W_3 \mathbf{x}\big)$$

where:

$$\text{Swish}(\mathbf{z}) = \mathbf{z} \odot \sigma(\mathbf{z}) = \frac{\mathbf{z}}{1 + e^{-\mathbf{z}}}$$

Three weight matrices: $W_1, W_3 \in \mathbb{R}^{d \times d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$. $W_1$ computes the "activation" branch (passed through Swish). $W_3$ computes the "gate" branch (linear). Their element-wise product $\text{Swish}(W_1 \mathbf{x}) \odot W_3 \mathbf{x}$ produces a gated, smooth selection of features that $W_2$ then down-projects.

#### Parameter Parity

Using three matrices but maintaining the same total parameter count as the vanilla FFN requires adjusting $d_{\text{ff}}$:

$$3 \times d \times d_{\text{ff}}^{\text{SwiGLU}} = 2 \times d \times 4d = 8d^2$$

$$d_{\text{ff}}^{\text{SwiGLU}} = \frac{8d}{3} \approx 2.67d$$

In practice, this is rounded up to the nearest multiple of 64 (or 128 on H100) for GPU tensor core alignment:

$$d_{\text{ff}}^{\text{SwiGLU}} = \left\lfloor \frac{8d/3 + 63}{64} \right\rfloor \times 64$$

For $d = 4096$: $\lfloor 10922.67 / 64 \rfloor \times 64 = 170 \times 64 = 10{,}880$.

For $d = 8192$ (Llama 3 70B): $\lfloor 21845.33 / 64 \rfloor \times 64 = 341 \times 64 = 21{,}824$. Llama 3 70B rounds further to 28{,}672 because it targets a specific total parameter budget.

#### Empirical Gains

Shazeer's (2020) ablations showed consistent $\sim$0.5–1.0 perplexity point improvement from SwiGLU over GELU FFN at matched parameter and compute budgets. The pattern has been independently confirmed by PaLM, Llama 1/2/3, Gemma, Qwen, and many others. The gain is consistent but modest — SwiGLU is not the dominant factor in model quality, but it is essentially free given it matches the parameter count of the alternative.

---

### 4.6.5 Mixture-of-Experts (MoE)

#### Motivation

A dense Transformer FFN applies the same set of parameters to every token, regardless of content. A token like "photosynthesis" and a token like "hello" both flow through exactly the same 28B parameters. MoE relaxes this: different tokens route to different experts, so the model can specialize different experts for different kinds of content.

The key property: **total parameters scale with the number of experts, but active parameters per token do not.**

#### Router and Top-k Selection

Replace each dense FFN with $E$ expert FFNs and a learned router. For input $\mathbf{x} \in \mathbb{R}^d$, the router computes gate logits:

$$\mathbf{g} = W_{\text{gate}} \mathbf{x} \in \mathbb{R}^E$$

where $W_{\text{gate}} \in \mathbb{R}^{E \times d}$ is a learned linear projection.

Top-$k$ routing selects the $k$ experts with the highest gate logits:

$$\mathcal{E}(\mathbf{x}) = \text{TopK}(\mathbf{g}, k)$$

The routing weights are normalized over the selected $k$ experts only (not all $E$):

$$s_i(\mathbf{x}) = \frac{e^{g_i}}{\sum_{j \in \mathcal{E}(\mathbf{x})} e^{g_j}}, \quad i \in \mathcal{E}(\mathbf{x})$$

The MoE output is the weighted sum of the selected expert outputs:

$$\text{MoE}(\mathbf{x}) = \sum_{i \in \mathcal{E}(\mathbf{x})} s_i(\mathbf{x}) \cdot \text{FFN}_i(\mathbf{x})$$

**Total parameters:** $E \times \text{FFN params}$ (plus the router $W_{\text{gate}}$, which is negligible).
**Active parameters per token:** $k \times \text{FFN params}$ — independent of $E$.

With $E = 8$, $k = 2$: total params are $8\times$ a dense model, but each token runs through only $2$ experts — the active compute is $2/8 = 0.25\times$ that of using all 8 at once (i.e., $2\times$ a single dense model equivalent).

#### Load Balancing Auxiliary Loss

Without regularization, the router collapses: one or two popular experts receive nearly all tokens, and the rest atrophy. This is called **routing collapse**.

Fedus et al. (2022) introduced an auxiliary load balancing loss added to the main language modeling loss:

$$\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot p_i$$

where:
- $f_i = \frac{1}{T} \sum_{t=1}^{T} \mathbb{1}[i \in \mathcal{E}(\mathbf{x}_t)]$ — fraction of tokens (out of $T$ in the batch) routed to expert $i$
- $p_i = \frac{1}{T} \sum_{t=1}^{T} \text{softmax}(\mathbf{g}_t)_i$ — mean routing probability for expert $i$
- $\alpha \approx 10^{-2}$ — coefficient controlling the strength of load balancing relative to the LM loss

The product $f_i \cdot p_i$ is minimized when load is perfectly uniform ($f_i = p_i = 1/E$ for all $i$), and is maximized when a single expert receives all tokens. The factor of $E$ ensures the loss magnitude is stable regardless of the number of experts.

#### Expert Capacity and Token Dropping

Batched GPU computation requires fixed tensor shapes, but different experts receive different numbers of tokens. To handle this, each expert is assigned a capacity $C$:

$$C = \frac{T}{E} \times \text{capacity\_factor}$$

where $T$ is the total number of tokens in the batch. With perfect load balancing and $\text{capacity\_factor} = 1.0$, each expert receives exactly $T/E$ tokens. A capacity factor of 1.25 tolerates 25% imbalance before tokens are dropped.

Tokens that exceed an expert's capacity are either **dropped** (skipped, with the residual stream passing through unchanged) or handled by an **overflow expert**. Token dropping causes silent quality degradation; monitoring the drop rate during training is essential.

#### Expert Parallelism

MoE models are typically distributed with **expert parallelism**: the $E$ experts are partitioned across multiple GPUs (e.g., 8 experts per GPU × 32 GPUs = 256 experts). All GPUs hold the same attention layers and router; each holds only its local experts.

This requires **all-to-all communication**: tokens from any GPU may be assigned to experts on any other GPU. After expert computation, tokens are scattered back to their origin GPUs. This all-to-all adds latency overhead that grows with the number of GPUs and token batch size, and is one of the main engineering challenges of large MoE deployment.

#### DeepSeek-V3 MoE Design (2024)

DeepSeek-V3 represents the current state of the art in MoE design:
- 256 routed experts + 1 always-active shared expert
- Top-2 routing per token (so each token activates 2 routed + 1 shared = 3 experts)
- 671B total parameters, 37B active per token
- Fine-grained experts: each expert is smaller than in Mixtral-style designs, but there are many more of them
- **Auxiliary-loss-free load balancing**: instead of adding $\mathcal{L}_{\text{aux}}$ to the training loss, DeepSeek-V3 adds a small learnable bias term to each expert's gate logit. The bias is updated by a simple rule: if expert $i$ is overloaded, decrease its bias; if underloaded, increase it. This avoids the tradeoff between LM loss quality and load balancing.

---

## Code

### Block 1: RMSNorm

```python
# Block 1: RMSNorm — clean implementation with comparison to LayerNorm
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).
    
    Simpler than LayerNorm: no mean subtraction, no bias parameter.
    Used in: Llama, Mistral, Falcon, Qwen, DeepSeek, and most modern LLMs.
    
    Args:
        dim: hidden dimension size
        eps: small constant for numerical stability (avoids division by zero)
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # Learnable per-dimension scale parameter (initialized to 1)
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS: sqrt(mean(x^2))
        # rsqrt = 1/sqrt for efficiency
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to float32 for norm computation (avoids fp16 underflow),
        # then cast back to original dtype — standard practice
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


def compare_norms(batch=4, seq=16, dim=512):
    """Verify RMSNorm and LayerNorm produce similar normalization behavior."""
    x = torch.randn(batch, seq, dim) * 5  # unnormalized activations

    ln  = nn.LayerNorm(dim)
    rms = RMSNorm(dim)

    with torch.no_grad():
        out_ln  = ln(x)
        out_rms = rms(x)

    print("LayerNorm output  — mean: {:.4f}, std: {:.4f}".format(
        out_ln.mean().item(), out_ln.std().item()))
    print("RMSNorm output    — mean: {:.4f}, std: {:.4f}".format(
        out_rms.mean().item(), out_rms.std().item()))

    # Count parameters
    print(f"\nLayerNorm params:  {sum(p.numel() for p in ln.parameters())} (weight + bias)")
    print(f"RMSNorm params:    {sum(p.numel() for p in rms.parameters())} (weight only)")


if __name__ == "__main__":
    compare_norms()
```

### Block 2: SwiGLU Feed-Forward Network

```python
# Block 2: SwiGLU Feed-Forward Network
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SwiGLUFFN(nn.Module):
    """
    SwiGLU Feed-Forward Network (Shazeer 2020).
    
    Used in Llama, PaLM, Mistral, Gemma, and other modern LLMs.
    Replaces the 2-matrix GELU FFN with a 3-matrix gated variant.
    
    Parameter count: 3 * dim * hidden_dim
    To match vanilla FFN (2 * dim * 4*dim = 8*dim^2):
        hidden_dim = 8*dim/3, rounded up to multiple of 64.
    """
    def __init__(self, dim: int, hidden_dim: int = None, multiple_of: int = 64):
        super().__init__()
        if hidden_dim is None:
            # Compute hidden dim for parameter parity with 4x FFN
            # SwiGLU needs 3 matrices, so hidden = 8d/3 ≈ 2.67d
            hidden_dim = int(2 * (4 * dim) / 3)  # = 8d/3
            # Round up to nearest multiple for GPU alignment
            hidden_dim = multiple_of * math.ceil(hidden_dim / multiple_of)

        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # gate
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)  # value
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # down-projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # w1 branch: apply Swish activation (also called SiLU in PyTorch)
        # w3 branch: linear (no activation) — this is the gate
        # Element-wise product: selectively pass features through based on gate
        # w2: down-project back to model dimension
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class VanillaGELUFFN(nn.Module):
    """Standard FFN with GELU, for comparison."""
    def __init__(self, dim: int, expansion: int = 4):
        super().__init__()
        self.w1 = nn.Linear(dim, dim * expansion, bias=False)
        self.w2 = nn.Linear(dim * expansion, dim, bias=False)

    def forward(self, x):
        return self.w2(F.gelu(self.w1(x)))


def compare_ffn_params(dim=4096):
    vanilla = VanillaGELUFFN(dim)
    swiglu  = SwiGLUFFN(dim)
    n_vanilla = sum(p.numel() for p in vanilla.parameters())
    n_swiglu  = sum(p.numel() for p in swiglu.parameters())
    print(f"dim={dim}")
    print(f"  Vanilla GELU FFN (4x):  {n_vanilla:,} params  (hidden={dim*4})")
    print(f"  SwiGLU FFN (8/3x):      {n_swiglu:,} params  (hidden={swiglu.w1.out_features})")
    print(f"  Ratio: {n_swiglu/n_vanilla:.3f}x  (ideally 1.000)")


if __name__ == "__main__":
    compare_ffn_params(4096)
    compare_ffn_params(8192)
```

### Block 3: Grouped-Query Attention (GQA)

```python
# Block 3: Grouped-Query Attention (GQA)
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Expand KV heads to match the number of Q heads.
    
    Input:  (batch, seq, n_kv_heads, head_dim)
    Output: (batch, seq, n_kv_heads * n_rep, head_dim)
    
    This is the "expand" step in GQA — conceptually, each KV head
    is shared by n_rep query heads.
    """
    if n_rep == 1:
        return x  # MHA: no expansion needed
    bs, slen, n_kv_heads, head_dim = x.shape
    return (
        x[:, :, :, None, :]                              # (bs, slen, n_kv_heads, 1, head_dim)
         .expand(bs, slen, n_kv_heads, n_rep, head_dim)  # broadcast along rep dim
         .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention (Ainslie et al., 2023).
    
    Generalizes MHA (n_kv_heads == n_heads) and MQA (n_kv_heads == 1).
    All frontier models (Llama 3, Mistral, Qwen, Gemma) use GQA.
    
    Memory savings: KV cache is (n_kv_heads / n_heads) x smaller than MHA.
    Llama 3 70B: 64 Q heads, 8 KV heads → 8x KV cache reduction.
    """
    def __init__(
        self,
        dim:        int,  # model hidden dimension
        n_heads:    int,  # number of query heads
        n_kv_heads: int,  # number of key/value heads (<= n_heads)
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads    = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep      = n_heads // n_kv_heads   # how many Q heads share each KV head
        self.head_dim   = dim // n_heads

        self.wq = nn.Linear(dim, n_heads    * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(dim, dim,                        bias=False)

    def forward(
        self,
        x:     torch.Tensor,              # (batch, seq, dim)
        mask:  torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape

        # Project to Q, K, V
        q = self.wq(x).view(B, T, self.n_heads,    self.head_dim)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)

        # Expand K/V to match number of Q heads
        k = repeat_kv(k, self.n_rep)  # (B, T, n_heads, head_dim)
        v = repeat_kv(v, self.n_rep)

        # Transpose to (B, n_heads, T, head_dim) for attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention
        # In PyTorch 2.0+, use F.scaled_dot_product_attention for FlashAttention
        scale = math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / scale  # (B, H, T, T)

        if mask is not None:
            attn_weights = attn_weights + mask  # causal mask adds -inf to future positions

        attn_weights = F.softmax(attn_weights, dim=-1)
        out = torch.matmul(attn_weights, v)          # (B, H, T, head_dim)
        out = out.transpose(1, 2).contiguous()       # (B, T, H, head_dim)
        out = out.view(B, T, -1)                     # (B, T, dim)
        return self.wo(out)


def kv_cache_size_bytes(
    n_layers: int, n_kv_heads: int, seq_len: int, head_dim: int,
    bytes_per_element: int = 2  # bf16/fp16
) -> int:
    """Compute KV cache memory in bytes for a given configuration."""
    return 2 * n_layers * n_kv_heads * seq_len * head_dim * bytes_per_element


def demo_kv_cache_savings():
    """Compare KV cache for Llama 3 70B with MHA vs GQA."""
    configs = [
        ("Llama 3 70B (GQA, actual)",       80,  8, 4096, 128),
        ("Llama 3 70B (MHA, hypothetical)", 80, 64, 4096, 128),
    ]
    for name, L, G, T, d_k in configs:
        size = kv_cache_size_bytes(L, G, T, d_k)
        print(f"  {name}: {size / 1e9:.2f} GB at T={T}")

    print()
    # Also show at long context
    for T in [4096, 16384, 32768, 131072]:
        size_gqa = kv_cache_size_bytes(80, 8,  T, 128) / 1e9
        size_mha = kv_cache_size_bytes(80, 64, T, 128) / 1e9
        print(f"  T={T:>7}: GQA={size_gqa:.2f}GB  MHA={size_mha:.2f}GB  ratio={size_mha/size_gqa:.1f}x")


if __name__ == "__main__":
    demo_kv_cache_savings()
```

### Block 4: Mixture-of-Experts Layer

```python
# Block 4: Mixture-of-Experts layer with load balancing loss
import torch
import torch.nn as nn
import torch.nn.functional as F


class MoELayer(nn.Module):
    """
    Sparse Mixture-of-Experts FFN layer (Fedus et al., 2022 / Shazeer et al., 2017).
    
    Replaces the dense FFN in a Transformer block with E expert FFNs.
    Only top-k experts are active for each token — all others are skipped.
    This gives: total_params = E x FFN_params, but active_params = k x FFN_params.
    
    Used in: Mixtral 8x7B (k=2, E=8), DeepSeek-V3 (k=2, E=256), Llama 4.
    """
    def __init__(
        self,
        dim:              int,    # model hidden dimension
        n_experts:        int,    # total number of experts (E)
        n_experts_active: int,    # top-k experts per token
        ffn_hidden_dim:   int,    # expert FFN hidden dimension
        aux_loss_alpha:   float = 0.01,  # load balancing loss coefficient
    ):
        super().__init__()
        self.n_experts        = n_experts
        self.n_experts_active = n_experts_active
        self.aux_loss_alpha   = aux_loss_alpha

        # Router: maps token → gate logits for each expert
        self.router = nn.Linear(dim, n_experts, bias=False)

        # Expert FFNs (each is a standard 2-layer FFN for simplicity)
        # In practice, use SwiGLU experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, ffn_hidden_dim, bias=False),
                nn.SiLU(),
                nn.Linear(ffn_hidden_dim, dim, bias=False),
            )
            for _ in range(n_experts)
        ])

        self.last_aux_loss = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq, dim)
        Returns:
            output: (batch, seq, dim)
        """
        B, T, D = x.shape
        # Flatten batch and sequence for routing
        x_flat = x.view(-1, D)   # (B*T, D)
        n_tokens = x_flat.size(0)

        # --- Router ---
        gate_logits = self.router(x_flat)   # (n_tokens, n_experts)

        # Select top-k experts per token
        top_k_logits, top_k_indices = gate_logits.topk(
            self.n_experts_active, dim=-1
        )   # both: (n_tokens, k)

        # Normalize routing weights over selected experts only
        routing_weights = F.softmax(top_k_logits, dim=-1)  # (n_tokens, k)

        # --- Compute load balancing auxiliary loss ---
        # We want each expert to receive roughly equal token load
        # f_i: fraction of tokens assigned to expert i
        # p_i: mean routing probability for expert i
        gate_probs = F.softmax(gate_logits, dim=-1)  # (n_tokens, n_experts) — for p_i

        # One-hot indicator of which expert a token is assigned to (for top-1 counting)
        top1_indices = top_k_indices[:, 0]           # (n_tokens,)
        expert_mask  = F.one_hot(top1_indices, num_classes=self.n_experts).float()
        f = expert_mask.mean(dim=0)    # (n_experts,) — fraction of tokens to each expert
        p = gate_probs.mean(dim=0)     # (n_experts,) — mean routing prob per expert

        # Auxiliary loss: penalize unequal load (scale by E so loss magnitude is stable)
        self.last_aux_loss = (
            self.aux_loss_alpha * self.n_experts * (f * p).sum()
        )

        # --- Dispatch tokens to experts ---
        output = torch.zeros_like(x_flat)

        for expert_idx in range(self.n_experts):
            # Find which (token_position, rank_within_k) pairs use this expert
            expert_mask_2d = (top_k_indices == expert_idx)  # (n_tokens, k)
            token_indices, k_indices = expert_mask_2d.nonzero(as_tuple=True)

            if len(token_indices) == 0:
                continue  # no tokens for this expert

            # Get tokens assigned to this expert
            expert_input  = x_flat[token_indices]              # (n_assigned, D)
            expert_output = self.experts[expert_idx](expert_input)

            # Weight by routing weight and accumulate
            weights = routing_weights[token_indices, k_indices].unsqueeze(-1)
            output.index_add_(0, token_indices, weights * expert_output)

        return output.view(B, T, D)


def demo_moe():
    """Verify MoE layer forward pass and auxiliary loss."""
    layer = MoELayer(dim=256, n_experts=8, n_experts_active=2, ffn_hidden_dim=512)
    x = torch.randn(2, 16, 256)
    out = layer(x)
    print(f"Input shape:      {x.shape}")
    print(f"Output shape:     {out.shape}")
    print(f"Aux loss:         {layer.last_aux_loss.item():.4f}")
    total  = sum(p.numel() for p in layer.parameters())
    router = sum(p.numel() for p in layer.router.parameters())
    print(f"Total params:     {total:,}  (router: {router:,})")


if __name__ == "__main__":
    demo_moe()
```

### Block 5: ModernTransformerBlock

```python
# Block 5: ModernTransformerBlock combining all improvements
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ModernTransformerBlock(nn.Module):
    """
    A single Transformer block with all 2025-era architectural improvements:
    - Pre-norm with RMSNorm (instead of post-norm LayerNorm)
    - Grouped-Query Attention (instead of MHA)
    - SwiGLU FFN (instead of GELU FFN)
    
    Optionally replace FFN with MoE via use_moe=True.
    
    This matches the architecture of Llama 3, Mistral, Qwen 2.5, Gemma 2, etc.
    """
    def __init__(
        self,
        dim:         int,
        n_heads:     int,
        n_kv_heads:  int,
        ffn_dim:     int,
        eps:         float = 1e-6,
        use_flash:   bool  = True,
    ):
        super().__init__()
        self.use_flash = use_flash

        # Pre-attention RMSNorm
        self.attn_norm = RMSNorm(dim, eps)
        # Grouped-Query Attention
        self.attn = GroupedQueryAttention(dim, n_heads, n_kv_heads)

        # Pre-FFN RMSNorm
        self.ffn_norm = RMSNorm(dim, eps)
        # SwiGLU FFN
        self.ffn = SwiGLUFFN(dim, ffn_dim)

    def forward(
        self,
        x:    torch.Tensor,            # (batch, seq, dim)
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Pre-norm attention with residual connection
        # x = x + Attention(RMSNorm(x))
        h = x + self.attn(self.attn_norm(x), mask=mask)

        # Pre-norm FFN with residual connection
        # x = x + FFN(RMSNorm(x))
        out = h + self.ffn(self.ffn_norm(h))

        return out


def parameter_count_comparison():
    """Compare parameter counts: vanilla 2017 block vs modern block."""
    dim     = 4096
    n_heads = 32
    ffn_4x  = dim * 4

    # Vanilla block (original Transformer): MHA + GELU FFN
    # Attention: Q/K/V/O projections = 4 * dim^2
    # FFN: W1 (dim -> 4d) + W2 (4d -> dim) = 2 * 4 * dim^2 = 8 * dim^2
    # LayerNorm: 2 * dim * 2 = 4 * dim (negligible)
    attn_params_mha    = 4 * dim * dim
    ffn_params_vanilla = 2 * ffn_4x * dim
    vanilla_total      = attn_params_mha + ffn_params_vanilla

    # Modern block: GQA (8 KV heads) + SwiGLU
    n_kv_heads   = 8
    head_dim     = dim // n_heads
    # Attention: Q (dim, n_heads*head_dim) + K/V (dim, n_kv_heads*head_dim each) + O
    attn_params_gqa = (
        dim * n_heads    * head_dim +   # Q
        dim * n_kv_heads * head_dim +   # K
        dim * n_kv_heads * head_dim +   # V
        dim * dim                       # O
    )
    swiglu_dim        = int(8 * dim / 3 / 64) * 64
    ffn_params_swiglu = 3 * dim * swiglu_dim  # W1 + W3 + W2
    modern_total      = attn_params_gqa + ffn_params_swiglu

    print(f"{'Component':<30} {'Vanilla':>12} {'Modern':>12}")
    print("-" * 56)
    print(f"{'Attention (Q/K/V/O)':<30} {attn_params_mha:>12,} {attn_params_gqa:>12,}")
    print(f"{'FFN':<30} {ffn_params_vanilla:>12,} {ffn_params_swiglu:>12,}")
    print("-" * 56)
    print(f"{'TOTAL per block':<30} {vanilla_total:>12,} {modern_total:>12,}")
    print(f"\nModern/Vanilla ratio: {modern_total/vanilla_total:.3f}")
    print(f"GQA attn savings: {attn_params_mha/attn_params_gqa:.2f}x fewer attention params")


def demo_modern_block():
    """Instantiate and run a modern Transformer block."""
    # Small config for demonstration
    dim, n_heads, n_kv_heads, seq = 512, 8, 2, 32
    ffn_dim = int(8 * dim / 3 / 64) * 64
    block = ModernTransformerBlock(dim, n_heads, n_kv_heads, ffn_dim)

    x = torch.randn(2, seq, dim)
    out = block(x)
    print(f"Input  shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Block params: {sum(p.numel() for p in block.parameters()):,}")
    parameter_count_comparison()


if __name__ == "__main__":
    demo_modern_block()
```

---

## Diagrams

### MoE Routing

![Mixture-of-Experts token routing](../../assets/part4-moe-routing.svg)

*Figure 4.6.1: MoE routing. Each token independently selects top-k experts. The router computes gate logits via a linear projection, selects the top-2 (or top-k) experts, normalizes their weights with softmax, and dispatches the token to those expert FFNs. The weighted sum of expert outputs replaces the single FFN output.*

### KV Cache Comparison (MHA vs GQA vs MQA)

| Config | KV heads | KV cache (4K ctx) | KV cache (32K ctx) |
|--------|----------|-------------------|--------------------|
| MHA (H=64) | 64 | 10.0 GB | 80.0 GB |
| GQA (G=8)  |  8 |  1.25 GB | 10.0 GB |
| MQA (G=1)  |  1 |  0.16 GB |  1.25 GB |

*For Llama 3 70B: 80 layers, 128 head_dim, bf16. GQA with 8 KV heads is the standard choice — it achieves near-MHA quality at near-MQA memory efficiency.*

### FlashAttention Memory Access Pattern

![FlashAttention tiled computation](../../assets/part4-flashattention.svg)

*Figure 4.6.2: FlashAttention tiles Q and K/V into blocks sized to fit in SRAM. Each Q block is multiplied against all K/V blocks, accumulating the output incrementally using the online softmax trick. This avoids writing the O(n²) attention matrix to HBM entirely.*

### SwiGLU vs GELU FFN

| | GELU FFN | SwiGLU FFN |
|---|---|---|
| Matrices | 2 (W1, W2) | 3 (W1, W3, W2) |
| Hidden dim (for parity) | 4d | 8d/3 ≈ 2.67d |
| Activation | GELU on W1x | Swish(W1x) ⊙ W3x |
| Params | 8d² | ≈8d² |
| Quality (PPL) | baseline | −0.5 to −1.0 PPL |

---

## Best Practices & How to Improve

### Grouped-Query Attention

- **Default KV ratio for models >7B:** use $G = H/8$ as the starting point. For a 64-head model this means 8 KV heads — a configuration validated across Llama 3, Qwen 2.5, Gemma 2, and Mistral. At this ratio, quality is essentially indistinguishable from MHA on standard benchmarks.
- **Small models (<7B):** MHA is fine. The KV cache is small enough at 7B scale that the additional memory is not a bottleneck for typical deployment scenarios.
- **Long-context models:** if your deployment target is >32K context, consider reducing KV heads further (G=4 or even G=2). The KV cache grows linearly with sequence length; at 128K tokens, even GQA with 8 heads can exceed 10GB for large models.
- **GQA from a pre-trained MHA checkpoint:** Ainslie et al. (2023) showed that you can convert an MHA model to GQA by mean-pooling the K/V heads within each group and fine-tuning for a small number of steps (~5% of the original training compute). The quality loss is minor.
- **Always verify repeat_kv is in your attention path:** it is the most commonly omitted piece when adapting MHA code to GQA.

### FlashAttention

- **PyTorch 2.0+:** `F.scaled_dot_product_attention` automatically dispatches to FlashAttention on CUDA when input shapes are compatible. Always prefer this over manual attention implementations — it is the path of least resistance and least risk of bugs.
- **Custom attention patterns (ALiBi, sliding window, document masking):** use the `xformers` library's `memory_efficient_attention` or the `flash_attn` package directly. Both support custom attention bias masks.
- **Flash decoding for inference:** FlashAttention is a training optimization. For autoregressive decoding with a large KV cache, use Flash-Decoding (Flashdecoding++), which parallelizes across the key/value sequence dimension rather than the query dimension.
- **CPU fallback:** FlashAttention is CUDA-only. In unit tests or CPU-only environments, add a guard: `attn_impl = "flash" if torch.cuda.is_available() else "eager"`.

### RMSNorm

- **Use `eps=1e-6`**, not the 1e-5 default in some LayerNorm implementations. The smaller epsilon avoids numerical issues in fp16 while still providing stability.
- **Always upcast to float32** inside the norm computation and then cast back to the original dtype. This is essential for bf16 and fp16 training — the squared values can underflow in fp16 if the hidden states are very small.
- **No bias is the standard.** If you are porting from a LayerNorm-based model, drop $\boldsymbol{\beta}$ entirely. The bias term in LayerNorm is theoretically motivated by mean centering; without mean centering, bias is redundant.
- **Placement:** always pre-norm. If you encounter an older model that uses post-norm, do not switch to pre-norm mid-training — the learning rate schedule and optimizer state are calibrated to the existing gradient magnitude. Pre-norm is a design decision made at the start of training.

### SwiGLU

- **Recompute `hidden_dim` when switching from GELU FFN.** The most common mistake is keeping `hidden_dim = 4 * dim` when switching to SwiGLU, which inflates parameter count by 50%. The formula is `hidden_dim = int(8 * dim / 3)`, rounded up to a multiple of 64.
- **Round to a multiple of 128 on H100/H200** for warp-level alignment with Hopper tensor cores. On A100, 64 is sufficient.
- **`bias=False` is universally standard** in modern LLMs for all linear layers in attention and FFN. Biases add parameter count without quality benefit at scale and complicate weight-tying and quantization.
- **F.silu is preferred over a manual sigmoid implementation.** PyTorch's `F.silu` is fused and efficient; do not compute `x * torch.sigmoid(x)` explicitly.

### Mixture-of-Experts

- **Capacity factor 1.25** is a good default. It allows 25% token imbalance before tokens are dropped. If your loss curves show sudden spikes during training, check the token drop rate — if >5% of tokens are being dropped, increase capacity_factor or aux_loss_alpha.
- **Monitor expert utilization** throughout training. Log the fraction of tokens routed to each expert per batch. A healthy MoE has roughly uniform utilization; an unhealthy one has 1-2 experts receiving >30-40% of tokens. Early detection is critical — routing collapse is very hard to recover from without resetting the router.
- **`aux_loss_alpha` in the range [0.001, 0.02]** is the standard range. Values too low (< 0.001) fail to prevent routing collapse; values too high (> 0.05) cause the model to over-optimize for load balancing at the expense of task quality.
- **LoRA fine-tuning on MoE:** LoRA works on expert weight matrices ($W_1$, $W_2$, $W_3$ in each SwiGLU expert). Freeze the router weights during fine-tuning unless you have substantial task-specific data (>1B tokens). Expert specialization takes many training tokens to develop and can be disrupted by aggressive fine-tuning on small datasets.
- **Expert parallelism sizing:** set experts-per-GPU to at most 2-4. Too many experts per GPU creates memory pressure; too few wastes GPU memory on expert weights that are rarely activated.

### Combined Architecture

The modern block (RMSNorm + GQA + SwiGLU) uses approximately 25% less memory and roughly 15% fewer FLOPs than a vanilla 2017 block at equal total parameter count, due to: (1) GQA reducing KV cache, (2) RMSNorm reducing norm overhead, and (3) SwiGLU at the parity-adjusted hidden dim. These gains compound — 80 layers × 15% fewer FLOPs is a meaningful training throughput improvement.

---

## Common Pitfalls & Debugging

### GQA Pitfalls

**Forgetting `repeat_kv`:** This is the most common GQA implementation bug. If you project K and V to `n_kv_heads` heads but feed them directly into an attention kernel that expects `n_heads` heads, one of two things happens: (a) a shape mismatch error (easily caught), or (b) silent broadcasting where each KV head is used by all Q heads in a way that happens to produce valid but wrong tensors. Always verify `k.shape[-2] == q.shape[-2]` before the attention kernel.

**Using the wrong repeat_kv shape convention:** `repeat_kv` expects input in `(batch, seq, n_kv_heads, head_dim)` format (before the transpose). If you have already transposed to `(batch, n_kv_heads, seq, head_dim)`, the repeat logic needs to change accordingly. Decide on one convention and be consistent.

**GQA checkpoint conversion errors:** when loading a GQA checkpoint into an MHA model (or vice versa), weight shapes for `wk` and `wv` differ. Always check `state_dict` key shapes before loading.

### FlashAttention Pitfalls

**CPU execution:** FlashAttention is CUDA-only. Running code with `attn_implementation="flash_attention_2"` on CPU raises a cryptic error. Always guard with `if torch.cuda.is_available()` or use `F.scaled_dot_product_attention` which has a CPU fallback.

**Non-contiguous tensors:** FlashAttention requires contiguous input tensors. After a `.transpose()` or `.permute()`, call `.contiguous()` before passing to the flash attention kernel. The error message when this fails is not always obvious.

**Causal mask handling:** `F.scaled_dot_product_attention` has a built-in `is_causal=True` argument that applies the causal mask efficiently inside the kernel. Passing an explicit $-\infty$ mask to the flash kernel is less efficient and can cause numerical issues at large sequence lengths. Prefer `is_causal=True`.

### SwiGLU Pitfalls

**`hidden_dim` mismatch after switching from GELU FFN:** if you copy a GELU FFN config and set `hidden_dim = 4 * dim`, then switch the FFN class to SwiGLU, you now have 50% more FFN parameters than intended. Re-derive `hidden_dim = int(8 * dim / 3 / 64) * 64` whenever you change FFN variant.

**Activation function naming:** PyTorch's `F.silu` is Swish (they are identical). Some codebases call it `swish`, others `silu`. They are the same function: $x \sigma(x)$. Do not implement it as `x * torch.sigmoid(x)` in a hot path — use `F.silu(x)` directly for the fused kernel.

### MoE Pitfalls

**Routing collapse:** all tokens route to 1-2 experts; the rest are unused. Symptoms: perplexity plateaus early, expert utilization is highly skewed. Root cause: `aux_loss_alpha` too small, or learning rate for the router too high. Fix: increase `aux_loss_alpha` by 5-10× and monitor utilization. If collapse has already happened, re-initializing router weights (with the rest of the model frozen) and retraining is often needed.

**Expert capacity overflow and silent token dropping:** tokens beyond an expert's capacity are silently dropped (or zero-filled) without any loss signal. This manifests as slightly worse-than-expected perplexity that is hard to attribute. Always log `n_tokens_dropped / n_tokens_total` per batch during training.

**`aux_loss_alpha` too high:** if set to 0.1 or above, the auxiliary load balancing loss can dominate the LM loss and cause the model to optimize for uniform routing at the expense of actual language modeling quality. Keep it in the range [0.001, 0.02].

**MoE with gradient checkpointing:** gradient checkpointing and expert parallelism interact badly if not implemented carefully. The all-to-all communication must be re-executed during the backward pass recomputation. Use libraries (Megablocks, MegaLM) that handle this correctly rather than rolling your own.

### RMSNorm Pitfalls

**`eps` too small in fp16:** using `eps=1e-8` in fp16 can cause division by near-zero when hidden states have small magnitude (early in training or after initialization). `eps=1e-6` is the safe standard.

**Not upcasting to float32:** if you compute `x.pow(2).mean()` in fp16, the squared values can underflow and you get a zero RMS, causing division by zero (or division by eps, which produces extreme outputs). The pattern `x.float() ... .type_as(x)` is the standard fix.

**Post-norm placement:** if you accidentally place RMSNorm after the residual addition (post-norm), gradient magnitude will decrease through depth and training becomes unstable at scale. Modern architectures always use pre-norm: `x + sublayer(norm(x))`.

---

## 2026 State of the Art

### GQA is Universal

Every major production LLM deployed or released as of mid-2026 uses GQA. The ratio $H/G = 8$ (e.g., 64 query heads / 8 KV heads) has become the de facto standard for models in the 13B–70B range. Smaller models (3B, 7B) sometimes use 4 KV heads; very large dense models (405B+) sometimes use 16 KV heads.

Notable configurations:
- Llama 3 8B: 32 Q heads, 8 KV heads (4:1 ratio)
- Llama 3 70B: 64 Q heads, 8 KV heads (8:1 ratio)
- Mistral 7B v0.3: 32 Q heads, 8 KV heads
- Qwen 2.5 72B: 64 Q heads, 8 KV heads
- Gemma 3 27B: 16 Q heads, 8 KV heads (2:1 ratio — unusually low)
- Phi-4: 32 Q heads, 8 KV heads

### FlashAttention-3

FlashAttention-3 (Shah et al., 2024) is the current standard for H100/H200 deployments. It uses Hopper-specific features:
- **Tensor Memory Accelerator (TMA):** asynchronous bulk data movement from HBM to SRAM, allowing computation and data transfer to overlap
- **Warp specialization:** dedicated warps for data movement vs matrix multiplication, eliminating pipeline stalls
- **FP8 attention:** optional FP8 compute for the attention matrix multiply, providing a further 2× throughput increase with minimal quality impact

Available in `flash-attn >= 2.6.0`. For PyTorch 2.3+, `F.scaled_dot_product_attention` delegates to FlashAttention-3 automatically on H100.

### MoE at Frontier Scale

MoE is now the dominant architecture for frontier-capability models:

| Model | Total params | Active params | Experts | Top-k |
|-------|-------------|---------------|---------|-------|
| DeepSeek-V3 | 671B | 37B | 256 + 1 shared | top-2 |
| Llama 4 Maverick | ~400B | ~17B | 128 | top-2 |
| Mixtral 8×22B | 141B | 39B | 8 | top-2 |
| Grok-1 (xAI) | 314B | 86B | 8 | top-2 |

The trend is toward more, smaller experts rather than fewer, larger ones. DeepSeek-V3's 256 experts each have a smaller hidden dimension than Mixtral's 8 experts, but the model has far more total capacity and finer-grained specialization.

### DeepSeek-V3 Innovations in Detail

DeepSeek-V3 (2024) introduced several refinements beyond the standard MoE recipe:

1. **Auxiliary-loss-free load balancing:** instead of adding $\mathcal{L}_{\text{aux}}$ to the training loss, a small bias term $b_i$ is added to each expert's gate logit for routing decisions only (not for weight updates). The bias is updated by a rule outside gradient descent: if expert $i$ receives more than its target share of tokens, decrease $b_i$; if less, increase $b_i$. This decouples load balancing from the main LM objective.

2. **Multi-Token Prediction (MTP) auxiliary objective:** in addition to next-token prediction, the model is trained to predict the next 2-4 tokens simultaneously using auxiliary output heads. This provides a denser training signal and appears to improve in-context learning and reasoning quality.

3. **FP8 training:** the entire training run used FP8 precision for weight storage and matrix multiplications, with careful scaling to avoid precision loss. This reduced training compute cost significantly and enabled training 671B parameters within a practical budget.

4. **Multi-head Latent Attention (MLA):** DeepSeek-V3 also uses MLA rather than GQA. MLA compresses the K/V cache into a low-dimensional latent vector and reconstructs K/V at inference time, reducing KV cache further than GQA while maintaining quality. The compressed dimension is much smaller than $G \times d_k$ in GQA.

### Speculative Decoding

A complementary inference optimization (not an architectural change): a small draft model (e.g., 3B params) proposes $K$ candidate tokens autoregressively, and the large target model verifies all $K$ tokens in parallel in a single forward pass. Accepted tokens are kept; the first rejected token triggers a correction.

This achieves 2–4× latency reduction without any change to model quality, because the target model's acceptance/rejection guarantees the output distribution is identical to standard sampling. Widely deployed in production (e.g., Gemini uses Medusa/EAGLE-style speculative decoding; Anthropic uses speculative decoding for Claude Haiku/Sonnet).

### Sliding Window Attention

Used in Mistral 7B and Mixtral: alternating layers use full attention and sliding-window attention. In sliding-window layers, each token attends only to the $W$ most recent tokens (e.g., $W = 4096$), reducing the per-layer attention complexity from $O(n^2)$ to $O(nW)$. Full attention layers handle long-range dependencies. This achieves near-full-attention quality at significantly lower compute for long sequences.

---

## Hands-On Exercise

### Exercise 1: Throughput Benchmark — Modern vs Vanilla Block

Implement a `VanillaTransformerBlock` (MHA + LayerNorm + GELU FFN) and a `ModernTransformerBlock` (GQA + RMSNorm + SwiGLU). Make them parameter-equivalent by setting GQA `n_kv_heads = 8` and SwiGLU `hidden_dim = int(8 * dim / 3 / 64) * 64`.

Benchmark:
- Forward pass throughput in tokens/sec for batch sizes [1, 4, 16] and sequence lengths [512, 2048, 8192]
- Peak memory via `torch.cuda.memory_allocated()` at each configuration
- Use `torch.utils.benchmark.Timer` for accurate timing (warm up for 10 steps, measure over 100 steps)

Report: speedup of Modern over Vanilla at each configuration. Expected: 1.1–1.3× speedup and 20–30% memory reduction.

```python
import torch
import torch.utils.benchmark as benchmark

def run_benchmark(block, batch, seq, dim, device="cuda", n_warmup=10, n_repeat=100):
    block = block.to(device)
    x = torch.randn(batch, seq, dim, device=device)
    
    # Warmup
    for _ in range(n_warmup):
        _ = block(x)
    torch.cuda.synchronize()
    
    # Measure
    t = benchmark.Timer(
        stmt="block(x)",
        globals={"block": block, "x": x},
    )
    result = t.timeit(n_repeat)
    tokens_per_sec = (batch * seq * n_repeat) / result.mean / n_repeat
    mem_gb = torch.cuda.memory_allocated() / 1e9
    return result.mean * 1000, tokens_per_sec, mem_gb  # ms, tok/s, GB
```

### Exercise 2: KV Cache Memory Profiling

For a model with 80 layers, 4096 hidden dim, vary `n_kv_heads` over [1, 4, 8, 16, 32, 64]:

1. Compute KV cache size (in GB) at context lengths [4K, 32K, 128K, 1M] tokens in bf16.
2. Plot `n_kv_heads` on the x-axis vs KV cache size on the y-axis, with one curve per context length (use matplotlib).
3. Draw a horizontal line at 24GB (RTX 3090/4090 VRAM).
4. For each context length, identify the maximum `n_kv_heads` that keeps the KV cache below 24GB.

Expected finding: at 128K context with 80 layers and $d_k = 128$, even `n_kv_heads = 8` requires ~10GB; `n_kv_heads = 16` exceeds 20GB and leaves almost no room for activations. At 1M tokens, only `n_kv_heads = 1` (MQA) or specialized compression (MLA) is feasible on 24GB GPUs.

### Exercise 3: MoE Expert Specialization Visualization

Implement a small 2-layer character-level language model with a 4-expert MoE FFN in one of the layers. Train it on the Tiny Shakespeare dataset (~1MB, freely available).

After training for 10,000 steps:
1. Route 10,000 validation tokens through the model and record the top-1 expert assignment for each token.
2. Group tokens by type: uppercase letters, lowercase letters, digits, punctuation (`.,:;!?`), spaces and newlines, and other.
3. For each character type, compute the distribution over the 4 experts (what fraction of tokens of that type route to each expert).
4. Visualize as a heatmap: rows = character types, columns = experts, cells = routing probability.

If the model has learned useful specialization, you should see non-uniform distributions — e.g., punctuation tokens may cluster on expert 0, uppercase letters on expert 2, etc. Perfect uniformity across all types suggests the router has not specialized.

---

## Further Reading

- Ainslie et al. 2023. "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints." EMNLP 2023. arXiv:2305.13245. [https://arxiv.org/abs/2305.13245]
- Shazeer 2019. "Fast Transformer Decoding: One Write-Head is All You Need." (MQA) arXiv:1911.02150. [https://arxiv.org/abs/1911.02150]
- Dao et al. 2022. "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." NeurIPS 2022. arXiv:2205.14135. [https://arxiv.org/abs/2205.14135]
- Dao 2023. "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." ICLR 2024. arXiv:2307.08691. [https://arxiv.org/abs/2307.08691]
- Shah et al. 2024. "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision." arXiv:2407.08608. [https://arxiv.org/abs/2407.08608]
- Zhang & Sennrich 2019. "Root Mean Square Layer Normalization." NeurIPS 2019. arXiv:1910.07467. [https://arxiv.org/abs/1910.07467]
- Shazeer 2020. "GLU Variants Improve Transformer." arXiv:2002.05202. [https://arxiv.org/abs/2002.05202]
- Fedus et al. 2022. "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity." JMLR 2022. arXiv:2101.03961. [https://arxiv.org/abs/2101.03961]
- DeepSeek-AI 2024. "DeepSeek-V3 Technical Report." arXiv:2412.19437. [https://arxiv.org/abs/2412.19437]
- Milakov & Gimelshein 2018. "Online normalizer calculation for softmax." arXiv:1805.02867. [https://arxiv.org/abs/1805.02867]
- Ba et al. 2016. "Layer Normalization." arXiv:1607.06450. [https://arxiv.org/abs/1607.06450]
- Dauphin et al. 2017. "Language Modeling with Gated Convolutional Networks." ICML 2017. arXiv:1612.08083. [https://arxiv.org/abs/1612.08083]

---

## Related Topics

- [4.1 Self-Attention](01-self-attention.md)
- [4.2 Multi-Head Attention](02-multi-head-attention.md)
- [4.4 The Transformer Block & miniGPT](04-transformer-block-minigpt.md)
- [4.7 Model Families: GPT, Llama, Mistral, Gemini](07-model-families.md)
- [Part 7: Production LLMOps](../part-7-production-llmops/README.md)
