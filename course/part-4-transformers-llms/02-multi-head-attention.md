# 4.2 Multi-Head Attention

> [← Part 4 index](README.md) · [Course home](../README.md)

**TL;DR.** Multi-head attention (MHA) runs $h$ independent scaled dot-product attention operations in parallel, each in a lower-dimensional learned subspace, then concatenates and projects the results back to $d_{\text{model}}$. The key motivation is representational diversity: a single attention head must commit one score per (query, key) pair, forcing all relationships — syntactic agreement, semantic similarity, coreference, positional proximity — to be blended into a single scalar. Multiple heads let the model maintain $h$ independent relationship graphs simultaneously. In practice, different heads reliably specialise: some track syntax, some detect rare-token cooccurrences, some act as identity functions for shallow copying. The parameter count is identical to a single full-rank head ($4d^2$), but expressiveness is substantially higher. Modern LLMs extend MHA with Grouped-Query Attention (GQA) and Multi-Query Attention (MQA) to reduce the KV-cache memory that dominates inference cost at scale.

---

## Definition

Multi-head attention with $h$ heads, model dimension $d_{\text{model}}$, and head dimension $d_k = d_{\text{model}} / h$ is defined as:

$$\text{head}_i = \text{Attention}\!\left(X W_Q^i,\; X W_K^i,\; X W_V^i\right), \quad i = 1, \ldots, h$$

$$\text{MHA}(X) = \text{Concat}\!\left(\text{head}_1, \ldots, \text{head}_h\right) W_O$$

where:

- $W_Q^i, W_K^i, W_V^i \in \mathbb{R}^{d_{\text{model}} \times d_k}$ are per-head projection matrices
- $W_O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ is the output projection
- $\text{Attention}(\cdot)$ is the scaled dot-product attention from §4.1

The Concat operation stacks the $h$ outputs of shape $(n \times d_k)$ along the feature axis to produce $(n \times h d_k) = (n \times d_{\text{model}})$, which $W_O$ then mixes across heads.

---

## Intuition

### The committee-of-experts analogy

Imagine a committee of $h$ subject-matter experts tasked with summarising a document. Each expert sits in the same room (sees the same sequence $X$) but examines it from a different angle:

- **Expert 1** is a syntactician: focuses on grammatical dependencies (subject-verb agreement, prepositional attachment).
- **Expert 2** is a semanticist: looks for synonymy, entailment, topical coherence.
- **Expert 3** is a discourse analyst: tracks coreference chains and rhetorical structure.
- **Expert 4** is a positional analyst: attends to nearby tokens — a soft version of a convolutional window.

After each expert produces a summary, the committee chair (the output projection $W_O$) synthesises all summaries into a single coherent report for the next layer.

**Single attention = one perspective.** A single head must trade off all these relationship types with one set of Q/K/V projections. A head trained on coreference will distort its keys away from syntactic positions; a head trained on syntax will miss long-range semantic ties.

**Multi-head = many perspectives simultaneously.** Because the projection weights $W_Q^i, W_K^i, W_V^i$ are independent per head, each head's subspace is free to specialise. The total computation is unchanged — you are partitioning the same $d_{\text{model}}$-dimensional space across $h$ views rather than using it for one view.

### Why splitting dimensions works

If $d_{\text{model}} = 512$ and $h = 8$, each head operates in a 64-dimensional subspace. A natural question: haven't we just made every head 8× less expressive?

Not quite. The head projections $W_Q^i$ are full-rank $512 \times 64$ matrices — they can extract any 64-dimensional hyperplane from the 512-dimensional input. Each head spans a different 64-dimensional slice. Together they provide 8 independent, globally-informed views of the input, whereas a single 512-dimensional head provides only one.

Empirically, heads trained on natural language text do specialise in interpretable ways (see Michel et al. 2019, Clark et al. 2019). The head diversity is a real phenomenon, not just a parameter counting argument.

---

## The Math

### Notation

| Symbol | Shape | Meaning |
|---|---|---|
| $X$ | $n \times d$ | Input sequence ($d = d_{\text{model}}$) |
| $h$ | scalar | Number of attention heads |
| $d_k$ | scalar | $= d / h$, per-head dimension for Q and K |
| $d_v$ | scalar | $= d / h$, per-head dimension for V (usually $d_k = d_v$) |
| $W_Q^i, W_K^i, W_V^i$ | $d \times d_k$ | Per-head projection matrices |
| $W_O$ | $h d_v \times d$ | Output projection |

### Per-head projections

For head $i$:

$$Q_i = X W_Q^i \in \mathbb{R}^{n \times d_k}$$
$$K_i = X W_K^i \in \mathbb{R}^{n \times d_k}$$
$$V_i = X W_V^i \in \mathbb{R}^{n \times d_v}$$

### Per-head attention

$$\text{head}_i = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right) V_i \in \mathbb{R}^{n \times d_v}$$

### Concatenation and output projection

$$\text{MHA}(X) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h) W_O$$

where $\text{Concat}(\cdot) \in \mathbb{R}^{n \times h d_v}$ and $W_O \in \mathbb{R}^{h d_v \times d}$, so the output is $\in \mathbb{R}^{n \times d}$.

### Parameter count

Each head has three projection matrices:

$$3 \times (d \times d_k) = 3 d \cdot \frac{d}{h} = \frac{3d^2}{h}$$

Across $h$ heads:

$$h \times \frac{3d^2}{h} = 3d^2$$

Plus the output projection:

$$W_O: h d_v \times d = d \times d = d^2$$

**Total MHA parameters: $4d^2$** — identical to a single attention head using $d_k = d_v = d$.

This is a key insight: multi-head attention is not heavier than single-head; it is a *reparameterisation* of the same parameter budget into a more expressive form.

### The efficient "batched" formulation

In practice, computing $h$ separate attention operations sequentially is wasteful. The efficient approach reshapes the projections to compute all heads in parallel using a single batched matrix multiply:

Define combined projection matrices:

$$W_Q \in \mathbb{R}^{d \times h d_k}, \quad W_K \in \mathbb{R}^{d \times h d_k}, \quad W_V \in \mathbb{R}^{d \times h d_v}$$

where $W_Q = [W_Q^1 \| W_Q^2 \| \cdots \| W_Q^h]$ (column-wise concatenation).

**Step 1 — project all heads at once:**

$$Q' = X W_Q \in \mathbb{R}^{n \times h d_k}$$
$$K' = X W_K \in \mathbb{R}^{n \times h d_k}$$
$$V' = X W_V \in \mathbb{R}^{n \times h d_v}$$

**Step 2 — reshape into batch-of-heads:**

$$Q = \text{reshape}(Q',\; [n, h, d_k]) \rightarrow \text{permute}(1, 0, 2) \rightarrow [h, n, d_k]$$

(In PyTorch with a batch dimension: $[B, n, h d_k] \to [B, h, n, d_k]$.)

**Step 3 — batched attention:**

$$\text{Attn} = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V \in \mathbb{R}^{B \times h \times n \times d_v}$$

**Step 4 — concatenate and project:**

$$\text{MHA} = \text{reshape}(\text{Attn},\; [B, n, h d_v]) \cdot W_O \in \mathbb{R}^{B \times n \times d}$$

### Fused QKV projection trick

Many modern implementations fuse $W_Q$, $W_K$, $W_V$ into a single $d \times 3d$ matrix for a single GEMM (General Matrix Multiply) call, which is more GPU-efficient:

$$[Q', K', V'] = X \cdot W_{QKV}, \quad W_{QKV} \in \mathbb{R}^{d \times 3d}$$

This reduces kernel-launch overhead and can exploit CUDA tensor core tiling more effectively.

### Computational complexity

Each head computes attention in $O(n^2 d_k)$. With $h$ heads:

$$O(h \cdot n^2 d_k) = O(h \cdot n^2 \cdot d/h) = O(n^2 d)$$

MHA's complexity is the same $O(n^2 d)$ as single-head attention. The per-head computation is smaller by $1/h$, but there are $h$ heads. Memory for the $h$ separate $n \times n$ attention matrices is $O(h n^2)$ — each head needs its own matrix. FlashAttention (§4.1, §4.6) avoids materialising these.

---

## Code

```python
"""
Multi-head attention from scratch — complete, runnable, heavily commented.
Demonstrates both the "loop over heads" version and the efficient
batched/fused version. Run with: python 02_multihead_attention.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# 0.  Reuse the core attention function from §4.1
# ─────────────────────────────────────────────────────────────────────────────

def scaled_dot_product_attention(Q, K, V, mask=None):
    """Scaled dot-product attention. See §4.1 for full derivation."""
    d_k = Q.shape[-1]
    scores = torch.bmm(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1).nan_to_num(nan=0.0)
    return torch.bmm(weights, V), weights


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Pedagogical version: loop over heads, makes shapes explicit
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadAttentionNaive(nn.Module):
    """
    Pedagogically clear MHA: run h attention heads in a Python loop.
    Not efficient — use MultiHeadAttention (below) in production.
    """

    def __init__(self, d_model: int, n_heads: int, causal: bool = False):
        super().__init__()
        assert d_model % n_heads == 0, \
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # per-head dimension
        self.causal = causal

        # Separate projection matrices per head —  pedagogically clear,
        # but inefficient (h separate small GEMMs instead of one large one)
        self.W_Q = nn.ModuleList([nn.Linear(d_model, self.d_k, bias=False)
                                  for _ in range(n_heads)])
        self.W_K = nn.ModuleList([nn.Linear(d_model, self.d_k, bias=False)
                                  for _ in range(n_heads)])
        self.W_V = nn.ModuleList([nn.Linear(d_model, self.d_k, bias=False)
                                  for _ in range(n_heads)])
        # Output projection mixes all heads back into d_model space
        self.W_O = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (batch, n, d_model)
        Returns:
            out    : (batch, n, d_model)
            weights: list of h tensors of shape (batch, n, n)
        """
        batch, n, _ = x.shape
        head_outputs = []
        all_weights = []

        # Build causal mask if needed
        mask = None
        if self.causal:
            mask = torch.tril(
                torch.ones(n, n, dtype=torch.bool, device=x.device)
            ).unsqueeze(0)  # (1, n, n)

        for i in range(self.n_heads):
            Q_i = self.W_Q[i](x)   # (batch, n, d_k)
            K_i = self.W_K[i](x)   # (batch, n, d_k)
            V_i = self.W_V[i](x)   # (batch, n, d_k)

            out_i, w_i = scaled_dot_product_attention(Q_i, K_i, V_i, mask)
            head_outputs.append(out_i)   # (batch, n, d_k)
            all_weights.append(w_i)      # (batch, n, n)

        # Concatenate along the feature dimension
        concat = torch.cat(head_outputs, dim=-1)  # (batch, n, d_model)

        # Output projection — critical! Without this, heads cannot interact
        out = self.W_O(concat)    # (batch, n, d_model)
        return out, all_weights


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Efficient batched version (production-quality)
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """
    Production-quality MHA using the batched reshape trick.
    All heads are computed in a single batched matrix multiply.

    Key shape annotations (B=batch, n=seq_len, H=n_heads, d_k=d_model//H):
        x              :  (B, n, d_model)
        After QKV proj :  (B, n, 3*d_model)   <- fused projection
        After split    :  Q,K,V each (B, n, d_model)
        After reshape  :  Q,K,V each (B, H, n, d_k)
        Attention out  :  (B, H, n, d_k)
        After concat   :  (B, n, d_model)
        After W_O      :  (B, n, d_model)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        causal: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0, \
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads   # per-head dimension
        self.causal = causal
        self.dropout = dropout

        # Fused QKV projection: one (d_model → 3*d_model) linear layer.
        # Equivalent to three separate d_model→d_model projections, but
        # computed as a single GEMM for better GPU utilisation.
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)

        # Output projection W_O: mixes head outputs back into d_model space
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Optional dropout on attention weights (Vaswani et al. used 0.1)
        self.attn_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):
        """
        Args:
            x              : (B, n, d_model) — input sequence
            return_weights : if True, also return attention weight tensor

        Returns:
            out     : (B, n, d_model)
            weights : (B, H, n, n) — only if return_weights=True
        """
        B, n, D = x.shape

        # ── Step 1: Fused QKV projection ──────────────────────────────────────
        # One large GEMM instead of three: (B, n, D) @ (D, 3D) = (B, n, 3D)
        qkv = self.qkv_proj(x)           # (B, n, 3 * d_model)

        # Split the last dimension into Q, K, V — each (B, n, d_model)
        Q, K, V = qkv.split(self.d_model, dim=-1)

        # ── Step 2: Reshape into multi-head layout ────────────────────────────
        # Target shape: (B, H, n, d_k)
        # Intermediate: (B, n, H, d_k) → transpose to (B, H, n, d_k)
        def split_heads(t):
            # t: (B, n, d_model)
            t = t.view(B, n, self.n_heads, self.d_k)   # (B, n, H, d_k)
            return t.transpose(1, 2).contiguous()       # (B, H, n, d_k)

        Q = split_heads(Q)   # (B, H, n, d_k)
        K = split_heads(K)   # (B, H, n, d_k)
        V = split_heads(V)   # (B, H, n, d_k)

        # ── Step 3: Scaled dot-product attention (all heads in parallel) ──────
        # F.scaled_dot_product_attention expects: (B, H, n, d_k)
        # It dispatches to FlashAttention-2/3 when available on CUDA
        attn_out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.causal,
        )
        # attn_out: (B, H, n, d_k)

        # ── Step 4: Concatenate heads ─────────────────────────────────────────
        # (B, H, n, d_k) → (B, n, H, d_k) → (B, n, H * d_k) = (B, n, d_model)
        attn_out = attn_out.transpose(1, 2).contiguous()   # (B, n, H, d_k)
        attn_out = attn_out.view(B, n, self.d_model)       # (B, n, d_model)

        # ── Step 5: Output projection ─────────────────────────────────────────
        # This is crucial: it mixes information across heads.
        # Without W_O, each head's output would be independently added to the
        # residual stream — heads could not collaborate.
        out = self.out_proj(attn_out)   # (B, n, d_model)

        if return_weights:
            # Recompute attention weights for visualisation
            # (not using FlashAttention here — materialise the matrix)
            scale = math.sqrt(self.d_k)
            scores = (Q @ K.transpose(-2, -1)) / scale
            if self.causal:
                mask = torch.tril(torch.ones(n, n, device=x.device, dtype=torch.bool))
                scores = scores.masked_fill(~mask, float("-inf"))
            weights = F.softmax(scores, dim=-1).nan_to_num(nan=0.0)
            return out, weights

        return out


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Shape debugging: print shapes at every step
# ─────────────────────────────────────────────────────────────────────────────

def debug_shapes():
    """Trace tensor shapes through a forward pass to build intuition."""
    B, n, d_model, n_heads = 2, 16, 128, 8
    d_k = d_model // n_heads  # 16

    x = torch.randn(B, n, d_model)
    print(f"Input x              : {tuple(x.shape)}")

    # Fused QKV projection
    qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
    qkv = qkv_proj(x)
    print(f"After QKV proj       : {tuple(qkv.shape)}")   # (2, 16, 384)

    Q, K, V = qkv.split(d_model, dim=-1)
    print(f"Q, K, V (pre-split)  : {tuple(Q.shape)}")     # (2, 16, 128)

    # Reshape to multi-head
    Q = Q.view(B, n, n_heads, d_k).transpose(1, 2)
    K = K.view(B, n, n_heads, d_k).transpose(1, 2)
    V = V.view(B, n, n_heads, d_k).transpose(1, 2)
    print(f"Q, K, V (multi-head) : {tuple(Q.shape)}")     # (2, 8, 16, 16)

    # Attention scores
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    print(f"Attention scores     : {tuple(scores.shape)}")  # (2, 8, 16, 16)

    weights = F.softmax(scores, dim=-1)
    print(f"Attention weights    : {tuple(weights.shape)}") # (2, 8, 16, 16)

    attn_out = weights @ V
    print(f"Per-head output      : {tuple(attn_out.shape)}")# (2, 8, 16, 16)

    # Concatenate
    attn_out = attn_out.transpose(1, 2).contiguous().view(B, n, d_model)
    print(f"After concat         : {tuple(attn_out.shape)}")# (2, 16, 128)

    out_proj = nn.Linear(d_model, d_model, bias=False)
    out = out_proj(attn_out)
    print(f"After W_O projection : {tuple(out.shape)}")     # (2, 16, 128)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Verify against PyTorch's nn.MultiheadAttention
# ─────────────────────────────────────────────────────────────────────────────

def verify_against_pytorch(B=1, n=6, d_model=64, n_heads=4, seed=0):
    """
    Weight-transfer test: copy weights from our MHA into nn.MultiheadAttention
    and confirm outputs match to floating-point precision.
    """
    torch.manual_seed(seed)

    our_mha = MultiHeadAttention(d_model, n_heads, causal=False)
    pt_mha = nn.MultiheadAttention(
        d_model,
        n_heads,
        bias=False,
        batch_first=True,   # (B, n, d) layout, matching our convention
    )

    # nn.MultiheadAttention stores weights as in_proj_weight (3d × d) and
    # out_proj.weight (d × d). Copy from our fused QKV + out_proj.
    with torch.no_grad():
        pt_mha.in_proj_weight.copy_(our_mha.qkv_proj.weight)
        pt_mha.out_proj.weight.copy_(our_mha.out_proj.weight)

    x = torch.randn(B, n, d_model)

    with torch.no_grad():
        our_out = our_mha(x)
        pt_out, _ = pt_mha(x, x, x, need_weights=False)

    max_diff = (our_out - pt_out).abs().max().item()
    print(f"[verify] max abs diff (our MHA vs nn.MultiheadAttention): {max_diff:.2e}")
    if max_diff < 1e-4:
        print("[verify] PASSED ✓")
    else:
        print("[verify] FAILED — check weight layout")

    return max_diff


# ─────────────────────────────────────────────────────────────────────────────
# 5.  GQA: Grouped-Query Attention (used in LLaMA 2/3, Mistral)
# ─────────────────────────────────────────────────────────────────────────────

class GroupedQueryAttention(nn.Module):
    """
    GQA with n_kv_heads K/V head groups and n_heads query heads.
    Each K/V head is shared by (n_heads // n_kv_heads) query heads.

    Special cases:
        n_kv_heads == n_heads  →  standard MHA
        n_kv_heads == 1        →  MQA (Multi-Query Attention)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,       # number of query heads
        n_kv_heads: int,    # number of key/value heads (≤ n_heads, must divide n_heads)
        causal: bool = True,
    ):
        super().__init__()
        assert n_heads % n_kv_heads == 0, \
            f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads   # how many Q heads share each K/V head
        self.d_k = d_model // n_heads
        self.causal = causal

        # Q projects to full (n_heads * d_k) = d_model dimensions
        self.q_proj = nn.Linear(d_model, n_heads * self.d_k, bias=False)
        # K and V project to reduced (n_kv_heads * d_k) dimensions
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        # Output projection restores d_model
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, n, _ = x.shape

        Q = self.q_proj(x).view(B, n, self.n_heads, self.d_k).transpose(1, 2)
        # Q: (B, n_heads, n, d_k)

        K = self.k_proj(x).view(B, n, self.n_kv_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(x).view(B, n, self.n_kv_heads, self.d_k).transpose(1, 2)
        # K, V: (B, n_kv_heads, n, d_k)

        # Expand K and V to match Q's head count by repeating each KV head
        # n_rep times.  This is equivalent to sharing; no new parameters.
        K = K.repeat_interleave(self.n_rep, dim=1)   # (B, n_heads, n, d_k)
        V = V.repeat_interleave(self.n_rep, dim=1)   # (B, n_heads, n, d_k)

        # Standard attention (FlashAttention dispatched via F.sdpa)
        out = F.scaled_dot_product_attention(
            Q, K, V,
            is_causal=self.causal,
            dropout_p=0.0,
        )
        # out: (B, n_heads, n, d_k)

        out = out.transpose(1, 2).contiguous().view(B, n, self.n_heads * self.d_k)
        return self.out_proj(out)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("1.  Tensor shape walkthrough")
    print("=" * 60)
    debug_shapes()

    print("\n" + "=" * 60)
    print("2.  Verification against nn.MultiheadAttention")
    print("=" * 60)
    verify_against_pytorch()

    print("\n" + "=" * 60)
    print("3.  GQA demo (LLaMA 3 style: 32 Q heads, 8 KV heads)")
    print("=" * 60)
    B, n, d_model = 1, 32, 512
    gqa = GroupedQueryAttention(d_model, n_heads=32, n_kv_heads=8)
    x = torch.randn(B, n, d_model)
    out = gqa(x)
    print(f"GQA output shape: {tuple(out.shape)}")  # (1, 32, 512)

    # Parameter count comparison
    mha = MultiHeadAttention(d_model, n_heads=32)
    mha_params = sum(p.numel() for p in mha.parameters())
    gqa_params = sum(p.numel() for p in gqa.parameters())
    print(f"\nMHA params  : {mha_params:,}")
    print(f"GQA params  : {gqa_params:,}")
    print(f"Saving      : {(mha_params - gqa_params) / mha_params:.1%} fewer params")
    print("  (most of the saving is in K/V projections — reflects KV-cache reduction)")

    print("\n" + "=" * 60)
    print("4.  Memory profile: MHA vs GQA KV cache at sequence length 4096")
    print("=" * 60)
    seq_len = 4096
    dtype_bytes = 2   # fp16

    def kv_cache_bytes(n_layers, n_kv_heads, d_k, seq_len, dtype_bytes):
        # KV cache stores K and V tensors for each layer and head
        # Shape per layer: 2 (K+V) * n_kv_heads * seq_len * d_k
        return 2 * n_layers * n_kv_heads * seq_len * d_k * dtype_bytes

    n_layers, d_k = 32, 128   # Llama-3 8B style
    mha_cache = kv_cache_bytes(n_layers, 32, d_k, seq_len, dtype_bytes)
    gqa_cache = kv_cache_bytes(n_layers, 8, d_k, seq_len, dtype_bytes)

    print(f"MHA KV cache @ seq={seq_len}: {mha_cache / 1e9:.2f} GB")
    print(f"GQA KV cache @ seq={seq_len}: {gqa_cache / 1e9:.2f} GB  (4× reduction)")
```

---

## Diagrams

**Figure 4.2-A — Multi-head split and projection**

![Multi-head attention: input split across h heads, each attending independently](../../assets/part4-multihead-split.svg)

The figure shows how the input embedding is projected into $h$ separate Q/K/V subspaces, how each head computes its own attention map, and how the outputs are concatenated and mixed by $W_O$.

---

## Best Practices & How to Improve

### Choosing the number of heads and head dimension

The dominant convention in modern LLMs is to fix $d_k = 64$ or $d_k = 128$ and vary $h$ with model scale:

| Model | $d_{\text{model}}$ | $h$ | $d_k$ |
|---|---|---|---|
| GPT-2 small | 768 | 12 | 64 |
| LLaMA 3 8B | 4096 | 32 | 128 |
| LLaMA 3 70B | 8192 | 64 | 128 |
| GPT-4 (est.) | ~12288 | ~96 | 128 |

**Why $d_k = 64$ or $128$?** These are powers of 2, fitting neatly into CUDA tensor core tile sizes ($16 \times 16$ in Ampere). Head dimensions that are not powers of 2 can reduce GPU efficiency by 20–40%.

**GQA/MQA as the modern default.** As of 2025-2026, virtually every production LLM uses GQA rather than full MHA:

```
MHA:   n_kv_heads == n_heads    (e.g., 32 KV heads for 32 Q heads)
GQA:   n_kv_heads <  n_heads    (e.g.,  8 KV heads for 32 Q heads) ← LLaMA 3
MQA:   n_kv_heads == 1          (e.g.,  1 KV head  for 32 Q heads)
```

The KV cache grows as $O(n \cdot n_{\text{kv heads}} \cdot d_k)$ per token. Reducing $n_{\text{kv heads}}$ from 32 to 8 cuts KV-cache memory by 4×, directly enabling longer batches and longer contexts at inference.

### Dropout on attention weights

The original paper (Vaswani et al. 2017) applied dropout with $p = 0.1$ *on the attention weights* (after softmax, before multiplying by $V$). This is an unusual place for dropout compared to MLP layers:

- **Effect:** Randomly zeros some attention connections during training, preventing heads from becoming overly dependent on specific query-key pairs.
- **Modern practice:** Dropout is typically $0.0$ for LLMs at scale (residual dropout on the full layer output is preferred instead). Keep it nonzero only for small-scale training where overfitting is a risk.

### Inspecting and pruning heads

Not all attention heads are equally important. Michel et al. (2019) showed that 20–40% of heads in BERT-large can be pruned with minimal accuracy loss. Techniques:

1. **Gradient-based importance**: run a forward/backward pass, compute $\sum |\partial \mathcal{L} / \partial A_{ij}|$ per head, prune the lowest-scoring heads.
2. **Spectral analysis**: compute the effective rank of each head's weight matrices — low-rank heads are candidates for removal.
3. **Structured pruning**: zero out entire $W_Q^i, W_K^i, W_V^i$ triplets, then retrain. Reduces FLOPs proportionally.

For debugging which heads are active, a simple heuristic is the *head attention entropy*:

$$H_i = -\frac{1}{n^2} \sum_{j,k} A_{ij}^{(i)} \log A_{ij}^{(i)}$$

High-entropy heads are diffuse (attending everywhere — potentially redundant or acting as aggregators). Low-entropy heads are sharp (attending to specific positions — more interpretable).

### The output projection $W_O$ is load-bearing

A common misconception is that $W_O$ is just a reshape after concatenation. It is not: it is a learned $d \times d$ mixing matrix that allows head $i$'s features to be combined with head $j$'s features in the final output. Without $W_O$, heads are constrained to add to orthogonal subspaces of the residual stream and cannot collaborate. Always include it.

### FlashAttention compatibility

`F.scaled_dot_product_attention` (PyTorch ≥ 2.0) dispatches to FlashAttention automatically when inputs are on CUDA and the head dimension is ≤ 128. The reshape trick above (Q/K/V to shape `(B, H, n, d_k)`) is exactly the layout this function expects:

```python
# Most efficient: SDPA with FlashAttention backend, all heads at once
out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
```

For sequences beyond 32 k tokens, explicitly enable the memory-efficient backend:

```python
with torch.backends.cuda.sdp_kernel(
    enable_flash=True,
    enable_math=False,
    enable_mem_efficient=False,
):
    out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
```

---

## Common Pitfalls & Debugging

### 1. `n_heads` does not divide `d_model`

**Symptom:** `AssertionError` or silent incorrect shapes.

**Fix:** Always assert `d_model % n_heads == 0` at `__init__` time. Common safe choices: $d_{\text{model}} \in \{256, 512, 768, 1024, 2048, 4096\}$, $h \in \{4, 8, 12, 16, 32\}$.

### 2. Forgetting the output projection $W_O$

**Symptom:** Model converges slowly; heads cannot mix features — equivalent to forcing all head outputs into orthogonal residual-stream subspaces.

**Diagnosis:** Check that `out_proj` / `W_O` exists in `model.named_parameters()`.

**Fix:** Add `self.out_proj = nn.Linear(d_model, d_model, bias=False)` and call it on the concatenated output.

### 3. Transpose/reshape bugs

The reshape from `(B, n, d_model)` to `(B, H, n, d_k)` requires two steps: `view` then `transpose`. Forgetting the transpose (or transposing the wrong dimensions) produces a valid-shaped tensor with scrambled data — no runtime error, but very wrong semantics.

**Debugging tool:** Verify that slicing head 0 from the reshaped Q matches the first $d_k$ columns of the flat projection:

```python
Q_flat = qkv_proj(x)[..., :d_model]                          # (B, n, d_model)
Q_heads = Q_flat.view(B, n, H, d_k).transpose(1, 2)          # (B, H, n, d_k)
assert (Q_heads[:, 0, :, :] == Q_flat[:, :, :d_k]).all()     # head 0 = first d_k features
```

### 4. Confusing `head_dim` with `d_model` in `scaled_dot_product_attention`

PyTorch's `F.scaled_dot_product_attention` scales by $1/\sqrt{d_k}$ where $d_k$ is the *last* dimension of $Q$ — make sure $Q$'s shape is `(B, H, n, d_k)`, not `(B, H, n, d_model)`.

### 5. Weight-transfer mismatch with `nn.MultiheadAttention`

`nn.MultiheadAttention` stores `in_proj_weight` as a single `(3*d_model, d_model)` matrix in the order `[W_Q; W_K; W_V]`, but the head interleaving layout differs slightly from a naive concat. Always copy weights via `chunk(3, dim=0)` and validate with a numerical comparison rather than assuming layout matches.

### 6. GQA: wrong repeat dim

In GQA, K and V must be repeated along the **head** dimension (`dim=1` after transposing), not the sequence dimension. Using `repeat_interleave` on `dim=-2` (sequence) would broadcast keys across positions rather than query heads.

---

## 2026 State of the Art

### Grouped-Query Attention (GQA) is the new default

Ainslie et al. (2023) showed that GQA achieves near-MHA quality while dramatically reducing KV-cache memory. As of mid-2026 it is the default in:

- **LLaMA 3.1 / 3.2 / 3.3** (Meta): 32 Q heads, 8 KV heads at 8B/70B scale; 128 Q heads, 8 KV heads at 405B.
- **Mistral 7B / Mixtral 8×7B**: GQA with 8 KV heads.
- **Gemma 2 / 2.0**: GQA throughout.
- **Qwen 2.5**: GQA at all sizes.
- **Phi-3 / 3.5**: GQA.

MQA (single KV head) appears in some inference-optimised variants where latency matters most over quality.

### The KV-cache memory equation

During autoregressive inference, K and V tensors for all processed tokens must be stored to avoid recomputation. The total KV-cache memory is:

$$\text{KV cache} = 2 \times L \times n_{\text{kv heads}} \times d_k \times n_{\text{ctx}} \times \text{bytes per element}$$

where $L$ is the number of layers and $n_{\text{ctx}}$ is the current context length.

For LLaMA 3 70B at context 8192 with 4-bit KV quantisation:

| Setting | KV cache |
|---|---|
| MHA (64 heads) | ~8 GB |
| GQA (8 heads) | ~1 GB |
| GQA + 4-bit quant | ~0.5 GB |

At batch size 32 and 128 k context, MHA KV-caches would require hundreds of GB; GQA makes 128 k contexts practical on 80 GB A100 GPUs.

### Attention with KV-cache quantisation

In production systems (vLLM, TGI), KV caches are increasingly stored in int4 or fp8 rather than fp16/bf16. Research (Hooper et al. 2024) shows that keys and values have different sensitivity: keys benefit more from per-channel scaling, values tolerate coarser quantisation. Frameworks like vLLM v0.5+ implement this by default.

### Multi-Latent Attention (DeepSeek-V2/V3)

DeepSeek introduced *Multi-head Latent Attention* (MLA), which compresses K and V into a low-dimensional latent vector and reconstructs full K/V via up-projection. This achieves smaller KV caches than GQA while maintaining MHA-quality representations — a promising direction beyond GQA that may become standard in next-generation open models.

---

## Hands-On Exercise

### Exercise 1 — Implement MHA from single-head attention

Using *only* the `scaled_dot_product_attention` function from §4.1, implement a `MultiHeadAttentionFromScratch` class that:

1. Applies $h$ separate `nn.Linear` projections to produce $Q_i, K_i, V_i$ for each head.
2. Calls `scaled_dot_product_attention` in a Python loop (the pedagogical version above).
3. Concatenates outputs and applies $W_O$.

Then verify that it produces numerically identical output to `torch.nn.MultiheadAttention` after a careful weight transfer.

### Exercise 2 — Verify GQA reduces KV-cache

Instantiate `GroupedQueryAttention` with $h = 32$, $n_{\text{kv}} = 8$ and full `MultiHeadAttention` with $h = 32$. Using Python's `tracemalloc` or `torch.cuda.memory_allocated()`, measure the peak memory during a forward pass at sequence length 4096. Confirm that GQA uses approximately 4× less KV-related memory.

```python
# Starter code
import torch
torch.backends.cuda.matmul.allow_tf32 = True

device = "cuda" if torch.cuda.is_available() else "cpu"
B, n, d = 1, 4096, 512

mha = MultiHeadAttention(d, n_heads=32).to(device)
gqa = GroupedQueryAttention(d, n_heads=32, n_kv_heads=8).to(device)
x   = torch.randn(B, n, d, device=device)

torch.cuda.reset_peak_memory_stats()
_ = mha(x)
mha_mem = torch.cuda.max_memory_allocated() / 1e6

torch.cuda.reset_peak_memory_stats()
_ = gqa(x)
gqa_mem = torch.cuda.max_memory_allocated() / 1e6

print(f"MHA peak: {mha_mem:.0f} MB")
print(f"GQA peak: {gqa_mem:.0f} MB")
print(f"Reduction: {mha_mem / gqa_mem:.1f}×")
```

### Exercise 3 — Attention head visualisation and entropy analysis

Train a small 2-layer transformer on a character-level language modelling task (Shakespeare, for example). After training:

1. Extract the attention weight tensor from every head in both layers.
2. Compute the per-head entropy $H_i = -\sum_{j} A_{ij} \log A_{ij}$ for a held-out batch.
3. Rank heads by entropy. Visualise the highest- and lowest-entropy heads. Do the low-entropy heads focus on specific syntactic patterns? Do the high-entropy heads act as "no-ops" (close to uniform)?

This exercise connects to head pruning: low-entropy heads are often more important; high-entropy heads are often pruneable.

---

## Further Reading

| Resource | Notes |
|---|---|
| Vaswani et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | §3.2 defines MHA; §5 ablates $h$ on WMT translation |
| Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) | Introduces GQA; shows "uptrained" conversion from MHA checkpoints |
| Shazeer (2019). *Fast Transformer Decoding: One Write-Head is All You Need.* [arXiv:1911.02150](https://arxiv.org/abs/1911.02150) | Original MQA paper — single K/V head for fastest inference |
| Michel et al. (2019). *Are Sixteen Heads Really Better than One?* [arXiv:1905.10650](https://arxiv.org/abs/1905.10650) | Empirical head-pruning study; shows most heads are redundant |
| Clark et al. (2019). *What Does BERT Look at? An Analysis of BERT's Attention.* [arXiv:1906.04341](https://arxiv.org/abs/1906.04341) | Shows head specialisation in syntactic and semantic patterns |
| Liu et al. (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) | Introduces Multi-head Latent Attention (MLA) |

---

## Related Topics

- [4.1 Self-Attention](01-self-attention.md) — the single-head foundation this section extends; derivation of scaled dot-product attention, causal masking
- [4.4 Transformer Block & miniGPT](04-transformer-block-minigpt.md) — MHA embedded in the full residual block with LayerNorm and feed-forward network
- [4.6 Modern Architectural Improvements](06-modern-architectural-improvements.md) — GQA and MQA in full depth, KV-cache quantisation, RoPE, SwiGLU, RMSNorm
