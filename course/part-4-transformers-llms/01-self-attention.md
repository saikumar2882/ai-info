# 4.1 Self-Attention

> [← Part 4 index](README.md) · [Course home](../README.md)

**TL;DR.** Self-attention is the core operation of the Transformer: every token in a sequence simultaneously computes a query (what am I looking for?), a key (what do I advertise?), and a value (what do I contribute?). The queries and keys interact via a scaled dot-product to produce content-dependent weights, which then blend the values into a new contextual representation for each token. Because the operation is a matrix multiply with no sequential dependency, it runs fully in parallel and captures arbitrarily long-range dependencies in a single layer — replacing the recurrent cell that bottlenecked RNNs and LSTMs. The main cost is an $O(n^2)$ attention matrix that becomes the practical bottleneck for long contexts, motivating FlashAttention and sparse variants covered in §4.6.

---

## Definition

Self-attention (also called *intra-attention*) is a function that maps a sequence of token representations $X \in \mathbb{R}^{n \times d}$ to a same-shape output $Z \in \mathbb{R}^{n \times d}$ by:

1. Linearly projecting $X$ into query, key, and value matrices $Q, K, V$.
2. Computing a scaled dot-product score matrix $S = QK^\top / \sqrt{d_k}$.
3. Applying softmax row-wise to $S$ to get a probability matrix $A$.
4. Forming the output as the weighted sum of values: $Z = A V$.

The adjective *self* distinguishes this from *cross-attention* (where queries come from one sequence and keys/values from another). Every token can attend to every other token in a single forward pass, giving the model global receptive field at every layer.

---

## Intuition

### The pronoun resolution example

Consider the sentence:

> *"The trophy didn't fit in the suitcase because **it** was too big."*

To resolve what *it* refers to, a reader must connect the pronoun to *trophy* rather than *suitcase*. An RNN has to propagate this signal through every intermediate hidden state, diluting it over distance. Self-attention resolves it in one shot: the token *it* generates a query that scores highly against the key of *trophy*, pulling that token's value into its output representation.

### Q / K / V mental model

Think of a library:

| Attention component | Library analogy |
|---|---|
| **Query $Q$** | Your search query on the library's catalogue terminal |
| **Key $K$** | The index card on every book's spine — what the book *says it is about* |
| **Value $V$** | The actual text inside the book |

You type a query, the system matches it against all index cards (dot-product scores), softmax turns those scores into a probability over books, and you receive a weighted blend of the actual book content. The *learning* happens through gradient descent adjusting $W_Q$, $W_K$, $W_V$ so that the query-key similarity surface encodes useful relationships.

Crucially, both the query and the keys are *learned*: the model teaches itself what questions to ask and how to answer them from data alone.

---

## The Math

### Setup and projections

Let the input sequence be a matrix:

$$X \in \mathbb{R}^{n \times d}$$

where $n$ is sequence length and $d$ is the model's embedding dimension (often called $d_{\text{model}}$).

Three learned weight matrices project $X$ into a lower-dimensional head space of dimension $d_k$ (for queries and keys) and $d_v$ (for values):

$$W_Q \in \mathbb{R}^{d \times d_k}, \quad W_K \in \mathbb{R}^{d \times d_k}, \quad W_V \in \mathbb{R}^{d \times d_v}$$

The projections are:

$$Q = X W_Q \in \mathbb{R}^{n \times d_k}$$
$$K = X W_K \in \mathbb{R}^{n \times d_k}$$
$$V = X W_V \in \mathbb{R}^{n \times d_v}$$

> **Note on dimensions.** In single-head attention $d_k = d_v = d$. In multi-head attention (§4.2) we set $d_k = d_v = d/h$ so total computation is the same.

### The scaled dot-product score matrix

Raw attention logits are:

$$S = \frac{Q K^\top}{\sqrt{d_k}} \in \mathbb{R}^{n \times n}$$

Entry $S_{ij}$ measures how much token $i$ should attend to token $j$.

### Why divide by $\sqrt{d_k}$?

**The variance argument.** Suppose query and key vectors are initialized with components drawn i.i.d. from $\mathcal{N}(0, 1)$. Then the dot product $q_i \cdot k_j = \sum_{\ell=1}^{d_k} q_{i\ell} k_{j\ell}$ is a sum of $d_k$ independent products of zero-mean, unit-variance variables.

Each term $q_{i\ell} k_{j\ell}$ has:

$$\mathbb{E}[q_{i\ell} k_{j\ell}] = 0, \quad \operatorname{Var}(q_{i\ell} k_{j\ell}) = \mathbb{E}[q_{i\ell}^2]\mathbb{E}[k_{j\ell}^2] = 1$$

By the variance-of-a-sum formula for independent terms:

$$\operatorname{Var}(q_i \cdot k_j) = d_k$$

So the standard deviation of a raw dot product grows as $\sqrt{d_k}$. Dividing by $\sqrt{d_k}$ normalises the variance back to 1 regardless of head dimension:

$$\operatorname{Var}\!\left(\frac{q_i \cdot k_j}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = 1$$

**Why this matters.** The softmax function $\sigma(s_i) = e^{s_i}/\sum_j e^{s_j}$ is nearly flat when inputs are near zero (good gradients) but saturates — approaching a one-hot distribution — when one logit is much larger than others. Large logits produce near-zero softmax gradients, the *attention saturation* problem. Scaling by $\sqrt{d_k}$ keeps logits in a healthy regime during early training.

### Softmax: turning scores into a probability distribution

The attention weight matrix is:

$$A = \text{softmax}\!\left(S\right) \in \mathbb{R}^{n \times n}$$

Softmax is applied *row-wise*: for each query token $i$,

$$A_{ij} = \frac{\exp(S_{ij})}{\sum_{j'=1}^{n} \exp(S_{ij'})}$$

so that $\sum_j A_{ij} = 1$ for every row $i$. $A_{ij}$ is the fraction of token $j$'s value that token $i$ incorporates.

### The output

$$Z = A V \in \mathbb{R}^{n \times d_v}$$

Row $i$ of $Z$ is a convex combination of the rows of $V$ (the value representations of all tokens), weighted by how much token $i$ attends to each.

### Full formula

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

### Causal masking for autoregressive models

Language models generate tokens one at a time from left to right. During *training* we process all tokens in parallel for efficiency, but we must prevent token $i$ from attending to any token $j > i$ (the future). We enforce this with a causal (lower-triangular) mask:

$$M_{ij} = \begin{cases} 0 & j \leq i \\ -\infty & j > i \end{cases}$$

Adding $M$ before softmax:

$$A = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)$$

Since $e^{-\infty} = 0$, masked positions receive exactly zero attention weight. In practice $-\infty$ is replaced by a very large negative number such as $-10^9$ or `-1e9` (or `torch.finfo.min`).

### Complexity analysis

| Operation | Cost |
|---|---|
| Projections $Q, K, V$ | $O(n d^2)$ — three matrix multiplies |
| Score matrix $QK^\top$ | $O(n^2 d_k)$ |
| Softmax over $n$ keys for each of $n$ queries | $O(n^2)$ |
| Output $AV$ | $O(n^2 d_v)$ |

The dominant term is $O(n^2 d)$, and the $n^2$ memory footprint of storing the full attention matrix is the main obstacle to long-context models (a 128 k-token sequence at fp16 requires $\approx 32$ GB for the attention matrix alone at $d_k = 64$).

### Worked numerical example (3 tokens, $d_k = 2$)

Suppose $n = 3$, $d_k = 2$. Use identity projections for clarity ($W_Q = W_K = W_V = I$):

$$X = Q = K = V = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$$

**Step 1 — raw scores** $S = QK^\top / \sqrt{2}$:

$$QK^\top = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \end{bmatrix}$$

$$S = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 1 & 1 & 2 \end{bmatrix} \approx \begin{bmatrix} 0.707 & 0 & 0.707 \\ 0 & 0.707 & 0.707 \\ 0.707 & 0.707 & 1.414 \end{bmatrix}$$

**Step 2 — softmax** row 0: $[0.707, 0, 0.707]$

$$e^{0.707} \approx 2.028, \quad e^0 = 1, \quad \text{sum} = 5.056$$

$$A_{0,:} \approx [0.401, 0.198, 0.401]$$

**Step 3 — output** $Z_0 = 0.401 \cdot [1,0] + 0.198 \cdot [0,1] + 0.401 \cdot [1,1] \approx [0.802, 0.599]$

Token 0 blends most with tokens 0 and 2 (which share its first feature), pulling a mix of both representations.

---

## Code

```python
"""
Self-attention from scratch — fully self-contained, no external dependencies
beyond PyTorch.  Run with: python 01_self_attention.py
"""

import math
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Core scaled dot-product attention (bidirectional / encoder-style)
# ─────────────────────────────────────────────────────────────────────────────

def scaled_dot_product_attention(
    Q: torch.Tensor,          # (batch, n, d_k)
    K: torch.Tensor,          # (batch, n, d_k)
    V: torch.Tensor,          # (batch, n, d_v)
    mask: torch.Tensor | None = None,  # (batch, n, n) or (n, n) — boolean True = KEEP
    dropout_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
        output : (batch, n, d_v)  — context vectors
        weights: (batch, n, n)    — attention probabilities (useful for visualisation)
    """
    d_k = Q.shape[-1]  # head dimension

    # --- Step 1: raw logits -------------------------------------------------
    # Q @ K^T gives shape (batch, n_q, n_k)
    # Dividing by sqrt(d_k) keeps variance ~1 regardless of head size
    scores = torch.bmm(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    # shape: (batch, n, n)

    # --- Step 2: optional masking -------------------------------------------
    # Additive mask: positions we want to BLOCK get -inf before softmax,
    # so exp(-inf)=0 and they receive zero attention weight.
    if mask is not None:
        # mask is True where we want to KEEP, False where we want to BLOCK
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # --- Step 3: softmax row-wise -------------------------------------------
    # Each row sums to 1; represents a probability distribution over positions.
    weights = F.softmax(scores, dim=-1)   # (batch, n, n)

    # Numeric guard: if every key in a row is masked, softmax produces NaN.
    # Replace NaN with 0 so masked query positions contribute nothing.
    weights = weights.nan_to_num(nan=0.0)

    # --- Step 4: optional dropout on attention weights ----------------------
    # Original Transformer paper used dropout=0.1 during training.
    if dropout_p > 0.0:
        weights = F.dropout(weights, p=dropout_p)

    # --- Step 5: weighted sum of values ------------------------------------
    output = torch.bmm(weights, V)   # (batch, n, d_v)

    return output, weights


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Causal (autoregressive) masked version
# ─────────────────────────────────────────────────────────────────────────────

def causal_attention(
    Q: torch.Tensor,   # (batch, n, d_k)
    K: torch.Tensor,
    V: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Masked self-attention where token i can only attend to positions <= i.
    Used in decoder-only models (GPT, LLaMA, etc.) during training.
    """
    n = Q.shape[1]  # sequence length

    # Build a lower-triangular boolean mask of shape (n, n).
    # torch.tril gives the lower triangle; True = KEEP, False = MASK OUT.
    # Example for n=4:
    #   [[T, F, F, F],
    #    [T, T, F, F],
    #    [T, T, T, F],
    #    [T, T, T, T]]
    causal_mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=Q.device))

    # Broadcast to (1, n, n) so it works across any batch size
    causal_mask = causal_mask.unsqueeze(0)

    return scaled_dot_product_attention(Q, K, V, mask=causal_mask)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  A simple single-head attention module with learned projections
# ─────────────────────────────────────────────────────────────────────────────

import torch.nn as nn

class SingleHeadSelfAttention(nn.Module):
    """
    Full self-attention layer:
      X (n×d)  →  Q=XW_Q, K=XW_K, V=XW_V  →  Attention(Q,K,V)  →  output (n×d_v)
    """

    def __init__(self, d_model: int, d_k: int, d_v: int, causal: bool = False):
        """
        Args:
            d_model : input embedding dimension
            d_k     : query/key projection dimension
            d_v     : value/output projection dimension
            causal  : if True, apply lower-triangular causal mask
        """
        super().__init__()
        self.d_k = d_k
        self.causal = causal

        # Linear layers implement the W_Q, W_K, W_V projections.
        # bias=False follows the convention in most LLM implementations.
        self.W_Q = nn.Linear(d_model, d_k, bias=False)
        self.W_K = nn.Linear(d_model, d_k, bias=False)
        self.W_V = nn.Linear(d_model, d_v, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, n, d_model)
        Returns:
            output : (batch, n, d_v)
            weights: (batch, n, n)  attention map
        """
        Q = self.W_Q(x)   # (batch, n, d_k)
        K = self.W_K(x)   # (batch, n, d_k)
        V = self.W_V(x)   # (batch, n, d_v)

        if self.causal:
            return causal_attention(Q, K, V)
        else:
            return scaled_dot_product_attention(Q, K, V)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Comparison with PyTorch's built-in F.scaled_dot_product_attention
# ─────────────────────────────────────────────────────────────────────────────

def compare_with_pytorch(batch=2, n=8, d_k=16, seed=42):
    """
    Verify our implementation matches PyTorch's fused kernel (which also
    dispatches to FlashAttention when available).
    """
    torch.manual_seed(seed)
    Q = torch.randn(batch, n, d_k)
    K = torch.randn(batch, n, d_k)
    V = torch.randn(batch, n, d_k)

    # Our implementation
    out_ours, _ = scaled_dot_product_attention(Q, K, V)

    # PyTorch built-in (no mask → bidirectional)
    # Note: PyTorch's API transposes the batch/head layout; reshape accordingly
    out_pt = F.scaled_dot_product_attention(
        Q, K, V,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
    )

    max_diff = (out_ours - out_pt).abs().max().item()
    print(f"[compare] max abs diff (ours vs PyTorch): {max_diff:.2e}")
    assert max_diff < 1e-5, "Mismatch — check implementation!"
    print("[compare] PASSED ✓")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Visualise attention weights
# ─────────────────────────────────────────────────────────────────────────────

def visualize_attention(tokens: list[str], weights: torch.Tensor, title: str):
    """
    Plot a heatmap of attention weights.

    Args:
        tokens  : list of n token strings
        weights : (n, n) attention matrix (row=query, col=key)
        title   : plot title
    """
    n = len(tokens)
    fig, ax = plt.subplots(figsize=(n * 0.8 + 1, n * 0.7 + 1))
    im = ax.imshow(weights.numpy(), cmap="Blues", vmin=0, vmax=weights.max().item())

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(tokens, fontsize=10)
    ax.set_xlabel("Keys (what tokens attend TO)", fontsize=9)
    ax.set_ylabel("Queries (tokens ATTENDING)", fontsize=9)
    ax.set_title(title, fontsize=11, pad=12)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(f"{title.replace(' ', '_').lower()}.png", dpi=150)
    plt.show()
    print(f"[viz] Saved {title.replace(' ', '_').lower()}.png")


def demo_attention_weights():
    """
    Demonstrate how attention weights differ between causal and bidirectional
    attention on a short sentence.
    """
    torch.manual_seed(0)

    tokens = ["The", "trophy", "didn't", "fit", "because", "it", "was", "big"]
    n = len(tokens)
    d_model, d_k = 32, 16

    # Random embeddings for illustration (in a real model these come from
    # the embedding layer + positional encoding)
    x = torch.randn(1, n, d_model)  # batch=1

    # Build a simple attention layer
    attn = SingleHeadSelfAttention(d_model, d_k, d_k, causal=False)
    _, weights_bidir = attn(x)

    attn_causal = SingleHeadSelfAttention(d_model, d_k, d_k, causal=True)
    _, weights_causal = attn_causal(x)

    # Remove batch dimension for plotting
    visualize_attention(tokens, weights_bidir[0].detach(), "Bidirectional Attention")
    visualize_attention(tokens, weights_causal[0].detach(), "Causal Attention")

    print("\nCausal mask enforces: upper triangle is exactly zero")
    print(f"Upper-triangle max weight: {weights_causal[0].triu(1).max().item():.6f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Sliding window attention (preview of Mistral's local attention)
# ─────────────────────────────────────────────────────────────────────────────

def sliding_window_attention(
    Q: torch.Tensor,   # (batch, n, d_k)
    K: torch.Tensor,
    V: torch.Tensor,
    window: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Each token i attends only to tokens in [i - window, i] (causal window).
    This reduces the effective context but cuts memory to O(n * window)
    instead of O(n^2).
    """
    n = Q.shape[1]
    device = Q.device

    # Start from a causal lower-triangular mask (True = keep)
    mask = torch.tril(torch.ones(n, n, dtype=torch.bool, device=device))

    # Zero out positions that are more than `window` steps back
    # torch.tril(..., diagonal=-(window+1)) gives positions > window away
    too_far = torch.tril(
        torch.ones(n, n, dtype=torch.bool, device=device),
        diagonal=-(window + 1)
    )
    mask = mask & (~too_far)

    # mask[i,j] is True iff  i - window <= j <= i
    return scaled_dot_product_attention(Q, K, V, mask=mask.unsqueeze(0))


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("1.  Comparing our attention with PyTorch built-in...")
    compare_with_pytorch()

    print("\n2.  Demonstrating causal vs bidirectional attention weights...")
    demo_attention_weights()

    print("\n3.  Sliding window demo...")
    torch.manual_seed(1)
    Q = torch.randn(1, 6, 8)
    K = torch.randn(1, 6, 8)
    V = torch.randn(1, 6, 8)
    out_sw, w_sw = sliding_window_attention(Q, K, V, window=2)
    print("Window=2 mask (True=attend):")
    n = 6
    mask_sw = torch.tril(torch.ones(n, n, dtype=torch.bool))
    too_far = torch.tril(torch.ones(n, n, dtype=torch.bool), diagonal=-3)
    print((mask_sw & ~too_far).int())
    print(f"Output shape: {out_sw.shape}")
```

---

## Diagrams

The following assets illustrate self-attention visually.

**Figure 4.1-A — Q/K/V Projection**

![QKV projection: how X is projected into Q, K, V spaces](../../assets/part4-qkv-projection.svg)

Each input token's embedding is multiplied by three separate learned weight matrices, producing a query vector (used to score other tokens), a key vector (used to respond to queries), and a value vector (the actual information contributed).

**Figure 4.1-B — Attention Score Matrix and Softmax**

![Attention score matrix heatmap](../../assets/attention.svg)

The $n \times n$ score matrix $S$ is computed as $QK^\top / \sqrt{d_k}$. Each row is normalised by softmax to give the probability distribution a single query token uses to blend value vectors.

---

## Best Practices & How to Improve

### Causal vs bidirectional attention

| Use case | Attention type | Why |
|---|---|---|
| Decoder-only LM (GPT, LLaMA) | **Causal** | Prevents looking at future tokens during next-token prediction |
| Encoder for classification / retrieval | **Bidirectional** | Full context improves representation quality |
| Encoder-decoder (T5, Whisper) | Bidirectional in encoder, causal in decoder | Encoder sees full source; decoder generates autoregressively |

Always double-check which type you are using. A missing causal mask in a decoder is a silent correctness bug — the model trains fine (future tokens are available as labels) but generates incoherently at inference because it never learned to be causal.

### The $n^2$ memory problem and FlashAttention

Standard attention materialises the full $n \times n$ matrix in HBM (GPU main memory). At $n = 32{,}768$ and 16-bit floats, a single head's attention matrix is $32768^2 \times 2 \approx 2$ GB — unacceptable for a single head, let alone 32.

**FlashAttention** (Dao et al., 2022) avoids materialising the full matrix by computing attention in tiles that fit in SRAM. The algorithm:

1. Tiles $Q$, $K$, $V$ into blocks.
2. Streams blocks through SRAM, computing output incrementally using the *online softmax* trick (updating running max and denominator).
3. Never writes the full $n \times n$ matrix to HBM.

Result: memory usage is $O(n)$ for the output (plus $O(n)$ for the logsumexp statistics needed for the backward pass), IO complexity drops by $\Theta(n / d)$ over standard attention.

**In PyTorch ≥ 2.0**, `torch.nn.functional.scaled_dot_product_attention` dispatches to FlashAttention automatically when:
- The query/key/value are on CUDA.
- No custom attention mask is provided (or a simple causal mask).
- Head dimension $\leq 128$.

Prefer this API over hand-rolled attention in production code:

```python
# This will use FlashAttention-2/3 when available — free performance
out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
```

### Context length and the $n^2$ cost

Memory grows quadratically:

| Context length | Attention matrix (fp16, 1 head, $d_k=64$) |
|---|---|
| 2 048 | 8 MB |
| 8 192 | 128 MB |
| 32 768 | 2 GB |
| 131 072 | 32 GB |

For contexts beyond 8 k tokens, either use FlashAttention (reduces from $O(n^2)$ memory to $O(n)$) or adopt a sparse pattern (sliding window, BigBird, etc.).

### Numerical stability with masking

The naive implementation `softmax(scores + mask)` where `mask = -1e9` works but can produce `NaN` when all keys are masked (the softmax denominator becomes $e^{-10^9}$ for every term). Better practices:

- Use `torch.finfo(dtype).min / 2` as the mask value.
- Call `.nan_to_num(nan=0.0)` after softmax as a guard.
- PyTorch's `F.scaled_dot_product_attention` handles this internally.

### Attention visualisation for debugging

Plotting the attention weight matrix (heatmap of $A \in [0,1]^{n \times n}$) is one of the most informative debugging tools available:

- If attention is nearly uniform across all keys, the model has not learned to be selective — usually a sign of poor learning-rate, missing causal mask, or attention saturation.
- If attention collapses to the diagonal (every token attends only to itself), the model may have degenerated heads — common with very deep models and inadequate residual connections.
- In LLMs, inspecting attention patterns for `[BOS]` and separator tokens reveals where the model "parks" residual information (a known phenomenon in LLM internals research).

---

## Common Pitfalls & Debugging

### 1. Forgetting the causal mask in an autoregressive model

**Symptom:** Training loss is suspiciously low (the model has free access to the answer token), but perplexity on held-out data is terrible and generation is incoherent.

**Fix:** Add `is_causal=True` to `F.scaled_dot_product_attention`, or create the lower-triangular mask explicitly and verify with `assert weights.triu(1).abs().max() < 1e-6`.

### 2. Attention score saturation

**Symptom:** Gradients flowing through attention become zero; training stalls after a few thousand steps.

**Root cause:** Large logit magnitudes push softmax into saturation. Common triggers: not dividing by $\sqrt{d_k}$; initialising $W_Q$, $W_K$ with too-large variance.

**Fix:** Always include the $1/\sqrt{d_k}$ scaling. Consider QK-norm (used in recent architectures like Gemma 2) which adds LayerNorm to Q and K before the dot product.

### 3. Wrong matrix transposition

**Symptom:** Runtime shape error `RuntimeError: mat1 and mat2 shapes cannot be multiplied`.

**Root cause:** `Q @ K` should be `Q @ K.transpose(-2, -1)` — transposing the last two dimensions. A common mistake is `K.T` which transposes all dimensions and fails for batched tensors.

### 4. Not scaling by $\sqrt{d_k}$

**Symptom:** Hard to diagnose; the model may still converge but slowly. Often manifests as very large or very small attention weights in early layers.

**Fix:** Add `/ math.sqrt(d_k)`. The fix is a single line; there is no reason to omit it.

### 5. Memory OOM on long sequences

**Symptom:** `torch.cuda.OutOfMemoryError` during the attention forward pass.

**Fix:** Switch to `F.scaled_dot_product_attention` (FlashAttention backend). For inference with very long contexts, use `torch.backends.cuda.enable_flash_sdp(True)`.

### 6. Nan/Inf after masked softmax

**Symptom:** Loss is `nan` after the first few steps.

**Root cause:** A query token whose entire row is masked gets softmax on all `-inf` inputs, producing `nan`.

**Fix:** Use `.nan_to_num(nan=0.0)` after softmax, or ensure at least one position is always unmasked per query (e.g., always attend to self).

---

## 2026 State of the Art

### FlashAttention-3 (2024–2025)

Tri Dao and colleagues released FlashAttention-3 targeting the H100's asynchronous memory pipeline (Tensor Core + TMA). Key advances over FA-2:

- **Warp-specialisation**: separate warps for data loading and compute, hiding memory latency.
- **fp8 support**: 8-bit floating point attention, halving bandwidth vs fp16.
- **2× throughput** over FA-2 on H100 for typical LLM head dimensions.

FlashAttention-3 ships as an optional backend in vLLM and is the default in PyTorch 2.4+ on Hopper GPUs.

### Sparse and local attention patterns

When full $O(n^2)$ attention is too expensive, several structured patterns trade recall for efficiency:

| Pattern | Description | Used in |
|---|---|---|
| **Sliding window** | Each token attends to the nearest $w$ tokens | Mistral 7B (window=4096), Longformer |
| **Global + local** | Some tokens (e.g., `[CLS]`) attend globally; others locally | Longformer, BigBird |
| **Dilated sliding window** | Window with gaps, increasing effective receptive field | BigBird |
| **Strided** | Every $k$-th token attends globally | Reformer |

### Cross-attention in encoder-decoder vs self-attention in decoder-only

| Architecture | Attention type | Examples |
|---|---|---|
| Encoder-decoder | Self-attention in encoder + cross-attention in decoder (Q from decoder, K/V from encoder) | T5, Whisper, BART |
| Decoder-only | Self-attention only (causal) | GPT-4, LLaMA 3.1/3.2, Gemini 2.0, Claude 3.5 |

Decoder-only models dominate the 2024–2026 generation of large language models because they are simpler to scale and serve (single KV cache, no separate encoder pass).

### Positional information in attention

Vanilla attention is permutation-invariant (reordering rows of $X$ and reordering outputs the same way gives the same result). Positional signal is added via:

- **Absolute sinusoidal** (Vaswani 2017): fixed, generalises poorly beyond training length.
- **Learned absolute** (GPT-2): trained, similarly length-limited.
- **Rotary Position Embedding (RoPE)** (Su et al., 2021): encodes position directly into the dot product, used in LLaMA, Mistral, Qwen. Enables length extrapolation via RoPE scaling.
- **ALiBi** (Press et al., 2022): adds a linear bias to attention scores based on key-query distance; no modification to embeddings needed.

---

## Hands-On Exercise

### Exercise 1 — Verify your implementation

Implement `scaled_dot_product_attention(Q, K, V)` from scratch using only `torch.matmul` and `torch.softmax`. Then confirm it produces numerically identical results to `F.scaled_dot_product_attention`:

```python
import torch, torch.nn.functional as F, math

def my_attention(Q, K, V):
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    return F.softmax(scores, dim=-1) @ V

Q = torch.randn(2, 10, 32)
K = torch.randn(2, 10, 32)
V = torch.randn(2, 10, 32)

out_mine = my_attention(Q, K, V)
out_pt   = F.scaled_dot_product_attention(Q, K, V)
print((out_mine - out_pt).abs().max())   # should be < 1e-5
```

### Exercise 2 — Visualise attention on a real sentence

Using a pre-trained BERT model (or a randomly initialised one for structure), run a forward pass and extract the attention weight tensor. Plot a heatmap for each head using matplotlib. Observe:

- Which tokens in *"The trophy didn't fit because it was too big"* does *"it"* most strongly attend to?
- Does the pattern change across layers?

```python
from transformers import BertModel, BertTokenizer
import torch, matplotlib.pyplot as plt

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased", output_attentions=True)

sentence = "The trophy didn't fit in the suitcase because it was too big"
inputs = tokenizer(sentence, return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)

# outputs.attentions: tuple of (batch, heads, n, n) per layer
attn_layer0 = outputs.attentions[0][0]   # (12, n, n)
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
# Plot head 0
plt.imshow(attn_layer0[0].numpy(), cmap="Blues")
plt.xticks(range(len(tokens)), tokens, rotation=45, ha="right")
plt.yticks(range(len(tokens)), tokens)
plt.title("BERT Layer 0 Head 0 Attention")
plt.tight_layout(); plt.show()
```

### Exercise 3 — Sliding window attention

Extend the `scaled_dot_product_attention` function to implement causal sliding window attention: token $i$ attends only to tokens in $[\max(0, i - W), i]$ for window size $W$. Test with $W \in \{1, 3, 8\}$ and observe how perplexity on a held-out sentence increases as $W$ decreases (the model has less context). Use the code from Section "Code" above as a starting point.

---

## Further Reading

| Resource | Notes |
|---|---|
| Vaswani et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | The original Transformer paper; §3.2 defines scaled dot-product attention precisely |
| Bahdanau et al. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate.* [arXiv:1409.0473](https://arxiv.org/abs/1409.0473) | The precursor; introduced additive (soft) attention in sequence-to-sequence models |
| Dao et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) | The foundational paper for modern long-context training |
| Dao (2024). *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision.* [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | H100-optimised version |
| Jay Alammar. *The Illustrated Transformer.* [jalammar.github.io](https://jalammar.github.io/illustrated-transformer/) | The best visual walkthrough of Transformer internals; canonical reference for visual learners |
| Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | RoPE positional encoding, used in LLaMA 3, Mistral, Qwen |

---

## Related Topics

- [4.2 Multi-Head Attention](02-multi-head-attention.md) — runs $h$ attention heads in parallel subspaces; builds directly on this section
- [4.3 Positional Encodings](03-positional-encodings.md) — how position information is injected into the permutation-invariant attention operation
- [4.4 Transformer Block & miniGPT](04-transformer-block-minigpt.md) — self-attention wrapped with LayerNorm, residual connections, and a feed-forward network
- [4.6 Modern Architectural Improvements](06-modern-architectural-improvements.md) — FlashAttention, GQA, SwiGLU, RMSNorm, RoPE in full detail
- [Part 3: Deep Learning](../part-3-deep-learning/README.md) — prerequisite: backpropagation, layer types, optimisation
