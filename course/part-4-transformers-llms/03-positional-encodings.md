# 4.3 Positional Encodings

> [← Part 4 index](README.md) · [Course home](../README.md)

**TL;DR.** The self-attention mechanism at the heart of every Transformer is inherently *permutation-invariant*: feed it the tokens of "dog bites man" or "man bites dog" and, without extra information, it produces identical outputs. Positional encodings solve this by injecting token-order information into the model before attention is computed. The original 2017 "Attention Is All You Need" paper (Vaswani et al.) proposed fixed *sinusoidal* encodings — deterministic sine/cosine waves that uniquely fingerprint each position. BERT and GPT-2 popularized *learned absolute* position embeddings, a simple lookup table with one trainable vector per position. In 2021, Su et al. introduced *RoPE (Rotary Position Embedding)*, which encodes position by rotating query and key vectors; because relative position appears naturally in the dot product, RoPE handles length generalization far better than fixed or learned absolute schemes. By 2026, RoPE has become the near-universal standard for decoder-only LLMs — Llama 4, Qwen 3, Mistral 3, and DeepSeek-V3 all use it. *ALiBi* (Press et al. 2022) offers an alternative that adds a linear position-based bias to attention logits rather than modifying embeddings, giving strong length extrapolation with zero positional parameters. Finally, *iRoPE* (used in Llama 4) interleaves RoPE layers with "NoPE" layers (no positional encoding), combined with a very large RoPE base frequency, enabling native 10-million-token contexts.

---

## Definition

A **positional encoding** (PE) is any mechanism that injects information about the sequential order of tokens into a representation that would otherwise be order-agnostic.

More precisely, let $X \in \mathbb{R}^{T \times d_{\text{model}}}$ be a matrix of token embeddings for a sequence of length $T$, where row $t$ is the embedding of the $t$-th token. The standard Transformer attention operation

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

is fully symmetric with respect to the row ordering of $X$: permuting the rows of $X$ permutes the rows of the output in the same way, and the pairwise attention scores between two tokens do not depend on *where* those tokens sit in the sequence — only on *what* they are. This is the permutation-invariance problem.

A positional encoding modifies the input so that the model receives both *content* information (what token) and *positional* information (where in the sequence). This can happen via:

1. **Additive absolute encodings** — add a position-specific vector to each token embedding: $X'_t = X_t + \text{PE}(t)$.
2. **Relative attention biases** — add a position-dependent scalar to each attention logit: $A_{ij} = q_i^\top k_j / \sqrt{d_k} + b(i, j)$.
3. **Rotation-based encodings** — rotate query and key vectors by position-dependent angles so that their dot product naturally captures relative displacement.

All three families are in active use; the sections below cover the most important members of each family.

---

## Intuition

### Attention is a bag-of-words with relevance weighting

Imagine a library where every book is placed in an unordered pile. You can ask "which books are relevant to *transformers*?" and get a ranked list back, but you cannot ask "what is the third book in the pile?" because there is no third position — the pile has no order.

Self-attention works the same way. Given the sentence **"dog bites man"**, the three token embeddings go into the pile. The attention mechanism computes how relevant each token is to every other token, but the words "dog", "bites", and "man" are treated as a *set*, not a *sequence*. The model sees the same three tokens whether the input was "dog bites man" or "man bites dog" or "bites man dog". For many language tasks, word order is the difference between meaning and nonsense.

### The theater-seat analogy

Think of a theater with $T$ seats numbered $0, 1, 2, \ldots, T-1$. Each attendee (token) has a program (embedding) describing who they are. Without seat numbers, you only know that a specific person is *in* the theater, not *where* they are sitting. Two people sitting at opposite ends of the theater cannot tell each other their relative distance.

Positional encodings give each seat a unique badge. Once each attendee wears their seat badge, any two attendees can determine their distance from each other just by reading each other's badge — even if they have never met.

Different positional encoding schemes correspond to different badge designs:

- **Sinusoidal PE**: Each badge shows a fixed pattern of light and dark bands — like a barcode. The pattern is uniquely determined by seat number but was not designed by any attendee (no training required). Two attendees can estimate their distance from the difference between their barcodes.
- **Learned absolute PE**: The theater manager assigned each seat a custom badge during rehearsals. The badges are optimized for the shows performed in that theater. A visiting company trying to perform a *longer* show cannot use the badges — they only go up to the original seat count.
- **RoPE**: Each attendee rotates a compass needle by a fixed amount per seat. To find relative distance, you just subtract compass headings. The relative heading works even if the total number of seats changes.
- **ALiBi**: Instead of badges, the usher mentally penalizes pairs of attendees for being far apart: two adjacent people communicate freely, but two people ten rows apart pay a penalty. No badge needed.

### Why it matters for language

Order distinguishes:
- Subject from object: "**dog** bites man" vs. "man bites **dog**"
- Modifier from modified: "small dog food" vs. "dog small food"
- Causality: "she fell because she ran" vs. "she ran because she fell"
- Dependency: long-range subject-verb agreement

A model that ignores order will eventually learn some statistics that correlate with order (because certain tokens co-occur more with certain neighbors), but it will systematically fail on order-sensitive tasks unless position is made explicit.

---

## The Math

### 1. Sinusoidal Positional Encoding (Vaswani et al. 2017)

#### Symbol Glossary

| Symbol | Meaning |
|--------|---------|
| $\text{pos}$ | Token position, integer in $[0, T-1]$ |
| $i$ | Dimension index of a PE pair, integer in $[0, d_{\text{model}}/2 - 1]$ |
| $d_{\text{model}}$ | Total embedding dimension (e.g., 512, 768, 4096) |
| $\omega_i$ | Angular frequency for dimension pair $i$ |
| $\lambda_i$ | Wavelength for dimension pair $i$ |

#### Formulas

For even-indexed dimension $2i$:
$$\text{PE}(\text{pos},\, 2i) = \sin\!\left(\frac{\text{pos}}{10000^{2i/d_{\text{model}}}}\right)$$

For odd-indexed dimension $2i+1$:
$$\text{PE}(\text{pos},\, 2i+1) = \cos\!\left(\frac{\text{pos}}{10000^{2i/d_{\text{model}}}}\right)$$

The angular frequency for pair $i$ is:
$$\omega_i = \frac{1}{10000^{2i/d_{\text{model}}}}$$

So the formulas become $\text{PE}(\text{pos}, 2i) = \sin(\text{pos} \cdot \omega_i)$ and $\text{PE}(\text{pos}, 2i+1) = \cos(\text{pos} \cdot \omega_i)$.

#### Wavelength Intuition

The wavelength (spatial period) for dimension pair $i$ is:
$$\lambda_i = \frac{2\pi}{\omega_i} = 2\pi \cdot 10000^{2i/d_{\text{model}}}$$

- At $i = 0$: $\lambda_0 = 2\pi \approx 6.28$ — the sine completes one full cycle every $\approx 6.28$ positions. This is a very fast oscillation, distinguishing nearby positions finely.
- At $i = d_{\text{model}}/2 - 1$: $\lambda \approx 10000 \cdot 2\pi \approx 62{,}832$ — one cycle over 62K positions. This dimension barely changes across a typical sequence, encoding only the coarsest global position.

This is exactly analogous to how a clock encodes time: the seconds hand completes a cycle every 60 seconds (fast, fine-grained), the minutes hand every 3600 seconds (slower), the hours hand every 43200 seconds (very slow, coarse). Together they uniquely identify any time within a day.

#### The Linear Relative Position Property

A crucial property of sinusoidal PE is that the encoding at position $\text{pos} + k$ can be expressed as a fixed linear transformation of the encoding at position $\text{pos}$, regardless of $\text{pos}$.

For a single dimension pair $i$, define:
$$\mathbf{p}_i(\text{pos}) = \begin{bmatrix} \sin(\text{pos} \cdot \omega_i) \\ \cos(\text{pos} \cdot \omega_i) \end{bmatrix}$$

Apply the angle addition formulas:
$$\sin((\text{pos}+k)\omega_i) = \sin(\text{pos}\cdot\omega_i)\cos(k\omega_i) + \cos(\text{pos}\cdot\omega_i)\sin(k\omega_i)$$
$$\cos((\text{pos}+k)\omega_i) = \cos(\text{pos}\cdot\omega_i)\cos(k\omega_i) - \sin(\text{pos}\cdot\omega_i)\sin(k\omega_i)$$

In matrix form:
$$\mathbf{p}_i(\text{pos}+k) = \underbrace{\begin{bmatrix} \cos(k\omega_i) & \sin(k\omega_i) \\ -\sin(k\omega_i) & \cos(k\omega_i) \end{bmatrix}}_{M_k^{(i)}} \mathbf{p}_i(\text{pos})$$

The matrix $M_k^{(i)}$ depends only on the offset $k$ and the frequency $\omega_i$ — it does not depend on the absolute position $\text{pos}$. This means a model can, in principle, learn to extract relative position information from sinusoidal encodings using a fixed linear transformation: $\text{PE}(\text{pos}+k) = M_k \cdot \text{PE}(\text{pos})$ where $M_k$ is a block-diagonal matrix built from all the $M_k^{(i)}$ blocks.

However, this property is *latent* — the model must learn to use it. RoPE, described below, makes relative position *explicit* in the attention dot product.

---

### 2. Learned Absolute Position Embeddings (BERT / GPT-2)

#### Setup

Define a learnable matrix:
$$E_{\text{pos}} \in \mathbb{R}^{T_{\max} \times d_{\text{model}}}$$

where $T_{\max}$ is the maximum supported sequence length (e.g., 512 for BERT, 1024 for GPT-2). The matrix is initialized randomly and trained by gradient descent alongside the rest of the model.

At inference, for a sequence of length $T \leq T_{\max}$, the positional embedding for token $t$ is simply row $t$ of $E_{\text{pos}}$:
$$x'_t = x_t + E_{\text{pos}}[t], \quad t \in \{0, 1, \ldots, T-1\}$$

#### Parameter Count

GPT-2 small uses $T_{\max} = 1024$ and $d_{\text{model}} = 768$:
$$\text{PE params} = 1024 \times 768 = 786{,}432$$

This is roughly 1.6% of GPT-2 small's total 117M parameters — a small overhead, but the parameters are entirely tied to specific absolute positions.

#### Hard Generalization Limit

If $T > T_{\max}$ at inference, rows $T_{\max}, T_{\max}+1, \ldots$ simply do not exist in the lookup table. The model either crashes (out-of-bounds index) or wraps around (using position 0's embedding for position $T_{\max}$), both producing garbage. Even near $T_{\max}$, performance degrades because those positions are underrepresented in training (shorter sequences dominate most training corpora).

---

### 3. RoPE: Rotary Position Embedding (Su et al. 2021)

RoPE is the most mathematically elegant and practically successful positional encoding in modern use. The core insight is to encode position by *rotating* query and key vectors, so that the attention dot product naturally becomes a function of *relative* position.

#### Motivation and Desideratum

We want a function $f$ such that:
$$\langle f_q(\mathbf{x}_m, m),\; f_k(\mathbf{x}_n, n) \rangle = g(\mathbf{x}_m, \mathbf{x}_n, m - n)$$

That is: the inner product between the (position-encoded) query at position $m$ and the key at position $n$ should depend on the content vectors $\mathbf{x}_m$, $\mathbf{x}_n$ and on the *relative displacement* $(m - n)$ — but *not* on $m$ and $n$ individually. This is the property that makes RoPE intrinsically relative.

#### 2D Case: Single Feature Pair

Consider the simplest non-trivial case: $d = 2$. We have a query vector $\mathbf{q} = [q_0, q_1]^\top$ and a key vector $\mathbf{k} = [k_0, k_1]^\top$.

Define the rotation matrix at position $m$ with angle $\theta$:
$$R_m = \begin{bmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{bmatrix}$$

Apply RoPE to query at position $m$ and key at position $n$:
$$\tilde{\mathbf{q}}_m = R_m \mathbf{q}_m, \quad \tilde{\mathbf{k}}_n = R_n \mathbf{k}_n$$

Compute the dot product:
$$\tilde{\mathbf{q}}_m^\top \tilde{\mathbf{k}}_n = (R_m \mathbf{q}_m)^\top (R_n \mathbf{k}_n) = \mathbf{q}_m^\top R_m^\top R_n \mathbf{k}_n$$

Now we use two properties of rotation matrices:
1. **Transpose is inverse**: $R_m^\top = R_{-m}$ (a rotation by $-m\theta$)
2. **Composition**: $R_{-m} R_n = R_{n-m}$ (rotations add: $-m + n = n - m$)

Therefore:
$$\tilde{\mathbf{q}}_m^\top \tilde{\mathbf{k}}_n = \mathbf{q}_m^\top R_{n-m} \mathbf{k}_n$$

This depends only on the relative displacement $(n - m)$. The desideratum is satisfied.

#### Explicit Algebra: $R_m^\top R_n = R_{n-m}$

$$R_m^\top R_n = \begin{bmatrix} \cos(m\theta) & \sin(m\theta) \\ -\sin(m\theta) & \cos(m\theta) \end{bmatrix} \begin{bmatrix} \cos(n\theta) & -\sin(n\theta) \\ \sin(n\theta) & \cos(n\theta) \end{bmatrix}$$

Expand the $(1,1)$ entry: $\cos(m\theta)\cos(n\theta) + \sin(m\theta)\sin(n\theta) = \cos((n-m)\theta)$

Expand the $(1,2)$ entry: $-\cos(m\theta)\sin(n\theta) + \sin(m\theta)\cos(n\theta) = -\sin((n-m)\theta)$

Expand the $(2,1)$ entry: $-\sin(m\theta)\cos(n\theta) + \cos(m\theta)\sin(n\theta) = \sin((n-m)\theta)$

Expand the $(2,2)$ entry: $\sin(m\theta)\sin(n\theta) + \cos(m\theta)\cos(n\theta) = \cos((n-m)\theta)$

Collecting:
$$R_m^\top R_n = \begin{bmatrix} \cos((n-m)\theta) & -\sin((n-m)\theta) \\ \sin((n-m)\theta) & \cos((n-m)\theta) \end{bmatrix} = R_{n-m} \quad \checkmark$$

#### General $d$-Dimensional Case

For feature dimension $d$ (assumed even), partition the $d$ features into $d/2$ consecutive pairs: $(x_0, x_1)$, $(x_2, x_3)$, $\ldots$, $(x_{d-2}, x_{d-1})$.

Assign a distinct frequency $\theta_i$ to each pair $i \in \{0, 1, \ldots, d/2 - 1\}$:
$$\theta_i = \frac{1}{10000^{2i/d}}$$

The frequencies range from $\theta_0 = 1$ (fast rotation, every position moves a full radian) down to $\theta_{d/2-1} = 10000^{-1}$ (slow rotation, takes 10000 positions to complete one radian).

The full rotation matrix for position $m$ is block-diagonal:
$$R_m = \operatorname{diag}\!\left(R_{m\theta_0},\; R_{m\theta_1},\; \ldots,\; R_{m\theta_{d/2-1}}\right) \in \mathbb{R}^{d \times d}$$

where each $2 \times 2$ block is:
$$R_{m\theta_i} = \begin{bmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{bmatrix}$$

The same algebra as the 2D case applies independently to each block, so the result $R_m^\top R_n = R_{n-m}$ holds in the full $d$-dimensional space.

#### Complex Number Form

Represent each feature pair $(x_{2i}, x_{2i+1})$ as a complex number $z_i = x_{2i} + j \cdot x_{2i+1}$.

Applying the rotation $R_{m\theta_i}$ to this pair is equivalent to complex multiplication:
$$\tilde{z}_i = z_i \cdot e^{jm\theta_i} = z_i \cdot \bigl(\cos(m\theta_i) + j\sin(m\theta_i)\bigr)$$

Expanding:
$$\tilde{z}_i = (x_{2i}\cos(m\theta_i) - x_{2i+1}\sin(m\theta_i)) + j(x_{2i}\sin(m\theta_i) + x_{2i+1}\cos(m\theta_i))$$

The real part gives the new $x_{2i}$ and the imaginary part gives the new $x_{2i+1}$ — exactly what the matrix multiplication would produce.

#### Efficient Implementation (No Explicit Matrix Multiply)

Precompute for all positions $m \in \{0, \ldots, T-1\}$ and all pairs $i \in \{0, \ldots, d/2-1\}$:
$$C[m, i] = \cos(m\theta_i), \quad S[m, i] = \sin(m\theta_i)$$

This is a cache of shape $(T, d/2)$.

For an input vector $\mathbf{x} \in \mathbb{R}^d$, define:
$$\text{rotate\_half}(\mathbf{x}) = \bigl[-x_{d/2},\, \ldots,\, -x_{d-1},\, x_0,\, \ldots,\, x_{d/2-1}\bigr]$$

That is, negate the second half and concatenate it in front of the first half. Then:
$$\text{RoPE}(\mathbf{x}, m) = \mathbf{x} \odot \cos(m\boldsymbol{\theta}) + \text{rotate\_half}(\mathbf{x}) \odot \sin(m\boldsymbol{\theta})$$

where $\cos(m\boldsymbol{\theta}) = [\cos(m\theta_0), \cos(m\theta_0), \cos(m\theta_1), \cos(m\theta_1), \ldots]$ (each scalar repeated twice to align with the paired layout) and similarly for $\sin$. This requires only element-wise multiplications and additions — no $d \times d$ matrix multiply.

#### Context Length Extension via YaRN (Base Scaling)

The frequency $\theta_i = 1/10000^{2i/d}$ determines how fast each dimension rotates per token. If the model was trained with base 10000 and maximum context 4096, then at position 8192 the fast dimensions ($i=0$) have rotated $8192$ radians — far beyond anything seen during training.

YaRN's core idea: replace the base 10000 with a larger value $B$:
$$\theta_i^{\text{new}} = \frac{1}{B^{2i/d}}, \quad B \gg 10000$$

A larger base means slower rotations. For $B = 500{,}000$ (Llama 4):
$$\theta_0^{\text{new}} = 1/500{,}000^{0} = 1 \quad (\text{unchanged for } i=0)$$
$$\theta_i^{\text{new}} = 1/500{,}000^{2i/d} \ll 1/10{,}000^{2i/d} \quad \text{for } i > 0$$

The high-index pairs rotate much more slowly, so positions up to 500K (or 10M with iRoPE) fit within the rotational range the model can usefully distinguish.

---

### 4. ALiBi: Attention with Linear Biases (Press et al. 2022)

ALiBi does not modify token embeddings at all. Instead, it adds a learned-free bias to the attention score matrix before the softmax.

#### Bias Definition

For attention head $h$ (out of $H$ heads total), define the slope:
$$m_h = 2^{-8h/H}, \quad h = 1, 2, \ldots, H$$

For example, with $H = 8$ heads: $m_1 = 2^{-1} = 0.5$, $m_2 = 2^{-2} = 0.25$, $\ldots$, $m_8 = 2^{-8} = 1/256$.

The bias matrix for head $h$ is:
$$B_h \in \mathbb{R}^{T \times T}, \quad B_h(i, j) = -m_h \cdot |i - j|$$

That is, attending from position $i$ to position $j$ incurs a penalty proportional to their distance, scaled by the head-specific slope.

#### Modified Attention

$$\text{Attention}_h = \text{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_k}} + B_h\right) V_h$$

The effect: every head has a "locality preference" — nearby tokens are favored, and the preference is stronger for heads with larger slopes. This naturally implements a soft sliding window.

#### Why ALiBi Extrapolates

During training at sequence length 512, ALiBi sees biases up to $-m_h \cdot 511$. At inference with length 1024, the bias smoothly extends to $-m_h \cdot 1023$. The softmax denominator normalizes appropriately. There is no embedding lookup out of bounds, no positional parameter, and no distribution shift — just larger values of the same linear function.

---

### 5. NoPE and iRoPE (Llama 4)

#### NoPE (No Positional Encoding)

Some Transformer layers in Llama 4 use *no* positional encoding at all. In these layers, attention is computed purely based on content:
$$\text{Attention} = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

NoPE layers cannot distinguish position, but they excel at content-based, position-agnostic retrieval: "find the word that means X, wherever it is." This is useful for long-document question answering where the relevant passage could be anywhere.

#### iRoPE: Interleaved RoPE

Llama 4 uses iRoPE: alternate between RoPE layers (which handle positional reasoning) and NoPE layers (which handle content matching). Specifically, in a 48-layer model, roughly every 4th layer is NoPE. This gives the model complementary representations.

Combined with a RoPE base of $B = 500{,}000$ and training on sequences up to 10 million tokens, Llama 4 achieves native 10M-token context. The NoPE layers reduce the model's dependence on precise positional information at extreme distances, where even a well-scaled RoPE has limited discriminative power.

#### The "Lost in the Middle" Problem

Even with perfect positional encodings, models trained on short sequences systematically fail to use information from the *middle* of very long contexts — they prefer tokens near the beginning (primary attention) or the end (recency bias). This is not a positional encoding failure per se; it is a training distribution problem. Mitigation requires training on long-document tasks where the relevant answer is explicitly placed in the middle of the context.

---

## Code

```python
"""
03-positional-encodings.py
Self-contained, runnable demonstration of:
  1. Sinusoidal positional encoding (Vaswani 2017) with heatmap visualization
  2. RoPE (Rotary Position Embedding) with efficient implementation
  3. ALiBi bias matrix construction
  4. Shape comparison between sinusoidal and RoPE outputs
  5. Numerical verification that RoPE dot product depends only on relative position

Requirements:
    pip install torch numpy matplotlib
"""

import math
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ──────────────────────────────────────────────────────────────────────────────
# PART 1: Sinusoidal Positional Encoding
# ──────────────────────────────────────────────────────────────────────────────

class SinusoidalPE(nn.Module):
    """
    Fixed sinusoidal positional encoding from Vaswani et al. 2017.

    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

    The encoding matrix is created once and stored as a buffer (not a parameter,
    so it is not updated by the optimizer).
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model:  Embedding dimension (must be even).
            max_len:  Maximum sequence length to pre-compute.
            dropout:  Dropout probability applied after adding PE to embeddings.
        """
        super().__init__()

        assert d_model % 2 == 0, "d_model must be even for sinusoidal PE"

        self.dropout = nn.Dropout(p=dropout)

        # pe[pos, 2i]   = sin(pos * omega_i)
        # pe[pos, 2i+1] = cos(pos * omega_i)
        # Shape: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)

        # positions: column vector of shape (max_len, 1)
        positions = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        # Compute omega_i = 1 / 10000^(2i / d_model) for i = 0 .. d_model/2 - 1
        # Using log-space for numerical stability:
        #   omega_i = exp(-2i / d_model * log(10000))
        # Shape: (d_model/2,)
        dim_indices = torch.arange(0, d_model, 2, dtype=torch.float32)  # [0, 2, 4, ...]
        omega = torch.exp(-dim_indices / d_model * math.log(10000.0))

        # Outer product: (max_len, 1) * (1, d_model/2) = (max_len, d_model/2)
        angles = positions * omega  # shape: (max_len, d_model/2)

        # Fill even columns with sin, odd columns with cos
        pe[:, 0::2] = torch.sin(angles)  # columns 0, 2, 4, ...
        pe[:, 1::2] = torch.cos(angles)  # columns 1, 3, 5, ...

        # Register as a buffer: saved in state_dict but not a trainable parameter.
        # Add a batch dimension so we can add to (batch, seq_len, d_model) tensors.
        # Shape after unsqueeze: (1, max_len, d_model)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Token embeddings of shape (batch_size, seq_len, d_model).
        Returns:
            x + PE, same shape as input, with dropout applied.
        """
        seq_len = x.size(1)
        # self.pe[:, :seq_len, :] slices the pre-computed PE to the actual sequence length.
        # Broadcasting adds the same PE to every item in the batch.
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)

    def get_pe_matrix(self, seq_len: int) -> torch.Tensor:
        """Return the raw PE matrix (no dropout) for visualization."""
        return self.pe[0, :seq_len, :].cpu()


def visualize_sinusoidal_pe(d_model: int = 128, seq_len: int = 64):
    """
    Plot the sinusoidal PE as a heatmap.
    X-axis: dimension index (0 to d_model-1)
    Y-axis: position (0 to seq_len-1)
    Color:  PE value in [-1, 1]
    """
    pe_module = SinusoidalPE(d_model=d_model, max_len=seq_len)
    pe_matrix = pe_module.get_pe_matrix(seq_len).numpy()  # shape: (seq_len, d_model)

    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(
        pe_matrix,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        origin="upper",
    )
    plt.colorbar(im, ax=ax, label="PE value")
    ax.set_xlabel("Dimension index", fontsize=12)
    ax.set_ylabel("Token position", fontsize=12)
    ax.set_title(
        f"Sinusoidal Positional Encoding  (seq_len={seq_len}, d_model={d_model})",
        fontsize=13,
    )
    # Mark the fast-oscillation (left) vs slow-oscillation (right) regions
    ax.axvline(x=d_model * 0.1, color="black", linestyle="--", alpha=0.5, label="10% of dims (fast)")
    ax.axvline(x=d_model * 0.9, color="black", linestyle=":", alpha=0.5, label="90% of dims (slow)")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig("sinusoidal_pe_heatmap.png", dpi=150)
    plt.show()
    print(f"Saved: sinusoidal_pe_heatmap.png  |  PE matrix shape: {pe_matrix.shape}")


# ──────────────────────────────────────────────────────────────────────────────
# PART 2: RoPE — Rotary Position Embedding
# ──────────────────────────────────────────────────────────────────────────────

def build_rope_cache(
    seq_len: int,
    d_head: int,
    base: float = 10000.0,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pre-compute cosine and sine caches for RoPE.

    For each position m and frequency index i, we need:
        cos(m * theta_i)  and  sin(m * theta_i)
    where theta_i = 1 / base^(2i / d_head).

    The efficient 'rotate_half' formulation pairs features as:
        (x_0, x_{d/2}), (x_1, x_{d/2+1}), ..., (x_{d/2-1}, x_{d-1})
    rather than the consecutive pairing (x_0, x_1), (x_2, x_3), ...
    Both are correct; the rotate_half version avoids interleaving.

    Args:
        seq_len: Maximum number of positions to cache.
        d_head:  Head dimension (per-head, not full d_model). Must be even.
        base:    RoPE base frequency (10000 for standard; 500000 for Llama 4).
        device:  Torch device.

    Returns:
        cos_cache: shape (seq_len, d_head), dtype float32
        sin_cache: shape (seq_len, d_head), dtype float32
    """
    assert d_head % 2 == 0, "d_head must be even for RoPE"

    # theta_i = 1 / base^(2i / d_head)  for i = 0, 1, ..., d_head/2 - 1
    # Shape: (d_head/2,)
    i_indices = torch.arange(0, d_head // 2, dtype=torch.float32, device=device)
    theta = 1.0 / (base ** (2.0 * i_indices / d_head))  # (d_head/2,)

    # positions: (seq_len,)
    positions = torch.arange(0, seq_len, dtype=torch.float32, device=device)

    # Outer product: (seq_len, d_head/2)
    # freqs[m, i] = m * theta_i
    freqs = torch.outer(positions, theta)  # (seq_len, d_head/2)

    # Duplicate each frequency: (seq_len, d_head)
    # [theta_0, theta_1, ..., theta_{d/2-1}]  →  [theta_0, theta_1, ..., theta_{d/2-1}, theta_0, ...]
    # This pairs features as (x_0, x_{d/2}), consistent with rotate_half below.
    freqs_full = torch.cat([freqs, freqs], dim=-1)  # (seq_len, d_head)

    cos_cache = torch.cos(freqs_full)  # (seq_len, d_head)
    sin_cache = torch.sin(freqs_full)  # (seq_len, d_head)

    return cos_cache, sin_cache


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate the feature vector by swapping and negating halves.

    For x = [x_0, x_1, ..., x_{d/2-1}, x_{d/2}, ..., x_{d-1}]:
    rotate_half(x) = [-x_{d/2}, ..., -x_{d-1}, x_0, ..., x_{d/2-1}]

    This implements the rotation R_{mθ_i} on the paired features
    (x_i, x_{i+d/2}) without interleaving, matching the frequency layout
    in build_rope_cache.

    Args:
        x: Tensor of shape (..., d_head)

    Returns:
        Tensor of same shape with halves negated and swapped.
    """
    d = x.shape[-1]
    x1 = x[..., : d // 2]   # first half
    x2 = x[..., d // 2 :]   # second half
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    x: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
) -> torch.Tensor:
    """
    Apply RoPE to query or key tensor.

    The rotation formula is:
        rotated_x = x * cos(m*theta) + rotate_half(x) * sin(m*theta)

    which is equivalent to multiplying each 2D pair by the rotation matrix:
        [[cos(m*theta_i), -sin(m*theta_i)],
         [sin(m*theta_i),  cos(m*theta_i)]]

    Args:
        x:          Query or key tensor of shape (batch, heads, seq_len, d_head)
        cos_cache:  Cosine cache of shape (seq_len, d_head)
        sin_cache:  Sine cache of shape (seq_len, d_head)

    Returns:
        Rotated tensor of same shape as x.
    """
    seq_len = x.shape[2]

    # Slice to the actual sequence length and add batch/head dimensions for broadcasting.
    # cos_cache[:seq_len]: (seq_len, d_head)  →  unsqueeze to (1, 1, seq_len, d_head)
    cos = cos_cache[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, d_head)
    sin = sin_cache[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, d_head)

    # Element-wise operations — no explicit d_head × d_head matrix multiply needed.
    return x * cos + rotate_half(x) * sin


# ──────────────────────────────────────────────────────────────────────────────
# PART 3: ALiBi Bias Matrix
# ──────────────────────────────────────────────────────────────────────────────

def build_alibi_bias(n_heads: int, seq_len: int) -> torch.Tensor:
    """
    Build the ALiBi attention bias matrix.

    For head h (1-indexed), slope m_h = 2^(-8h/H).
    Bias B_h[i, j] = -m_h * |i - j|.

    The bias is added to the (unnormalized) attention logit matrix QK^T / sqrt(d_k)
    before the softmax.

    Args:
        n_heads: Number of attention heads (H).
        seq_len: Sequence length.

    Returns:
        bias: shape (n_heads, seq_len, seq_len), dtype float32.
    """
    # Compute slopes for each head.
    # h is 1-indexed: h = 1, 2, ..., n_heads
    h_indices = torch.arange(1, n_heads + 1, dtype=torch.float32)
    # m_h = 2^(-8h / H) — these are fixed, not learned.
    slopes = 2.0 ** (-8.0 * h_indices / n_heads)  # shape: (n_heads,)

    # Build pairwise absolute distance matrix: |i - j|  for i, j in [0, seq_len-1]
    # positions: (seq_len,)
    positions = torch.arange(seq_len, dtype=torch.float32)
    # Outer broadcast subtraction: (seq_len, seq_len)
    distances = torch.abs(positions.unsqueeze(0) - positions.unsqueeze(1))  # (seq_len, seq_len)

    # For each head h, bias = -m_h * distances.
    # slopes: (n_heads,) → reshape to (n_heads, 1, 1) for broadcasting.
    bias = -slopes.view(n_heads, 1, 1) * distances.unsqueeze(0)  # (n_heads, seq_len, seq_len)

    return bias


# ──────────────────────────────────────────────────────────────────────────────
# PART 4: Shape Comparison — Sinusoidal vs RoPE
# ──────────────────────────────────────────────────────────────────────────────

def compare_sinusoidal_and_rope():
    """
    Demonstrate both encodings on the same input and verify output shapes.
    """
    print("=" * 60)
    print("PART 4: Sinusoidal vs RoPE — shape comparison")
    print("=" * 60)

    batch_size = 2
    n_heads    = 8
    seq_len    = 16
    d_model    = 512   # total embedding dimension
    d_head     = d_model // n_heads  # 64 per head

    # ── Sinusoidal ──
    # Input: token embeddings (batch, seq_len, d_model)
    token_embeddings = torch.randn(batch_size, seq_len, d_model)
    sin_pe = SinusoidalPE(d_model=d_model, max_len=seq_len, dropout=0.0)

    # eval() mode disables dropout so output is deterministic
    sin_pe.eval()
    with torch.no_grad():
        x_with_sinpe = sin_pe(token_embeddings)

    print(f"\nSinusoidal PE:")
    print(f"  Input shape:  {token_embeddings.shape}")
    print(f"  Output shape: {x_with_sinpe.shape}")
    print(f"  Max delta (output - input): {(x_with_sinpe - token_embeddings).abs().max():.4f}")

    # ── RoPE ──
    # RoPE is applied to Q and K inside each attention head, not to embeddings.
    # Simulate Q and K tensors after linear projection.
    # Shape: (batch, heads, seq_len, d_head)
    Q = torch.randn(batch_size, n_heads, seq_len, d_head)
    K = torch.randn(batch_size, n_heads, seq_len, d_head)

    cos_cache, sin_cache = build_rope_cache(seq_len=seq_len, d_head=d_head, base=10000)
    Q_rope = apply_rope(Q, cos_cache, sin_cache)
    K_rope = apply_rope(K, cos_cache, sin_cache)

    print(f"\nRoPE:")
    print(f"  Q input shape:  {Q.shape}")
    print(f"  Q_rope shape:   {Q_rope.shape}")
    print(f"  K_rope shape:   {K_rope.shape}")
    print(f"  cos_cache shape: {cos_cache.shape}")
    print(f"  sin_cache shape: {sin_cache.shape}")

    # ── ALiBi ──
    alibi_bias = build_alibi_bias(n_heads=n_heads, seq_len=seq_len)
    print(f"\nALiBi:")
    print(f"  Bias tensor shape: {alibi_bias.shape}")
    print(f"  Slopes (first 4 heads): {[f'{2**(-8*(h+1)/n_heads):.4f}' for h in range(4)]}")


# ──────────────────────────────────────────────────────────────────────────────
# PART 5: Numerical RoPE Verification
# ──────────────────────────────────────────────────────────────────────────────

def verify_rope_relative_position():
    """
    Numerical verification that RoPE dot product depends only on relative position.

    For fixed content vectors q and k, compute:
        dot(RoPE_q(m), RoPE_k(n))
    for several (m, n) pairs with the SAME relative offset r = n - m
    and for pairs with DIFFERENT relative offsets.

    Observation:
        - Pairs with same r should give nearly identical dot products.
        - Pairs with different r should give different dot products.
    """
    print("\n" + "=" * 60)
    print("PART 5: RoPE relative-position verification")
    print("=" * 60)

    torch.manual_seed(42)  # reproducibility
    d = 64    # head dimension
    base = 10000.0

    # Fixed random content vectors (no position information yet)
    q_content = torch.randn(d)
    k_content = torch.randn(d)

    # Build a large RoPE cache to support positions up to 200
    cos_cache, sin_cache = build_rope_cache(seq_len=200, d_head=d, base=base)

    def rope_dot(m: int, n: int) -> float:
        """Apply RoPE at positions m and n, then compute dot product."""
        # Reshape to (1, 1, 1, d) for apply_rope (batch=1, heads=1, seq=1, d_head)
        q_m = q_content.clone().view(1, 1, 1, d)
        k_n = k_content.clone().view(1, 1, 1, d)

        # Build single-position caches: we need position m for q and n for k.
        # Extract the single position row and wrap it into a (1, d) "cache" of length 1.
        cos_m = cos_cache[m:m+1]   # (1, d)  — position m
        sin_m = sin_cache[m:m+1]   # (1, d)
        cos_n = cos_cache[n:n+1]   # (1, d)  — position n
        sin_n = sin_cache[n:n+1]   # (1, d)

        q_rotated = apply_rope(q_m, cos_m, sin_m)  # (1, 1, 1, d)
        k_rotated = apply_rope(k_n, cos_n, sin_n)  # (1, 1, 1, d)

        return torch.dot(q_rotated.view(-1), k_rotated.view(-1)).item()

    # Test 1: Same relative offset r = 4, different absolute positions
    r = 4
    same_offset_pairs = [(3, 7), (10, 14), (100, 104), (50, 54)]
    print(f"\n[Test 1] Pairs with relative offset r = {r}:")
    dots_same = []
    for m, n in same_offset_pairs:
        d_val = rope_dot(m, n)
        dots_same.append(d_val)
        print(f"  m={m:3d}, n={n:3d}, offset={n-m}, dot = {d_val:.6f}")
    spread_same = max(dots_same) - min(dots_same)
    print(f"  → Spread across same-offset pairs: {spread_same:.2e}  (should be ~0)")

    # Test 2: Different relative offsets
    diff_offset_pairs = [(3, 4), (3, 7), (3, 12), (3, 25)]
    print(f"\n[Test 2] Pairs with DIFFERENT relative offsets (fixed m=3):")
    dots_diff = []
    for m, n in diff_offset_pairs:
        d_val = rope_dot(m, n)
        dots_diff.append(d_val)
        print(f"  m={m:3d}, n={n:3d}, offset={n-m}, dot = {d_val:.6f}")
    spread_diff = max(dots_diff) - min(dots_diff)
    print(f"  → Spread across different-offset pairs: {spread_diff:.2e}  (should be >> 0)")

    # Summary
    print(f"\n[Summary]")
    print(f"  Same-offset variation:      {spread_same:.2e}")
    print(f"  Different-offset variation: {spread_diff:.2e}")
    if spread_diff > 100 * spread_same:
        print("  PASS: dot product is effectively a function of relative position only.")
    else:
        print("  WARNING: Unexpected result — check implementation.")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN: Run all demos
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Sinusoidal PE heatmap visualization...")
    visualize_sinusoidal_pe(d_model=128, seq_len=64)

    compare_sinusoidal_and_rope()
    verify_rope_relative_position()

    print("\nAll demos complete.")
```

---

## Diagrams

![RoPE rotation visualization](../../assets/part4-rope-rotation.svg)

**Figure:** Each arrow represents a 2D feature pair $(x_{2i}, x_{2i+1})$ as a vector in the complex plane. Applying RoPE at position $m$ rotates the vector by angle $m\theta_i$. The left panel shows three tokens at positions 0, 3, and 7 before rotation (all arrows at the same angle, reflecting identical content). The right panel shows the same vectors after RoPE — each token's vector has been rotated by its position-specific angle. The key property: the *angular difference* between any two rotated vectors equals $(n - m)\theta_i$, which depends only on relative position, not absolute position.

---

## Best Practices & How to Improve

### Choose the Right Encoding for Your Architecture

**For new decoder-only LLMs in 2026**: Always use RoPE. Sinusoidal encodings are a legacy choice — they were appropriate when the Transformer was first proposed, but RoPE dominates on every axis: length generalization, expressiveness, efficiency, and compatibility with modern implementations. Every major open-weight model (Llama 4, Qwen 3, Mistral 3, DeepSeek-V3) uses RoPE.

**For encoder-only models** (BERT-style, for classification or retrieval): ALiBi is a strong choice when you need length generalization without any positional parameters. The fixed slopes require no training, and the model can be run at longer-than-trained lengths without degradation. Learned absolute encodings also remain common here because encoder models are typically applied to short fixed-length inputs.

**For encoder-decoder models** (T5, BART style): T5 uses learned relative position biases (a precursor to ALiBi). For new models, RoPE on the encoder self-attention and cross-attention is a reasonable default.

### Extending Context Length on a Pretrained RoPE Model

Never increase context length by extending the learned embedding table or by simply increasing `max_position_embeddings` without recomputing the RoPE cache. The correct procedure is to scale the base frequency:

1. **Identify the original base** $B_0$ (usually 10000) and the original max length $L_0$.
2. **Choose a new base** $B_{\text{new}}$ that scales the per-dimension wavelengths to cover the new length $L_{\text{new}}$:
   $$B_{\text{new}} = B_0 \cdot \left(\frac{L_{\text{new}}}{L_0}\right)^{d / (d - 2)}$$
   This is the NTK-aware scaling formula. For simpler cases, empirically searching $B_{\text{new}} \in \{100{,}000,\; 500{,}000,\; 1{,}000{,}000\}$ and evaluating perplexity at the new length is practical.
3. **Fine-tune** on a mix of short and long-context data. Even YaRN requires some fine-tuning to recover performance lost from the base change — a few hundred steps on long documents is usually sufficient.

### Apply RoPE in the Right Place

RoPE must be applied *after* the linear projections that produce Q and K, and it must be applied *only to Q and K* — not to V.

```python
# Correct order:
Q = self.W_q(x)    # linear projection first
K = self.W_k(x)    # linear projection first
Q = apply_rope(Q, cos_cache, sin_cache)  # rotate after projection
K = apply_rope(K, cos_cache, sin_cache)
# V is NOT rotated:
V = self.W_v(x)
```

Applying RoPE before the projection would change the relative importance of different head features and generally hurts performance.

### Use the Efficient Formulation

Do not implement RoPE as an explicit $d \times d$ rotation matrix multiply. The block-diagonal structure means the full matrix has $d/2$ non-zero $2 \times 2$ blocks and zeros everywhere else. The `rotate_half` formulation reduces this to element-wise operations:

```python
rotated = x * cos + rotate_half(x) * sin
```

This runs in $O(d)$ per token vs. $O(d^2)$ for a naive matrix multiply, and is cache-efficient on modern hardware.

### YaRN for Post-Training Context Extension

If you have a pretrained model and want to extend its context without full retraining, YaRN is the state-of-the-art approach as of 2026:

1. Replace the RoPE base with a larger value (e.g., multiply by a scale factor $s \in [8, 32]$).
2. Apply NTK-aware interpolation: for dimensions below a certain index, scale the frequency differently than for dimensions above it (the "ramp" in YaRN).
3. Fine-tune for 100–1000 steps on long-context examples.

YaRN allows extending Llama 3 (original context 8192) to 128K tokens with only ~400 fine-tuning steps.

### Address the "Lost in the Middle" Problem

Positional encodings tell the model *where* tokens are, but they do not ensure the model *attends* to them. When prompting models with long contexts:

- **Place the most critical information at the beginning** of the context (primary position bias) or at the end (recency bias). Information in the middle of a 100K token context is systematically underutilized.
- **Chunk and retrieve**: for document QA, use a retrieval system to surface the top-k relevant passages and place only those in context.
- **Train on long-context tasks**: if you are fine-tuning a model, include examples where the answer is explicitly located in the middle of a long document.

---

## Common Pitfalls & Debugging

### Pitfall 1: Applying RoPE Before the Q/K Projection

This is the most common implementation error. The rotation is designed to work on the projected query and key vectors, not on the raw token embeddings. Applying it before the projection changes what the rotation "means" relative to the attention computation.

**Symptom**: Model trains but shows much worse perplexity than expected for a given architecture size; ablations suggest the positional encoding is not helping.

**Fix**: Ensure `apply_rope` is called after `nn.Linear` in your attention block.

### Pitfall 2: Using Sinusoidal PE for Long Contexts

The original Vaswani et al. sinusoidal scheme has never been shown to extrapolate cleanly beyond the training length. The encoding values at positions beyond training are in-distribution for the sinusoidal function itself, but the model has never been trained to use them. In practice, perplexity degrades significantly above the training length.

**Symptom**: You fine-tune a Transformer with sinusoidal PE on 1024-token sequences, then run inference at 2048 — perplexity roughly doubles even though the sinusoidal encoding can mathematically represent those positions.

**Fix**: Use RoPE with a scaled base, or use ALiBi which extrapolates by construction.

### Pitfall 3: Forgetting to Scale the RoPE Base for Long-Context Fine-Tuning

If you fine-tune a RoPE model on longer sequences *without changing the base frequency*, the model will see out-of-distribution rotation angles (specifically, angles larger than $2\pi$ for the fastest-rotating dimensions at the new longer positions). The model has no mechanism to interpret these correctly.

**Symptom**: Fine-tuning on 32K-token data with original base 10000 makes the model worse at *both* short and long contexts.

**Fix**: Before fine-tuning, set `base = 500000` (or use the NTK formula) in your `build_rope_cache` call. Rebuild the cache with the new base and proceed with fine-tuning.

### Pitfall 4: Off-By-One Errors in Position Indexing

Most implementations use 0-indexed positions: the first token is at position 0, the last at position $T-1$. Some papers use 1-indexed positions: the first token is at position 1, the last at position $T$. This 1-position shift changes all the rotation angles slightly and can cause reproducibility issues when comparing against reference implementations.

**Symptom**: Your RoPE implementation gives slightly different values than the reference, and the difference scales with position.

**Fix**: Always check whether a reference implementation starts positions at 0 or 1. Use 0-indexing unless you have a specific reason not to. When comparing implementations, verify `rope_dot(0, 1)` matches between yours and the reference.

### Pitfall 5: Wrong ALiBi Slope Formula

ALiBi slopes must be $m_h = 2^{-8h/H}$ for $h = 1, \ldots, H$. A common mistake is to use $h = 0, \ldots, H-1$ (0-indexed) which gives a different set of slopes, including $m_0 = 2^0 = 1$ which is far too large and will make the attention nearly local for the first head.

**Symptom**: The first head of your model always attends only to the immediately adjacent token; other heads behave normally.

**Fix**: Use 1-indexed slopes. If using 0-indexed `h`, shift by 1: `slopes = 2 ** (-8 * (h + 1) / H)`.

### Pitfall 6: Applying the Same RoPE Base to All Heads in iRoPE Incorrectly

In standard RoPE, every head uses the same rotation (same base, same frequencies). In iRoPE, some *layers* use RoPE and others use NoPE — but within a RoPE layer, all heads still use the same rotation. A misreading of the iRoPE paper might lead you to apply NoPE to only some heads within a single layer, which is not the correct architecture.

**Symptom**: Some heads within a single layer have no positional sensitivity, while others do — unintended hybrid behavior.

**Fix**: Apply the RoPE/NoPE decision at the *layer* level. If layer $l$ is a RoPE layer, all its heads use rotation. If layer $l$ is NoPE, none of its heads use rotation.

### Debugging Checklist

When your positional encoding is not working as expected:

1. **Shape check**: Print shapes of `cos_cache`, `sin_cache`, `Q`, `K` at the point of application. They must broadcast correctly.
2. **Value range check**: After applying PE, values should not explode. `apply_rope` preserves vector norms (rotations are isometric). If norms change significantly, something is wrong.
3. **Permutation test**: Shuffle the input sequence, run through the model, verify the output changes. If shuffling makes no difference, your PE is not being applied.
4. **RoPE relative-position test**: Run the numerical verification from Part 5 of the Code section with your specific implementation.
5. **Attention entropy**: Inspect attention maps. With ALiBi, entropy should be higher (more distributed) for later heads (smaller slopes). With NoPE, attention should look purely content-based.

---

## 2026 State of the Art

### RoPE as the Dominant Standard

As of mid-2026, Rotary Position Embedding is the near-universal choice for decoder-only LLMs:

| Model | Positional Encoding | RoPE Base | Max Context |
|-------|-------------------|-----------|-------------|
| Llama 4 Scout | iRoPE (RoPE + NoPE interleaved) | 500,000 | 10M tokens |
| Llama 4 Maverick | iRoPE | 500,000 | 1M tokens |
| Qwen 3 (72B) | RoPE | 1,000,000 | 128K tokens |
| Mistral 3 | RoPE + sliding window | 1,000,000 | 128K tokens |
| DeepSeek-V3 | RoPE | 10,000 (base) + YaRN | 128K tokens |
| Gemma 3 | RoPE | 10,000 | 128K tokens |

Learned absolute encodings (BERT, GPT-2 style) are no longer used in frontier models. Sinusoidal encodings are present only in legacy deployments and educational contexts.

### iRoPE: Llama 4's Architecture Innovation

The key insight behind iRoPE is that not all tasks require position sensitivity. Long-document QA benefits from content-only attention in some layers (to find semantically relevant passages regardless of their position) and position-aware attention in others (to understand local syntax and discourse structure).

Llama 4's specific configuration: in a 48-layer decoder, layers 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44 (every 4th layer) are NoPE; the remaining layers use standard RoPE with base 500,000. This 3:1 ratio of RoPE:NoPE gives the model both local positional structure and global content retrieval.

### YaRN and Dynamic NTK-Aware Scaling

YaRN remains the recommended approach for extending a pretrained RoPE model's context window:

- **Static YaRN**: Scale the base and fine-tune. Used by most production models to extend from 4K to 32K or 128K context.
- **Dynamic YaRN**: Adjust the effective base at inference time based on the actual sequence length being processed. No fine-tuning required; moderate quality reduction.
- **NTK-aware interpolation**: A mathematical refinement that scales different frequency bands by different amounts, preserving high-frequency positional discriminability at short distances while extending low-frequency coverage to long distances.

### ALiBi's Continued Role in Encoders

ALiBi's no-parameter, length-invariant bias makes it attractive for encoder architectures in classification and retrieval systems:

- **Information retrieval**: Models that encode queries and passages for bi-encoder retrieval benefit from ALiBi's ability to handle variable-length inputs without any positional parameters. The same model can encode a 10-word query and a 500-word passage without special handling.
- **Classification**: ALiBi's locality bias acts as a soft inductive prior that long-range dependencies are less common than short-range ones — a reasonable prior for many classification tasks.

### Research Frontiers

Several active research directions challenge the current RoPE-dominated paradigm:

1. **Non-parametric position representations**: Representing position as a continuous function of token content (e.g., normalized timestamp in a timestamped corpus) rather than an integer index. This allows the model to attend based on actual temporal or structural distance, not just token count.

2. **Position-free long-context architectures**: Mixture of state-space models (Mamba) and attention (hybrid architectures) that use recurrent state to implicitly encode position without explicit positional parameters. These architectures naturally handle arbitrary lengths but lack the precise token-to-token attention that pure Transformers provide.

3. **Learned position coupling**: Instead of fixed geometric sequences for $\theta_i$, learn the per-dimension frequencies as model parameters. This trades the mathematical guarantees of fixed RoPE for potential expressiveness gains on specific corpora.

4. **Content-dependent position weights**: Rather than fixed slopes in ALiBi or fixed rotations in RoPE, use the content of tokens to modulate how much their position matters. A named entity might want to be position-insensitive (it means the same wherever it appears), while a pronoun's meaning depends heavily on its position relative to its antecedent.

---

## Hands-On Exercise

### Exercise 1: Sinusoidal PE Heatmap

**Goal**: Visualize the frequency structure of sinusoidal PE and develop intuition for fast vs. slow dimensions.

**Steps**:
1. Instantiate `SinusoidalPE(d_model=128, max_len=64)`.
2. Extract the PE matrix of shape `(64, 128)` using `get_pe_matrix(64)`.
3. Plot it as a heatmap with `matplotlib.pyplot.imshow`. Set `aspect='auto'` so both axes are visible. Use a diverging colormap (e.g., `RdBu_r`).
4. Observe: the left columns (small $i$) oscillate rapidly along the vertical axis (position axis). The right columns (large $i$) barely change at all.
5. **Bonus**: For each dimension index $i$ (even indices), numerically measure the period by finding the first zero crossing after position 0 in `pe_matrix[:, i]`. Verify it matches the theoretical wavelength $\lambda_i / (2\pi) \cdot 2\pi = \lambda_i$ = $2\pi \cdot 10000^{2i/d_{\text{model}}}$.

**Expected result**: The heatmap should look like a series of sinusoidal waves where the wavelength increases monotonically from left to right. The leftmost columns cycle through full periods in just a few positions; the rightmost columns look nearly constant across all 64 positions.

### Exercise 2: RoPE Relative-Position Verification

**Goal**: Confirm numerically that $\langle \text{RoPE}_q(m), \text{RoPE}_k(n) \rangle$ depends only on $n - m$, not on $m$ and $n$ individually.

**Steps**:
1. Set `d = 64`, `base = 10000`. Fix random vectors `q` and `k` of dimension 64 (use `torch.manual_seed(0)` for reproducibility).
2. Build a RoPE cache of length 200.
3. For each of the following (m, n) pairs with relative offset $r = n - m = 4$:
   - $(3, 7)$, $(10, 14)$, $(100, 104)$
4. Apply RoPE at positions $m$ and $n$ respectively, compute $\langle \text{RoPE}_q(m), \text{RoPE}_k(n) \rangle$.
5. Verify that all three dot products are equal (within floating-point tolerance ~1e-5).
6. Now try pairs with *different* offsets: $(3, 4)$, $(3, 7)$, $(3, 12)$. Verify the dot products are different.

**Expected result**: The three same-offset dot products should agree to at least 5 significant figures. The different-offset dot products should differ by at least 0.1 in magnitude.

**Deeper extension**: Try very large positions, e.g., $m = 1000$, $n = 1004$. If `base = 10000`, do the fast-rotating dimensions (small $i$) still produce correct relative-position dot products? What happens if you use `base = 500000`? The answer reveals why a larger base is needed for longer contexts.

### Exercise 3: Context Extension by Base Scaling

**Goal**: Demonstrate that scaling the RoPE base enables inference at lengths beyond the training window, while leaving the base fixed causes degradation.

**Setup**: Take a small GPT-2-style model (e.g., from HuggingFace: `gpt2` with `max_position_embeddings = 1024`). GPT-2 uses learned absolute positional embeddings — to use this exercise with RoPE, either:
- Use a small RoPE-based model such as `mistralai/Mistral-7B-v0.1` (practical only with a GPU), or
- Build a 4-layer, 128-dim toy Transformer with RoPE and train it on a small text corpus to length 256.

**Steps**:
1. Train (or download) the model with max context $L_0 = 256$ and RoPE base $B_0 = 10000$.
2. Evaluate perplexity on held-out sequences of length 256 (in-distribution).
3. Extend to length 512 **without changing the base**: evaluate perplexity on sequences of length 512. Note the degradation.
4. Now rebuild the RoPE cache with base $B_{\text{new}} = 100000$ and evaluate at length 512 again. Compare.
5. Fine-tune for 200 steps on length-512 sequences with $B_{\text{new}} = 100000$. Evaluate again.

**Expected results**:
- Step 2 → Step 3: Perplexity increases significantly (e.g., from 20 to 60+) because the fast-rotating dimensions have wrapped beyond their training range.
- Step 3 → Step 4: Perplexity partially recovers (e.g., drops to ~35) because base scaling slows the rotation, bringing angles back in range — even without fine-tuning.
- Step 4 → Step 5: Perplexity recovers fully (back near 20) after brief fine-tuning.

---

## Further Reading

- **Vaswani, A. et al. (2017).** "Attention Is All You Need." *NeurIPS 2017.* arXiv:[1706.03762](https://arxiv.org/abs/1706.03762). — See §3.5 for the original sinusoidal PE derivation and the motivation for using trigonometric functions.

- **Su, J. et al. (2021).** "RoFormer: Enhanced Transformer with Rotary Position Embedding." arXiv:[2104.09864](https://arxiv.org/abs/2104.09864). — The RoPE paper. §3 derives the relative-position property rigorously; §4 describes the efficient implementation.

- **Press, O., Smith, N. A., & Lewis, M. (2022).** "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation." *ICLR 2022.* arXiv:[2108.12409](https://arxiv.org/abs/2108.12409). — The ALiBi paper. Includes strong empirical evidence that ALiBi extrapolates to 2× training length with no quality degradation on WikiText-103.

- **Peng, B. et al. (2023).** "YaRN: Efficient Context Window Extension of Large Language Models." arXiv:[2309.00071](https://arxiv.org/abs/2309.00071). — Introduces the NTK-aware interpolation ramp; §3.2 has the mathematical derivation of the ramp function. Demonstrates Llama 2 extended to 128K context with 400 fine-tuning steps.

- **Chen, S. et al. (2023).** "Extending Context Window of Large Language Models via Positional Interpolation." arXiv:[2306.15595](https://arxiv.org/abs/2306.15595). — An earlier, simpler approach to RoPE context extension (linear interpolation rather than base scaling). Useful as a baseline against which YaRN improves.

- **Meta AI (2025).** "Llama 4 Model Card." — Describes the iRoPE architecture, the 500K base frequency, and the training recipe for 10M-token context. Available at [https://ai.meta.com/models/llama/](https://ai.meta.com/models/llama/).

- **Liu, N. F. et al. (2023).** "Lost in the Middle: How Language Models Use Long Contexts." arXiv:[2307.03172](https://arxiv.org/abs/2307.03172). — The empirical study showing that models systematically underuse context tokens in the middle of long sequences, regardless of positional encoding scheme.

---

## Related Topics

- [4.1 Self-Attention](01-self-attention.md) — The permutation-invariant mechanism that positional encodings are designed to augment. Understanding why attention is permutation-invariant is prerequisite to understanding why positional encodings are needed.

- [4.2 Multi-Head Attention](02-multi-head-attention.md) — RoPE is applied independently to Q and K in each attention head. Understanding the head structure is necessary to implement RoPE correctly in a full model.

- [4.4 Transformer Block and Mini-GPT](04-transformer-block-minigpt.md) — Where positional encodings fit in the full Transformer architecture: the encoding is added (or applied via rotation) immediately before the attention computation in each layer (for RoPE) or once at the input (for sinusoidal/learned absolute).

- [4.6 Modern Architectural Improvements](06-modern-architectural-improvements.md) — Covers other architecture choices (grouped-query attention, sliding window attention, mixture of experts) that interact with positional encodings in production LLMs. YaRN and iRoPE are often discussed in this context.

- [Part 3: Deep Learning Foundations](../part-3-deep-learning/README.md) — Background on embeddings, gradient-based training, and normalization — all of which are prerequisites for understanding how positional encodings are learned or applied within a trained system.
