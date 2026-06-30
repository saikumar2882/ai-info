# 4.4 The Full Transformer Block & a Minimal GPT

> [← Part 4 index](README.md) · [Course home](../README.md)

**TL;DR.** A Transformer decoder block is composed of two sub-layers, each wrapped in a residual connection and a layer normalization: first, Multi-Head Causal Self-Attention (MHA) that lets each token gather context from all preceding tokens, and second, a position-wise Feed-Forward Network (FFN) that processes each token independently and stores factual associations. The residual connections form a "stream" that all layers read from and write back into — no single block rewrites the representation wholesale, each contributes a delta. Stack N such blocks, prepend a token-plus-position embedding layer, append a linear unembedding head, and you have a GPT. This section walks through every step from raw text to sampled token, derives all the math including parameter counts and gradient flow, and delivers a fully self-contained, runnable MiniGPT implementation in Python with no placeholders or ellipses.

---

## Definition

A **Transformer decoder block** consists of exactly two sub-layers, applied in sequence:

1. **Multi-Head Causal Self-Attention + residual + LayerNorm**
   Every token attends to itself and all tokens before it (causal masking prevents looking forward). The output is added back to the input via a residual connection, and the result is normalized.

2. **Feed-Forward Network + residual + LayerNorm**
   A two-layer MLP with a 4× hidden-dimension expansion applied independently to each token position. Again, the output is added back via residual and normalized.

Using **pre-norm** convention (LayerNorm before the sublayer, the modern standard), a single block computes:

$$x \leftarrow x + \text{MHA}(\text{LN}_1(x))$$
$$x \leftarrow x + \text{FFN}(\text{LN}_2(x))$$

A **GPT model** is N such blocks preceded by a combined token-and-position embedding and followed by a final LayerNorm and a linear unembedding head that projects from $d_\text{model}$ to vocabulary logits:

$$\text{GPT}(t_{1:T}) = \text{Unembed}(\text{LN}_f(\text{Block}_N(\cdots \text{Block}_1(\text{Embed}(t_{1:T})))))$$

The model is trained with **next-token prediction** (autoregressive language modeling): given tokens $t_1, \ldots, t_T$, maximize the probability of $t_2, \ldots, t_{T+1}$. At inference, the model generates one token at a time, appending each sampled token back to the context and re-running forward passes until a stopping criterion is met.

---

## Intuition

### The Residual Stream as the Accumulation Bus

Think of the $d_\text{model}$-dimensional vector at each sequence position as a **bus** that carries information forward through the network. At the start, the bus carries only the embedding of the token at that position. Each block reads from this bus (via LayerNorm and sublayer computations), produces a small refinement, and **adds** that refinement back onto the bus. No single layer replaces the representation — they all contribute incremental updates.

This metaphor is made precise by the residual connection: $x_{l+1} = x_l + F_l(x_l)$. The representation accumulates contributions from every layer. This has a profound implication for interpretability: you can often trace a specific piece of information (say, the subject of a sentence) by watching which layers write to specific dimensions of the residual stream.

For a 12-layer GPT-2, the architecture looks like 12 successive refinements of the same $768$-dimensional vector. Early blocks at layers 1–3 tend to resolve local syntax (part-of-speech, simple co-references). Middle blocks at layers 4–8 build up semantic relationships (entity types, subject-verb agreement). Late blocks at layers 9–12 tilt the representation toward specific vocabulary predictions. This layer-specialization emerges from training, not from any explicit design.

### LayerNorm as Keeping Activations Well-Behaved

Without normalization, residuals compound across layers. After $N$ residual additions, the activation norm can grow by $O(\sqrt{N})$ or more, depending on the sublayer outputs. In very deep networks (32, 64, 80+ layers in modern LLMs), this causes two problems: (1) the dot-product attention scores $QK^T$ become enormous, pushing softmax into saturation where gradients vanish, and (2) the FFN inputs go out of the regime where GELU behaves like a useful nonlinearity.

LayerNorm solves this by renormalizing each token's activation vector to zero mean and unit variance before feeding it into each sublayer. Crucially, it operates over the **feature** dimension (across the $d_\text{model}$ coordinates of a single token), not across the sequence or batch. This makes it suitable for variable-length sequences and batch sizes of 1, which is why Transformers use LayerNorm and not BatchNorm.

The learned scale ($\gamma$) and shift ($\beta$) parameters let the model "undo" the normalization to whatever extent is useful. In practice, $\gamma$ values in well-trained models cluster around 1 but vary significantly across layers and dimensions, encoding layer-specific scaling preferences.

### FFN as Per-Token Knowledge Storage

The FFN processes each token independently (no communication between positions). It first expands from $d_\text{model}$ to $4 \times d_\text{model}$, applies a nonlinearity, then contracts back. Each "neuron" in the expanded hidden layer is a pattern detector: its pre-activation is a dot product between the token's representation and a learned weight vector $w_1^{(k)}$, and the nonlinearity selects which patterns are active.

Research from Geva et al. (2021, "Transformer Feed-Forward Layers Are Key-Value Memories") shows that individual FFN neurons in GPT-2 and similar models respond to specific factual associations, syntactic patterns, or semantic concepts. The first linear layer acts as "keys" (pattern detectors), and the second linear layer acts as "values" (what to add to the residual stream when that pattern is detected). In this sense, the FFN is the part of the model that stores and recalls factual knowledge, while the attention layers primarily route information between positions.

The 4× expansion ratio is an empirically settled choice — it provides enough capacity for the FFN to encode rich patterns without consuming too much memory. Models like LLaMA and Mistral use a slightly different variant (SwiGLU, covered in §4.6) where the expansion ratio is adjusted to $\approx 8/3 \times d_\text{model}$ to keep parameter counts comparable.

### The Full Model as Iterative Refinement

The stack of blocks can be understood as an iterative algorithm that repeatedly refines a noisy approximation. After the embedding layer, the representation is "just" the embedding of the local token with position information — no context from neighboring tokens. After the first attention block, each token has glimpsed its neighbors. By the final layer, every token's representation is a rich, contextually-informed summary of everything the model knows about "what comes next given this prefix."

This iterative view also explains why depth matters more than width for language quality: adding more layers gives the model more "thinking steps" to process complex dependencies, while adding width primarily adds capacity within each step.

---

## How a Prompt Becomes the Next Token

We will trace the input string **"The cat sat on the"** through a GPT-2-sized model ($d=768$, $N=12$, $h=12$, $V=50257$) step by step.

### Step 1: Tokenization

Tokenization is not word-splitting. GPT-2 uses Byte-Pair Encoding (BPE) which merges common character sequences into single tokens. For our input:

| Word | Token ID |
|------|----------|
| "The" | 464 |
| " cat" | 3797 |
| " sat" | 3332 |
| " on" | 319 |
| " the" | 262 |

The leading space is part of the token in most BPE tokenizers. The result is a sequence of integer IDs: $[464, 3797, 3332, 319, 262]$, i.e., $T = 5$ tokens.

For words that are rare or absent from the vocabulary, BPE would split them into subword units: for example "unbelievable" might become ["un", "bel", "iev", "able"]. This is why modern LLMs count tokens rather than words, and why short strings can produce surprisingly many tokens.

### Step 2: Token Embedding Lookup

The model has a learned token embedding table $E_\text{tok} \in \mathbb{R}^{V \times d}$, where $V = 50257$ and $d = 768$ for GPT-2 Small. Each token ID is used as a row index:

$$x_\text{tok} = E_\text{tok}[[464, 3797, 3332, 319, 262]] \in \mathbb{R}^{5 \times 768}$$

This operation is conceptually a one-hot lookup but is implemented as an indexed select for efficiency. The result is a matrix of 5 vectors, one per token, each of dimension 768. At initialization these are random; after training they encode rich semantic and syntactic properties.

### Step 3: Position Embedding

The attention mechanism has no built-in sense of order — the dot products are the same regardless of which token is first. Position information must be injected explicitly.

**GPT-2 uses learned absolute position embeddings**: a second table $E_\text{pos} \in \mathbb{R}^{T_\text{max} \times d}$ where $T_\text{max} = 1024$. Positions $0, 1, 2, 3, 4$ are looked up and added element-wise:

$$x = x_\text{tok} + E_\text{pos}[[0, 1, 2, 3, 4]] \in \mathbb{R}^{5 \times 768}$$

The result $x$ is the input to the first Transformer block. Each row is a 768-dimensional vector encoding both the identity of the token and its absolute position.

**Modern models (LLaMA, Mistral, GPT-4) use Rotary Position Embeddings (RoPE)** instead. With RoPE, there is no addition step here — position information is injected inside each attention layer by rotating the query and key vectors by position-dependent angles before computing dot products. This allows better generalization to sequence lengths beyond those seen in training, which learned absolute embeddings cannot do. RoPE is covered in detail in §4.3.

### Step 4: N Transformer Blocks (Applied Sequentially)

For each block $l = 1, \ldots, N=12$, the following sub-steps are applied. We write $x$ for the current residual stream (shape $5 \times 768$).

#### Step 4a: Pre-LayerNorm (Attention)

$$x_\text{norm} = \text{LN}_1(x) \in \mathbb{R}^{5 \times 768}$$

Each of the 5 token vectors is independently normalized to zero mean and unit variance over its 768 dimensions, then rescaled by learned $\gamma_1$ and shifted by $\beta_1$.

#### Step 4b: Multi-Head Causal Self-Attention

With $h = 12$ heads and $d_k = d/h = 64$ per head:

1. **Project to Q, K, V**: $Q = x_\text{norm} W_Q$, $K = x_\text{norm} W_K$, $V = x_\text{norm} W_V$ where $W_Q, W_K, W_V \in \mathbb{R}^{768 \times 768}$. Output shape: each is $(5, 768)$.
2. **Reshape for multi-head**: reshape each to $(h, T, d_k) = (12, 5, 64)$ by splitting the last dimension into $h$ heads.
3. **Scaled dot-product scores**: $S = QK^T / \sqrt{d_k} \in \mathbb{R}^{12 \times 5 \times 5}$. Entry $S_{h, i, j}$ is the raw attention score from position $i$ to position $j$ in head $h$.
4. **Causal mask**: set $S_{h, i, j} = -\infty$ for all $j > i$ (upper triangle). This prevents position $i$ from attending to future positions $j > i$.
5. **Softmax**: $A = \text{softmax}(S) \in \mathbb{R}^{12 \times 5 \times 5}$. Positions with $-\infty$ score become 0.0 in the softmax output. Row $i$ of $A$ sums to 1 and is nonzero only for positions $j \leq i$.
6. **Context vectors**: $C = AV \in \mathbb{R}^{12 \times 5 \times 64}$. Reshape back to $(5, 768)$.
7. **Output projection**: $x_\text{attn} = C W_O$ where $W_O \in \mathbb{R}^{768 \times 768}$. Output shape: $(5, 768)$.

At the causal boundary: position 0 ("The") can only attend to itself. Position 4 ("the") can attend to all five tokens. This is the autoregressive constraint that makes generation possible — at position $t$, only tokens $0 \ldots t$ were available, matching the training setup.

#### Step 4c: Residual Add (After Attention)

$$x \leftarrow x + x_\text{attn}$$

Shape is unchanged: $(5, 768)$. This is the delta write to the residual stream.

#### Step 4d: Pre-LayerNorm (FFN)

$$x_\text{norm2} = \text{LN}_2(x) \in \mathbb{R}^{5 \times 768}$$

A separate LayerNorm with its own $\gamma_2, \beta_2$ parameters.

#### Step 4e: Feed-Forward Network

$$h = \text{GELU}(x_\text{norm2} W_1 + b_1) \in \mathbb{R}^{5 \times 3072}$$
$$x_\text{ff} = h W_2 + b_2 \in \mathbb{R}^{5 \times 768}$$

where $W_1 \in \mathbb{R}^{768 \times 3072}$, $W_2 \in \mathbb{R}^{3072 \times 768}$ (4× expansion). Each of the 5 tokens is processed identically and independently by the same FFN. The GELU activation introduces non-linearity, allowing the FFN to implement arbitrary piecewise-smooth functions of the token representation.

#### Step 4f: Residual Add (After FFN)

$$x \leftarrow x + x_\text{ff}$$

The block is complete. $x$ is passed as input to the next block.

### Step 5: Final LayerNorm

After all 12 blocks:

$$x_\text{final} = \text{LN}_f(x) \in \mathbb{R}^{5 \times 768}$$

This ensures the output of the last block is on a normalized scale before the unembedding projection.

### Step 6: Unembedding — Project to Vocabulary Logits

$$\text{logits} = x_\text{final} W_\text{unembed} \in \mathbb{R}^{5 \times 50257}$$

where $W_\text{unembed} \in \mathbb{R}^{768 \times 50257}$. In GPT-2 (and MiniGPT), this matrix is **weight-tied** to the token embedding: $W_\text{unembed} = E_\text{tok}^T$. This saves 38.6M parameters and links the input and output token spaces in a geometrically principled way.

We only need the logits at the **last position** to predict the next token:

$$\ell = \text{logits}[-1] \in \mathbb{R}^{50257}$$

### Step 7: Softmax — Convert Logits to Probabilities

$$p = \text{softmax}(\ell / \tau) = \frac{e^{\ell_i / \tau}}{\sum_j e^{\ell_j / \tau}} \in \mathbb{R}^{50257}$$

The temperature $\tau$ controls the sharpness: $\tau = 1$ is standard; $\tau < 1$ makes the distribution sharper (more greedy); $\tau > 1$ makes it flatter (more random).

### Step 8: Sampling the Next Token

Three common strategies:

**Greedy decoding**: always pick $\hat{t} = \arg\max(p)$. Deterministic and fast, but tends to produce repetitive text because the model keeps re-selecting the highest-probability tokens in a loop.

**Top-k sampling**: keep only the $k$ highest-probability tokens, set all others to 0, renormalize, and sample. Common values: $k \in \{40, 50\}$. Prevents the model from sampling very unlikely tokens while preserving diversity.

**Top-p (nucleus) sampling** (Holtzman et al. 2020): sort tokens by probability descending, accumulate until the cumulative probability exceeds $p$ (e.g. $p = 0.9$), discard the tail, renormalize, and sample. The set size is adaptive — for high-confidence predictions it may be just 1–2 tokens; for uncertain positions it may be 100+. This is the most popular sampling strategy in 2026.

### Step 9: Autoregressive Loop

Append $\hat{t}$ to the token sequence: $[464, 3797, 3332, 319, 262, \hat{t}]$. If the sequence length exceeds $T_\text{max}$, drop the oldest tokens (sliding window). Go back to Step 4 and run the forward pass again. Repeat until a maximum token budget is exhausted or an end-of-sequence token is generated.

The correct prediction for "The cat sat on the" is "mat" (token ID 6405 in GPT-2), the beginning of the nursery rhyme. A well-trained GPT-2 should assign high probability to this token.

---

## The Math

### 1. Pre-Norm vs Post-Norm

The **original Transformer** (Vaswani et al. 2017) used **post-norm**:

$$x = \text{LN}(x + \text{Sublayer}(x))$$

**Modern practice** (GPT-2, GPT-3, LLaMA, Mistral) uses **pre-norm**:

$$x = x + \text{Sublayer}(\text{LN}(x))$$

Why does pre-norm stabilize training? Consider the gradient flow. With post-norm, the main path through the network passes through LayerNorm at every layer. The Jacobian of LayerNorm includes a projection that removes the component of the gradient aligned with the mean direction, effectively reducing the gradient magnitude. In very deep networks, this causes the gradient to vanish through composition of many such projections.

With pre-norm, the residual path $x$ is unmodified — it bypasses the sublayer entirely. The gradient of the loss with respect to $x_l$ decomposes as:

$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_{l+1}} \left(I + \frac{\partial F_l(\text{LN}(x_l))}{\partial x_l}\right)$$

The identity matrix $I$ term ensures that the gradient cannot vanish even if $\partial F_l / \partial x_l \approx 0$. This makes pre-norm networks much more stable at depths of 32, 64, or even 100+ layers.

The practical difference: with post-norm, training large models required careful learning rate warmup and sometimes gradient rescaling tricks. With pre-norm, training is stable with standard Adam and a simple warmup schedule.

### 2. Residual Connection Gradient Flow

Define the residual update as $x_{l+1} = x_l + F_l(x_l)$. Applying the chain rule:

$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_{l+1}} \cdot \frac{\partial x_{l+1}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_{l+1}} \left(I + \frac{\partial F_l}{\partial x_l}\right)$$

For a network with $N$ layers, unrolling this recurrence gives:

$$\frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_N} \prod_{l=0}^{N-1} \left(I + \frac{\partial F_l}{\partial x_l}\right)$$

The product of terms each equal to $(I + \text{small matrix})$ behaves very differently from the product of plain Jacobians $\frac{\partial F_l}{\partial x_l}$. Even if every $\frac{\partial F_l}{\partial x_l}$ has spectral norm much less than 1 (which causes vanishing gradients in plain networks), the sum with $I$ keeps each factor close to the identity, so the product does not collapse to zero. This is why ResNets (He et al. 2016) and Transformers can be trained to depths that were previously impractical.

### 3. LayerNorm

Given an input vector $x \in \mathbb{R}^d$, LayerNorm computes:

$$\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sigma + \epsilon} + \beta$$

where:
- $\mu = \frac{1}{d}\sum_{i=1}^d x_i$ (mean over the feature dimension)
- $\sigma = \sqrt{\frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2}$ (std over the feature dimension)
- $\gamma, \beta \in \mathbb{R}^d$ are learned scale and shift parameters, initialized to $\gamma = \mathbf{1}$, $\beta = \mathbf{0}$
- $\epsilon \approx 10^{-5}$ prevents division by zero

The key properties: (1) the output has mean $\beta$ and std $\gamma$ along the feature dimension; (2) it is equivariant to scaling and shifting the input (meaning if $x \to \lambda x + c$, the output is unchanged up to the learned parameters absorbing the shift); (3) it operates independently per token, unlike BatchNorm which mixes across the batch.

**RMSNorm** (used in LLaMA, Mistral, Qwen, DeepSeek) drops the mean subtraction, which saves computation and has been found empirically equivalent:

$$\text{RMSNorm}(x) = \gamma \odot \frac{x}{\text{RMS}(x) + \epsilon}, \quad \text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$$

RMSNorm is covered in §4.6.

### 4. FFN with GELU Activation

The FFN is a two-layer MLP:

$$\text{FFN}(x) = W_2 \cdot \text{GELU}(W_1 x + b_1) + b_2$$

where $W_1 \in \mathbb{R}^{4d \times d}$, $W_2 \in \mathbb{R}^{d \times 4d}$, $b_1 \in \mathbb{R}^{4d}$, $b_2 \in \mathbb{R}^d$.

**GELU** (Gaussian Error Linear Unit, Hendrycks & Gimpel 2016) is defined as:

$$\text{GELU}(x) = x \cdot \Phi(x)$$

where $\Phi$ is the CDF of the standard normal distribution. Intuitively, GELU smoothly gates the input by the probability that a standard Gaussian exceeds the negative of $x$. For large positive $x$, $\Phi(x) \approx 1$ and GELU behaves like a linear function. For large negative $x$, $\Phi(x) \approx 0$ and GELU suppresses the signal.

The fast approximation used in practice:

$$\text{GELU}(x) \approx 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)$$

GELU consistently outperforms ReLU on language tasks. The smoothness at $x = 0$ (GELU has no kink, unlike ReLU) is believed to help with gradient-based optimization. SwiGLU (used in LLaMA) modifies the FFN to include a gating mechanism and is covered in §4.6.

### 5. Parameter Count Breakdown

We derive every term for a GPT with block size $T_\text{max}$, vocabulary size $V$, model dimension $d$, $N$ layers, $h$ heads, and with biases.

**Embedding layers:**
- Token embedding: $V \times d$
- Position embedding (learned): $T_\text{max} \times d$

**Per Transformer block (pre-norm):**

| Component | Parameters |
|-----------|-----------|
| LayerNorm 1 ($\gamma_1, \beta_1$) | $2d$ |
| Q projection ($W_Q$, bias) | $d^2 + d$ |
| K projection ($W_K$, bias) | $d^2 + d$ |
| V projection ($W_V$, bias) | $d^2 + d$ |
| Output projection ($W_O$, bias) | $d^2 + d$ |
| LayerNorm 2 ($\gamma_2, \beta_2$) | $2d$ |
| FFN $W_1$ (bias) | $4d^2 + 4d$ |
| FFN $W_2$ (bias) | $4d^2 + d$ |
| **Subtotal (no bias approx.)** | $4d^2 + 8d^2 = 12d^2$ |

Ignoring biases (small for large $d$): **$12d^2$ parameters per block**.

**Full model (no biases, weight-tied unembedding):**

$$P_\text{total} = V \cdot d + T_\text{max} \cdot d + N \cdot 12d^2 + 2d$$

**GPT-2 Small** example: $V = 50257$, $d = 768$, $T_\text{max} = 1024$, $N = 12$:

| Component | Count |
|-----------|-------|
| Token embedding | $50257 \times 768 = 38,597,376 \approx 38.6\text{M}$ |
| Position embedding | $1024 \times 768 = 786,432 \approx 0.8\text{M}$ |
| 12 blocks × $12 \times 768^2$ | $12 \times 12 \times 589,824 = 84,934,656 \approx 84.9\text{M}$ |
| Final LN + biases | $\approx 0.1\text{M}$ |
| **Total** | $\approx 124\text{M}$ |

The unembedding head shares parameters with the token embedding (weight tying), adding $0$ extra parameters.

**MiniGPT** ($d = 384$, $N = 6$, $V = 50257$, $T_\text{max} = 512$):

| Component | Count |
|-----------|-------|
| Token embedding | $50257 \times 384 \approx 19.3\text{M}$ |
| Position embedding | $512 \times 384 \approx 0.2\text{M}$ |
| 6 blocks × $12 \times 384^2$ | $6 \times 12 \times 147,456 \approx 10.6\text{M}$ |
| **Total** | $\approx 30\text{M}$ |

With character-level tokenization ($V = 65$), the embedding is negligible, and the model is dominated by the $\approx 10.6\text{M}$ block parameters, giving a $\sim 10$M parameter model ideal for the hands-on exercise.

### 6. Training Loss — Next-Token Prediction

Given a batch of $B$ token sequences each of length $T$, the model's training objective is the average negative log-likelihood of the correct next token at every position:

$$\mathcal{L} = -\frac{1}{BT} \sum_{b=1}^{B} \sum_{t=1}^{T} \log p_\theta(t_{b,t+1} \mid t_{b,1:t})$$

where $p_\theta(t_{b,t+1} \mid t_{b,1:t})$ is the softmax probability the model assigns to the true next token $t_{b,t+1}$ given the prefix.

In code, using PyTorch's cross-entropy loss which combines log-softmax and NLL in a numerically stable way:

```python
# logits: (B, T, V)  targets: (B, T) where targets[b, t] = t_{b, t+1}
loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))
```

The targets are the input sequence shifted by 1: `targets = tokens[:, 1:]`, `inputs = tokens[:, :-1]`. A common implementation error is passing the same token sequence as both `inputs` and `targets` without shifting, which trains the model to copy its input rather than predict the next token.

**Perplexity** is a common evaluation metric: $\text{PPL} = e^\mathcal{L}$. A random model on $V = 65$ characters has $\text{PPL} = 65$ and loss $\approx \ln(65) \approx 4.17$. A well-trained character-level model achieves PPL $\approx 3.5$ to $6$ on Shakespearean text.

---

## Code

Below is a complete, self-contained, runnable MiniGPT implementation. Every method is fully implemented — there are no ellipses or placeholder comments.

```python
"""
MiniGPT: A complete, self-contained minimal GPT implementation.

Architecture:
  - Token + position embeddings
  - N x Transformer decoder blocks (pre-norm)
  - Final LayerNorm + linear unembedding head (weight-tied)
  - Causal (autoregressive) self-attention with dropout

Usage:
  python minigpt.py
  # Instantiates the model, does a forward pass, computes loss,
  # runs a backward pass, and generates a short sequence.

Dependencies: Python 3.10+, PyTorch 2.0+
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    """Hyperparameters for MiniGPT.

    Defaults give a ~10M parameter model suitable for training on
    TinyShakespeare on a single GPU or CPU in under an hour.
    """
    block_size: int = 512      # Maximum context / sequence length
    vocab_size: int = 50257    # GPT-2 BPE vocabulary size; use 65 for char-level
    n_layer: int = 6           # Number of Transformer blocks
    n_head: int = 6            # Number of attention heads
    n_embd: int = 384          # Model dimension (d_model)
    dropout: float = 0.1       # Dropout probability (0.0 = no dropout)
    bias: bool = True          # Use biases in linear layers and LayerNorm


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """LayerNorm with an optional bias.

    PyTorch's built-in nn.LayerNorm always includes both weight (gamma) and
    bias (beta). This implementation allows bias=False, following modern
    LLMs (LLaMA, Mistral) that drop biases everywhere for efficiency.

    Normalizes over the last dimension (the feature/embedding dimension).
    """

    def __init__(self, ndim: int, bias: bool = True):
        """
        Args:
            ndim: The number of features to normalize over (d_model).
            bias: If True, include a learnable bias (beta). If False, omit it.
        """
        super().__init__()
        # Learnable scale parameter, initialized to 1 (no rescaling at start)
        self.weight = nn.Parameter(torch.ones(ndim))
        # Learnable shift parameter, initialized to 0 (no shifting at start)
        # Registered as None when bias=False so it is excluded from parameters
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize x over its last dimension, then rescale and shift.

        Args:
            x: Input tensor of any shape (..., ndim).
        Returns:
            Normalized tensor of same shape as x.
        """
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, eps=1e-5)


# ---------------------------------------------------------------------------
# Multi-Head Causal Self-Attention
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Implements the attention sublayer of a Transformer decoder block:
      1. Project input to Q, K, V using a single fused linear layer.
      2. Split into h attention heads.
      3. Compute scaled dot-product attention with a causal mask.
      4. Concatenate head outputs and project back to d_model.

    Uses PyTorch 2.0+ F.scaled_dot_product_attention (Flash Attention) when
    available via torch.backends.cuda.flash_sdp_enabled(), falling back to
    manual implementation for clarity and compatibility.

    The causal mask is registered as a buffer (not a parameter) so it is
    moved to the correct device automatically and excluded from gradients.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, (
            f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head})"
        )

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head  # d_k = d_model / h
        self.dropout_p = config.dropout

        # Fused QKV projection: one linear layer computes Q, K, V in a single
        # matrix multiply, which is faster than three separate projections.
        # Input: (B, T, d_model)  Output: (B, T, 3 * d_model)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)

        # Output projection: maps concatenated head outputs back to d_model.
        # Input: (B, T, d_model)  Output: (B, T, d_model)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # Dropout on attention weights (applied after softmax)
        self.attn_dropout = nn.Dropout(config.dropout)
        # Dropout on the output projection (applied after c_proj)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: a lower-triangular matrix of shape (T_max, T_max).
        # Entry (i, j) = 0 means position i CAN attend to position j.
        # Entry (i, j) = -inf means position i CANNOT attend to position j.
        # We store it as a buffer so it moves to the right device automatically
        # and is saved/loaded with the model checkpoint.
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute multi-head causal self-attention.

        Args:
            x: Input tensor of shape (B, T, C) where C = n_embd.
        Returns:
            Output tensor of same shape (B, T, C).
        """
        B, T, C = x.size()  # batch size, sequence length, embedding dim

        # 1. Compute Q, K, V all at once via the fused projection.
        #    q, k, v each have shape (B, T, C).
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # 2. Reshape to (B, n_head, T, head_dim) for multi-head computation.
        #    We process all heads in parallel via batch matrix multiply.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, h, T, d_k)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, h, T, d_k)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, h, T, d_k)

        # 3. Scaled dot-product attention with causal mask.
        #    Score (i, j) = q_i · k_j / sqrt(d_k)
        #    Masking: set score to -inf for j > i (future positions).
        #    Softmax: convert masked scores to attention weights (probs).
        #    Context: weighted sum of values.

        # Compute raw attention scores: (B, h, T, T)
        scale = 1.0 / math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale  # (B, h, T, T)

        # Apply causal mask: positions beyond the current sequence position
        # receive -inf so that softmax maps them to 0.
        # self.causal_mask is (1, 1, T_max, T_max); slice to current T.
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float('-inf'))

        # Softmax over the key dimension (last axis).
        att = F.softmax(att, dim=-1)

        # Replace NaN values that arise when an entire row is -inf
        # (this can happen for the very first token if all keys are masked,
        # though with a lower-triangular mask position 0 always attends to itself).
        att = torch.nan_to_num(att, nan=0.0)

        # Dropout on attention weights (zero out some key-value connections
        # during training to prevent over-reliance on specific positions).
        att = self.attn_dropout(att)

        # Weighted sum of values: (B, h, T, T) @ (B, h, T, d_k) = (B, h, T, d_k)
        y = att @ v

        # 4. Merge heads: (B, h, T, d_k) -> (B, T, h * d_k) = (B, T, C)
        #    contiguous() is needed before view() after transpose.
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # 5. Output projection: (B, T, C) -> (B, T, C)
        y = self.resid_dropout(self.c_proj(y))

        return y


# ---------------------------------------------------------------------------
# Feed-Forward Network (MLP)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Position-wise two-layer feed-forward network with GELU activation.

    Implements the FFN sublayer of a Transformer block:
      FFN(x) = W_2 * GELU(W_1 * x + b_1) + b_2

    The hidden dimension is 4 * n_embd, following the original Transformer
    paper and GPT-2. This 4× expansion provides capacity for the model to
    store factual associations as "key-value memories" (Geva et al. 2021).

    Applied independently to each token position (no cross-position mixing).
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        # First linear: expand from d_model to 4 * d_model
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        # GELU activation (approximate version, same as GPT-2)
        self.gelu = nn.GELU(approximate='tanh')
        # Second linear: contract from 4 * d_model back to d_model
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        # Dropout on the output of the FFN
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the FFN to each token position independently.

        Args:
            x: Input tensor of shape (B, T, C).
        Returns:
            Output tensor of same shape (B, T, C).
        """
        # Expand, activate, project, dropout
        x = self.c_fc(x)     # (B, T, 4C)
        x = self.gelu(x)     # (B, T, 4C) — nonlinear pattern selection
        x = self.c_proj(x)   # (B, T, C)  — project back to residual stream dim
        x = self.dropout(x)  # (B, T, C)  — regularization
        return x


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class Block(nn.Module):
    """A single Transformer decoder block using pre-norm convention.

    Computation:
        x = x + attn(ln_1(x))   # residual + multi-head attention
        x = x + mlp(ln_2(x))    # residual + feed-forward network

    Pre-norm means LayerNorm is applied BEFORE the sublayer (not after).
    This stabilizes gradient flow in deep networks and is the standard
    since GPT-2, LLaMA, and virtually all 2024+ LLMs.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        # LayerNorm before attention sublayer
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        # Multi-head causal self-attention
        self.attn = CausalSelfAttention(config)
        # LayerNorm before FFN sublayer
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        # Feed-forward network
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply one Transformer block to the residual stream x.

        Args:
            x: Residual stream tensor of shape (B, T, C).
        Returns:
            Updated residual stream tensor of same shape (B, T, C).
        """
        # Attention sublayer with pre-norm and residual
        x = x + self.attn(self.ln_1(x))
        # FFN sublayer with pre-norm and residual
        x = x + self.mlp(self.ln_2(x))
        return x


# ---------------------------------------------------------------------------
# MiniGPT
# ---------------------------------------------------------------------------

class MiniGPT(nn.Module):
    """A minimal, complete GPT decoder model.

    Architecture:
        1. Token embedding table: V x d
        2. Position embedding table: T_max x d
        3. Input dropout
        4. N Transformer blocks (pre-norm)
        5. Final LayerNorm
        6. Linear unembedding head: d x V (weight-tied to token embedding)

    The model predicts a probability distribution over the next token
    at every sequence position.

    Key features:
        - Weight tying between token embedding and unembedding head
        - GPT-2-style weight initialization
        - configure_optimizers() for correct weight decay application
        - generate() for autoregressive text generation with top-k sampling
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.vocab_size is not None, "vocab_size must be set"
        assert config.block_size is not None, "block_size must be set"

        self.config = config

        # Core model components as a ModuleDict for clean access
        self.transformer = nn.ModuleDict({
            # Token embedding: maps token IDs to d_model-dimensional vectors
            'wte': nn.Embedding(config.vocab_size, config.n_embd),
            # Position embedding: maps position indices to d_model-dimensional vectors
            'wpe': nn.Embedding(config.block_size, config.n_embd),
            # Dropout on combined embeddings (applied once before the first block)
            'drop': nn.Dropout(config.dropout),
            # N Transformer blocks
            'h': nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            # Final LayerNorm applied after all blocks
            'ln_f': LayerNorm(config.n_embd, bias=config.bias),
        })

        # Language model head: projects from d_model to V (vocabulary size)
        # bias=False because the bias would be redundant with the token embedding bias
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the unembedding matrix is the transpose of the token embedding.
        # This shares the same underlying tensor (not a copy), saving V*d parameters.
        # For GPT-2 Small this is ~38.6M parameters. It also ties the input and output
        # token spaces geometrically, which improves sample quality.
        self.transformer['wte'].weight = self.lm_head.weight

        # Initialize all weights using GPT-2-style initialization
        self.apply(self._init_weights)

        # Special scaled initialization for residual projections:
        # The output projections of MHA (c_proj) and FFN (c_proj) accumulate
        # their contributions into the residual stream. With N such projections,
        # the residual stream variance would grow as O(N) without correction.
        # GPT-2 scales these projections by 1/sqrt(2*N) to keep variance stable.
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        # Print parameter count
        n_params = self.get_num_params()
        print(f"MiniGPT initialized: {n_params/1e6:.2f}M parameters")

    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights following GPT-2 conventions.

        - Linear layers: normal distribution with std=0.02
        - Embedding layers: normal distribution with std=0.02
        - Bias terms: initialized to zero
        - LayerNorm weight: initialized to 1 (identity scaling)
        - LayerNorm bias: initialized to 0 (no shift)

        The std=0.02 comes from GPT-2's original implementation and is a
        reasonable choice for d_model ~ 768. For larger models, a smaller
        std proportional to 1/sqrt(d_model) may be more appropriate.
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # LayerNorm parameters are handled by its own __init__ (ones and zeros)

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Count the total number of trainable parameters.

        Args:
            non_embedding: If True, subtract position embedding parameters.
                The position embeddings are not counted in the GPT-2 paper's
                reported parameter count (they are considered fixed-cost overhead).
        Returns:
            Integer count of parameters.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            # Subtract position embedding (wpe) parameters
            n_params -= self.transformer['wpe'].weight.numel()
        return n_params

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass through the model.

        Args:
            idx: Token index tensor of shape (B, T) with values in [0, vocab_size).
            targets: Optional target token tensor of shape (B, T).
                     If provided, computes and returns cross-entropy loss.
                     Targets should be idx shifted by one position (next tokens).
        Returns:
            (logits, loss) where:
              - logits has shape (B, T, V) — raw scores over vocabulary
              - loss is a scalar tensor if targets is given, else None
        """
        device = idx.device
        B, T = idx.size()

        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds model block_size {self.config.block_size}. "
            f"Truncate the input or increase block_size."
        )

        # Sequence of position indices: [0, 1, 2, ..., T-1]
        # Shape: (T,)  — will broadcast over the batch dimension
        pos = torch.arange(0, T, dtype=torch.long, device=device)

        # Token embeddings: (B, T, C)
        tok_emb = self.transformer['wte'](idx)
        # Position embeddings: (T, C), broadcast-added to all batch elements
        pos_emb = self.transformer['wpe'](pos)
        # Sum token + position embeddings, apply dropout
        x = self.transformer['drop'](tok_emb + pos_emb)

        # Pass through all N Transformer blocks sequentially
        for block in self.transformer['h']:
            x = block(x)

        # Final LayerNorm
        x = self.transformer['ln_f'](x)

        if targets is not None:
            # Training / validation mode: compute loss over all positions.
            # logits: (B, T, V) — predictions for every position
            logits = self.lm_head(x)
            # Cross-entropy loss: reshape to (B*T, V) and (B*T,) for PyTorch
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1  # -1 targets are masked out (padding)
            )
        else:
            # Inference mode: only compute logits for the last position.
            # This is more efficient: we only need the prediction for position T-1.
            # logits: (B, 1, V)
            logits = self.lm_head(x[:, [-1], :])
            loss = None

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = None,
    ) -> torch.Tensor:
        """Autoregressively generate tokens given a context.

        At each step:
          1. Truncate context to block_size if needed.
          2. Forward pass to get logits at the last position.
          3. Scale by temperature.
          4. Optionally filter to top-k logits.
          5. Sample from the resulting distribution.
          6. Append sampled token and repeat.

        Args:
            idx: Conditioning token tensor of shape (B, T).
            max_new_tokens: Number of new tokens to generate.
            temperature: Sampling temperature. 1.0 = standard; < 1.0 = sharper
                         (more deterministic); > 1.0 = flatter (more random).
            top_k: If set, keep only the top-k highest-probability tokens.
                   Setting top_k=1 is equivalent to greedy decoding.
        Returns:
            Token tensor of shape (B, T + max_new_tokens).
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size if it's too long
            # (sliding window: keep the most recent block_size tokens)
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]

            # Forward pass: logits has shape (B, 1, V)
            logits, _ = self(idx_cond)

            # Take the logits at the last step and scale by temperature.
            # logits: (B, V)
            logits = logits[:, -1, :] / temperature

            # Optionally apply top-k filtering.
            # Set all logits outside the top-k to -inf so they get 0 probability.
            if top_k is not None:
                # topk returns (values, indices); we need the threshold value.
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                # v[:, [-1]] is the smallest value in the top-k for each batch element.
                logits[logits < v[:, [-1]]] = float('-inf')

            # Convert logits to probabilities via softmax.
            probs = F.softmax(logits, dim=-1)  # (B, V)

            # Sample one token from the distribution for each batch element.
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append sampled token to the running sequence.
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

        return idx

    def configure_optimizers(
        self,
        weight_decay: float = 0.1,
        learning_rate: float = 3e-4,
        betas: tuple = (0.9, 0.95),
        device_type: str = 'cpu',
    ) -> torch.optim.AdamW:
        """Create an AdamW optimizer with weight decay applied correctly.

        Weight decay (L2 regularization) should only be applied to weight
        matrices (2D tensors), NOT to:
          - Bias terms (1D vectors): regularizing them would shift predictions
          - LayerNorm scale/shift (1D): would distort the normalization
          - Embedding matrices: are handled via the tied lm_head weight

        This follows the practice from GPT-2/GPT-3 and nanoGPT.

        Args:
            weight_decay: L2 regularization strength for weight matrices.
            learning_rate: Peak learning rate for AdamW.
            betas: AdamW momentum hyperparameters (beta1, beta2).
            device_type: 'cuda' or 'cpu' — enables fused AdamW on CUDA.
        Returns:
            Configured AdamW optimizer.
        """
        # Separate parameters into two groups:
        # 1. Parameters that get weight decay (all 2D weight matrices)
        # 2. Parameters that do NOT get weight decay (biases, norms, embeddings)
        decay_params = []
        no_decay_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue  # Skip frozen parameters
            if param.dim() >= 2:
                # Weight matrices: Linear weights, Embedding weights
                decay_params.append(param)
            else:
                # Bias vectors, LayerNorm gamma and beta
                no_decay_params.append(param)

        n_decay = sum(p.numel() for p in decay_params)
        n_no_decay = sum(p.numel() for p in no_decay_params)
        print(f"Optimizer: {n_decay:,} decay params, {n_no_decay:,} no-decay params")

        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ]

        # Use fused AdamW on CUDA for ~2-4× speedup (PyTorch 2.0+)
        use_fused = (device_type == 'cuda') and ('fused' in torch.optim.AdamW.__init__.__doc__ if torch.optim.AdamW.__init__.__doc__ else False)
        extra_args = {'fused': True} if use_fused else {}

        optimizer = torch.optim.AdamW(
            optim_groups,
            lr=learning_rate,
            betas=betas,
            **extra_args
        )
        return optimizer


# ---------------------------------------------------------------------------
# Learning Rate Schedule
# ---------------------------------------------------------------------------

def get_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Compute the learning rate at a given training step.

    Schedule:
      - Steps 0 to warmup_steps: linear warmup from 0 to max_lr.
      - Steps warmup_steps to max_steps: cosine decay from max_lr to min_lr.
      - Steps beyond max_steps: constant min_lr.

    The cosine schedule is preferred over a constant or step decay because
    it smoothly reduces the learning rate, allowing the optimizer to fine-tune
    the weights at the end of training without oscillating.

    Args:
        step: Current training step (0-indexed).
        warmup_steps: Number of linear warmup steps.
        max_steps: Total training steps for the cosine decay.
        max_lr: Peak learning rate after warmup.
        min_lr: Final learning rate at the end of cosine decay.
    Returns:
        Learning rate as a float.
    """
    # Phase 1: linear warmup
    if step < warmup_steps:
        return max_lr * step / warmup_steps

    # Phase 3: after cosine decay, stay at min_lr
    if step > max_steps:
        return min_lr

    # Phase 2: cosine decay
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    assert 0.0 <= decay_ratio <= 1.0
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1.0 -> 0.0
    return min_lr + coeff * (max_lr - min_lr)


# ---------------------------------------------------------------------------
# Training Step
# ---------------------------------------------------------------------------

def train_step(
    model: MiniGPT,
    optimizer: torch.optim.AdamW,
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
    grad_clip: float = 1.0,
    scaler: torch.cuda.amp.GradScaler = None,
) -> float:
    """Perform one training step: forward, backward, optimizer step.

    Args:
        model: The MiniGPT model.
        optimizer: The AdamW optimizer.
        batch_x: Input token indices of shape (B, T).
        batch_y: Target token indices of shape (B, T).
                 batch_y[b, t] should equal batch_x[b, t+1] (shifted by 1).
        grad_clip: Maximum gradient norm for gradient clipping.
                   Set to 0.0 to disable clipping.
        scaler: Optional GradScaler for mixed-precision training.
                If None, uses full float32 precision.
    Returns:
        Loss value as a Python float.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)  # set_to_none saves memory vs zero fill

    if scaler is not None:
        # Mixed-precision forward pass (bfloat16 on A100/H100)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            logits, loss = model(batch_x, batch_y)
        # Scale loss and compute gradients
        scaler.scale(loss).backward()
        # Unscale before clipping (clipping should be on real gradient scale)
        scaler.unscale_(optimizer)
    else:
        # Standard float32 forward and backward pass
        logits, loss = model(batch_x, batch_y)
        loss.backward()

    # Gradient clipping: prevents gradient explosions that cause NaN loss.
    # Clips the global gradient norm to grad_clip (1.0 is a safe default).
    if grad_clip > 0.0:
        if scaler is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
    else:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

    return loss.item()


# ---------------------------------------------------------------------------
# Checkpoint Utilities
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: MiniGPT,
    optimizer: torch.optim.AdamW,
    config: GPTConfig,
    step: int,
    loss: float,
    path: str,
) -> None:
    """Save a model checkpoint to disk.

    Saves all model parameters, optimizer state, configuration, and
    training metadata. The optimizer state allows resuming training
    with correctly warmed-up Adam moments.

    The GPTConfig is serialized as a plain dict (not a Python object) so
    that the checkpoint can be loaded with weights_only=True, preventing
    arbitrary code execution via pickle deserialization.

    Args:
        model: The MiniGPT model.
        optimizer: The AdamW optimizer.
        config: The GPTConfig dataclass.
        step: Current training step.
        loss: Current training loss.
        path: File path to save the checkpoint (e.g., 'ckpt_step1000.pt').
    """
    # Serialize config as a plain dict of Python primitives so the checkpoint
    # contains no arbitrary Python objects beyond tensors and built-in types.
    # This is required for safe loading with weights_only=True.
    import dataclasses
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config_dict': dataclasses.asdict(config),  # plain dict, no custom class
        'step': step,
        'loss': loss,
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path} (step={step}, loss={loss:.4f})")


def load_checkpoint(path: str, device: str = 'cpu') -> tuple:
    """Load a model checkpoint from disk.

    Uses weights_only=True to prevent arbitrary code execution via pickle.
    torch.load() with weights_only=False (the historical default) would
    unpickle arbitrary Python objects embedded in the checkpoint file,
    allowing a malicious checkpoint to execute code on load.

    Because we saved config as a plain dict, weights_only=True is safe here:
    the file contains only tensors, strings, and Python primitives.

    Args:
        path: File path to the saved checkpoint.
        device: Device to load the model onto ('cpu' or 'cuda').
    Returns:
        (model, optimizer, config, step, loss) tuple.
    """
    # weights_only=True restricts unpickling to tensors and safe built-in types.
    # This blocks arbitrary code execution from a crafted checkpoint file.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    # Reconstruct GPTConfig from the plain dict
    config = GPTConfig(**checkpoint['config_dict'])
    model = MiniGPT(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer = model.configure_optimizers()
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    step = checkpoint['step']
    loss = checkpoint['loss']
    print(f"Checkpoint loaded from {path} (step={step}, loss={loss:.4f})")
    return model, optimizer, config, step, loss


# ---------------------------------------------------------------------------
# Demo: instantiate, forward pass, loss, backward, generation
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 60)
    print("MiniGPT Demo")
    print("=" * 60)

    # --- 1. Instantiate the model ---
    config = GPTConfig(
        block_size=128,    # short for demo
        vocab_size=65,     # character-level (e.g., TinyShakespeare)
        n_layer=6,
        n_head=6,
        n_embd=384,
        dropout=0.0,       # no dropout for demo (set to 0.1 for training)
        bias=True,
    )
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = MiniGPT(config).to(device)

    # --- 2. Count parameters ---
    n_params = model.get_num_params()
    print(f"\nParameter count: {n_params:,} ({n_params/1e6:.2f}M)")
    print(f"Device: {device}")

    # --- 3. Forward pass with a random batch ---
    B, T = 4, 64  # batch of 4 sequences, each 64 tokens long
    # Random token indices in [0, vocab_size)
    batch_x = torch.randint(0, config.vocab_size, (B, T), device=device)
    # Targets: shift input by 1 (next-token prediction)
    # We use batch_x[:, 1:] as targets for positions 0..T-2.
    # During training we would use real data from a dataset loader.
    batch_y = torch.randint(0, config.vocab_size, (B, T), device=device)

    # Forward pass: get logits and loss
    logits, loss = model(batch_x, batch_y)
    print(f"\nForward pass:")
    print(f"  Input shape:  {batch_x.shape}")
    print(f"  Logits shape: {logits.shape}")  # (B, T, V) = (4, 64, 65)
    print(f"  Loss:         {loss.item():.4f}")

    # Verify: for a random model with V=65 classes, expected loss = ln(65) ≈ 4.174
    import math
    expected_loss = math.log(config.vocab_size)
    print(f"  Expected loss (random model): {expected_loss:.4f}")

    # --- 4. Backward pass ---
    loss.backward()
    # Check that gradients flow back to the first layer (embedding)
    grad_norm = model.transformer['wte'].weight.grad.norm().item()
    print(f"\nBackward pass:")
    print(f"  Gradient norm at token embedding: {grad_norm:.6f}")
    assert grad_norm > 0, "Gradients did not reach the embedding layer!"
    print("  Gradient flow check: PASSED")

    # --- 5. Optimizer step ---
    model.zero_grad()
    optimizer = model.configure_optimizers(
        weight_decay=0.1,
        learning_rate=3e-4,
        betas=(0.9, 0.95),
        device_type=device,
    )

    loss_before = None
    print("\nRunning 10 training steps on random data...")
    for step in range(10):
        # Learning rate schedule
        lr = get_lr(
            step=step,
            warmup_steps=5,
            max_steps=100,
            max_lr=3e-4,
            min_lr=3e-5,
        )
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Generate a fresh random batch for each step
        bx = torch.randint(0, config.vocab_size, (B, T), device=device)
        by = torch.randint(0, config.vocab_size, (B, T), device=device)

        step_loss = train_step(model, optimizer, bx, by, grad_clip=1.0)
        if step == 0:
            loss_before = step_loss
        if step % 2 == 0:
            print(f"  Step {step:2d}: loss = {step_loss:.4f}, lr = {lr:.2e}")

    print(f"\nLoss went from {loss_before:.4f} to {step_loss:.4f}")
    print("(Decrease on random data shows the optimizer is working)")

    # --- 6. Generation ---
    print("\nGenerating 50 tokens from a random context...")
    model.eval()
    # Start with a single token (index 0 = first character in char vocab)
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(
        context,
        max_new_tokens=50,
        temperature=1.0,
        top_k=10,
    )
    print(f"  Generated token IDs: {generated[0].tolist()}")
    print(f"  Total sequence length: {generated.shape[1]} tokens")
    print("  (Tokens appear random because the model is untrained)")

    # --- 7. Checkpoint save/load ---
    print("\nTesting checkpoint save/load...")
    save_checkpoint(model, optimizer, config, step=10, loss=step_loss, path='/tmp/minigpt_demo.pt')
    model2, optimizer2, config2, ckpt_step, ckpt_loss = load_checkpoint('/tmp/minigpt_demo.pt', device=device)

    # Verify loaded model produces identical output
    with torch.no_grad():
        logits1, _ = model(context)
        logits2, _ = model2(context)
    max_diff = (logits1 - logits2).abs().max().item()
    print(f"  Max logit difference after reload: {max_diff:.2e}")
    assert max_diff < 1e-5, f"Checkpoint round-trip failed: max_diff = {max_diff}"
    print("  Checkpoint round-trip check: PASSED")

    print("\n" + "=" * 60)
    print("Demo complete. All checks passed.")
    print("=" * 60)
```

---

## Diagrams

![Transformer block architecture](../../assets/transformer_block.svg)

*Figure 1: A single pre-norm Transformer decoder block. The input residual stream $x$ (left) is passed through LayerNorm to Multi-Head Causal Self-Attention, then added back via the first residual connection. The result passes through a second LayerNorm to the Feed-Forward Network, then added back via the second residual connection. The output is the updated residual stream.*

---

![LLM overview: embedding → blocks → unembedding](../../assets/llm_overview.svg)

*Figure 2: Full GPT architecture. A sequence of token IDs enters at the left. The token embedding and position embedding tables convert IDs to dense vectors, which are summed. The residual stream then passes sequentially through $N$ Transformer blocks. After a final LayerNorm, a linear unembedding head (weight-tied to the token embedding) projects to vocabulary logits. Softmax converts logits to a probability distribution over the next token.*

---

![Next-token prediction training](../../assets/part4-next-token-prediction.svg)

*Figure 3: Next-token prediction training signal. Given an input sequence $t_1, t_2, t_3, t_4$ (blue), the model produces logits at every position. The targets (orange) are the same sequence shifted by one: $t_2, t_3, t_4, t_5$. Cross-entropy loss is computed at every position simultaneously, giving a dense training signal from every token in every sequence.*

---

## Best Practices & How to Improve

### Use Pre-Norm (LayerNorm Before Sublayer)

The original Transformer paper (Vaswani et al. 2017) used post-norm. Since GPT-2, the field has converged on pre-norm because it stabilizes training in deep networks (see the gradient flow analysis in The Math section). If you are porting an old codebase, check which convention it uses — accidentally using post-norm is a common source of instability when scaling up.

### Apply Weight Tying Between Token Embedding and Unembedding Head

In the code: `self.transformer['wte'].weight = self.lm_head.weight`. This must be an assignment of the same tensor object, not a copy. The benefit is dual: it saves $V \times d$ parameters (38.6M for GPT-2 Small, which is 31% of the model), and it geometrically links the input and output token representations, encouraging the model to learn consistent embeddings for the same token whether it appears as input or output.

### Gradient Clipping

Always apply gradient clipping in the training loop: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`. Without it, a single outlier batch can produce an extremely large gradient update that destroys learned weights. The max_norm=1.0 is a well-established default; values in the range 0.5–2.0 are all reasonable.

### Learning Rate Schedule: Warmup + Cosine Decay

Start the learning rate at 0 and increase linearly to `max_lr` over 100–500 warmup steps (longer warmup for larger models). Then apply cosine decay from `max_lr` to `min_lr ≈ 0.1 × max_lr` over the remaining training steps. The warmup prevents Adam from using stale, high-variance gradient estimates in the first steps when its moment estimates are far from their true values. The cosine decay allows fine-grained adjustments in the final phase of training.

### Bias=False in Linear Layers (Optional)

Modern LLMs (LLaMA, Mistral) drop biases from all linear layers and use them only in LayerNorm. This slightly reduces parameter count and simplifies weight decay (biases must always be excluded from decay, and there are fewer of them). The performance difference is marginal. Whether to include biases is mostly a style choice, but bias=False is the emerging default for new architectures.

### Residual Projection Scaling (GPT-2 Init)

For the output projection of MHA (`c_proj`) and FFN (`c_proj`), initialize with std `= 0.02 / sqrt(2 * N)` where N is the number of layers. Without this scaling, the residual stream variance grows with depth during initialization, causing the first few steps of training to be spent correcting this divergence. The factor of 2 accounts for the two residual additions per block (one for attention, one for FFN).

### Mixed Precision Training

Wrap the forward pass in `torch.autocast(device_type='cuda', dtype=torch.bfloat16)` on modern NVIDIA GPUs (A100, H100, B200). BFloat16 uses 16 bits but retains the same exponent range as float32, making it safe for most activations. Pair with a `torch.cuda.amp.GradScaler` to handle the few operations (like softmax) that can underflow in float16. This gives approximately 2× memory savings and 1.5–2× throughput improvement, allowing larger batches and faster training.

### Flash Attention

Replace the manual `QK^T V` computation with `F.scaled_dot_product_attention` (PyTorch 2.0+). Flash Attention (Dao et al. 2022) reorders the attention computation to read/write HBM only $O(N)$ times instead of $O(N^2)$, reducing memory from $O(N^2)$ to $O(N)$ while producing identical results. For sequences of 1024+ tokens, this is the single biggest practical optimization available. On a 4096-token sequence, it uses approximately 16× less memory for attention.

---

## Common Pitfalls & Debugging

### Forgetting the Causal Mask

If you omit the upper-triangular mask in attention, the model can attend to future tokens during training. This causes the model to "cheat": the loss appears artificially low during training (because the model can copy the next token directly from its attention input), but generation will be nonsensical because future tokens are unavailable at inference time.

**Symptom**: Very low training loss that does not improve perplexity at inference, or generated text that repeats the input.
**Fix**: Verify that `att.masked_fill(causal_mask == 0, float('-inf'))` is applied before softmax. Add a test: run a forward pass in training and inference mode on the same input and verify the logits differ (they should if the model uses a KV cache or the causal mask correctly). You can also print the attention weight matrix and verify it is lower-triangular.

### Wrong Target Shift

Targets must be `tokens[:, 1:]`, the sequence shifted forward by one position. The model at position $t$ predicts the token at position $t+1$. A common bug is using the same sequence as both input and target without shifting, which trains the model to predict the token at the same position (an identity function), not the next token.

**Symptom**: Loss appears to decrease but the model always outputs the same token as the input.
**Fix**: Always construct `(inputs, targets)` as `(tokens[:, :-1], tokens[:, 1:])`.

### Weight Tying Implementation Error

Both `wte.weight` and `lm_head.weight` must share the **same underlying tensor**. The correct assignment is `self.lm_head.weight = self.transformer['wte'].weight`. An incorrect implementation might copy the values instead: `self.lm_head.weight.data = self.transformer['wte'].weight.data.clone()`. After a copy, they start with the same values but diverge during training, defeating the purpose of weight tying and doubling the effective embedding parameter count.

**Symptom**: Parameter count is higher than expected; no error is raised.
**Fix**: Assert `model.lm_head.weight.data_ptr() == model.transformer['wte'].weight.data_ptr()` after initialization.

### Sequence Length Out of Range at Inference

If the generation loop appends tokens without truncating, the sequence will eventually exceed `block_size`. Position embedding lookups will be out of bounds, causing an IndexError or silent garbage behavior.

**Symptom**: IndexError in the position embedding lookup, or model outputs deteriorate after `block_size` tokens.
**Fix**: The `generate()` method in MiniGPT handles this with `idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]`. Always apply this truncation.

### NaN Loss

NaN loss usually has one of three causes:
1. **Learning rate too high**: the optimizer step causes weight updates so large that activations overflow.
2. **Missing gradient clipping**: a rare batch triggers an extremely large gradient norm.
3. **Numerical instability in attention**: very large dot products before softmax push the softmax into the saturated region where gradients vanish, causing all attention weights to become exactly 0 or 1, which then causes log(0) = -inf in the cross-entropy.

**Fix**: Add `assert not loss.isnan(), f"NaN loss at step {step}"` to fail fast. Lower `max_lr` by a factor of 10. Add gradient clipping (`max_norm=1.0`). For attention instability, the `scale = 1/sqrt(d_k)` factor prevents the dot products from growing large — verify it is applied. Using `torch.nan_to_num(att, nan=0.0)` after softmax is a defensive measure.

### BatchNorm vs LayerNorm

Never use `nn.BatchNorm1d` in Transformers. BatchNorm normalizes over the **batch** dimension, not the feature dimension. This introduces two problems: (1) at inference with batch size 1, BatchNorm estimates of mean and variance become noisy; (2) for variable-length sequences, different sequence positions would be mixed during normalization, breaking the token-independence that makes Transformers work. Always use LayerNorm (or RMSNorm) in any Transformer component.

### Exploding Activations in Very Deep Models

In models with 32+ layers, even with pre-norm and proper initialization, activations can drift. Symptoms include the residual stream norm growing monotonically across layers instead of staying roughly constant.

**Fix**: Check the residual stream norms: `for block in model.transformer['h']: print(x.norm().item())`. If norms grow significantly, reduce the learning rate, reduce the residual projection initialization scale, or add `nn.utils.clip_grad_norm_` with a tighter max_norm.

---

## 2026 State of the Art

The core Transformer block architecture has not changed since Vaswani et al. 2017: it is still (attention + residual + norm) + (FFN + residual + norm). However, every component has been modernized:

### Normalization: RMSNorm

RMSNorm (Zhang & Sennrich 2019) replaces LayerNorm in virtually all new 2024–2026 architectures: LLaMA 1/2/3, Mistral, Mixtral, Qwen, DeepSeek, Gemma. It drops the mean subtraction, reducing FLOPs by ~15% for the normalization layers and simplifying backpropagation. See §4.6 for a full treatment.

### Activation Function: SwiGLU / GeGLU

The FFN in LLaMA, PaLM, and most 2024+ models uses SwiGLU instead of GELU:

$$\text{SwiGLU}(x) = (W_1 x) \odot \text{Swish}(W_3 x)$$

where $\text{Swish}(x) = x \cdot \sigma(x)$, and $W_1, W_3 \in \mathbb{R}^{4d/3 \times d}$ (the expansion ratio is reduced to $8/3 \times$ to maintain parameter count parity with the GELU FFN). SwiGLU consistently outperforms GELU by 1–2 perplexity points at equivalent parameter counts. See §4.6.

### Position Embeddings: RoPE

Rotary Position Embeddings (Su et al. 2021) are used in LLaMA, Mistral, Falcon, and GPT-NeoX. Unlike learned absolute embeddings, RoPE is applied by rotating Q and K vectors inside each attention layer, encodes relative rather than absolute positions, and generalizes to longer sequences than seen in training (with appropriate adjustments like YaRN or LongRoPE). See §4.3.

### Attention Mechanism: Grouped-Query Attention (GQA)

Standard Multi-Head Attention (MHA) stores one K and V matrix per head in the KV cache at inference, which costs $O(N \times h \times d_k)$ memory per token per layer. For long-context inference (128K tokens), this dominates memory usage.

Multi-Query Attention (MQA, Shazeer 2019) uses one shared K and V across all heads, reducing the KV cache by $h\times$ at the cost of some quality.

Grouped-Query Attention (GQA, Ainslie et al. 2023) splits the h heads into G groups, with each group sharing K and V. LLaMA 3, Mistral, and Mixtral all use GQA with G = 8 groups. This reduces KV cache memory by $h/G\times$ (e.g., $12\times$ for $h=96, G=8$) with negligible quality loss. See §4.6.

### Efficient Attention: Flash Attention 3

Flash Attention 3 (Shah et al. 2024) achieves near-theoretical peak throughput on H100 GPUs by exploiting asynchronous memory access (TMA instructions) and FP8 mixed precision. It computes exact attention in $O(N)$ HBM memory and $O(N^2)$ FLOPs, making 128K–1M context windows practically tractable. Available in PyTorch 2.0+ via `F.scaled_dot_product_attention`.

### Mixture of Experts (MoE)

Mixture-of-Experts replaces the dense FFN with $E$ expert FFN sub-networks and a lightweight router that selects the top $k$ experts for each token. Only $k$ of $E$ experts are activated per token, so the FLOPs per forward pass scale as $k/E \times$ a dense model, while the total parameter count scales as $E\times$.

DeepSeek-V3 (2025): 671B total parameters, 37B active per token ($k=8, E=256$), outperforming GPT-4 on most benchmarks. Mixtral 8×7B: 47B total parameters, 13B active ($k=2, E=8$), performs competitively with LLaMA 70B dense models.

### Minimal Reference Implementations

- **nanoGPT** (Karpathy, 2022–2024): `github.com/karpathy/nanoGPT` — the canonical 300-line GPT, frequently updated to include Flash Attention and GQA. The MiniGPT implementation in this section follows nanoGPT conventions.
- **litGPT** (Lightning AI, 2024): Supports LLaMA 3, Mistral, Phi-2, Gemma, and other modern architectures in clean, documented code with training scripts and quantization support.

---

## Hands-On Exercise

### Exercise 1: Build MiniGPT from Scratch

Implement the MiniGPT class from scratch, starting from an empty file. Do not copy the code from this section — implement it from the architecture description and math. Steps:
1. Implement `LayerNorm`, `CausalSelfAttention`, `MLP`, `Block` in that order.
2. Implement `MiniGPT` with `__init__`, `forward`, and `generate`.
3. Instantiate with `n_layer=6, n_head=6, n_embd=384, vocab_size=65, block_size=256`.
4. Count the parameters using `get_num_params()` and verify you get approximately 10–15M.
5. Run a forward pass on a random batch and verify the loss is approximately $\ln(65) \approx 4.17$.

### Exercise 2: Train on TinyShakespeare

Download TinyShakespeare (~1MB, available at `raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`). Use character-level tokenization:

```python
text = open('input.txt', 'r').read()
chars = sorted(set(text))
vocab_size = len(chars)          # should be 65
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
```

Train for 5000 steps with `batch_size=32`, `block_size=256`, `max_lr=3e-4`. You should observe:
- Step 0: loss ≈ 4.17 (random model, confirming initialization)
- Step 100: loss ≈ 3.0 (model learns character frequencies)
- Step 1000: loss ≈ 2.2 (model learns common word patterns)
- Step 5000: loss ≈ 1.5 (model generates plausible early-modern English)

### Exercise 3: Generation Callback

Every 500 training steps, generate 200 characters starting from `'\n'` and print them. To do this:

```python
if step % 500 == 0:
    model.eval()
    context = torch.tensor([[stoi['\n']]], dtype=torch.long, device=device)
    sample = model.generate(context, max_new_tokens=200, temperature=0.8, top_k=40)
    decoded = ''.join([itos[i] for i in sample[0].tolist()])
    print(f"\n--- Step {step} sample ---\n{decoded}\n")
    model.train()
```

Observe the qualitative transition:
- Step 0: `ajqxwnbpkzlvm...` (completely random characters)
- Step 500: `the the the the...` (word frequencies learned, but repetitive)
- Step 2000: `HAMLET: What art thou, that dost...` (structure emerging)
- Step 5000: `ROMEO: Thou art more lovely than summer day...` (Shakespeare-like text)

### Exercise 4: Parameter Scaling to GPT-2 Small

Count the parameters of your trained TinyShakespeare model (with `vocab_size=65`). It should be approximately 10–12M. Now calculate what changes you need to make to reach GPT-2 Small (124M parameters with `vocab_size=50257`):

Using the formula $P \approx V \times d + 12 N d^2$:
- With $V=50257$ and target $P=124\text{M}$: the embedding alone costs $50257 \times d$ parameters.
- Solve for the configuration: `n_layer=12, n_head=12, n_embd=768` gives $50257 \times 768 + 12 \times 12 \times 768^2 \approx 38.6\text{M} + 85.7\text{M} = 124.3\text{M}$.
- This means scaling to GPT-2 Small requires: 2× as many layers (6→12), 2× more heads (6→12), 2× larger embedding dimension (384→768), and a 775× larger vocabulary (65→50257). The vocabulary alone accounts for 31% of the parameters in GPT-2 Small.

---

## Further Reading

- **Vaswani et al. 2017** "Attention Is All You Need" — arXiv:1706.03762. The paper that introduced the Transformer. The encoder-decoder architecture described here is now mostly used for translation; the decoder-only GPT variant is described in the papers below.

- **Radford et al. 2019** "Language Models are Unsupervised Multitask Learners" — OpenAI blog (GPT-2). Introduces the decoder-only GPT architecture with 1.5B parameters, demonstrating zero-shot task performance. The first paper to use weight tying, the 4× FFN expansion, and learned absolute position embeddings.

- **Karpathy 2022–2024** "nanoGPT" — github.com/karpathy/nanoGPT. The canonical minimal GPT implementation, approximately 300 lines of clean PyTorch. The code in this section follows nanoGPT conventions. The accompanying lecture series "Neural Networks: Zero to Hero" on YouTube is an excellent companion resource.

- **Raschka 2024** "Build a Large Language Model (From Scratch)" — Manning Publications. A complete book-length treatment of building GPT from scratch, covering tokenization, pretraining, instruction fine-tuning, and RLHF. Highly recommended for a deeper dive beyond this section.

- **Ba et al. 2016** "Layer Normalization" — arXiv:1607.06450. The original LayerNorm paper. Explains why BatchNorm fails for RNNs and sequence models and introduces the layer-wise normalization approach.

- **He et al. 2016** "Deep Residual Learning for Image Recognition" — arXiv:1512.03385. The original ResNet paper that introduced skip connections (residual connections) for image classification. The gradient-flow argument in The Math section is adapted from this paper.

- **Geva et al. 2021** "Transformer Feed-Forward Layers Are Key-Value Memories" — arXiv:2012.14913. Empirical analysis showing that individual FFN neurons in GPT-2 correspond to specific factual associations, supporting the "FFN as knowledge storage" intuition.

- **Dao et al. 2022** "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" — arXiv:2205.14135. The paper behind Flash Attention. Required reading for anyone working on attention efficiency.

---

## Related Topics

- [01-self-attention.md](01-self-attention.md) — Scaled dot-product attention from first principles; the building block of MHA
- [02-multi-head-attention.md](02-multi-head-attention.md) — How h attention heads are computed in parallel and why multiple heads help
- [03-positional-encodings.md](03-positional-encodings.md) — Sinusoidal vs learned vs RoPE position encodings in depth
- [05-tokenization.md](05-tokenization.md) — BPE, WordPiece, and SentencePiece tokenization algorithms; vocabulary size trade-offs
- [06-modern-architectural-improvements.md](06-modern-architectural-improvements.md) — RMSNorm, SwiGLU, GQA, MoE, and other upgrades used in LLaMA 3, Mistral, and DeepSeek
- [../part-5-training-alignment/README.md](../part-5-training-alignment/README.md) — Pretraining at scale, instruction fine-tuning, RLHF, and DPO
