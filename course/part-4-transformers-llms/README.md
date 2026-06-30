# Part 4 — The Transformer & LLM Architecture

> [Course home](../README.md)

The Transformer is the single most important architecture in modern AI — GPT, Claude, Gemini, and Llama are all Transformers at their core. This part builds one from scratch: from scaled dot-product attention through multi-head attention, positional encodings, and complete GPT blocks, then covers the modern improvements (GQA, FlashAttention, RMSNorm, SwiGLU, MoE) that define 2025–2026 frontier models. You will finish with a working, trained LLM you built yourself — every parameter understood, every matrix multiply deliberate.

---

## Table of Contents

| # | File | Topic |
|---|---|---|
| 4.1 | [Self-Attention](01-self-attention.md) | Scaled dot-product attention from first principles: Q, K, V, softmax, the $1/\sqrt{d_k}$ scaling |
| 4.2 | [Multi-Head Attention](02-multi-head-attention.md) | Parallel attention heads; the reshape/permute tricks that make it efficient |
| 4.3 | [Positional Encodings](03-positional-encodings.md) | Sinusoidal (original), RoPE (with full derivation), ALiBi; why position matters |
| 4.4 | [Transformer Block & MiniGPT](04-transformer-block-minigpt.md) | Full decoder block with pre-norm and residuals; how a prompt token-by-token becomes the next token |
| 4.5 | [Tokenization](05-tokenization.md) | BPE, WordPiece, Unigram, tiktoken; why tokenization choices matter for model behavior |
| 4.6 | [Modern Improvements](06-modern-architectural-improvements.md) | GQA, FlashAttention, RMSNorm, SwiGLU, Mixture-of-Experts; the delta between 2017 and 2026 |
| 4.7 | [Model Families](07-model-families.md) | Closed and open-weight frontier landscape as of mid-2026; engineering decision guide |
| 4.8 | [State-Space Models & Mamba](08-state-space-models-mamba.md) | SSM recurrence, Mamba's selective mechanism, hybrid architectures — the $O(n)$ alternative to attention |
| — | [Part 4 Project](99-project.md) | Build and train a GPT from scratch: character-level → BPE → modern internals → KV cache |

---

## Prerequisites

Before starting Part 4, you should be comfortable with:

- **Part 1 — Foundations:** Linear algebra (matrix multiplication, dot products, eigenvalues), probability (softmax, cross-entropy loss), Python and NumPy
- **Part 2 — Classical ML:** Gradient descent, overfitting/regularization, the bias-variance tradeoff
- **Part 3 — Deep Learning:** PyTorch basics, backpropagation, MLPs, CNNs, the training loop, AdamW, learning rate scheduling

If you can implement a two-layer MLP that classifies MNIST and understand every line, you are ready.

**Hardware:** The project works on a free Google Colab T4 GPU (Milestones 1–3) and benefits from an A100 for Milestones 4–5. No GPU is required to read the theory sections.

**Software:**
```bash
pip install torch>=2.0 tiktoken datasets matplotlib
```

---

## What You'll Build

By the end of this part you will have implemented and trained:

1. **A character-level GPT** — 10M parameters, trained on TinyShakespeare, generating Shakespearean text. Every component written from scratch: attention, positional embeddings, Transformer blocks, training loop, generation with temperature and top-k sampling.

2. **A modern-internals GPT** — the same model upgraded to use RMSNorm, RoPE, SwiGLU FFN, and Grouped Query Attention — the exact stack used by Llama 3, Mistral, and Gemma. Measurable perplexity and throughput improvements documented.

3. **A KV-cached inference engine** — your trained model serving new tokens at 2–7× the speed of the naive implementation, through incremental forward passes that reuse previously computed key/value pairs.

4. **(Stretch) A tiny MoE layer** — replacing one FFN with 8 experts and top-2 routing, observing load-balancing dynamics firsthand.

This is not a "plug API keys into a framework" exercise. You will write the matrix multiplications, the masking, the rotary embeddings, the scan for KV cache reuse. If something generates gibberish, you will know exactly which tensor to inspect.

---

## How to Use This Part

Each section file is self-contained: definition, intuition, full math derivation with LaTeX, runnable Python code, best practices, pitfalls, and 2026 state-of-the-art notes. Read them in order — each section builds on the previous one.

**Suggested pace:**
- §4.1–4.2 (attention): 2–3 hours each; implement the code yourself before reading the solution
- §4.3–4.4 (position + full block): 2 hours each
- §4.5 (tokenization): 1–2 hours; lighter on math, heavier on practical decisions
- §4.6 (modern improvements): 2–3 hours; dense but essential before the project
- §4.7–4.8 (landscape + Mamba): 1–2 hours each; more survey-style
- Project: 4–12 hours depending on milestones attempted

---

## Key Equations to Internalize

Before moving to Part 5, you should be able to derive these from memory:

**Scaled dot-product attention:**
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

**Why the $\sqrt{d_k}$ scaling:** without it, dot products grow as $O(d_k)$, pushing softmax into saturation (near-zero gradients).

**Transformer block (pre-norm):**
$$x \leftarrow x + \text{MHA}(\text{Norm}(x))$$
$$x \leftarrow x + \text{FFN}(\text{Norm}(x))$$

**Parameter count (dense Transformer, $L$ layers, $d$ model dim, $V$ vocab):**
$$N \approx 12 L d^2 + 2 V d \quad \text{(ignoring biases)}$$

For a 7B model: $L=32$, $d=4096$ → $12 \times 32 \times 4096^2 \approx 6.4\text{B}$ + embedding layer.

---

## Further Reading (Part-Level)

- Vaswani et al. 2017 — "Attention Is All You Need" — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) — the original Transformer paper
- Radford et al. 2019 — "Language Models are Unsupervised Multitask Learners" (GPT-2) — [openai.com/research/gpt-2](https://openai.com/research/gpt-2)
- Brown et al. 2020 — "Language Models are Few-Shot Learners" (GPT-3) — [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
- Touvron et al. 2023 — "Llama 2: Open Foundation and Fine-Tuned Chat Models" — [arXiv:2307.09288](https://arxiv.org/abs/2307.09288)
- Karpathy 2022 — "nanoGPT" — [github.com/karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) — the spiritual predecessor to this project

---

[Course home](../README.md)
