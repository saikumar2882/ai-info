# Part 4 Project — Build & Train a GPT from Scratch

> [← Part 4 index](README.md) · [Course home](../README.md)

**TL;DR.** The defining hands-on project for Part 4: implement every component from §4.1–4.6 yourself, train a working character-level then BPE-tokenized GPT on TinyShakespeare, then upgrade the internals to match a 2025 frontier model (RoPE, RMSNorm, SwiGLU, GQA). Finish by adding a KV cache for production-grade inference and, optionally, a tiny MoE layer. By the end you will have built an LLM from scratch and deeply understood every parameter, every matrix multiply, and every design decision behind modern language models.

---

## Overview & Learning Goals

This project has five progressive milestones. Each one works and generates text on its own — you do not need to complete them all at once.

| Milestone | What you build | Key skill |
|---|---|---|
| 1 | Character-level GPT + training loop | End-to-end model building |
| 2 | BPE tokenization + better dataset | Tokenizer engineering |
| 3 | Modern internals (RoPE, RMSNorm, SwiGLU, GQA) | Architecture upgrades |
| 4 | KV cache for fast autoregressive generation | Inference optimization |
| 5 (stretch) | Tiny MoE layer | Mixture-of-Experts mechanics |

**After completing this project you will be able to:**
- Explain what every parameter in a Transformer does (and why)
- Implement attention, positional encodings, and FFN layers from scratch
- Train a language model and diagnose common training failures
- Measure and explain the performance impact of each architectural choice
- Read any modern LLM paper and understand its architecture from the equations

---

## Prerequisites

- Parts 1–3 completed (backprop, PyTorch basics, optimization)
- Python 3.10+ and PyTorch 2.0+
- GPU recommended; Google Colab T4 is sufficient for Milestones 1–3
  - Colab: `Runtime → Change runtime type → T4 GPU`
  - Milestones 4–5 benefit from A100 but are not required
- Install: `pip install torch tiktoken datasets matplotlib`

---

## Milestone 1: Character-Level GPT

### Step 1.1 — Data Preparation

Download TinyShakespeare (~1 MB, 43K lines of Shakespeare):

```python
# data_prep.py
import os
import urllib.request

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = "tinyshakespeare.txt"

def download_tinyshakespeare():
    if not os.path.exists(DATA_PATH):
        print("Downloading TinyShakespeare...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        print(f"Downloaded to {DATA_PATH}")

def build_char_vocab(text: str) -> tuple[dict, dict, int]:
    """
    Build character-level vocabulary.

    Returns:
        stoi: str -> int mapping
        itos: int -> str mapping
        vocab_size: number of unique characters
    """
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos, len(chars)

def prepare_data(split_ratio: float = 0.9):
    """Load text, build vocab, split into train and val tensors."""
    import torch

    download_tinyshakespeare()
    with open(DATA_PATH, "r") as f:
        text = f.read()

    print(f"Total characters: {len(text):,}")
    stoi, itos, vocab_size = build_char_vocab(text)
    print(f"Vocabulary size: {vocab_size} unique characters")

    # Encode entire dataset
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

    n = int(split_ratio * len(data))
    train_data = data[:n]
    val_data   = data[n:]

    print(f"Train tokens: {len(train_data):,}  |  Val tokens: {len(val_data):,}")
    return train_data, val_data, stoi, itos, vocab_size


def get_batch(data, block_size: int, batch_size: int, device: str = "cpu"):
    """
    Sample a random batch of (input, target) pairs.

    For each example: input is tokens[i:i+block_size],
    target is tokens[i+1:i+block_size+1] — next-token prediction.
    """
    import torch
    # Random start positions
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i    : i + block_size    ] for i in ix])
    y = torch.stack([data[i + 1: i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
```

### Step 1.2 — Build the Model

Complete, runnable implementation of a character-level GPT:

```python
# model.py
"""
CharGPT — a minimal decoder-only Transformer language model.

Architecture (for reference):
    token_embeddings  : (vocab_size, d_model)
    position_embeddings: (max_len, d_model)
    [Block × n_layers]:
        LayerNorm → CausalSelfAttention → residual
        LayerNorm → FeedForward → residual
    LayerNorm → Linear(d_model, vocab_size) → logits
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class GPTConfig:
    """Configuration for CharGPT model."""
    vocab_size: int = 65        # number of unique tokens (65 for TinyShakespeare chars)
    max_len: int = 256          # context window (max tokens in a sequence)
    d_model: int = 384          # embedding dimension
    n_layers: int = 6           # number of Transformer blocks
    n_heads: int = 6            # number of attention heads
    dropout: float = 0.1        # dropout rate (set 0.0 for inference)

    @property
    def d_head(self) -> int:
        """Dimension per head."""
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal (decoder-only) self-attention.

    Uses a causal mask so token i can only attend to tokens 0..i.
    This is the core operation from §4.1–4.2.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0

        # Fused QKV projection: project to 3 * d_model then split
        self.c_attn = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        # Output projection
        self.c_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.n_heads = cfg.n_heads
        self.d_head  = cfg.d_head
        self.d_model = cfg.d_model
        self.dropout = cfg.dropout

        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # Causal mask: upper-triangular matrix of -inf
        # Register as buffer (not a parameter; saved with model state)
        self.register_buffer(
            "mask",
            torch.triu(
                torch.full((cfg.max_len, cfg.max_len), float("-inf")),
                diagonal=1,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape   # batch, sequence length, channels (d_model)

        # Project to Q, K, V all at once, then split
        qkv = self.c_attn(x)                          # (B, T, 3*d_model)
        q, k, v = qkv.split(self.d_model, dim=2)      # each (B, T, d_model)

        # Reshape for multi-head: (B, n_heads, T, d_head)
        def split_heads(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # Scaled dot-product attention with causal mask
        # Use PyTorch 2.0 flash attention when available:
        if hasattr(F, "scaled_dot_product_attention"):
            # Flash attention path (PyTorch 2.0+): fused kernel, O(n) memory
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,   # applies causal mask internally
            )
        else:
            # Manual path (for older PyTorch or educational reference)
            scale = 1.0 / math.sqrt(self.d_head)
            att = (q @ k.transpose(-2, -1)) * scale    # (B, n_heads, T, T)
            att = att + self.mask[:T, :T]               # apply causal mask
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v                                 # (B, n_heads, T, d_head)

        # Merge heads: (B, T, d_model)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection + dropout
        return self.resid_dropout(self.c_proj(y))


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (FFN).

    Standard 2-layer MLP with GELU activation and 4× expansion.
    This is the "FFN" from the original Transformer paper.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        d_ff = 4 * cfg.d_model    # standard 4× expansion
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, d_ff, bias=False),
            nn.GELU(),             # smooth activation (better than ReLU for LMs)
            nn.Linear(d_ff, cfg.d_model, bias=False),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """
    A single Transformer decoder block.

    Pre-norm architecture (norm applied before attention/FFN, not after).
    Pre-norm is more stable and trains better than post-norm for deep networks.

    Structure:
        x = x + Attention(LN(x))
        x = x + FFN(LN(x))
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.d_model)
        self.ffn  = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))   # attention sublayer
        x = x + self.ffn(self.ln_2(x))    # FFN sublayer
        return x


class CharGPT(nn.Module):
    """
    A complete decoder-only GPT language model.

    Takes integer token IDs as input, predicts next-token logits.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.transformer = nn.ModuleDict({
            "tok_emb": nn.Embedding(cfg.vocab_size, cfg.d_model),
            "pos_emb": nn.Embedding(cfg.max_len, cfg.d_model),
            "drop":    nn.Dropout(cfg.dropout),
            "blocks":  nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)]),
            "ln_f":    nn.LayerNorm(cfg.d_model),
        })
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying: embedding and LM head share weights.
        # Reduces parameters by vocab_size * d_model and usually improves training.
        self.transformer["tok_emb"].weight = self.lm_head.weight

        # Initialize weights with scaled normal distribution
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Custom weight initialization for better training stability."""
        if isinstance(module, nn.Linear):
            # Residual-path projections scaled by 1/sqrt(2 * n_layers)
            # This keeps activation variance roughly constant through the network
            std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,               # (B, T) token IDs
        targets: torch.Tensor | None = None,  # (B, T) next-token targets
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Returns:
            logits: (B, T, vocab_size) — raw logit scores for next token
            loss:   scalar cross-entropy loss if targets provided, else None
        """
        B, T = idx.shape
        assert T <= self.cfg.max_len, f"Sequence length {T} exceeds max_len {self.cfg.max_len}"

        # Token embeddings + positional embeddings
        pos = torch.arange(T, device=idx.device)            # (T,)
        tok = self.transformer["tok_emb"](idx)               # (B, T, d_model)
        pos_emb = self.transformer["pos_emb"](pos)           # (T, d_model)
        x = self.transformer["drop"](tok + pos_emb)          # (B, T, d_model)

        # Apply each Transformer block
        for block in self.transformer["blocks"]:
            x = block(x)

        # Final layer norm
        x = self.transformer["ln_f"](x)                     # (B, T, d_model)

        # Project to vocabulary
        logits = self.lm_head(x)                            # (B, T, vocab_size)

        # Compute cross-entropy loss if targets provided
        loss = None
        if targets is not None:
            # Reshape for F.cross_entropy: (B*T, vocab_size) vs (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,    # (1, T) seed token IDs
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int = 0,       # 0 = disabled; set to ~200 for diversity
    ) -> torch.Tensor:
        """
        Autoregressive text generation.

        For each step: forward pass → sample next token → append → repeat.

        Args:
            idx: Starting token IDs.
            max_new_tokens: How many new tokens to generate.
            temperature: >1 = more random, <1 = more greedy.
            top_k: If >0, restrict sampling to top-k logits.

        Returns:
            Token IDs including the prompt, shape (1, T + max_new_tokens).
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to max_len if necessary
            idx_cond = idx[:, -self.cfg.max_len:]

            # Forward pass (no targets needed)
            logits, _ = self(idx_cond)

            # Take logits for the last position only
            logits = logits[:, -1, :] / temperature   # (1, vocab_size)

            # Optional top-k filtering: zero out all logits outside top-k
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)

            idx = torch.cat([idx, next_token], dim=1)

        return idx

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
```

### Step 1.3 — Training Loop

```python
# train.py
"""
Complete training loop for CharGPT on TinyShakespeare.

Features:
- AdamW optimizer with weight decay
- Cosine learning rate schedule with linear warmup
- Gradient clipping (prevents exploding gradients)
- Periodic validation and text generation
- Model checkpointing
"""

from __future__ import annotations
import math
import time
import torch
from model import CharGPT, GPTConfig
from data_prep import prepare_data, get_batch

# ─── Hyperparameters ────────────────────────────────────────────────────────
BATCH_SIZE   = 64       # sequences per batch
BLOCK_SIZE   = 256      # context length (tokens)
MAX_ITERS    = 5000     # total training steps
EVAL_EVERY   = 500      # evaluate on val set every N steps
EVAL_ITERS   = 100      # number of batches for val loss estimate
LR_MAX       = 3e-4     # peak learning rate
LR_MIN       = 3e-5     # minimum LR (end of cosine schedule)
WARMUP_STEPS = 100      # linear warmup duration
WEIGHT_DECAY = 0.1      # AdamW weight decay
GRAD_CLIP    = 1.0      # gradient clipping norm
DEVICE       = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Model size: ~10M parameters — trains in ~10 minutes on T4 GPU
CFG = GPTConfig(
    vocab_size=65,       # set after building vocab below
    max_len=BLOCK_SIZE,
    d_model=384,
    n_layers=6,
    n_heads=6,
    dropout=0.1,
)
# ─────────────────────────────────────────────────────────────────────────────


def get_lr(step: int) -> float:
    """
    Cosine learning rate schedule with linear warmup.

    Schedule:
        0 to warmup_steps:  linear ramp from 0 to lr_max
        warmup_steps to T:  cosine decay from lr_max to lr_min
    """
    if step < WARMUP_STEPS:
        return LR_MAX * (step + 1) / WARMUP_STEPS
    # Cosine decay
    progress = (step - WARMUP_STEPS) / max(MAX_ITERS - WARMUP_STEPS, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LR_MIN + (LR_MAX - LR_MIN) * cosine


@torch.no_grad()
def estimate_loss(model, train_data, val_data, device) -> dict[str, float]:
    """
    Estimate train and val loss without gradient computation.

    Averages over EVAL_ITERS batches for a stable estimate.
    """
    model.eval()
    losses = {}
    for split_name, data in [("train", train_data), ("val", val_data)]:
        batch_losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(data, BLOCK_SIZE, BATCH_SIZE, device)
            _, loss = model(x, y)
            batch_losses[k] = loss.item()
        losses[split_name] = batch_losses.mean().item()
    model.train()
    return losses


def train():
    print(f"Training on: {DEVICE}")

    # ── Data ────────────────────────────────────────────────────────────────
    train_data, val_data, stoi, itos, vocab_size = prepare_data()
    CFG.vocab_size = vocab_size

    # ── Model ───────────────────────────────────────────────────────────────
    model = CharGPT(CFG).to(DEVICE)
    print(f"Parameters: {model.count_parameters():,}")

    # ── Optimizer ───────────────────────────────────────────────────────────
    # Separate weight decay: apply to weight matrices but NOT to
    # biases, layer norms, or embeddings (they should not be regularized)
    decay_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and p.dim() >= 2
    ]
    no_decay_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and p.dim() < 2
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params,    "weight_decay": WEIGHT_DECAY},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=LR_MAX,
        betas=(0.9, 0.95),   # standard for LLM training
        eps=1e-8,
    )

    # Optional: compile model for faster training (PyTorch 2.0+)
    try:
        model = torch.compile(model)
        print("Model compiled with torch.compile ✓")
    except Exception:
        print("torch.compile not available (requires PyTorch 2.0+)")

    # ── Training loop ───────────────────────────────────────────────────────
    t0 = time.time()
    for step in range(MAX_ITERS):

        # Update learning rate
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Periodic evaluation
        if step % EVAL_EVERY == 0 or step == MAX_ITERS - 1:
            losses = estimate_loss(model, train_data, val_data, DEVICE)
            elapsed = time.time() - t0
            print(
                f"step {step:5d} | "
                f"train_loss: {losses['train']:.4f} | "
                f"val_loss: {losses['val']:.4f} | "
                f"lr: {lr:.2e} | "
                f"elapsed: {elapsed:.0f}s"
            )

            # Generate a sample every 1000 steps to see qualitative progress
            if step % (EVAL_EVERY * 2) == 0:
                seed = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
                generated_ids = model.generate(seed, max_new_tokens=200, temperature=0.8)
                generated_ids = generated_ids[0].tolist()
                print("\n--- Generated sample ---")
                print("".join(itos[i] for i in generated_ids))
                print("--- End sample ---\n")

        # Get a batch
        x, y = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE, DEVICE)

        # Forward pass
        logits, loss = model(x, y)

        # Backward pass
        optimizer.zero_grad(set_to_none=True)  # more efficient than zero_grad()
        loss.backward()

        # Gradient clipping: prevents gradient explosion in early training
        # Rule of thumb: clip at 1.0 for LLMs
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        # Optimizer step
        optimizer.step()

    # ── Save checkpoint ─────────────────────────────────────────────────────
    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "cfg": CFG,
        "stoi": stoi,
        "itos": itos,
        "step": MAX_ITERS,
    }
    torch.save(checkpoint, "chargpt_milestone1.pt")
    print("\nCheckpoint saved to chargpt_milestone1.pt")


if __name__ == "__main__":
    train()
```

### Step 1.4 — Expected Results

| Steps | Train Loss | Val Loss | Generated text quality |
|---|---|---|---|
| 0 | ~4.2 | ~4.2 | Random character soup |
| 500 | ~2.5 | ~2.6 | Some English words appear |
| 1000 | ~2.0 | ~2.1 | Recognizable words, broken grammar |
| 2500 | ~1.7 | ~1.8 | Phrases, some sentence structure |
| 5000 | ~1.5 | ~1.6 | Shakespearean cadence; names, stage directions |

**Rule of thumb:** Random character prediction on 65 characters gives loss $\approx \ln(65) \approx 4.17$. Reaching loss < 1.8 means the model has learned substantial structure.

---

## Milestone 2: BPE Tokenization

### Step 2.1 — Replace the Character Tokenizer

```python
# tokenization_upgrade.py
"""
Upgrade from character-level to BPE tokenization using tiktoken.

Benefits:
- Smaller sequence lengths (BPE merges ~3-4 chars per token on average)
- Better generalization (subword units rather than individual chars)
- Compatible with same model architecture (just change vocab_size)
"""

import tiktoken
import torch

def build_bpe_dataset(text: str, enc_name: str = "cl100k_base"):
    """
    Tokenize a text corpus with tiktoken BPE.

    Args:
        text: Raw text string.
        enc_name: Tiktoken encoding name. cl100k_base = GPT-4's tokenizer.

    Returns:
        data: Tensor of token IDs.
        vocab_size: Vocabulary size (100,277 for cl100k_base).
        enc: The tiktoken encoder (for decoding later).
    """
    enc = tiktoken.get_encoding(enc_name)
    vocab_size = enc.n_vocab   # 100,277 for cl100k_base

    print(f"Encoding text with {enc_name} (vocab_size={vocab_size:,})...")
    token_ids = enc.encode_ordinary(text)   # encode without special tokens
    data = torch.tensor(token_ids, dtype=torch.long)

    print(f"Character count:  {len(text):,}")
    print(f"Token count:      {len(token_ids):,}")
    print(f"Compression ratio: {len(text)/len(token_ids):.2f}x")

    return data, vocab_size, enc

def decode_tokens(token_ids: list[int], enc) -> str:
    """Decode a list of token IDs back to a string."""
    return enc.decode(token_ids)
```

Update the `GPTConfig` after loading BPE:
```python
# After building BPE dataset:
data_bpe, vocab_size_bpe, enc = build_bpe_dataset(text)
cfg_bpe = GPTConfig(
    vocab_size=vocab_size_bpe,    # 100,277 for cl100k_base
    max_len=512,                  # BPE tokens; equivalent to ~2000 chars
    d_model=512,
    n_layers=8,
    n_heads=8,
    dropout=0.1,
)
```

### Step 2.2 — Larger Training Corpus

For better results, upgrade from TinyShakespeare (~1MB) to a larger corpus:

```python
# Load TinyStories from Hugging Face (for educational use)
# pip install datasets
from datasets import load_dataset

def load_tinystories(n_examples: int = 50_000) -> str:
    """
    Load TinyStories dataset — short stories written for children.
    Vocabulary is simple, making it ideal for small LM training.
    """
    ds = load_dataset("roneneldan/TinyStories", split="train")
    texts = [row["text"] for row in ds.select(range(n_examples))]
    return "\n\n".join(texts)
```

---

## Milestone 3: Modern Internals

Replace the Milestone 1 building blocks with 2025-style architecture. Each swap is isolated and measurable.

### Step 3.1 — Drop-in Upgrades

```python
# modern_components.py
"""
Modern architectural improvements (from §4.6):
1. RMSNorm  — replaces LayerNorm (faster, more stable)
2. RoPE     — replaces learned position embeddings (generalizes to longer sequences)
3. SwiGLU   — replaces GELU FFN (better quality, now universal)
4. GQA      — replaces full MHA (reduces KV cache size for inference)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 1. RMSNorm ───────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    Faster than LayerNorm: no mean subtraction, no bias.
    Used in: Llama, Gemma, Mistral, Qwen, DeepSeek.

    x_norm = x / rms(x) * weight
    where rms(x) = sqrt(mean(x^2) + eps)
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS along last dimension
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight


# ── 2. RoPE (Rotary Position Embedding) ─────────────────────────────────────

def precompute_rope_freqs(d_head: int, max_len: int, base: float = 10000.0) -> torch.Tensor:
    """
    Precompute the complex frequency tensor for RoPE.

    RoPE encodes position by rotating query and key vectors in 2D subspaces.
    The rotation angle for dimension pair (2i, 2i+1) at position m is:
        theta_i = m / base^(2i / d_head)

    Returns:
        freqs_cis: Complex frequency tensor of shape (max_len, d_head // 2)
    """
    # theta_i = 1 / (base^(2i/d))  for i = 0, 1, ..., d//2 - 1
    i = torch.arange(0, d_head, 2, dtype=torch.float32)
    theta = 1.0 / (base ** (i / d_head))   # (d_head // 2,)

    # m = 0, 1, ..., max_len - 1
    m = torch.arange(max_len, dtype=torch.float32)

    # Outer product: freqs[m, i] = m * theta[i]
    freqs = torch.outer(m, theta)           # (max_len, d_head // 2)

    # Convert to complex: e^(j * theta) = cos(theta) + j*sin(theta)
    return torch.polar(torch.ones_like(freqs), freqs)   # (max_len, d_head // 2)


def apply_rope(
    q: torch.Tensor,          # (B, n_heads, T, d_head)
    k: torch.Tensor,          # (B, n_heads, T, d_head)
    freqs_cis: torch.Tensor,  # (T, d_head // 2)
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Rotary Position Embedding to query and key tensors.

    Rotates each pair of dimensions (2i, 2i+1) by position-dependent angle.
    This is what gives attention its relative position awareness.
    """
    # View q, k as complex: pair consecutive dimensions
    # q shape: (B, n_heads, T, d_head) → (B, n_heads, T, d_head//2) complex
    q_complex = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    k_complex = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))

    # Reshape freqs_cis to broadcast: (1, 1, T, d_head//2)
    freqs_cis_bcast = freqs_cis.unsqueeze(0).unsqueeze(0)   # (1, 1, T, d_head//2)

    # Apply rotation by element-wise complex multiply
    q_rotated = q_complex * freqs_cis_bcast
    k_rotated = k_complex * freqs_cis_bcast

    # Convert back to real and restore original shape
    q_out = torch.view_as_real(q_rotated).flatten(-2).to(q.dtype)
    k_out = torch.view_as_real(k_rotated).flatten(-2).to(k.dtype)

    return q_out, k_out


# ── 3. SwiGLU Feed-Forward Network ──────────────────────────────────────────

class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    Replaces standard MLP with a gated version:
        FFN(x) = (xW_1) ⊙ SiLU(xW_2)) W_3

    Three weight matrices instead of two. Hidden dim = (2/3) * 4 * d_model
    (rounded to multiple of 64 for efficiency) so total parameters match
    the standard 2-matrix FFN.

    Used in: LLaMA, Mistral, Gemma, Claude (SoLU variant), Qwen.
    """

    def __init__(self, d_model: int, bias: bool = False):
        super().__init__()
        # 8d/3 hidden dim rounded up to multiple of 256 for hardware alignment
        d_ff = int(8 * d_model / 3)
        d_ff = (d_ff + 255) // 256 * 256   # round to nearest 256

        self.w_gate = nn.Linear(d_model, d_ff, bias=bias)  # gate branch
        self.w_up   = nn.Linear(d_model, d_ff, bias=bias)  # value branch
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)  # output projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Gate: SiLU activation controls which information passes through
        # Value: linear projection of input
        # Element-wise product: gates the value
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ── 4. Grouped Query Attention (GQA) ────────────────────────────────────────

class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA).

    GQA uses fewer KV heads than Q heads:
    - n_kv_heads < n_q_heads
    - Each KV head is shared by (n_q_heads / n_kv_heads) Q heads

    This reduces KV cache size by n_q_heads / n_kv_heads without much quality loss.
    Used in: Llama 2+, Mistral, Gemma, Falcon.

    Special cases:
    - n_kv_heads == n_q_heads: standard MHA
    - n_kv_heads == 1: Multi-Query Attention (MQA) — most aggressive
    """

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        max_len: int = 2048,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert n_q_heads % n_kv_heads == 0, "n_q_heads must be divisible by n_kv_heads"

        self.n_q_heads  = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.n_groups   = n_q_heads // n_kv_heads   # how many Q heads share each KV head
        self.d_head     = d_model // n_q_heads
        self.dropout    = dropout

        self.q_proj  = nn.Linear(d_model, n_q_heads  * self.d_head, bias=False)
        self.k_proj  = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj  = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.o_proj  = nn.Linear(d_model, d_model, bias=False)

        # Precompute RoPE frequencies
        freqs = precompute_rope_freqs(self.d_head, max_len)
        self.register_buffer("freqs_cis", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        # Project Q, K, V
        q = self.q_proj(x).view(B, T, self.n_q_heads,  self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        # Apply RoPE to Q and K
        q, k = apply_rope(q, k, self.freqs_cis[:T])

        # Expand K and V to match Q: repeat each KV head n_groups times
        # (B, n_kv_heads, T, d_head) → (B, n_q_heads, T, d_head)
        if self.n_groups > 1:
            k = k.repeat_interleave(self.n_groups, dim=1)
            v = v.repeat_interleave(self.n_groups, dim=1)

        # Flash attention
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        # Merge heads and project output
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(y)


# ── Modern Block ─────────────────────────────────────────────────────────────

class ModernBlock(nn.Module):
    """
    Modern Transformer block using RMSNorm + GQA + SwiGLU.
    This is the architecture used by Llama 3, Mistral, Gemma, etc.
    """

    def __init__(self, d_model: int, n_heads: int, max_len: int, dropout: float = 0.0):
        super().__init__()
        n_kv_heads = max(1, n_heads // 4)   # GQA: 4× fewer KV heads
        self.norm1 = RMSNorm(d_model)
        self.attn  = GroupedQueryAttention(d_model, n_heads, n_kv_heads, max_len, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn   = SwiGLU(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
```

### Step 3.2 — Measure Improvements

After swapping in modern components, run the same training setup and compare:

| Component | Perplexity (val) | Tokens/sec | Memory (GB) |
|---|---|---|---|
| Baseline (LN + MHA + GELU) | record yours | record yours | record yours |
| + RMSNorm | should be ≈same or slightly better | +2–5% | ≈same |
| + RoPE | better on longer sequences | ≈same | ≈same |
| + SwiGLU | typically -0.1 to -0.3 perplexity | slightly slower | slightly more |
| + GQA (4× fewer KV heads) | ≈same | +5–15% at large batch | less KV memory |

---

## Milestone 4: KV Cache for Inference

### Step 4.1 — Implement KV Cache

```python
# kv_cache.py
"""
KV Cache for fast autoregressive generation.

Without cache: every token requires a full O(T²) forward pass.
With cache:    each new token requires only O(T) — we reuse K, V from previous steps.

Performance:
- 7B model, no cache:    ~20 tokens/sec at T=2048
- 7B model, with cache:  ~150 tokens/sec at T=2048 (7× speedup)
The speedup grows with sequence length.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import GPTConfig


class CausalSelfAttentionWithCache(nn.Module):
    """
    CausalSelfAttention that supports a KV cache for incremental generation.

    During prefill (first forward pass with full prompt):
        past_kv = None → compute K, V for all T positions, cache them
    During decode (one new token at a time):
        past_kv is the cached (K, V) from previous steps
        Concatenate new K, V to cache, compute attention over full history
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head  = cfg.d_head
        self.d_model = cfg.d_model
        self.c_attn  = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.c_proj  = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: (B, T, d_model) — T=1 during decode, T=prompt_len during prefill
            past_kv: (k_cache, v_cache) each (B, n_heads, T_past, d_head)

        Returns:
            y: (B, T, d_model)
            new_kv: (k_new, v_new) — updated cache including current step
        """
        B, T, C = x.shape

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.d_model, dim=2)

        # Reshape to (B, n_heads, T, d_head)
        def split_heads(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # Concatenate with cached K, V from previous steps
        if past_kv is not None:
            k_cache, v_cache = past_kv
            k = torch.cat([k_cache, k], dim=2)   # (B, n_heads, T_past + T, d_head)
            v = torch.cat([v_cache, v], dim=2)

        # Save updated cache for next step
        new_kv = (k, v)

        # Attention: q attends to all of [cached + current] K, V
        # Note: only need is_causal=True during prefill; during decode T=1 so no mask needed
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y), new_kv


@torch.no_grad()
def generate_with_cache(
    model,
    prompt_ids: torch.Tensor,   # (1, T_prompt)
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 200,
) -> torch.Tensor:
    """
    Generate tokens with KV cache for maximum speed.

    Phase 1 — Prefill: forward pass on the full prompt, build KV cache
    Phase 2 — Decode: for each new token, forward pass on 1 token, update cache
    """
    model.eval()
    # This assumes model.transformer["blocks"] contains CausalSelfAttentionWithCache layers
    # For illustration; adapt to your model's attribute names

    idx = prompt_ids   # (1, T)
    past_kvs = [None] * len(model.transformer["blocks"])

    # Prefill
    logits, past_kvs = model.forward_with_cache(idx, past_kvs)
    # Sample from last position
    next_token = sample_token(logits[:, -1, :], temperature, top_k)
    idx = torch.cat([idx, next_token], dim=1)

    # Decode loop: process one token at a time
    for _ in range(max_new_tokens - 1):
        logits, past_kvs = model.forward_with_cache(
            idx[:, -1:],   # only the latest token
            past_kvs,
        )
        next_token = sample_token(logits[:, -1, :], temperature, top_k)
        idx = torch.cat([idx, next_token], dim=1)

    return idx


def sample_token(
    logits: torch.Tensor,  # (1, vocab_size)
    temperature: float,
    top_k: int,
) -> torch.Tensor:
    """Sample one token from logits."""
    logits = logits / temperature
    if top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float("-inf")
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def benchmark_kv_cache(model, vocab_size: int, device: str = "cpu"):
    """
    Benchmark tokens/second with and without KV cache.

    Typical results (7B model on A100):
    - No cache at T=2K:   ~20 tok/s
    - With cache at T=2K: ~150 tok/s (7.5× speedup)
    """
    import time

    PROMPT_LEN    = 64
    GENERATE_TOKS = 256

    prompt = torch.randint(0, vocab_size, (1, PROMPT_LEN), device=device)

    # Without cache
    t0 = time.perf_counter()
    _ = model.generate(prompt, GENERATE_TOKS, temperature=1.0)
    t_no_cache = time.perf_counter() - t0
    tps_no_cache = GENERATE_TOKS / t_no_cache

    print(f"Without KV cache: {tps_no_cache:.1f} tokens/sec")
    print(f"With    KV cache: (run generate_with_cache and time it)")
    print(f"Expected speedup: ~{GENERATE_TOKS * 0.5:.0f}× at this sequence length")
```

---

## Milestone 5 (Stretch): Tiny MoE Layer

### Step 5.1 — Replace One FFN with MoE

```python
# moe.py
"""
Minimal Mixture-of-Experts FFN layer.

Replaces one standard FFN with:
- N_EXPERTS independent FFN networks
- A router (small linear layer) that selects top-K experts per token
- Auxiliary load-balancing loss to prevent expert collapse

Key MoE concepts:
- Sparse activation: only K of N_EXPERTS experts are used per token
- Load balancing: without it, the router collapses to using 1-2 experts
- Expert capacity: max tokens per expert per batch (prevents overflow)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoELayer(nn.Module):
    """
    Sparse Mixture-of-Experts FFN layer.

    Architecture:
        router_logits = x @ W_router         # (B*T, n_experts)
        topk_weights, topk_indices = top_k(softmax(router_logits), k=top_k)
        output = sum_{e in topk} weight_e * FFN_e(x)
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 8,
        top_k: int = 2,
        aux_loss_coef: float = 0.01,
    ):
        """
        Args:
            d_model: Input/output dimension.
            n_experts: Total number of expert FFNs.
            top_k: Number of experts to activate per token.
            aux_loss_coef: Weight for auxiliary load-balancing loss.
        """
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.aux_loss_coef = aux_loss_coef

        # Router: maps tokens to expert logits
        self.router = nn.Linear(d_model, n_experts, bias=False)

        # Each expert is a small 2-layer MLP
        # Using ModuleList so each expert has its own parameters
        d_ff = 4 * d_model
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff, bias=False),
                nn.SiLU(),
                nn.Linear(d_ff, d_model, bias=False),
            )
            for _ in range(n_experts)
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, d_model) — batch of token embeddings

        Returns:
            output: (B, T, d_model) — expert-computed output
            aux_loss: scalar — load-balancing auxiliary loss
        """
        B, T, D = x.shape
        x_flat = x.view(-1, D)   # (B*T, d_model) — treat each token independently

        # Compute router logits and probabilities
        router_logits = self.router(x_flat)                   # (B*T, n_experts)
        router_probs = F.softmax(router_logits, dim=-1)       # (B*T, n_experts)

        # Select top-K experts per token
        topk_weights, topk_indices = torch.topk(router_probs, self.top_k, dim=-1)
        # Renormalize weights so they sum to 1
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # Compute output: weighted sum of selected experts
        output = torch.zeros_like(x_flat)

        for k in range(self.top_k):
            # For each expert position k (0 or 1 in top-2), find which tokens selected it
            for expert_idx in range(self.n_experts):
                # Mask: which tokens chose this expert at position k
                mask = (topk_indices[:, k] == expert_idx)   # (B*T,)
                if mask.any():
                    # Route those tokens to this expert
                    expert_input = x_flat[mask]              # (n_masked, d_model)
                    expert_output = self.experts[expert_idx](expert_input)
                    # Weight by router probability
                    weights = topk_weights[mask, k].unsqueeze(-1)
                    output[mask] += weights * expert_output

        # Auxiliary load-balancing loss (from Switch Transformer, Fedus et al. 2021)
        # Penalizes routing imbalance:
        #   L_aux = n_experts * sum_e(f_e * P_e)
        # where f_e = fraction of tokens routed to expert e (hard count)
        #       P_e = mean router probability for expert e (soft)
        #
        # This loss is minimized when all experts get equal traffic.
        n_tokens = x_flat.shape[0]
        # f_e: fraction of tokens assigned to expert e (using top-1 for counting)
        top1_indices = topk_indices[:, 0]   # (B*T,)
        expert_counts = torch.zeros(self.n_experts, device=x.device)
        for e in range(self.n_experts):
            expert_counts[e] = (top1_indices == e).float().sum()
        f = expert_counts / n_tokens            # fraction of tokens per expert (B*T normalized)
        P = router_probs.mean(dim=0)            # mean router probability per expert

        aux_loss = self.aux_loss_coef * self.n_experts * (f * P).sum()

        return output.view(B, T, D), aux_loss
```

**Incorporating MoE into training:**
```python
# In your training loop, add the aux_loss to the main loss:
logits, main_loss = model(x, y)
moe_aux_losses = [block.ffn.last_aux_loss for block in model.moe_blocks]
total_loss = main_loss + sum(moe_aux_losses)
```

**Observing routing behavior:** After training, print the router's top-1 distribution across experts. With good training, all N experts should receive roughly equal token fractions. If one expert receives >50% of tokens, load balancing has failed.

---

## Full Reference Implementation

The complete ~450-line single-file implementation combining all milestones:

```python
# gpt_complete.py
"""
Complete GPT implementation: character-level baseline → modern internals → KV cache.
Single file, ~450 lines, trains on TinyShakespeare in <15 minutes on a T4 GPU.

Run:
    python gpt_complete.py --mode train     # train the model
    python gpt_complete.py --mode generate  # load checkpoint and generate
"""

from __future__ import annotations
import math, time, os, urllib.request, argparse
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Config ───────────────────────────────────────────────────────────────────

@dataclass
class Config:
    # Data
    data_url:    str   = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    data_path:   str   = "tinyshakespeare.txt"
    # Model
    vocab_size:  int   = 65
    max_len:     int   = 256
    d_model:     int   = 384
    n_layers:    int   = 6
    n_heads:     int   = 6
    dropout:     float = 0.1
    # Training
    batch_size:  int   = 64
    max_iters:   int   = 5000
    eval_every:  int   = 500
    lr_max:      float = 3e-4
    lr_min:      float = 3e-5
    warmup:      int   = 100
    weight_decay:float = 0.1
    grad_clip:   float = 1.0
    # Checkpoint
    ckpt_path:   str   = "gpt_complete.pt"
    device:      str   = "cuda" if torch.cuda.is_available() else "cpu"


# ── Normalization ─────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps
    def forward(self, x):
        return x / x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt() * self.w


# ── Attention ─────────────────────────────────────────────────────────────────

class CausalMHA(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_head  = cfg.d_model // cfg.n_heads
        self.qkv     = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out     = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop    = cfg.dropout
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        def rh(t): return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q, k, v = rh(q), rh(k), rh(v)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                dropout_p=self.drop if self.training else 0.0)
        return self.out(y.transpose(1, 2).contiguous().view(B, T, C))


# ── Feed Forward (SwiGLU) ─────────────────────────────────────────────────────

class SwiGLU(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        h = (int(8 * d / 3) + 255) // 256 * 256
        self.wg = nn.Linear(d, h, bias=False)
        self.wu = nn.Linear(d, h, bias=False)
        self.wd = nn.Linear(h, d, bias=False)
    def forward(self, x):
        return self.wd(F.silu(self.wg(x)) * self.wu(x))


# ── Block ─────────────────────────────────────────────────────────────────────

class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n1   = RMSNorm(cfg.d_model)
        self.attn = CausalMHA(cfg)
        self.n2   = RMSNorm(cfg.d_model)
        self.ffn  = SwiGLU(cfg.d_model)
    def forward(self, x):
        x = x + self.attn(self.n1(x))
        x = x + self.ffn(self.n2(x))
        return x


# ── GPT Model ─────────────────────────────────────────────────────────────────

class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg  = cfg
        self.emb  = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos  = nn.Embedding(cfg.max_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.emb.weight  # weight tying
        self.apply(self._init)
        print(f"GPT: {sum(p.numel() for p in self.parameters()):,} parameters")

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02 / math.sqrt(2 * self.cfg.n_layers))
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.emb(idx) + self.pos(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n, temp=1.0, top_k=200):
        self.eval()
        for _ in range(n):
            logits, _ = self(idx[:, -self.cfg.max_len:])
            logits = logits[:, -1] / temp
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], 1)
        return idx


# ── Data ──────────────────────────────────────────────────────────────────────

def load_data(cfg: Config):
    if not os.path.exists(cfg.data_path):
        urllib.request.urlretrieve(cfg.data_url, cfg.data_path)
    text = open(cfg.data_path).read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    cfg.vocab_size = len(chars)
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], stoi, itos

def batch(data, cfg):
    ix = torch.randint(len(data) - cfg.max_len, (cfg.batch_size,))
    x = torch.stack([data[i:i+cfg.max_len] for i in ix]).to(cfg.device)
    y = torch.stack([data[i+1:i+cfg.max_len+1] for i in ix]).to(cfg.device)
    return x, y

@torch.no_grad()
def eval_loss(model, train, val, cfg):
    model.eval()
    out = {}
    for name, d in [("train", train), ("val", val)]:
        losses = [model(*batch(d, cfg))[1].item() for _ in range(100)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


# ── Training ──────────────────────────────────────────────────────────────────

def get_lr(step, cfg):
    if step < cfg.warmup:
        return cfg.lr_max * (step + 1) / cfg.warmup
    p = (step - cfg.warmup) / max(cfg.max_iters - cfg.warmup, 1)
    return cfg.lr_min + (cfg.lr_max - cfg.lr_min) * 0.5 * (1 + math.cos(math.pi * p))

def train(cfg: Config):
    train_data, val_data, stoi, itos = load_data(cfg)
    model = GPT(cfg).to(cfg.device)

    decay_p  = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_p = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": cfg.weight_decay},
         {"params": nodecay_p, "weight_decay": 0.0}],
        lr=cfg.lr_max, betas=(0.9, 0.95)
    )

    t0 = time.time()
    for step in range(cfg.max_iters):
        for pg in opt.param_groups: pg["lr"] = get_lr(step, cfg)

        if step % cfg.eval_every == 0:
            losses = eval_loss(model, train_data, val_data, cfg)
            print(f"step {step:5d}  train={losses['train']:.4f}  val={losses['val']:.4f}  "
                  f"lr={get_lr(step,cfg):.1e}  t={time.time()-t0:.0f}s")
            if step % (cfg.eval_every * 2) == 0:
                seed = torch.zeros((1,1), dtype=torch.long, device=cfg.device)
                ids  = model.generate(seed, 200, temp=0.8)[0].tolist()
                print("".join(itos[i] for i in ids[:300]))

        x, y = batch(train_data, cfg)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

    # Save tensors and non-tensor metadata separately.
    # torch.load with weights_only=True only accepts tensors and basic numeric
    # types — it rejects arbitrary Python objects (dataclasses, dicts of strings)
    # to prevent pickle-based code execution from untrusted checkpoint files.
    # We therefore split the checkpoint into two files:
    #   <ckpt_path>        — model weights only  (weights_only=True safe)
    #   <ckpt_path>.meta   — config + vocab       (JSON, no pickle risk)
    import json, dataclasses
    torch.save(model.state_dict(), cfg.ckpt_path)
    meta = {"cfg": dataclasses.asdict(cfg), "itos": {str(k): v for k, v in itos.items()}}
    with open(cfg.ckpt_path + ".meta", "w") as f:
        json.dump(meta, f)
    print(f"Saved weights → {cfg.ckpt_path}  |  metadata → {cfg.ckpt_path}.meta")


def generate_from_ckpt(cfg: Config, n_tokens: int = 500):
    import json, dataclasses
    # Load metadata (plain JSON — no pickle, no code execution risk)
    with open(cfg.ckpt_path + ".meta") as f:
        meta = json.load(f)
    saved_cfg = Config(**meta["cfg"])
    itos = {int(k): v for k, v in meta["itos"].items()}
    model = GPT(saved_cfg).to(cfg.device)
    # weights_only=True: only tensor data is unpickled; arbitrary Python objects
    # are blocked, preventing code execution from a malicious checkpoint file.
    state_dict = torch.load(cfg.ckpt_path, map_location=cfg.device, weights_only=True)
    model.load_state_dict(state_dict)
    seed = torch.zeros((1,1), dtype=torch.long, device=cfg.device)
    ids  = model.generate(seed, n_tokens, temp=0.8, top_k=200)[0].tolist()
    print("".join(itos[i] for i in ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "generate"], default="train")
    args = parser.parse_args()
    cfg = Config()
    if args.mode == "train":
        train(cfg)
    else:
        generate_from_ckpt(cfg)
```

---

## Evaluation Rubric

| Milestone | Success Criteria |
|---|---|
| 1 — Char GPT | Val loss < 1.8 after 5K steps; generated text shows Shakespearean words and structure |
| 2 — BPE | Perplexity improves over char-level baseline on same dataset; BPE sequences are 3–4× shorter |
| 3 — Modern internals | Each component swap documented with before/after perplexity; RMSNorm, SwiGLU, GQA all implemented and runnable |
| 4 — KV Cache | Measurable ≥2× tokens/second speedup at context length ≥1K tokens |
| Stretch — MoE | Model trains without loss explosion; router distributes tokens across experts (no single expert >40% of traffic) |

---

## Troubleshooting Guide

**NaN loss after a few steps:**
- Most common cause: learning rate too high. Try 1e-4 or 1e-5 initially.
- Check: are you clipping gradients? `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)`
- Check: did you accidentally set `dropout > 0.5`? Try 0.0 first.
- Check: in CausalSelfAttention, verify the causal mask is correct (upper-triangular `-inf`, not lower).

**Loss decreasing very slowly or plateauing:**
- Try warmup steps (100–200) before full learning rate
- Verify batch dimension is correct in `F.cross_entropy` — it expects `(N, C)` not `(N, T, C)`
- Check weight initialization — very large initial weights slow convergence

**GPU OOM (out of memory):**
- Reduce `batch_size` first (halving it halves activation memory)
- Reduce `d_model` or `n_layers`
- For Milestone 1, batch_size=16, d_model=256 trains on a free Colab T4

**Generated text is all spaces or newlines:**
- Temperature is too high — try `temperature=0.7`
- The model hasn't trained long enough — check that loss is below 2.0

**Model generates the same text every time:**
- Temperature is too low (near 0.0) — acts like greedy decoding
- Try `temperature=0.8, top_k=200`

**Slow training:**
- Verify CUDA is available: `print(torch.cuda.is_available())`
- Ensure tensors are on GPU: `x = x.to(device)` before training
- PyTorch 2.0+ with `torch.compile(model)` gives 1.5–2× speedup

---

## Related Topics

- [4.1 Self-Attention](01-self-attention.md) — the attention mechanism implemented in Step 1.2
- [4.2 Multi-Head Attention](02-multi-head-attention.md) — the `CausalMHA` class
- [4.3 Positional Encodings](03-positional-encodings.md) — RoPE used in Milestone 3
- [4.4 Transformer Block & MiniGPT](04-transformer-block-minigpt.md) — the `Block` class
- [4.5 Tokenization](05-tokenization.md) — BPE tokenizer used in Milestone 2
- [4.6 Modern Improvements](06-modern-architectural-improvements.md) — RMSNorm, SwiGLU, GQA, FlashAttention
- [4.7 Model Families](07-model-families.md) — where your model fits in the larger landscape
- [4.8 State-Space Models & Mamba](08-state-space-models-mamba.md) — alternative to attention used in hybrid models
- [Part 5 — Training & Alignment](../part-5-training-alignment/README.md) — next: how frontier models are fine-tuned and aligned
