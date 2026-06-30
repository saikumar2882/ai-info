# Part 3 Project — Train a CNN, Then Build a GPT Precursor

> [← Part 3 index](README.md) · [Course home](../../README.md)

**TL;DR.** Two-part capstone project bridging all of Part 3 and providing a direct on-ramp to Part 4. Part A: train a convolutional neural network on CIFAR-10 from scratch, applying every training technique from Part 3 (BatchNorm, dropout, LR schedule, data augmentation) and diagnosing overfitting visually. Part B: build a character-level language model evolving from a bigram baseline to an MLP language model — the exact architecture Karpathy's "Neural Networks: Zero to Hero" series uses to motivate the Transformer. By the end, you will have trained two real models and written every component from scratch.

---

## Learning Goals

After completing this project you will be able to:

1. Set up a full PyTorch training loop with proper train/val/test splits, logging, and checkpointing.
2. Apply BatchNorm, dropout, and cosine LR schedules and observe their effect on train vs. val loss curves.
3. Diagnose and fix overfitting, dead neurons, and gradient issues in a real training run.
4. Implement a character-level language model using an MLP over a fixed context window.
5. Understand exactly how an LM predicts the next token — the conceptual core of GPT.
6. Appreciate the limitations of the fixed-context MLP and understand what the Transformer solves.

---

## Prerequisites

- Completed (or read) sections 3.1–3.5: neurons/MLPs, backpropagation, training dynamics, CNNs, RNNs.
- PyTorch installed (`pip install torch torchvision`).
- A GPU is helpful for Part A (CIFAR-10) but not required; Part B runs on CPU in minutes.

---

## Part A — CNN Classifier on CIFAR-10

### A.1 Setup and Data

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
import math
import time

# ─── Reproducibility ───
torch.manual_seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ─── CIFAR-10 with data augmentation ───
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD  = (0.2470, 0.2435, 0.2616)

train_transform = T.Compose([
    T.RandomCrop(32, padding=4),          # Random translation augmentation
    T.RandomHorizontalFlip(),             # 50% chance of flip
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.ToTensor(),
    T.Normalize(CIFAR_MEAN, CIFAR_STD),
])

val_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(CIFAR_MEAN, CIFAR_STD),  # No augmentation at validation
])

# Download CIFAR-10 (~170MB, downloads once)
train_data = torchvision.datasets.CIFAR10("./data", train=True,  download=True,
                                           transform=train_transform)
val_data   = torchvision.datasets.CIFAR10("./data", train=False, download=True,
                                           transform=val_transform)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True,
                          num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_data,   batch_size=256, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f"Train samples: {len(train_data):,}  Val samples: {len(val_data):,}")
CLASSES = train_data.classes
print(f"Classes: {CLASSES}")
```

### A.2 Model Architecture

```python
# ─── Configurable CNN with all Part 3 techniques ───
class ConvBlock(nn.Module):
    """Conv → BatchNorm → ReLU → optional Dropout."""
    def __init__(self, c_in, c_out, kernel=3, stride=1, padding=1, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x): return self.block(x)


class ResidualBlock(nn.Module):
    """Mini ResNet block for CIFAR-10."""
    def __init__(self, channels, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)
        self.drop  = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)   # Skip connection


class CIFARCNN(nn.Module):
    """
    A modern CNN for CIFAR-10.
    Architecture:
      Conv(3→64) + ResBlock × 2 + Pool (32→16)
      Conv(64→128) + ResBlock × 2 + Pool (16→8)
      Conv(128→256) + ResBlock × 2 + GAP
      Linear(256→10)

    With BatchNorm + Dropout + Residual connections.
    Target: >90% validation accuracy.
    """
    def __init__(self, dropout=0.1):
        super().__init__()
        self.stage1 = nn.Sequential(
            ConvBlock(3, 64),
            ResidualBlock(64, dropout=dropout),
            ResidualBlock(64, dropout=dropout),
            nn.MaxPool2d(2),                    # 32 → 16
        )
        self.stage2 = nn.Sequential(
            ConvBlock(64, 128),
            ResidualBlock(128, dropout=dropout),
            ResidualBlock(128, dropout=dropout),
            nn.MaxPool2d(2),                    # 16 → 8
        )
        self.stage3 = nn.Sequential(
            ConvBlock(128, 256),
            ResidualBlock(256, dropout=dropout),
            ResidualBlock(256, dropout=dropout),
            nn.AdaptiveAvgPool2d(1),            # Global Average Pool → (B, 256, 1, 1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256, 10),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.classifier(x)


model = CIFARCNN(dropout=0.1).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
print(f"\nCIFARCNN: {total_params:,} parameters")

# Quick sanity check
with torch.no_grad():
    dummy = torch.randn(4, 3, 32, 32).to(DEVICE)
    out = model(dummy)
    print(f"Output shape: {out.shape}  (should be [4, 10])")
```

### A.3 Training Loop

```python
# ─── Optimizer + Schedule ───
NUM_EPOCHS  = 100
WARMUP_STEPS = 500

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.95),
    weight_decay=0.05,
)

steps_per_epoch = len(train_loader)
total_steps = NUM_EPOCHS * steps_per_epoch

def get_lr(step):
    """Linear warmup → cosine decay."""
    if step < WARMUP_STEPS:
        return step / WARMUP_STEPS
    prog = (step - WARMUP_STEPS) / (total_steps - WARMUP_STEPS)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr)
scaler = torch.amp.GradScaler("cuda") if DEVICE == "cuda" else None


# ─── Metrics logging ───
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}


def train_epoch(model, loader, optimizer, scheduler, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()

        if scaler:  # Mixed precision on GPU
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
                loss = F.cross_entropy(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:       # CPU / no mixed precision
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()
        total_loss += loss.item() * y.size(0)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += y.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += loss.item() * y.size(0)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += y.size(0)
    return total_loss / total, correct / total


# ─── Main training loop ───
best_val_acc = 0.0
for epoch in range(1, NUM_EPOCHS + 1):
    t0 = time.time()
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, scaler)
    val_loss,   val_acc   = eval_epoch(model, val_loader)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "cifar10_best.pth")

    elapsed = time.time() - t0
    print(f"Epoch {epoch:3d}/{NUM_EPOCHS} | "
          f"train loss={train_loss:.4f} acc={train_acc:.3f} | "
          f"val loss={val_loss:.4f} acc={val_acc:.3f} | "
          f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s")

print(f"\nBest validation accuracy: {best_val_acc:.4f}")
# Target: >90% with dropout+BatchNorm+augmentation+cosine schedule
# Typical: ~92-93% with this architecture and 100 epochs
```

### A.4 Visualization and Diagnosis

```python
# ─── Plot learning curves ───
try:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["train_loss"], label="train loss")
    ax1.plot(history["val_loss"],   label="val loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves — look for overfitting gap")
    ax1.legend()

    ax2.plot(history["train_acc"], label="train acc")
    ax2.plot(history["val_acc"],   label="val acc")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curves")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("cifar10_training_curves.png", dpi=150)
    plt.show()
    print("Saved training curves to cifar10_training_curves.png")
except ImportError:
    print("matplotlib not installed — skipping plots")


# ─── Per-class accuracy ───
@torch.no_grad()
def per_class_accuracy(model, loader, classes):
    model.eval()
    correct = torch.zeros(len(classes))
    total   = torch.zeros(len(classes))
    for x, y in loader:
        x = x.to(DEVICE)
        preds = model(x).argmax(1).cpu()
        for cls in range(len(classes)):
            mask = (y == cls)
            correct[cls] += (preds[mask] == cls).sum()
            total[cls]   += mask.sum()
    return {cls: (correct[i] / total[i]).item()
            for i, cls in enumerate(classes)}

accs = per_class_accuracy(model, val_loader, CLASSES)
print("\nPer-class validation accuracy:")
for cls, acc in sorted(accs.items(), key=lambda x: x[1]):
    bar = "█" * int(acc * 30)
    print(f"  {cls:12s}: {bar} {acc:.3f}")


# ─── Ablation: what does each technique contribute? ───
# Re-run training with modifications to observe impact:
# 1. Remove BatchNorm (set affine=False or use Identity): expect ~5-8% lower accuracy
# 2. Remove data augmentation (use only ToTensor + Normalize): expect faster overfitting
# 3. Remove residual connections: expect slower convergence, ~2-3% lower accuracy
# 4. Use constant LR (no schedule): expect ~2% lower final accuracy
print("\nAblation experiment (compare with baseline training run):")
print("  - No BatchNorm:      expected ~5-8% lower val accuracy")
print("  - No augmentation:   train_acc >> val_acc (severe overfitting)")
print("  - No residual:       slower convergence, ~2% lower")
print("  - Constant LR:       ~2% lower final accuracy")
```

### A.5 Expected Results and What You Should See

| Configuration | Val Accuracy | Key Observation |
|---|---|---|
| Full model (BN + aug + residual + cosine) | ~92–93% | Tight train/val gap |
| No BatchNorm | ~85–88% | Slower convergence |
| No augmentation | ~88–90% | Train acc >> val acc (overfit) |
| No residual connections | ~89–92% | Slower early training |
| SGD + constant LR | ~88–91% | More sensitive to LR choice |
| Plain MLP (no conv) | ~55–60% | CNNs are much better for images |

---

## Part B — Character-Level Language Model (MLP LM)

This part builds a character-level next-character predictor, following the approach of Andrej Karpathy's *Neural Networks: Zero to Hero* series. The path: bigram → trigram (lookup table) → MLP over fixed context window. The last step is a direct precursor to GPT.

### B.1 Data Preparation

```python
# ─── Download and prepare Shakespeare text ───
import os, urllib.request

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = "./shakespeare.txt"

if not os.path.exists(DATA_PATH):
    print("Downloading Shakespeare...")
    urllib.request.urlretrieve(SHAKESPEARE_URL, DATA_PATH)

with open(DATA_PATH, "r") as f:
    text = f.read()

print(f"Dataset: {len(text):,} characters")

# Build character-level vocabulary
chars = sorted(set(text))
VOCAB_SIZE = len(chars)
print(f"Vocabulary size: {VOCAB_SIZE} characters")
print(f"Chars: {''.join(chars[:30])}...")

# Encode/decode
stoi = {c: i for i, c in enumerate(chars)}   # char → int
itos = {i: c for c, i in stoi.items()}        # int → char
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

# Token IDs
data = torch.tensor(encode(text), dtype=torch.long)
print(f"Tokenized: {data.shape} tokens of dtype {data.dtype}")

# 90/10 train/val split
n = int(0.9 * len(data))
train_data_lm = data[:n]
val_data_lm   = data[n:]
print(f"Train: {len(train_data_lm):,}  Val: {len(val_data_lm):,}")
```

### B.2 Bigram Baseline

```python
# ─── Step 1: Bigram language model ───
# For each character, predict the next based ONLY on the current character.
# This is the absolute baseline — ignores all context beyond 1 step.

class BigramLM(nn.Module):
    """
    The simplest possible LM: a lookup table of next-character probabilities.
    Equivalent to counting bigram frequencies.
    """
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)     # (B, T, vocab_size)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """Autoregressive generation: sample one token at a time."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]              # last time step: (B, vocab_size)
            probs  = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, 1) # sample
            idx = torch.cat([idx, idx_next], dim=1)
        return idx


def get_batch_lm(data, batch_size=32, block_size=8):
    """Sample random chunks of `block_size` tokens."""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size]   for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y


# Train bigram model
bigram = BigramLM(VOCAB_SIZE)
opt_bigram = torch.optim.AdamW(bigram.parameters(), lr=1e-2)

print("Training bigram model...")
for step in range(10000):
    x, y = get_batch_lm(train_data_lm, batch_size=32, block_size=8)
    _, loss = bigram(x, y)
    opt_bigram.zero_grad(); loss.backward(); opt_bigram.step()
    if step % 2000 == 0:
        print(f"  step {step}: loss={loss.item():.4f}")

# Evaluate
with torch.no_grad():
    x_val, y_val = get_batch_lm(val_data_lm, batch_size=256, block_size=8)
    _, val_loss = bigram(x_val, y_val)
    print(f"Bigram val loss: {val_loss:.4f}")

# Generate
start = torch.zeros(1, 1, dtype=torch.long)
gen_ids = bigram.generate(start, max_new_tokens=200)[0].tolist()
print("\nBigram generation:")
print(decode(gen_ids))
# Expected: ~random-looking character sequences, some word-like patterns
```

### B.3 MLP Language Model (the GPT precursor)

```python
# ─── Step 2: MLP Language Model ───
# Context window of BLOCK_SIZE characters → predict the next character.
# Uses a learned embedding + MLP. This is Bengio et al. 2003 (NPLM),
# the direct ancestor of all neural LMs including GPT.

BLOCK_SIZE = 8     # context window (look back 8 characters)
D_EMBED    = 16    # embedding dimension per character
D_HIDDEN   = 256   # hidden layer size


class MLPLM(nn.Module):
    """
    MLP Language Model (Bengio et al. 2003 style).
    embed(context) → flatten → MLP → logits
    
    Architecture:
      Embedding:  VOCAB_SIZE → D_EMBED  (learnable)
      Flatten:    BLOCK_SIZE * D_EMBED
      Layer 1:    BLOCK_SIZE*D_EMBED → D_HIDDEN  + LayerNorm + GELU
      Layer 2:    D_HIDDEN → D_HIDDEN             + LayerNorm + GELU
      Head:       D_HIDDEN → VOCAB_SIZE           (logits)
    """
    def __init__(self, vocab_size, block_size, d_embed, d_hidden):
        super().__init__()
        self.block_size = block_size
        self.embed = nn.Embedding(vocab_size, d_embed)

        d_flat = block_size * d_embed
        self.mlp = nn.Sequential(
            nn.Linear(d_flat, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, vocab_size),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embed.weight, std=0.1)
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        """
        idx:     (B, T) — T must equal block_size at training
        targets: (B, T) — next-character targets
        """
        B, T = idx.shape
        emb = self.embed(idx)                    # (B, T, d_embed)
        x   = emb.view(B, T * self.embed.embedding_dim)  # flatten context
        logits = self.mlp(x)                     # (B, vocab_size)

        loss = None
        if targets is not None:
            # Predict next character after the full context — only one prediction per sample
            loss = F.cross_entropy(logits, targets[:, -1])
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Autoregressive generation with optional temperature scaling and top-k.
        Temperature < 1.0: more focused; > 1.0: more random.
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size
            idx_cond = idx[:, -self.block_size:]
            if idx_cond.size(1) < self.block_size:
                # Pad with zeros at the front if we have fewer than block_size chars
                pad = torch.zeros(1, self.block_size - idx_cond.size(1),
                                  dtype=torch.long)
                idx_cond = torch.cat([pad, idx_cond], dim=1)

            logits, _ = self(idx_cond)
            logits = logits / temperature

            if top_k is not None:
                # Zero out all but top-k logits
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, 1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx


mlp_lm = MLPLM(VOCAB_SIZE, BLOCK_SIZE, D_EMBED, D_HIDDEN)
print(f"\nMLP LM parameters: {sum(p.numel() for p in mlp_lm.parameters()):,}")

# Optimizer
opt_mlp = torch.optim.AdamW(mlp_lm.parameters(), lr=3e-4, weight_decay=0.01)

# LR schedule
total_lm_steps = 50_000
lr_fn = lambda s: min(s / 1000, 0.5 * (1 + math.cos(math.pi * s / total_lm_steps)))
scheduler_lm = torch.optim.lr_scheduler.LambdaLR(opt_mlp, lr_lambda=lr_fn)


# Training
print("Training MLP language model...")
for step in range(total_lm_steps + 1):
    x, y = get_batch_lm(train_data_lm, batch_size=128, block_size=BLOCK_SIZE)
    logits, loss = mlp_lm(x, y)
    opt_mlp.zero_grad(); loss.backward(); opt_mlp.step(); scheduler_lm.step()
    if step % 10_000 == 0:
        with torch.no_grad():
            xv, yv = get_batch_lm(val_data_lm, batch_size=512, block_size=BLOCK_SIZE)
            _, vloss = mlp_lm(xv, yv)
        print(f"  step {step:6d}: train={loss.item():.4f}  val={vloss.item():.4f}")

# Generate
start = torch.zeros(1, 1, dtype=torch.long)
gen = mlp_lm.generate(start, max_new_tokens=400, temperature=0.8, top_k=40)[0].tolist()
print("\nMLP LM generation (temp=0.8, top_k=40):")
print(decode(gen))
# Expected: rough Shakespeare-like text — words and some structure,
# but not coherent sentences (context window too short)
```

### B.4 Analysis — Limitations and the Path to the Transformer

```python
# ─── Experiment 1: Effect of context window size ───
def train_mlp_lm_with_block_size(block_size, steps=10000):
    """Show how larger context window improves quality (up to a point)."""
    model = MLPLM(VOCAB_SIZE, block_size, D_EMBED, 128)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(steps):
        x, y = get_batch_lm(train_data_lm, batch_size=64, block_size=block_size)
        _, loss = model(x, y); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        xv, yv = get_batch_lm(val_data_lm, batch_size=256, block_size=block_size)
        _, vloss = model(xv, yv)
    return vloss.item()

print("\nVal loss by context window size (fixed 10K steps, smaller model):")
for bs in [2, 4, 8, 16, 32]:
    vl = train_mlp_lm_with_block_size(bs)
    print(f"  block_size={bs:3d}: val_loss={vl:.4f}")
# You will see: larger context → lower val loss, up to a point.
# But the MLP input size grows linearly, and it doesn't share information
# across positions — this is what attention fixes.


# ─── Why the MLP LM is limited ───
print("""
Limitations of the MLP language model:
1. FIXED context: can only look back BLOCK_SIZE characters.
   A GPT with attention can use the full history.

2. NO POSITION SHARING: the MLP treats "word at position 3" completely
   differently from "word at position 5" — parameters don't generalize
   across positions. Attention queries the same key-value store everywhere.

3. QUADRATIC INPUT GROWTH: doubling the context doubles the MLP input
   (and parameters). Attention has O(n^2) time but O(1) parameter growth.

4. NO EXPLICIT MEMORY MECHANISM: the MLP must compress all context
   into a fixed vector. Attention maintains all token representations
   and selectively reads them.

=> The Transformer (Part 4) solves all four limitations with self-attention.
""")
```

### B.5 Extension: Add a Self-Attention Layer

```python
# ─── Preview of Part 4: add ONE attention layer to the MLP LM ───
# This is the exact path Karpathy's nanoGPT takes.

class SingleHeadAttention(nn.Module):
    """One head of causal self-attention (Part 4 preview)."""
    def __init__(self, d_embed, block_size):
        super().__init__()
        self.key   = nn.Linear(d_embed, d_embed, bias=False)
        self.query = nn.Linear(d_embed, d_embed, bias=False)
        self.value = nn.Linear(d_embed, d_embed, bias=False)
        # Causal mask: each position can only attend to previous positions
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, C)
        q = self.query(x)  # (B, T, C)
        v = self.value(x)  # (B, T, C)

        # Attention weights: (B, T, T)
        attn = q @ k.transpose(-2, -1) / C**0.5
        attn = attn.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)

        # Attend to values: (B, T, C)
        return attn @ v


class AttentionMLPLM(nn.Module):
    """
    MLP LM + one attention layer.
    This is the simplest form of a Transformer decoder.
    """
    def __init__(self, vocab_size, block_size, d_embed, d_hidden):
        super().__init__()
        self.block_size = block_size
        self.embed = nn.Embedding(vocab_size, d_embed)
        self.pos_embed = nn.Embedding(block_size, d_embed)  # learnable position encoding
        self.attn  = SingleHeadAttention(d_embed, block_size)
        self.norm  = nn.LayerNorm(d_embed)
        self.mlp   = nn.Sequential(
            nn.Linear(block_size * d_embed, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, vocab_size),
        )

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos  = torch.arange(T, device=idx.device)
        x = self.embed(idx) + self.pos_embed(pos)   # embed + position
        x = self.norm(x + self.attn(x))             # attention + residual + norm
        x = x.view(B, -1)                           # flatten
        # Pad if needed
        if x.size(1) < self.block_size * self.embed.embedding_dim:
            x = F.pad(x, (0, self.block_size * self.embed.embedding_dim - x.size(1)))
        logits = self.mlp(x)
        loss = F.cross_entropy(logits, targets[:, -1]) if targets is not None else None
        return logits, loss


attn_lm = AttentionMLPLM(VOCAB_SIZE, BLOCK_SIZE, D_EMBED, D_HIDDEN)
print(f"\nAttention+MLP LM parameters: {sum(p.numel() for p in attn_lm.parameters()):,}")
# Train briefly to verify it works
x_test, y_test = get_batch_lm(train_data_lm, batch_size=16, block_size=BLOCK_SIZE)
_, test_loss = attn_lm(x_test, y_test)
print(f"Attention+MLP initial loss: {test_loss.item():.4f}")
print("=> Full nanoGPT is just 6-12 of these blocks stacked. See Part 4!")
```

---

## Grading Rubric

| Task | Points | Success Criteria |
|---|---|---|
| A: CNN trains without NaN | 10 | Loss decreasing from step 1 |
| A: Val accuracy > 85% | 15 | Training + regularization working |
| A: Val accuracy > 90% | 15 | Full recipe (BN + aug + residual + schedule) |
| A: Ablation with 2+ configurations | 10 | Plots showing effect of each component |
| B: Bigram model trains | 10 | Val loss < 2.5 |
| B: MLP LM val loss < 1.9 | 20 | Good LM training |
| B: Generation looks like Shakespeare | 10 | Words are recognizable English-like |
| B: Analysis: explain MLP LM limits | 10 | Clear statement of 3+ limitations |
| **Total** | **100** | |

---

## Troubleshooting Guide

**CNN won't converge past 60%:**
- Check that input is normalized (`Normalize(CIFAR_MEAN, CIFAR_STD)`).
- Verify BatchNorm is active during training (`model.train()` called).
- Try reducing LR by 2×.

**CNN overfits badly (train 99%, val 70%):**
- Add more aggressive augmentation (RandomErasing, MixUp).
- Increase dropout from 0.1 to 0.25.
- Reduce model size.

**LM generates complete gibberish:**
- Check that `encode`/`decode` are inverses of each other.
- Verify that `targets` in `get_batch_lm` are the correct next-character targets.
- Train for more steps (50K is the minimum; 200K gives noticeably better results).

**LM generates only spaces/punctuation:**
- Learning rate too high — reduce to 1e-4.
- Temperature too high during generation — try `temperature=0.6`.

**CUDA out of memory:**
- Reduce batch size to 64 or 32.
- Enable gradient checkpointing.
- Use smaller model (`d_hidden=128`).

---

## Further Reading

- Karpathy, A. — *Neural Networks: Zero to Hero* (YouTube) — builds micrograd, bigram, MLP LM, and full GPT from scratch. Essential companion to this project.
- Karpathy, A. — *nanoGPT* (GitHub: karpathy/nanoGPT) — clean 300-line GPT implementation, the direct extension of the MLP LM above.
- Bengio, Y., et al. (2003) — *A Neural Probabilistic Language Model*. JMLR 3. The original MLP language model.
- He, K., et al. (2016) — *Deep Residual Learning for Image Recognition*. CVPR. The ResNet paper.

---

## Related Topics

- [Neurons & MLPs](01-neurons-mlps.md) — the MLP LM is a direct application
- [Backpropagation](02-backpropagation.md) — every training step runs backprop
- [Training Dynamics](03-training-dynamics.md) — all techniques applied here
- [CNNs](04-cnns.md) — Part A of this project
- [RNNs & LSTMs](05-rnns-lstms-grus.md) — LSTM LM is an alternative to the MLP LM
- [Transformers & LLMs](../part-4-transformers-llms/README.md) — the attention preview in B.5 is the on-ramp to Part 4
