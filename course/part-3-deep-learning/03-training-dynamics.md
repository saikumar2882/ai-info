# 3.3 Training Dynamics

> [← Part 3 index](README.md) · [Course home](../../README.md)

**TL;DR.** Getting a deep network to actually train — loss decreasing steadily, no NaNs, good generalization — is a craft that depends on weight initialization, normalization, regularization (dropout), optimizer choice, and learning-rate schedules. This section explains why each ingredient exists, derives BatchNorm and LayerNorm mathematically, shows the full AdamW + warmup/cosine schedule recipe, and gives a systematic checklist for diagnosing the most common training failures: loss not decreasing, exploding/vanishing gradients, overfitting, and dead neurons.

---

## Definition

**Training dynamics** refers to the behavior of a neural network's loss, gradients, and activations over the course of optimization. The goal is to navigate from a random initialization to a parameter configuration that achieves low loss on held-out data — without diverging, getting stuck, or memorizing the training set. Key tools:

- **Initialization:** controls the starting point and initial gradient magnitudes.
- **Normalization:** stabilizes activations and gradients throughout training.
- **Regularization (Dropout):** prevents overfitting to training data.
- **Optimizer + LR schedule:** controls the step size and direction of parameter updates.
- **Gradient clipping:** prevents catastrophic large updates.

---

## Intuition

Imagine you're blindfolded, trying to navigate a vast multi-dimensional landscape to find the lowest valley (minimum loss). The gradient tells you which direction is downhill. Problems:

- **Starting point matters.** If you start on a flat plateau (bad init → vanishing gradients) or a cliff (bad init → exploding gradients), you can't navigate.
- **The terrain rescales.** Batch normalization is like putting level sensors on your boots — every step you take, the landscape is renormalized so you're always on similar-scale terrain.
- **Random teleportation (dropout).** Randomly switching off neurons forces the network to not depend on any single feature path — like training with a different team member absent each day, forcing the team to be collectively robust.
- **Step size:** Too large → you overshoot valleys and diverge. Too small → takes forever. Warmup + decay: start cautiously, ramp up confidence, then taper off for fine-grained convergence.

---

## The Math

### 3.3.1 Weight Initialization

**The problem:** if weights are too large, activations explode through layers; too small, they vanish.

**Goal:** maintain constant activation variance across layers.

For a layer $\mathbf{h}^{(l)} = \phi(W^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)})$, with $d_{l-1}$ inputs, assuming inputs are iid with variance 1:

$$\text{Var}[z_i^{(l)}] = d_{l-1} \cdot \text{Var}[w_{ij}] \cdot \text{Var}[h_j^{(l-1)}]$$

For $\text{Var}[z_i^{(l)}] = \text{Var}[h_j^{(l-1)}]$ we need:

$$\text{Var}[w_{ij}] = \frac{1}{d_{l-1}}$$

**Xavier/Glorot initialization** (for symmetric activations like tanh/sigmoid, Glorot & Bengio 2010):
$$w \sim \mathcal{U}\!\left(-\frac{\sqrt{6}}{\sqrt{d_{l-1}+d_l}},\; \frac{\sqrt{6}}{\sqrt{d_{l-1}+d_l}}\right) \quad \text{or} \quad w \sim \mathcal{N}\!\left(0, \frac{2}{d_{l-1}+d_l}\right)$$

**He/Kaiming initialization** (for ReLU, He et al. 2015 — accounts for ReLU zeroing half the activations):
$$w \sim \mathcal{N}\!\left(0, \frac{2}{d_{l-1}}\right)$$

The factor of 2 corrects for the expected value of $\text{Var}[\text{ReLU}(z)] = \frac{1}{2}\text{Var}[z]$.

**Bias:** initialize to zero (or small positive for ReLU, e.g., $10^{-3}$, to avoid dead neurons at init).

### 3.3.2 Batch Normalization

**Problem:** as training progresses, the distribution of each layer's inputs shifts because weights in earlier layers change — **internal covariate shift** (Ioffe & Szegedy 2015). This forces later layers to constantly re-adapt.

**Solution:** normalize the pre-activations within each mini-batch, then let the network learn its own preferred scale and shift.

For a batch $\{x_1, \ldots, x_B\}$ at a given channel/feature:

$$\mu_B = \frac{1}{B}\sum_{i=1}^B x_i, \quad \sigma_B^2 = \frac{1}{B}\sum_{i=1}^B (x_i - \mu_B)^2$$

$$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \quad y_i = \gamma \hat{x}_i + \beta$$

where $\gamma$ (scale) and $\beta$ (shift) are **learnable parameters**, and $\epsilon \approx 10^{-5}$ prevents division by zero.

**At inference:** use running statistics $\mu_\text{running}, \sigma^2_\text{running}$ accumulated during training (batch statistics are not available at test time for a single sample).

**Benefits:**
- Allows much higher learning rates (less sensitive to initialization).
- Acts as mild regularization (batch noise adds variance).
- Reduces need for dropout in some architectures.

**Limitations:**
- Requires batch size $B \geq 8$ for stable statistics.
- Problematic for RNNs/Transformers (variable-length sequences, batch dependence in inference).
- Not suitable for online/streaming inference.

### 3.3.3 Layer Normalization

**LayerNorm** (Ba et al. 2016) normalizes across the **feature dimension** of a single sample, not the batch dimension:

$$\mu = \frac{1}{d}\sum_{j=1}^d h_j, \quad \sigma^2 = \frac{1}{d}\sum_{j=1}^d (h_j - \mu)^2$$

$$\text{LN}(\mathbf{h}) = \gamma \odot \frac{\mathbf{h} - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

**Key difference from BatchNorm:**
- Batch-independent: each sample normalized independently → works for any batch size, including 1.
- Used for: Transformers, RNNs, any architecture with variable-length sequences or small batches.
- **Standard for LLMs** (GPT, LLaMA, BERT all use LayerNorm or its variant).

**Pre-LN vs Post-LN:**
- **Post-LN** (original BERT): LayerNorm applied after residual add. Requires careful warmup; less stable.
- **Pre-LN** (GPT-2 onward): LayerNorm applied before the sublayer. More stable at large scale; now standard.

### 3.3.4 RMSNorm

**RMSNorm** (Zhang & Sennrich 2019) is LayerNorm without the mean-centering step:

$$\text{RMS}(\mathbf{h}) = \sqrt{\frac{1}{d}\sum_j h_j^2}, \quad \text{RMSNorm}(\mathbf{h}) = \frac{\mathbf{h}}{\text{RMS}(\mathbf{h})} \cdot \gamma$$

**No $\beta$ (shift) parameter.** Cheaper to compute (avoids mean computation). Empirically matches LayerNorm quality at lower cost. Used in: LLaMA 1/2/3, Mistral, Gemma, PaLM, and most modern LLMs.

### 3.3.5 Dropout

**Dropout** (Srivastava et al. 2014): during training, each neuron independently zeroed with probability $p$ (typically $p \in [0.1, 0.5]$):

$$\tilde{\mathbf{h}} = \frac{1}{1-p} \cdot \mathbf{m} \odot \mathbf{h}, \quad m_i \sim \text{Bernoulli}(1-p)$$

The $\frac{1}{1-p}$ scaling (inverted dropout) ensures $\mathbb{E}[\tilde{\mathbf{h}}] = \mathbf{h}$, so no change needed at inference (just disable dropout).

**Why it works:**
1. **Ensemble interpretation:** training $\sim 2^d$ different sub-networks simultaneously, sharing weights. At inference, the full network approximates the ensemble average.
2. **Co-adaptation prevention:** neurons can't rely on specific other neurons always being present → forces each neuron to be individually useful.
3. **Feature redundancy:** similar to a team trained without knowing who will be absent — members develop redundant competencies.

**Where to apply dropout:**
- After activations in dense layers: `Linear → Act → Dropout`.
- In Transformers: after attention output, after FFN output (typical $p = 0.1$).
- Not after final output layer; not inside BatchNorm.

### 3.3.6 AdamW Optimizer

**Adam** (Kingma & Ba 2015) maintains per-parameter adaptive learning rates using first and second moment estimates:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t \quad \text{(momentum, } \beta_1 = 0.9\text{)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \quad \text{(adaptive scale, } \beta_2 = 0.999\text{)}$$
$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t} \quad \text{(bias correction)}$$
$$\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

**AdamW** decouples weight decay from the gradient update (Loshchilov & Hutter 2017):

$$\theta_t = \theta_{t-1} - \alpha\!\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1}\right)$$

where $\lambda$ is the weight decay coefficient (typical: $0.01$–$0.1$). In standard Adam with L2 regularization, the weight decay is folded into the gradient, which the adaptive scaling distorts. AdamW applies decay directly to the weights — empirically much better for Transformers.

**Standard LLM hyperparameters (GPT-3 / LLaMA style):**
- $\beta_1 = 0.9$, $\beta_2 = 0.95$ (not 0.999 — faster adaptation to curvature changes)
- $\epsilon = 10^{-8}$
- Weight decay: $\lambda = 0.1$
- Max LR: depends on model size (typically $3\times10^{-4}$ for small models, $1\times10^{-4}$ for large)

### 3.3.7 Learning Rate Schedules

**Linear warmup + cosine decay** is the standard recipe:

$$\eta(t) = \begin{cases}\eta_{\max} \cdot \frac{t}{T_\text{warmup}} & t \leq T_\text{warmup} \\ \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\!\left(1 + \cos\!\left(\frac{t - T_\text{warmup}}{T_\text{total} - T_\text{warmup}} \pi\right)\right) & t > T_\text{warmup}\end{cases}$$

Typical: $T_\text{warmup} = 1{,}000$–$2{,}000$ steps; $\eta_{\min} = 0.1 \times \eta_{\max}$.

**Why warmup?** Early in training, gradients and second-moment estimates ($v_t$) are noisy. A large LR before Adam's $v_t$ stabilizes can cause bad early updates that are hard to recover from. Warmup lets the optimizer "warm up" its estimates before taking large steps.

**Why cosine decay?** Smooth decay performs better than step decay; the cosine shape provides slow decay early (explore) and rapid decay late (converge).

### 3.3.8 Gradient Clipping

Cap the global gradient norm before updating:

$$\text{if } \|\nabla\| > \tau: \quad \nabla \leftarrow \nabla \cdot \frac{\tau}{\|\nabla\|}$$

where $\tau$ is the clip threshold (common values: 1.0 for Transformers, 5.0 for RNNs).

The global norm is:

$$\|\nabla\| = \sqrt{\sum_{\theta \in \text{params}} \|\nabla_\theta\|_F^2}$$

This prevents rare catastrophic gradient spikes (caused by unlucky batch or numerical instability) from derailing training.

---

## Code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ─────────────────────────────────────────────
# 1. Initialization comparison
# ─────────────────────────────────────────────
def check_init_variance(d=512, n_layers=10, init_type="he"):
    """Show how activation variance evolves across layers."""
    torch.manual_seed(0)
    x = torch.randn(128, d)
    variances = [x.var().item()]
    for _ in range(n_layers):
        W = torch.randn(d, d)
        if init_type == "he":
            W *= math.sqrt(2 / d)       # He init for ReLU
        elif init_type == "xavier":
            W *= math.sqrt(2 / (2 * d)) # Xavier
        elif init_type == "naive":
            W *= 1.0                    # bad: std=1, will explode
        x = F.relu(x @ W)
        variances.append(x.var().item())
    return variances

for name in ["he", "xavier", "naive"]:
    v = check_init_variance(init_type=name)
    print(f"{name:8s}: start={v[0]:.3f}, after 5L={v[5]:.3f}, after 10L={v[10]:.3f}")
# Expected: He stays near 1.0; Xavier decays; naive explodes


# ─────────────────────────────────────────────
# 2. Batch Norm vs Layer Norm (manual forward)
# ─────────────────────────────────────────────
class ManualBatchNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta  = nn.Parameter(torch.zeros(d))
        self.eps = eps
        self.register_buffer("running_mean", torch.zeros(d))
        self.register_buffer("running_var",  torch.ones(d))
        self.momentum = 0.1

    def forward(self, x):
        # x: (B, d)
        if self.training:
            mu    = x.mean(dim=0)               # (d,) — average across BATCH
            var   = x.var(dim=0, unbiased=False)
            # Update running stats
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var  = (1 - self.momentum) * self.running_var  + self.momentum * var
        else:
            mu, var = self.running_mean, self.running_var
        x_hat = (x - mu) / (var + self.eps).sqrt()
        return self.gamma * x_hat + self.beta


class ManualLayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta  = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        # x: (..., d)  — normalize over last dimension (features)
        mu  = x.mean(dim=-1, keepdim=True)   # average across FEATURES
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_hat = (x - mu) / (var + self.eps).sqrt()
        return self.gamma * x_hat + self.beta


x_batch = torch.randn(8, 64)   # (B=8, d=64)
bn = ManualBatchNorm(64); ln = ManualLayerNorm(64)
out_bn = bn(x_batch)
out_ln = ln(x_batch)
print(f"\nBatchNorm output: mean={out_bn.mean():.4f} std={out_bn.std():.4f}")
print(f"LayerNorm output: mean={out_ln.mean():.4f} std={out_ln.std():.4f}")


# ─────────────────────────────────────────────
# 3. Dropout (inverted, training vs eval)
# ─────────────────────────────────────────────
class ManualDropout(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training: return x          # no dropout at eval time
        mask = (torch.rand_like(x) > self.p).float()
        return mask * x / (1 - self.p)          # scale to preserve expected value

h = torch.ones(4, 8)
drop = ManualDropout(p=0.5)
drop.train();  out_train = drop(h)
drop.eval();   out_eval  = drop(h)
print(f"\nDropout train mean={out_train.mean():.3f} (some zeros, some 2.0)")
print(f"Dropout eval  mean={out_eval.mean():.3f}  (all 1.0 — dropout off)")


# ─────────────────────────────────────────────
# 4. AdamW + warmup/cosine schedule
# ─────────────────────────────────────────────
def get_lr(step, warmup_steps=1000, total_steps=100_000, max_lr=3e-4, min_lr=3e-5):
    """Linear warmup then cosine decay."""
    if step < warmup_steps:
        return max_lr * (step / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    cosine   = 0.5 * (1 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)

# Demonstrate the schedule
steps_to_check = [0, 100, 1000, 10000, 50000, 99000, 100000]
print("\nLR schedule:")
for s in steps_to_check:
    lr = get_lr(s)
    print(f"  step {s:6d}: lr = {lr:.6f}")


# Apply to an optimizer via lambda scheduler
class TinyNet(nn.Module):
    def __init__(self): super().__init__(); self.fc = nn.Linear(32, 8)
    def forward(self, x): return self.fc(x)

model = TinyNet()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    betas=(0.9, 0.95),        # GPT-style betas
    eps=1e-8,
    weight_decay=0.1,
)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lambda step: get_lr(step) / 3e-4,   # LambdaLR expects multiplier
)


# ─────────────────────────────────────────────
# 5. Gradient clipping in a training loop
# ─────────────────────────────────────────────
def train_one_step(model, optimizer, x, y, max_grad_norm=1.0):
    optimizer.zero_grad()
    loss = F.mse_loss(model(x), y)
    loss.backward()

    # Inspect gradient norm BEFORE clipping
    total_norm = sum(p.grad.norm()**2 for p in model.parameters() if p.grad is not None) ** 0.5
    # Clip
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    clipped_norm = sum(p.grad.norm()**2 for p in model.parameters() if p.grad is not None) ** 0.5

    optimizer.step()
    return loss.item(), total_norm.item(), clipped_norm.item()

x_demo = torch.randn(16, 32); y_demo = torch.randn(16, 8)
loss_val, pre_clip, post_clip = train_one_step(model, optimizer, x_demo, y_demo)
print(f"\nGrad norm: {pre_clip:.4f} → {post_clip:.4f} (max_norm=1.0), loss={loss_val:.4f}")


# ─────────────────────────────────────────────
# 6. A robust modern training block (summary)
# ─────────────────────────────────────────────
class RobustBlock(nn.Module):
    """
    A modern deep-learning block combining:
      Pre-LN → Linear → Activation → Dropout → Linear
    Mirrors the FFN in a Transformer (minus the residual handled externally).
    """
    def __init__(self, d_model: int, d_ffn: int = None, p_dropout: float = 0.1):
        super().__init__()
        d_ffn = d_ffn or 4 * d_model
        self.norm = nn.LayerNorm(d_model)
        self.fc1  = nn.Linear(d_model, d_ffn)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(p_dropout)
        self.fc2  = nn.Linear(d_ffn, d_model)
        self._init_weights()

    def _init_weights(self):
        # GPT-2 style: scale residual projections by 1/sqrt(n_layers)
        for m in [self.fc1, self.fc2]:
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))
        # ^ residual add wraps the normalized sub-block

block = RobustBlock(d_model=256)
x_seq = torch.randn(4, 32, 256)   # (batch, seq_len, d_model)
print("\nRobustBlock output:", block(x_seq).shape)   # (4, 32, 256)
```

---

## Diagrams

Computation graph with forward and backward passes:

![Backpropagation graph](../../assets/part3-backprop-graph.svg)

---

## Best Practices & How to Improve

### Initialization checklist
- **ReLU/GELU/SiLU hidden layers:** He/Kaiming init (`nn.init.kaiming_normal_`, `nonlinearity='relu'`).
- **Sigmoid/tanh hidden layers:** Xavier/Glorot init.
- **Embedding layers:** normal with small std (e.g., $\sigma = 0.02$, as in GPT-2).
- **Last layer bias:** initialize to log(class_prior) for classification to give a good starting softmax.
- **Residual branches:** scale output by $\frac{1}{\sqrt{n_\text{layers}}}$ (GPT-2 trick) to prevent residual accumulation from dominating at depth.

### Normalization strategy
| Architecture | Recommended norm | Reason |
|---|---|---|
| CNN (ImageNet) | BatchNorm | Batch statistics stable, no variable-length issue |
| Transformer/LLM | Pre-LN with LayerNorm or RMSNorm | Batch-independent, stable at depth |
| RNN/LSTM | LayerNorm | Variable-length sequences |
| Tabular MLP | LayerNorm or BatchNorm | Either works; LayerNorm simpler for inference |

### Dropout placement
- **Standard position:** `Linear → [Norm] → Activation → Dropout → Linear`.
- **Attention dropout:** after softmax in attention (reduces reliance on specific token pairs).
- **Do not use dropout** with BatchNorm in the same block — dropout changes variance; BN's running stats become incorrect.
- Modern large models often use low dropout ($p = 0.0$–$0.1$) and rely more on weight decay + data augmentation.

### Learning rate finding
- Use the **LR range test** (Smith 2015): increase LR exponentially over a few epochs; find the LR where loss decreases fastest.
- Common base LRs: $3 \times 10^{-4}$ (Adam, small model), $1 \times 10^{-4}$ (large Transformer), $0.01$–$0.1$ (SGD with momentum).

### Training stability diagnosis
- **Monitor these metrics every 100 steps:** loss, gradient norm, parameter norm, weight update ratio ($\|\Delta\theta\|/\|\theta\|$, should be ~$10^{-3}$), activation mean/std per layer.
- **Ideal gradient norm:** 0.1–1.0. > 10 → likely to cause instability. < 0.001 → vanishing.

### Transfer learning / fine-tuning
- **Freeze backbone, train head:** efficient for small datasets. Unfreeze progressively (discriminative fine-tuning) for larger adaptation budgets.
- **Lower LR for pretrained layers:** use 10× smaller LR for earlier layers than the head.
- **LayerNorm parameters (γ, β) should always be fine-tuned** even when the rest of the model is frozen — they're cheap and carry distribution information.
- **LoRA** modifies specific linear layers (attention projections) without changing the rest — a parameter-efficient approach that builds directly on understanding of MLP weight matrices.

---

## Common Pitfalls & Debugging

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss is NaN from step 1 | LR too high, inf/nan in data, numerical instability | Reduce LR 10×; check input data for inf/nan; add `torch.autograd.set_detect_anomaly(True)` |
| Loss decreases then explodes | Unstable training — gradient spike | Add gradient clipping; add warmup; reduce peak LR |
| Loss flat from the start | LR too low, broken gradient path, dead neurons | Check that `.grad` is non-zero; increase LR 10×; check activations |
| Train loss low, val loss high | Overfitting | More dropout, weight decay, data augmentation, early stopping |
| Training very slow (loss barely moves) | LR too small, missing normalization | Add LayerNorm/BatchNorm; increase LR with warmup |
| Loss oscillates around plateau | LR too high | Reduce LR; use cosine decay to taper |
| BatchNorm behaves differently at inference | Forgot to call `model.eval()` | Always `model.eval()` for inference; `model.train()` for training |
| Large memory usage during backprop | Storing all activations | Use `torch.utils.checkpoint.checkpoint` for gradient checkpointing |

**Practical debugging protocol:**

```python
# Step 1: Check data pipeline
x, y = next(iter(train_loader))
assert not x.isnan().any(), "NaN in input!"
assert not y.isnan().any(), "NaN in labels!"

# Step 2: Overfit a single batch (sanity check)
model.train()
for step in range(200):
    loss = criterion(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        print(f"step {step}: loss={loss.item():.4f}")
# If loss doesn't reach near-zero, model has a bug, not a tuning problem.

# Step 3: Check gradient magnitudes
for name, p in model.named_parameters():
    if p.grad is not None:
        print(f"{name}: grad_norm={p.grad.norm():.4e}")

# Step 4: Check activation distributions
for name, m in model.named_modules():
    if isinstance(m, (nn.ReLU, nn.GELU)):
        m.register_forward_hook(
            lambda mod, inp, out, n=name:
                print(f"{n}: mean={out.mean():.3f} std={out.std():.3f} frac0={(out==0).float().mean():.2f}")
        )
```

---

## 2026 State of the Art

*Snapshot: mid-2026.*

- **RMSNorm has largely replaced LayerNorm** in production LLMs (LLaMA 3, Gemma, Qwen, Mistral) due to its computational efficiency and equivalent performance.
- **Muon optimizer** (Kosson et al. 2024) uses Nesterov momentum with gradient orthogonalization per layer; showed improvements over AdamW in some LLM training experiments.
- **SOAP** (Shampoo + Adam) and **Apollo** (Adam-like with sketched second moments) are being actively explored as more efficient second-order optimizers.
- **Constant LR + short decay** (used in Llama 3's training) — some practitioners find cosine decay slightly underperforms well-tuned constant schedules for very large models.
- **Gradient checkpointing is now default** in all large-scale training (saves ~50% memory for 30% extra compute).
- **ZeRO-3 / FSDP** shard optimizer states, gradients, and parameters across GPUs — essential for 70B+ parameter training.
- **Loss spike recovery:** large-scale LLM trainers (GPT-4, LLaMA 2 training reports) describe periodic loss spikes mid-training; standard recovery is to roll back a few thousand steps and resume with slightly lower LR.

---

## Hands-On Exercise

1. **Init ablation:** Run the `check_init_variance` function for "he", "xavier", and "naive" initializations on a 20-layer network. Plot activation variance by layer. Observe how He init maintains variance while naive init explodes.

2. **Normalization comparison:** Train a 6-layer MLP on CIFAR-10 with (a) no normalization, (b) BatchNorm, (c) LayerNorm. Track training and validation accuracy curves. Does BatchNorm converge faster? Does it generalize better?

3. **LR schedule experiment:** Take the MNIST MLP from section 3.1. Train with (a) constant LR 3e-4, (b) linear decay, (c) warmup + cosine decay. Plot loss curves. Which converges fastest? Which achieves the best final validation accuracy?

---

## Further Reading

- Ioffe, S. & Szegedy, C. (2015) — *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML. arXiv:1502.03167.
- Ba, J., Kiros, J., Hinton, G. (2016) — *Layer Normalization*. arXiv:1607.06450.
- Zhang, B. & Sennrich, R. (2019) — *Root Mean Square Layer Normalization*. arXiv:1910.07467.
- Srivastava, N., et al. (2014) — *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 15(56).
- He, K., et al. (2015) — *Delving Deep into Rectifiers* (He init). arXiv:1502.01852.
- Glorot, X. & Bengio, Y. (2010) — *Understanding the difficulty of training deep feedforward neural networks*. AISTATS.
- Loshchilov, I. & Hutter, F. (2017) — *Decoupled Weight Decay Regularization (AdamW)*. arXiv:1711.05101.
- Kingma, D. & Ba, J. (2014) — *Adam: A Method for Stochastic Optimization*. arXiv:1412.6980.
- Smith, L. (2015) — *Cyclical Learning Rates for Training Neural Networks*. arXiv:1506.01186.

---

## Related Topics

- [Neurons & MLPs](01-neurons-mlps.md) — architecture being trained
- [Backpropagation](02-backpropagation.md) — the gradient computation that init/norm/clipping support
- [CNNs](04-cnns.md) — BatchNorm is the normalization of choice for vision
- [RNNs & LSTMs](05-rnns-lstms-grus.md) — LayerNorm is required for sequential models
- [Transformers & LLMs](../part-4-transformers-llms/README.md) — Pre-LN + RMSNorm + AdamW is the standard Transformer training recipe
- [Training & Alignment](../part-5-training-alignment/README.md) — large-scale training stability and distributed optimization
