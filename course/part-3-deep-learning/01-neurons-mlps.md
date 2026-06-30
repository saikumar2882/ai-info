# 3.1 Neurons, ANNs, and MLPs

> [← Part 3 index](README.md) · [Course home](../../README.md)

**TL;DR.** The artificial neuron — a weighted sum followed by a nonlinearity — is the atom of all modern deep learning. Stack neurons in layers (a Multilayer Perceptron) and the Universal Approximation Theorem guarantees the network can represent any continuous function; add depth and the network learns hierarchical features efficiently. Choosing the right activation function (ReLU and its variants dominate; sigmoid/tanh mostly retired to gates and outputs) is one of the most consequential micro-decisions in architecture design. This section derives the neuron equation, surveys every major activation, proves the UAT intuitively, and connects MLPs directly to the FFN sub-block inside every Transformer.

---

## Definition

An **artificial neuron** computes:

$$a = \phi\!\left(\mathbf{w}^\top\mathbf{x} + b\right)$$

where $\mathbf{x} \in \mathbb{R}^n$ is the input vector, $\mathbf{w} \in \mathbb{R}^n$ is the weight vector, $b \in \mathbb{R}$ is the bias, $\phi$ is a nonlinear **activation function**, and $a \in \mathbb{R}$ is the scalar output.

A **Multilayer Perceptron (MLP)**, also called a **feedforward neural network (FFNN)**, is a directed acyclic graph of neurons arranged in layers:

$$\mathbf{h}^{(0)} = \mathbf{x}, \qquad \mathbf{h}^{(l)} = \phi\!\left(W^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right) \quad \text{for } l = 1, \ldots, L$$

Here $W^{(l)} \in \mathbb{R}^{d_l \times d_{l-1}}$ and $\mathbf{b}^{(l)} \in \mathbb{R}^{d_l}$ are learned; $\mathbf{h}^{(L)}$ is the final output (logits, probabilities, or regression values depending on the task head).

---

## Intuition

**A single neuron is logistic regression.** When $\phi = \sigma$ (sigmoid), the neuron outputs a Bernoulli probability for a single binary decision. The weight vector $\mathbf{w}$ defines a hyperplane; everything on one side is "yes", the other "no".

**Why stack layers?** A single layer with sigmoid activations is just a collection of independent binary classifiers. Stack them and feed the outputs into the next layer: layer 1 detects raw features (edges in an image, bigrams in text), layer 2 combines them into higher-order patterns (corners, words), layer 3 composes those into objects or sentences. This is **representation learning** — the model discovers its own feature hierarchy rather than requiring human-crafted features.

**The depth vs. width tradeoff.** The Universal Approximation Theorem says one infinite hidden layer suffices in theory. In practice, depth is exponentially more parameter-efficient than width for functions that naturally decompose hierarchically (nearly all interesting functions). A deep narrow network needs far fewer parameters than a shallow wide one for the same expressivity.

**Connection to Transformers.** Every Transformer block contains an FFN sub-block that is precisely a 2-layer MLP with GELU activation, applied independently per token position. The size ratio is typically $d_\text{ffn} = 4 \times d_\text{model}$. Understanding MLPs is prerequisite to understanding 40% of a Transformer's parameters.

---

## The Math

### 3.1.1 The Perceptron

The original **Perceptron** (Rosenblatt 1958) uses a step/threshold activation:

$$a = \begin{cases}1 & \text{if } \mathbf{w}^\top\mathbf{x} + b \geq 0 \\ 0 & \text{otherwise}\end{cases}$$

It is linearly separable only — it cannot learn XOR. The fix: add hidden layers with differentiable activations so gradient descent can train the whole network (Rumelhart, Hinton & Williams 1986).

### 3.1.2 Layer Dimensions and Parameter Count

For a network with layer widths $[d_0, d_1, \ldots, d_L]$ (input → hidden layers → output):

$$\text{Total params} = \sum_{l=1}^{L} \underbrace{d_l \times d_{l-1}}_{\text{weights}} + \underbrace{d_l}_{\text{biases}} = \sum_{l=1}^{L} d_l(d_{l-1} + 1)$$

Example: $[784, 512, 256, 10]$ (MNIST) → $784 \times 512 + 512 \times 256 + 256 \times 10 = 535,818$ parameters.

### 3.1.3 Activation Functions — Detailed

**Why nonlinearity is required.** Without $\phi$, stacking $L$ linear layers collapses to a single linear transformation:

$$W^{(L)} \cdots W^{(2)} W^{(1)} \mathbf{x} = \tilde{W}\mathbf{x}$$

No depth advantage. Activations break this collapse.

#### Sigmoid

$$\sigma(z) = \frac{1}{1+e^{-z}}, \quad \sigma'(z) = \sigma(z)(1-\sigma(z)), \quad \sigma'(0) = 0.25$$

- Range: $(0, 1)$. Saturates at both ends → gradients vanish for $|z| \gg 0$.
- **Still used:** output layer for binary classification; LSTM/GRU gates.
- **Not used:** hidden layers (dead zones, slow training).

#### Tanh

$$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}, \quad \tanh'(z) = 1 - \tanh^2(z)$$

- Range: $(-1, 1)$. Zero-centered (unlike sigmoid) — better gradient flow.
- Still saturates; mostly replaced by ReLU in MLPs, retained in LSTM cell state updates.

#### ReLU (Rectified Linear Unit)

$$\text{ReLU}(z) = \max(0, z), \quad \text{ReLU}'(z) = \mathbb{1}[z > 0]$$

- Non-saturating for $z > 0$ — gradients don't vanish in the positive regime.
- Sparse activation: ~50% of neurons output 0, acting as a built-in sparse regularizer.
- **Dead ReLU problem:** if $z < 0$ permanently (large negative bias, bad init, large LR step), neuron never fires and never recovers. Fix: use He init, good LR schedule, or switch to Leaky ReLU.
- **Default choice for most vision and tabular models.**

#### Leaky ReLU / PReLU

$$\text{LeakyReLU}(z) = \max(\alpha z, z), \quad \alpha = 0.01 \text{ (Leaky) or learned (PReLU)}$$

Prevents dead neurons by keeping a small gradient for $z < 0$. Slight improvement in practice for very deep networks.

#### ELU (Exponential Linear Unit)

$$\text{ELU}(z) = \begin{cases}z & z \geq 0 \\ \alpha(e^z - 1) & z < 0 \end{cases}$$

Smooth, negative mean pushes activations toward zero. Empirically good in some settings but computationally more expensive than ReLU.

#### GELU (Gaussian Error Linear Unit)

$$\text{GELU}(z) = z \cdot \Phi(z) \approx 0.5z\!\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}(z + 0.044715z^3)\right)\right)$$

where $\Phi$ is the standard Gaussian CDF. Smooth approximation of "gate by the probability that $z$ is positive under a Gaussian". Used in BERT, GPT-2/3, and all subsequent GPT-family models. Outperforms ReLU on Transformers empirically.

#### SiLU / Swish

$$\text{SiLU}(z) = z \cdot \sigma(z), \quad \text{SiLU}'(z) = \sigma(z) + z \cdot \sigma(z)(1-\sigma(z))$$

Smooth, non-monotonic, slightly negative for small $z$. Proposed as **Swish** (Ramachandran et al. 2017). Used in EfficientNet, many modern vision models.

#### SwiGLU (Gated Linear Unit variant)

$$\text{SwiGLU}(\mathbf{x}) = \text{SiLU}(W_1 \mathbf{x}) \odot (W_2 \mathbf{x})$$

A **gated** activation: one linear projection gates another via SiLU. Used in LLaMA, Mistral, PaLM, and most modern large language models. State-of-the-art for Transformer FFN blocks as of 2024–2026.

#### Mish

$$\text{Mish}(z) = z \cdot \tanh(\text{softplus}(z)), \quad \text{softplus}(z) = \ln(1+e^z)$$

Smooth, non-monotonic. Used in some object detection models (YOLOv4+).

### 3.1.4 Universal Approximation Theorem (UAT)

**Statement (Hornik 1991, Cybenko 1989):** For any continuous function $f: [0,1]^n \to \mathbb{R}$ and any $\varepsilon > 0$, there exists a single-hidden-layer neural network $\hat{f}$ with a finite number of neurons and a non-polynomial activation function such that $\sup_x |f(x) - \hat{f}(x)| < \varepsilon$.

**What it does NOT say:**
- It does not say how many neurons are needed (could be exponential).
- It does not say gradient descent will find such a network.
- It does not say anything about generalization to unseen data.

**The depth extension (Telgarsky 2016, Lu et al. 2017):** Deep networks with $O(\text{poly}(\log(1/\varepsilon)))$ layers can represent functions that require exponential width in a shallow network. This formally justifies depth.

**Intuitive proof sketch:** A neuron with sigmoid activation approximates a "bump" function (a localized spike) when two neurons are subtracted with appropriate biases. An arbitrary function can be approximated by a sum of bumps (Riemann sum intuition). More bumps = better approximation = more neurons.

---

## Code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

# ─────────────────────────────────────────────
# 1. The neuron equation, made explicit
# ─────────────────────────────────────────────
class SingleNeuron(nn.Module):
    """One artificial neuron: a = phi(w^T x + b)."""
    def __init__(self, n_in: int, activation: str = "relu"):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_in) * 0.1)
        self.b = nn.Parameter(torch.zeros(1))
        self.act = {"relu": F.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh,
                    "gelu": F.gelu, "silu": F.silu}[activation]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x * self.w).sum(dim=-1) + self.b   # scalar per sample: w^T x + b
        return self.act(z)

neuron = SingleNeuron(n_in=4, activation="relu")
x_demo = torch.randn(8, 4)
print("Single neuron output shape:", neuron(x_demo).shape)  # (8,)


# ─────────────────────────────────────────────
# 2. Full MLP with modern best practices
# ─────────────────────────────────────────────
class MLP(nn.Module):
    """
    Configurable MLP.
      layer_sizes : list of ints, e.g. [784, 512, 256, 10]
      activation  : 'relu' | 'gelu' | 'silu'
      dropout_p   : dropout probability (0 = off)
      norm        : 'layer' | 'batch' | None
    """
    def __init__(
        self,
        layer_sizes: list,
        activation: str = "relu",
        dropout_p: float = 0.0,
        norm: str = None,
    ):
        super().__init__()
        act_map = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}
        layers = []
        for i in range(len(layer_sizes) - 1):
            d_in, d_out = layer_sizes[i], layer_sizes[i + 1]
            layers.append(nn.Linear(d_in, d_out))
            if i < len(layer_sizes) - 2:          # no activation on last layer
                if norm == "layer":
                    layers.append(nn.LayerNorm(d_out))
                elif norm == "batch":
                    layers.append(nn.BatchNorm1d(d_out))
                layers.append(act_map[activation]())
                if dropout_p > 0:
                    layers.append(nn.Dropout(dropout_p))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        """He/Kaiming init for ReLU, Xavier for others."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# MNIST-like example
model = MLP([784, 512, 256, 10], activation="relu", dropout_p=0.2, norm="batch")
x_mnist = torch.randn(32, 784)
logits = model(x_mnist)
print("MLP output:", logits.shape)      # (32, 10)
params = sum(p.numel() for p in model.parameters())
print(f"Total params: {params:,}")      # ~535K


# ─────────────────────────────────────────────
# 3. Activation function comparison (numerical)
# ─────────────────────────────────────────────
z = torch.linspace(-3, 3, 7)
print("\nActivation values at z =", z.tolist())
for name, fn in [("ReLU",    F.relu),
                  ("GELU",    F.gelu),
                  ("SiLU",    F.silu),
                  ("Sigmoid", torch.sigmoid),
                  ("Tanh",    torch.tanh)]:
    vals = [f"{fn(zi).item():.3f}" for zi in z]
    print(f"  {name:8s}: {vals}")


# ─────────────────────────────────────────────
# 4. SwiGLU FFN (the Transformer FFN block)
# ─────────────────────────────────────────────
class SwiGLU_FFN(nn.Module):
    """
    The FFN block used in LLaMA/Mistral/PaLM.
    Replaces the standard 2-layer MLP with a gated variant.
    d_model → 4*d_model (gated) → d_model
    """
    def __init__(self, d_model: int, d_ffn: int = None):
        super().__init__()
        d_ffn = d_ffn or 4 * d_model
        self.gate_proj = nn.Linear(d_model, d_ffn, bias=False)  # W_1
        self.up_proj   = nn.Linear(d_model, d_ffn, bias=False)  # W_2
        self.down_proj = nn.Linear(d_ffn, d_model, bias=False)  # W_3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: SiLU(gate) * up, then project down
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

ffn = SwiGLU_FFN(d_model=512)
x_tok = torch.randn(4, 32, 512)   # (batch, seq_len, d_model)
out = ffn(x_tok)
print("\nSwiGLU FFN output:", out.shape)   # (4, 32, 512)


# ─────────────────────────────────────────────
# 5. Quick training loop on synthetic XOR
# ─────────────────────────────────────────────
torch.manual_seed(42)
# XOR cannot be solved without hidden layers — tests nonlinearity
X_xor = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
y_xor = torch.tensor([0., 1., 1., 0.])

xor_net = MLP([2, 8, 1], activation="relu")
opt = torch.optim.Adam(xor_net.parameters(), lr=1e-2)
for step in range(1000):
    pred = xor_net(X_xor).squeeze()
    loss = F.binary_cross_entropy_with_logits(pred, y_xor)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0:
        print(f"  step {step:4d}  loss={loss.item():.4f}")
probs = torch.sigmoid(xor_net(X_xor).squeeze())
print("XOR predictions:", [f"{p:.2f}" for p in probs.tolist()])
# Expected ~[0.0, 1.0, 1.0, 0.0]
```

---

## Diagrams

Pre-extracted activation function diagram:

![Neuron activation functions](../../assets/neuron_activations.svg)

Computation graph for a 2-layer MLP (forward + backward):

![Backpropagation computation graph](../../assets/part3-backprop-graph.svg)

---

## Best Practices & How to Improve

### Activation selection
- **Default for new models:** GELU for Transformers/NLP, ReLU for vision/tabular.
- **LLM FFN blocks:** SwiGLU — empirically superior to GELU in large-scale training (LLaMA 2/3 ablations).
- **Avoid sigmoid/tanh in hidden layers** unless you have a specific reason (gates, bounded outputs).
- **Monitor activation statistics:** healthy ReLU networks have ~40–60% active neurons per batch. If much less → dead ReLU problem.

### Architecture sizing
- A good starting heuristic for hidden dim: $d_\text{hidden} \approx \sqrt{d_\text{in} \times d_\text{out}}$ (geometric mean).
- Transformer FFN: $d_\text{ffn} = 4 \times d_\text{model}$ is standard; SwiGLU often uses $\frac{8}{3} d_\text{model}$ (to match parameter count accounting for the extra projection matrix).
- Too wide → overfitting, wasted compute. Too narrow → underfitting, poor capacity.

### Connecting to training stability
- **Initialization is tied to activation:** ReLU → He/Kaiming init ($\text{std} = \sqrt{2/d_\text{in}}$), sigmoid/tanh → Xavier/Glorot init ($\text{std} = \sqrt{2/(d_\text{in}+d_\text{out})}$). Using the wrong init causes activation variance to explode or collapse across layers.
- **Residual connections** (Part 3.4, 3.2) are the most important structural add-on: they make the gradient path identity at initialization, drastically easing training of 10+ layer networks.
- **LayerNorm before the MLP** (pre-LN architecture, used in GPT-2 onward) stabilizes training far better than post-LN.

### Transfer learning
- Pretrained MLP weights (e.g., from a BERT or ViT FFN) transfer well to similar domains. Fine-tuning only the head (final linear layer) is fast and data-efficient.
- **LoRA** (Low-Rank Adaptation) works by inserting trainable low-rank matrices into existing weight matrices — conceptually equivalent to fine-tuning specific directions in the MLP's weight space.

### Diagnosing bad training
- **Loss not decreasing after many steps:** check LR (too low or zero?), check data pipeline (labels shuffled?), check that gradients are actually flowing (`.grad` not None).
- **NaN loss:** usually exploding gradients — add gradient clipping, reduce LR, check for inf/nan in data.
- **Flat loss from step 0:** check that the network output isn't all-zero (dead ReLU on first pass) — use He init and a smaller negative weight initialization region.

---

## Common Pitfalls & Debugging

| Symptom | Likely cause | Fix |
|---|---|---|
| ~50% accuracy from step 1 (binary) | Random init is fine — but loss not moving | LR too low, no gradient flow, wrong loss fn |
| Loss → NaN in first few steps | Exploding gradients | Clip gradients (max_norm=1.0), reduce LR |
| Dead neurons (ReLU outputs all zero) | Large negative pre-activation, bad init | He init, reduce weight magnitude, use Leaky ReLU |
| Loss oscillates wildly | LR too high | Use warmup + decay schedule |
| Val loss much worse than train loss | Overfitting | Add dropout, reduce model size, add regularization |
| Activations all near 0 or ±1 | Saturating activation (sigmoid/tanh) | Switch to ReLU/GELU |
| Very slow convergence | No normalization | Add LayerNorm or BatchNorm |

**How to inspect activations in PyTorch:**
```python
# Register a forward hook to capture activation statistics
def make_hook(name):
    def hook(module, inp, out):
        t = out.detach()
        print(f"{name}: mean={t.mean():.3f} std={t.std():.3f} "
              f"frac_zero={((t==0).float().mean()):.2f}")
    return hook

for name, layer in model.named_modules():
    if isinstance(layer, nn.ReLU):
        layer.register_forward_hook(make_hook(name))
```

**Dead ReLU detector:**
```python
def count_dead_relu(model, x_sample):
    dead = {}
    hooks = []
    def make_dead_hook(name):
        def hook(module, inp, out):
            dead[name] = (out == 0).float().mean().item()
        return hook
    for name, m in model.named_modules():
        if isinstance(m, nn.ReLU):
            hooks.append(m.register_forward_hook(make_dead_hook(name)))
    with torch.no_grad():
        model(x_sample)
    for h in hooks: h.remove()
    return dead  # values > 0.9 indicate dead neurons

dead_info = count_dead_relu(model, x_mnist)
print("Dead ReLU fractions:", dead_info)
```

---

## 2026 State of the Art

*Snapshot: mid-2026. Numbers and rankings move quickly.*

- **SwiGLU dominates LLM FFN blocks.** LLaMA 3 (Meta, 2024), Mistral, Gemma, Qwen, and virtually all frontier-scale open models use SwiGLU or its variants.
- **GELU remains standard for encoder models** (BERT-class) and is widely used in vision Transformers (ViT, CLIP).
- **Activation research is active at very large scale.** Mixture-of-Experts (MoE) architectures effectively make different "experts" (sub-MLPs) active per token — this is the key to Mixtral, GPT-4 (reported), and Gemini 1.5.
- **MLP-Mixer** (Tolstikhin et al. 2021) showed that an image model consisting entirely of MLP layers (no convolutions, no attention) can match ViT — evidence that the MLP itself is the key computational primitive.
- **Hypernetworks** generate weights for one network from another MLP — an active frontier for efficient adaptation and meta-learning.
- **Neural Tangent Kernel theory** provides infinite-width limits of MLPs, enabling analytical training dynamics analysis — important theoretical foundation as of 2023–2026.

---

## Hands-On Exercise

1. **XOR from scratch:** Implement a 2-layer MLP in pure NumPy (no PyTorch) that solves XOR: inputs `{[0,0],[0,1],[1,0],[1,1]}`, targets `{0,1,1,0}`. Implement forward pass and backprop manually. This is the "hello world" of neural networks.

2. **Activation function ablation:** Take the MNIST training loop in the code above. Replace `activation="relu"` with `"gelu"`, `"silu"`, and train for 5 epochs each. Plot training and validation accuracy curves. Which activation converges fastest? Which achieves highest final accuracy?

3. **Dead neuron experiment:** Initialize an MLP with large negative bias ($b = -5$ on the first layer). Run one forward pass. Count the fraction of dead ReLU neurons using the hook utility above. Then use Leaky ReLU instead and observe whether dead neurons are eliminated.

---

## Further Reading

- Nielsen, M. — *Neural Networks and Deep Learning* (free online, neuralnetworksanddeeplearning.com) — Chapter 1–3.
- Goodfellow, Bengio, Courville — *Deep Learning* (2016) — Chapter 6 (Feedforward Networks).
- Cybenko, G. (1989) — *Approximation by superpositions of a sigmoidal function* — original UAT.
- Hornik, K. (1991) — *Approximation capabilities of multilayer feedforward networks*.
- Ramachandran, P., Zoph, B., Le, Q. (2017) — *Searching for Activation Functions* (Swish/SiLU). arXiv:1710.05941.
- Hendrycks, D., Gimpel, K. (2016) — *Gaussian Error Linear Units (GELUs)*. arXiv:1606.08415.
- Shazeer, N. (2020) — *GLU Variants Improve Transformer* (SwiGLU). arXiv:2002.05202.
- Telgarsky, M. (2016) — *Benefits of depth in neural networks*. COLT 2016.
- Karpathy, A. — *Neural Networks: Zero to Hero* (YouTube playlist) — builds from scratch.

---

## Related Topics

- [Backpropagation](02-backpropagation.md) — how MLP weights are trained
- [Training Dynamics](03-training-dynamics.md) — init, normalization, dropout
- [CNNs](04-cnns.md) — spatial MLPs with weight sharing
- [RNNs & LSTMs](05-rnns-lstms-grus.md) — MLPs applied recurrently
- [Transformers & LLMs](../part-4-transformers-llms/README.md) — the FFN block inside every Transformer
- [Classical ML](../part-2-classical-ml/README.md) — logistic regression is a single neuron
