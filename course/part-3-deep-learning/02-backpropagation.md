# 3.2 Backpropagation

> [← Part 3 index](README.md) · [Course home](../../README.md)

**TL;DR.** Backpropagation is reverse-mode automatic differentiation applied to neural networks: a single forward pass computes the loss; a single backward pass propagates the error gradient from the loss back through every parameter via the chain rule, in $O(\text{network size})$ time. It is the sole reason deep learning is computationally tractable. This section derives the algorithm from first principles, walks through a fully numeric example on a 2-layer net, explains why PyTorch's autograd implements it automatically via a dynamic computation graph, and connects the math to practical phenomena — vanishing gradients, exploding gradients, and why residual connections fix both.

---

## Definition

**Backpropagation** is an algorithm for computing $\nabla_\theta \mathcal{L}$ — the gradient of a scalar loss $\mathcal{L}$ with respect to all parameters $\theta$ of a neural network — by applying the **chain rule of calculus in reverse order** through the computation graph. It is not a learning algorithm itself; it computes the gradients that the optimizer (SGD, Adam) then uses to update parameters.

More precisely: backpropagation is **reverse-mode automatic differentiation (reverse-mode AD)** restricted to computation graphs that are DAGs (directed acyclic graphs). The key insight is that if you can decompose a function into a chain of primitive operations, each with a known derivative, the chain rule gives the full gradient in one backward sweep.

---

## Intuition

Think of the neural network as a factory assembly line:

- **Forward pass:** raw materials ($\mathbf{x}$) enter, each machine (layer) does its transformation, the final product ($\hat{\mathbf{y}}$) comes out, and quality control (loss $\mathcal{L}$) scores the output.
- **Backward pass:** quality control sends back a "blame signal" — how much each worker's output contributed to the defect. The signal flows backward, each worker's contribution is quantified (the gradient), and workers adjust their calibration (weight update).

The genius of backprop is that this blame signal flows in $O(1)$ extra cost per layer because of the **delta trick**: once you know how much the final loss depends on a layer's output, you can compute how much it depends on that layer's input and parameters by a single matrix-vector product, reusing the activations already computed in the forward pass.

---

## The Math

### 3.2.1 Setup and Notation

Consider an $L$-layer MLP. Let:
- $\mathbf{z}^{(l)} = W^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}$ — pre-activation at layer $l$
- $\mathbf{h}^{(l)} = \phi(\mathbf{z}^{(l)})$ — post-activation; $\mathbf{h}^{(0)} = \mathbf{x}$
- $\hat{\mathbf{y}} = \mathbf{h}^{(L)}$ — network output
- $\mathcal{L}(\hat{\mathbf{y}}, \mathbf{y})$ — scalar loss (e.g., MSE or cross-entropy)

### 3.2.2 The Chain Rule

For any composed function $f \circ g$:

$$\frac{d(f \circ g)}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}$$

In vector form, if $\mathbf{z} = g(\mathbf{x})$ and $\ell = f(\mathbf{z})$:

$$\frac{\partial \ell}{\partial \mathbf{x}} = \left(\frac{\partial \mathbf{z}}{\partial \mathbf{x}}\right)^\top \frac{\partial \ell}{\partial \mathbf{z}} = J_{g}^\top \frac{\partial \ell}{\partial \mathbf{z}}$$

where $J_g$ is the Jacobian of $g$. The backward pass computes left-multiplications by transposed Jacobians, starting from $\partial \mathcal{L}/\partial \hat{\mathbf{y}}$.

### 3.2.3 The Error Signal (Delta)

Define the **error signal** (delta) at layer $l$:

$$\boldsymbol{\delta}^{(l)} \triangleq \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}} \in \mathbb{R}^{d_l}$$

**Output layer ($l = L$):** For MSE loss $\mathcal{L} = \frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$ with linear output:

$$\boldsymbol{\delta}^{(L)} = \hat{\mathbf{y}} - \mathbf{y}$$

For softmax + cross-entropy (the standard for classification):

$$\boldsymbol{\delta}^{(L)} = \hat{\mathbf{p}} - \mathbf{y}_{\text{one-hot}}$$

This elegantly clean result is why cross-entropy + softmax is the standard output combination.

**Hidden layers ($l < L$): The backprop recurrence:**

$$\boldsymbol{\delta}^{(l)} = \underbrace{\left(W^{(l+1)\top}\boldsymbol{\delta}^{(l+1)}\right)}_{\text{error from above}} \odot \underbrace{\phi'(\mathbf{z}^{(l)})}_{\text{activation gradient}}$$

This is the core of backprop: the error signal at layer $l$ is the weighted (by $W^{(l+1)\top}$) error from the next layer, gated by the activation derivative.

### 3.2.4 Parameter Gradients

Once $\boldsymbol{\delta}^{(l)}$ is computed:

$$\frac{\partial \mathcal{L}}{\partial W^{(l)}} = \boldsymbol{\delta}^{(l)} \left(\mathbf{h}^{(l-1)}\right)^\top \in \mathbb{R}^{d_l \times d_{l-1}}$$

$$\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)} \in \mathbb{R}^{d_l}$$

**Proof of the weight gradient:**

$$\frac{\partial \mathcal{L}}{\partial W^{(l)}_{ij}} = \frac{\partial \mathcal{L}}{\partial z^{(l)}_i} \cdot \frac{\partial z^{(l)}_i}{\partial W^{(l)}_{ij}} = \delta^{(l)}_i \cdot h^{(l-1)}_j$$

The outer product $\boldsymbol{\delta}^{(l)} (\mathbf{h}^{(l-1)})^\top$ assembles all these scalars into the matrix.

### 3.2.5 Full Algorithm

```
FORWARD PASS (store all z^(l) and h^(l)):
  h^(0) = x
  for l = 1 to L:
    z^(l) = W^(l) h^(l-1) + b^(l)
    h^(l) = phi(z^(l))
  L = loss(h^(L), y)

BACKWARD PASS:
  delta^(L) = dL/dh^(L) * phi'(z^(L))    # output delta
  for l = L down to 1:
    dL/dW^(l) = delta^(l) (h^(l-1))^T    # weight gradient
    dL/db^(l) = delta^(l)                 # bias gradient
    delta^(l-1) = (W^(l)^T delta^(l)) * phi'(z^(l-1))   # propagate

UPDATE:
  for each parameter theta:
    theta <- theta - lr * dL/dtheta
```

**Time complexity:** $O(\sum_l d_l d_{l-1})$ — same order as the forward pass. No redundant computation.

### 3.2.6 Fully Worked Numeric Example

Consider a tiny 2-layer net for a regression problem. Input: scalar $x = 0.5$. Layers: $[1 \to 2 \to 1]$. Activation: ReLU. MSE loss. Target: $y = 1.0$.

**Initial weights (chosen to be small/clean):**
$$W^{(1)} = \begin{bmatrix}0.4 \\ -0.3\end{bmatrix}, \; \mathbf{b}^{(1)} = \begin{bmatrix}0.1 \\ 0.2\end{bmatrix}, \; W^{(2)} = \begin{bmatrix}0.5 & 0.6\end{bmatrix}, \; b^{(2)} = 0.0$$

**FORWARD PASS:**

$$\mathbf{z}^{(1)} = W^{(1)} x + \mathbf{b}^{(1)} = \begin{bmatrix}0.4 \cdot 0.5 + 0.1 \\ -0.3 \cdot 0.5 + 0.2\end{bmatrix} = \begin{bmatrix}0.30 \\ 0.05\end{bmatrix}$$

$$\mathbf{h}^{(1)} = \text{ReLU}(\mathbf{z}^{(1)}) = \begin{bmatrix}\max(0, 0.30) \\ \max(0, 0.05)\end{bmatrix} = \begin{bmatrix}0.30 \\ 0.05\end{bmatrix}$$

$$z^{(2)} = W^{(2)}\mathbf{h}^{(1)} + b^{(2)} = 0.5 \cdot 0.30 + 0.6 \cdot 0.05 + 0 = 0.150 + 0.030 = 0.180$$

$$\hat{y} = \text{(no activation on output)} = 0.180$$

$$\mathcal{L} = \frac{1}{2}(0.180 - 1.0)^2 = \frac{1}{2}(0.820)^2 = \frac{1}{2}(0.6724) = 0.3362$$

**BACKWARD PASS:**

$$\delta^{(2)} = \frac{\partial \mathcal{L}}{\partial z^{(2)}} = (\hat{y} - y) = 0.180 - 1.0 = -0.820$$

Weight gradients for layer 2:
$$\frac{\partial \mathcal{L}}{\partial W^{(2)}} = \delta^{(2)} \cdot (\mathbf{h}^{(1)})^\top = -0.820 \times \begin{bmatrix}0.30 & 0.05\end{bmatrix} = \begin{bmatrix}-0.246 & -0.041\end{bmatrix}$$

$$\frac{\partial \mathcal{L}}{\partial b^{(2)}} = \delta^{(2)} = -0.820$$

Propagate to layer 1:
$$W^{(2)\top}\delta^{(2)} = \begin{bmatrix}0.5 \\ 0.6\end{bmatrix} \cdot (-0.820) = \begin{bmatrix}-0.410 \\ -0.492\end{bmatrix}$$

$$\phi'(\mathbf{z}^{(1)}) = \text{ReLU}'(\mathbf{z}^{(1)}) = \begin{bmatrix}\mathbb{1}[0.30 > 0] \\ \mathbb{1}[0.05 > 0]\end{bmatrix} = \begin{bmatrix}1 \\ 1\end{bmatrix}$$

$$\boldsymbol{\delta}^{(1)} = \begin{bmatrix}-0.410 \\ -0.492\end{bmatrix} \odot \begin{bmatrix}1 \\ 1\end{bmatrix} = \begin{bmatrix}-0.410 \\ -0.492\end{bmatrix}$$

Weight gradients for layer 1:
$$\frac{\partial \mathcal{L}}{\partial W^{(1)}} = \boldsymbol{\delta}^{(1)} \cdot x = \begin{bmatrix}-0.410 \\ -0.492\end{bmatrix} \cdot 0.5 = \begin{bmatrix}-0.205 \\ -0.246\end{bmatrix}$$

$$\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(1)}} = \begin{bmatrix}-0.410 \\ -0.492\end{bmatrix}$$

**SGD update with $\eta = 0.1$:**
$$W^{(2)}_{\text{new}} = \begin{bmatrix}0.5 \\ 0.6\end{bmatrix} - 0.1 \times \begin{bmatrix}-0.246 \\ -0.041\end{bmatrix} = \begin{bmatrix}0.5246 \\ 0.6041\end{bmatrix}$$

The weights have moved in the direction that reduces the loss (increased, since gradients were negative, which increases $\hat{y}$ toward the target $1.0$). ✓

### 3.2.7 Vanishing and Exploding Gradients

The recurrence $\boldsymbol{\delta}^{(l)} = W^{(l+1)\top}\boldsymbol{\delta}^{(l+1)} \odot \phi'(\mathbf{z}^{(l)})$ chains $L$ matrix-vector products and element-wise multiplications. The gradient magnitude at layer $l$ is roughly:

$$\left\|\boldsymbol{\delta}^{(l)}\right\| \approx \left\|\boldsymbol{\delta}^{(L)}\right\| \prod_{k=l+1}^{L} \|W^{(k)}\| \cdot \overline{\phi'_k}$$

where $\overline{\phi'_k}$ is the average activation derivative magnitude.

- **If $\|W^{(k)}\| \cdot \overline{\phi'_k} < 1$** repeatedly: gradients vanish exponentially → early layers barely update → training stalls.
- **If $\|W^{(k)}\| \cdot \overline{\phi'_k} > 1$** repeatedly: gradients explode → NaN loss.

**Sigmoid aggravates vanishing gradients** because $\sigma'(z) \leq 0.25$ always, so each layer multiplies gradients by at most $0.25 \cdot \|W\|$.

**The fixes:**
1. **ReLU:** $\phi'(z) = 1$ for active neurons — no shrinkage in the active regime.
2. **Residual connections:** $\mathbf{h} = \mathbf{x} + F(\mathbf{x})$ gives $\partial \mathcal{L}/\partial \mathbf{x} = \partial \mathcal{L}/\partial \mathbf{h} \cdot (1 + \partial F/\partial \mathbf{x})$ — the "+1" ensures a gradient highway regardless of $F$.
3. **Normalization (LayerNorm/BatchNorm):** keeps pre-activations in a well-conditioned range, preventing both saturation and explosion.
4. **Gradient clipping:** caps $\|\nabla_\theta \mathcal{L}\|$ to `max_norm` before the update — essential for RNN/Transformer training.
5. **Careful initialization:** He/Xavier ensure that $\|W^{(l)}\|$ starts near 1 in expectation.

### 3.2.8 Automatic Differentiation (Autograd)

Manual backprop as above is tedious and error-prone. Modern frameworks implement **automatic differentiation**:

- **Forward pass:** record each primitive operation ($+$, $\times$, $\sin$, $\text{matmul}$, etc.) into a **tape** (dynamic computation graph in PyTorch; static graph in TensorFlow's `tf.function`).
- **Backward pass:** traverse the tape in reverse order, applying each primitive's known backward rule (VJP — Vector Jacobian Product).

This means: if you can write the forward pass in PyTorch, backprop is free. You never write gradients by hand.

---

## Code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────
# 1. NumPy from-scratch backprop (exactly the
#    worked example above, no autograd)
# ─────────────────────────────────────────────
import numpy as np

def relu(z): return np.maximum(0, z)
def relu_prime(z): return (z > 0).astype(float)

# Network: [1 -> 2 -> 1], ReLU hidden, MSE loss
W1 = np.array([[0.4], [-0.3]])    # (2,1)
b1 = np.array([0.1, 0.2])         # (2,)
W2 = np.array([[0.5, 0.6]])       # (1,2)
b2 = np.array([0.0])              # (1,)
x = np.array([[0.5]])             # (1,1)
y = 1.0
lr = 0.1

# FORWARD
z1 = (W1 @ x).flatten() + b1     # (2,)  -> [0.30, 0.05]
h1 = relu(z1)                    # (2,)  -> [0.30, 0.05]
z2 = (W2 @ h1[:, None]).flatten() + b2  # (1,) -> [0.18]
y_hat = z2[0]                    # scalar
loss = 0.5 * (y_hat - y) ** 2
print(f"Forward: z1={z1}, h1={h1}, yhat={y_hat:.4f}, loss={loss:.4f}")

# BACKWARD
delta2 = np.array([y_hat - y])             # (1,) = [-0.82]
dW2 = delta2[:, None] @ h1[None, :]       # (1,2) outer product
db2 = delta2

delta1 = (W2.T @ delta2[:, None]).flatten() * relu_prime(z1)  # (2,)
dW1 = delta1[:, None] @ x.T               # (2,1)
db1 = delta1

print(f"dW2={dW2}, db2={db2}")
print(f"dW1={dW1.flatten()}, db1={db1}")

# UPDATE
W2 -= lr * dW2
b2 -= lr * db2
W1 -= lr * dW1
b1 -= lr * db1

# Verify: second forward pass should have lower loss
z1_new = (W1 @ x).flatten() + b1
h1_new = relu(z1_new)
z2_new = (W2 @ h1_new[:, None]).flatten() + b2
y_hat_new = z2_new[0]
loss_new = 0.5 * (y_hat_new - y) ** 2
print(f"\nAfter update: yhat={y_hat_new:.4f}, loss={loss_new:.4f}  (was {loss:.4f})")


# ─────────────────────────────────────────────
# 2. The same thing in PyTorch autograd
#    (verifies our manual math)
# ─────────────────────────────────────────────
torch.manual_seed(0)
W1t = torch.tensor([[0.4], [-0.3]], dtype=torch.float32, requires_grad=True)
b1t = torch.tensor([0.1, 0.2],    dtype=torch.float32, requires_grad=True)
W2t = torch.tensor([[0.5, 0.6]],  dtype=torch.float32, requires_grad=True)
b2t = torch.tensor([0.0],         dtype=torch.float32, requires_grad=True)
xt  = torch.tensor([[0.5]])
yt  = torch.tensor([1.0])

# Forward (autograd records the graph)
z1t = (W1t @ xt).squeeze() + b1t
h1t = F.relu(z1t)
z2t = (W2t @ h1t.unsqueeze(1)).squeeze() + b2t
loss_t = 0.5 * (z2t - yt).pow(2).sum()

loss_t.backward()   # single backward call computes ALL gradients

print(f"\nAutograd dW2: {W2t.grad.numpy()}")   # should match manual
print(f"Autograd dW1: {W1t.grad.numpy().flatten()}")


# ─────────────────────────────────────────────
# 3. Implementing micrograd-style autograd
#    (builds intuition for how .backward() works)
# ─────────────────────────────────────────────
class Value:
    """Scalar autograd node — Karpathy micrograd style."""
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad  += out.grad   # dout/dself = 1
            other.grad += out.grad   # dout/dother = 1
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad  += other.data * out.grad  # dout/dself = other
            other.grad += self.data  * out.grad  # dout/dother = self
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,), "relu")
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        # Topological sort, then call _backward in reverse
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev: build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo): v._backward()

# Test: (0.5 * 0.4 + 0.1) * 0.5 = 0.30 * 0.5 = 0.15
a = Value(0.5, label="x")
w = Value(0.4, label="w")
b = Value(0.1, label="b")
z = a * w + b        # z = 0.30
h = z.relu()          # h = 0.30 (ReLU passes positive)
L = h * Value(0.5, label="w2")  # L = 0.15
L.backward()
print(f"\nmicrograd: dL/dw = {w.grad:.4f}")  # chain rule: dL/dz * dz/dw = 0.5 * 0.5 = 0.25


# ─────────────────────────────────────────────
# 4. Inspecting the computation graph
# ─────────────────────────────────────────────
x4 = torch.randn(1, 3, requires_grad=True)
W4 = torch.randn(4, 3, requires_grad=True)
b4 = torch.randn(4,    requires_grad=True)
h4 = F.relu(x4 @ W4.T + b4)
L4 = h4.sum()
L4.backward()

print(f"\nComputation graph depth (approx): W4.grad shape = {W4.grad.shape}")
# Each .grad is populated after .backward(); no graph traversal needed manually.


# ─────────────────────────────────────────────
# 5. Vanishing gradient demonstration
# ─────────────────────────────────────────────
def gradient_norms_by_depth(n_layers=20, activation="sigmoid"):
    """Show gradient norms across layers for deep nets."""
    act_fn = torch.sigmoid if activation == "sigmoid" else F.relu
    x5 = torch.randn(1, 50)
    # Build a deep net manually
    W_list = [torch.randn(50, 50, requires_grad=True) * 0.5 for _ in range(n_layers)]
    b_list = [torch.zeros(50, requires_grad=True) for _ in range(n_layers)]

    h = x5
    for W, b in zip(W_list, b_list):
        h = act_fn(h @ W + b)

    loss5 = h.sum()
    loss5.backward()

    norms = [W.grad.norm().item() for W in W_list]
    print(f"\n{activation.upper()} gradient norms (L1→L{n_layers}):")
    print([f"{n:.2e}" for n in norms[::4]])   # sample every 4th layer

gradient_norms_by_depth(20, "sigmoid")
gradient_norms_by_depth(20, "relu")
```

---

## Diagrams

Forward and backward passes through a 2-layer network, with the chain-rule annotation:

![Backpropagation computation graph](../../assets/part3-backprop-graph.svg)

---

## Best Practices & How to Improve

### Always use autograd; verify with finite differences
For research code, verify your custom layers with the **gradient check**:

```python
def grad_check(f, x, eps=1e-5):
    """Numerical vs analytical gradient."""
    analytical = torch.autograd.grad(f(x).sum(), x)[0]
    numerical = torch.zeros_like(x)
    for i in range(x.numel()):
        x_plus  = x.clone(); x_plus.view(-1)[i]  += eps
        x_minus = x.clone(); x_minus.view(-1)[i] -= eps
        numerical.view(-1)[i] = (f(x_plus).sum() - f(x_minus).sum()) / (2 * eps)
    max_err = (analytical - numerical).abs().max().item()
    print(f"Max gradient error: {max_err:.2e}  {'OK' if max_err < 1e-4 else 'FAIL'}")
```

PyTorch also provides `torch.autograd.gradcheck` for this.

### Gradient clipping
For RNNs and Transformers, always clip:
```python
optimizer.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
```

Clipping by global norm (not per-parameter) is standard. Typical `max_norm` values: 1.0 for transformers, 5.0 for RNNs.

### Mixed precision training
With `torch.autocast`, forward pass uses bfloat16 (faster); loss scaling prevents underflow in gradients:

```python
scaler = torch.cuda.amp.GradScaler()
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    loss = model(x)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### Gradient accumulation
For large batch sizes that don't fit in memory:
```python
accumulation_steps = 4
for i, (x, y) in enumerate(loader):
    loss = model(x, y) / accumulation_steps
    loss.backward()    # accumulates .grad
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### Residual connections fix vanishing gradients
The residual block $\mathbf{h} = \mathbf{x} + F(\mathbf{x})$ adds a skip path:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{h}} \underbrace{\frac{\partial \mathbf{h}}{\partial \mathbf{x}}}_{I + \frac{\partial F}{\partial \mathbf{x}}}$$

The identity term $I$ ensures a gradient highway even if $\partial F/\partial \mathbf{x} \approx 0$ — this is why ResNet/Transformers can train 100+ layers.

---

## Common Pitfalls & Debugging

| Symptom | Likely cause | Diagnostic / Fix |
|---|---|---|
| `loss.backward()` raises RuntimeError | Non-leaf tensor with no grad, or in-place op on tensor in graph | Check `requires_grad`; avoid in-place ops (`.add_()`) on tensors that need gradients |
| Gradients are None | Called `optimizer.zero_grad()` before `.grad` accessed, or forward pass not called | Always check gradients right after `.backward()` |
| NaN gradients | Exploding gradients or NaN in activations (log(0), 0/0) | Clip gradients; add `eps` inside log; inspect with `torch.autograd.detect_anomaly()` |
| Gradients identical across batch | Incorrect broadcasting, loss not summed/meaned properly | Print gradient shapes; verify loss reduction |
| Slow backward pass | Storing unnecessary intermediate tensors | Use `torch.no_grad()` in eval mode; detach tensors you don't need gradients for |
| Memory leak in training loop | Keeping references to the computation graph | Call `optimizer.zero_grad()` each step; don't accumulate `loss.item()` as `loss` |

**Anomaly detection for NaN debugging:**
```python
torch.autograd.set_detect_anomaly(True)
# Now .backward() will raise an error with a stack trace pointing to the first NaN
```

Turn this off in production — it's ~2–5x slower.

**Visualize the computation graph:**
```python
# pip install torchviz
from torchviz import make_dot
x = torch.randn(1, 4, requires_grad=True)
y = model(x)
make_dot(y, params=dict(model.named_parameters())).render("graph", format="png")
```

---

## 2026 State of the Art

*Snapshot: mid-2026.*

- **PyTorch 2.x `torch.compile`** compiles the computation graph (via Triton/TorchInductor) for 1.5–4× speedup on training, without changing the backprop interface.
- **FlashAttention-3** uses a custom CUDA backward pass that fuses attention + softmax gradients, cutting memory from $O(N^2)$ to $O(N)$ during backprop.
- **Gradient checkpointing (activation recomputation)** is now standard for training large models: instead of storing all activations for backprop, recompute them on the backward pass. Halves memory at ~30% compute overhead. `torch.utils.checkpoint` provides this.
- **Distributed backprop** (FSDP, DeepSpeed ZeRO-3) shards gradients and optimizer states across GPUs — essential for models with billions of parameters.
- **Second-order methods** (K-FAC, Shampoo) approximate the Hessian-vector product for better-conditioned gradient updates. Shampoo is used at Google for some production training runs.

---

## Hands-On Exercise

1. **From-scratch backprop:** Implement the full 2-layer backprop example in NumPy (it is in the code section above). Then extend it to 3 layers and verify that after 100 SGD steps the network achieves near-zero loss on the single training example.

2. **Build micrograd:** Follow Andrej Karpathy's *Neural Networks: Zero to Hero* lecture 1. Build the `Value` class with `+`, `*`, `**`, `tanh`, and `backward()`. Train a 2-layer MLP on the moons dataset using only your micrograd engine.

3. **Gradient flow analysis:** Train the deep sigmoid vs. deep ReLU nets from the code section. Plot gradient norm vs. layer depth for both. Visually confirm that sigmoid shows vanishing gradients while ReLU maintains gradient flow. Then add a residual connection and observe the improvement.

---

## Further Reading

- Rumelhart, D.E., Hinton, G.E., Williams, R.J. (1986) — *Learning representations by back-propagating errors*. Nature, 323, 533–536. The original paper.
- Goodfellow, Bengio, Courville — *Deep Learning* (2016), Chapter 6.5 (Back-Propagation).
- Karpathy, A. — *The spelled-out intro to neural networks and backpropagation: building micrograd* (YouTube, 2022). Essential viewing — builds autograd from scratch in 2 hours.
- Baydin et al. (2018) — *Automatic Differentiation in Machine Learning: a Survey*. JMLR 18(153). Comprehensive survey of AD methods.
- He et al. (2015) — *Deep Residual Learning for Image Recognition* (arXiv:1512.03385). Residual connections to fix vanishing gradients.
- Pascanu et al. (2013) — *On the difficulty of training recurrent neural networks* (arXiv:1211.5063). Vanishing/exploding gradient analysis.

---

## Related Topics

- [Neurons & MLPs](01-neurons-mlps.md) — what backprop trains
- [Training Dynamics](03-training-dynamics.md) — init, normalization, and other tools that make backprop work
- [CNNs](04-cnns.md) — backprop through convolutional layers
- [RNNs & LSTMs](05-rnns-lstms-grus.md) — Backpropagation Through Time (BPTT)
- [Transformers & LLMs](../part-4-transformers-llms/README.md) — autograd enables training 100B+ parameter models
