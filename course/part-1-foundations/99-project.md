# Part 1 Project — From Scratch to Autograd

> [← Part 1 index](README.md) · [Course home](../README.md)

**TL;DR.** You will build linear regression and logistic regression entirely from scratch in NumPy — deriving every gradient by hand — and then re-implement them in PyTorch to verify that `loss.backward()` produces identical gradients. Along the way you will close the loop between calculus, linear algebra, probability, and the Python stack covered in Part 1. Completing this project puts you in a strong position to understand why neural networks look the way they do and why training them is, at its core, just repeated application of the chain rule.

---

## Overview and Learning Goals

| Goal | What you will build |
|---|---|
| Derive gradients from first principles | MSE gradient, sigmoid gradient, cross-entropy gradient |
| Implement optimization | Batch GD, mini-batch SGD, convergence check |
| Verify correctness | Compare NumPy vs PyTorch gradients numerically |
| Understand regularization | L2 penalty derivation from MAP/Bayesian perspective |
| Read loss curves | Diagnose underfitting, overfitting, and divergence |

**Prerequisites:** §1.1 (linear algebra), §1.2 (probability), §1.4 (calculus/optimization), §1.5 (Python ML stack).

---

## Part A — Data Generation

### A.1 Regression Dataset

Generate **500 samples** from the linear model:

```
y = 3·x₁ − 2·x₂ + 1 + ε,     ε ~ N(0, 0.5²)
```

The true weight vector is `w* = [3, -2]` with bias `b* = 1`.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(42)

# -------------------------------------------------------
# A.1 Regression data
# -------------------------------------------------------
N_REG = 500
D     = 2           # number of features

X_reg = rng.standard_normal((N_REG, D)).astype(np.float64)
w_true = np.array([3.0, -2.0])
b_true = 1.0
noise  = rng.normal(0, 0.5, size=N_REG)
y_reg  = X_reg @ w_true + b_true + noise   # shape (500,)

# Augment X with a column of ones so bias is absorbed into w
# X_aug shape: (500, 3)  — w_aug = [w₁, w₂, b]
ones   = np.ones((N_REG, 1))
X_aug  = np.hstack([X_reg, ones])           # shape (500, 3)
w_aug_true = np.array([3.0, -2.0, 1.0])    # for reference

print(f"Regression: X shape {X_aug.shape}, y shape {y_reg.shape}")
print(f"y stats: mean={y_reg.mean():.2f}, std={y_reg.std():.2f}")

# Sanity check: predicted y from true weights should be close to y
y_hat_check = X_aug @ w_aug_true
residuals   = y_reg - y_hat_check
print(f"Residual std (should ≈ 0.5): {residuals.std():.3f}")
```

### A.2 Binary Classification Dataset

Generate **400 samples** from two Gaussians:

- Class 0 (200 samples): `x ~ N([-1, -1], I)`
- Class 1 (200 samples): `x ~ N([+1, +1], I)`

```python
# -------------------------------------------------------
# A.2 Binary classification data
# -------------------------------------------------------
N_CLS = 400

X_cls0 = rng.multivariate_normal(mean=[-1, -1], cov=np.eye(2), size=N_CLS // 2)
X_cls1 = rng.multivariate_normal(mean=[+1, +1], cov=np.eye(2), size=N_CLS // 2)

X_cls  = np.vstack([X_cls0, X_cls1]).astype(np.float64)   # (400, 2)
y_cls  = np.array([0] * (N_CLS // 2) + [1] * (N_CLS // 2), dtype=np.float64)

# Augment with bias column
X_cls_aug = np.hstack([X_cls, np.ones((N_CLS, 1))])        # (400, 3)

# Train/test split (80/20) without sklearn — manual index shuffle
idx    = rng.permutation(N_CLS)
split  = int(0.8 * N_CLS)
tr_idx, te_idx = idx[:split], idx[split:]

X_tr, y_tr = X_cls_aug[tr_idx], y_cls[tr_idx]
X_te, y_te = X_cls_aug[te_idx], y_cls[te_idx]

print(f"Classification: train {X_tr.shape}, test {X_te.shape}")
print(f"Class balance train: {y_tr.mean():.2f}")   # should be near 0.5

# Visualise (optional)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(*X_reg[:, :2].T, c=y_reg, cmap="coolwarm", s=8, alpha=0.6)
axes[0].set_title("Regression dataset (colour = target value)")
axes[1].scatter(*X_cls[:, :2].T, c=y_cls, cmap="bwr", s=8, alpha=0.6)
axes[1].set_title("Classification dataset (red=1, blue=0)")
plt.tight_layout()
plt.savefig("part1_data.png", dpi=120)
plt.show()
```

---

## Part B — Linear Regression from Scratch

### B.1 Gradient Derivation (Step by Step)

**Setup.** Let `X ∈ ℝ^{N×D}` (with a bias column absorbed), `w ∈ ℝ^D`, `y ∈ ℝ^N`.

**Loss.**
```
L(w) = (1/N) ‖Xw − y‖²
     = (1/N) Σᵢ (xᵢᵀw − yᵢ)²
```

**Gradient (step by step).**

Let `r = Xw − y` (residual vector, shape `N`). Then:

```
L = (1/N) rᵀr

∂L/∂w = (1/N) · ∂/∂w [ (Xw−y)ᵀ(Xw−y) ]
       = (1/N) · 2 (Xw−y)ᵀ · X        ← matrix chain rule
       = (2/N) Xᵀ(Xw − y)             ← transpose to get column vector
```

This is a `D`-dimensional vector — one partial derivative per weight.

**Gradient descent update:**
```
w ← w − η · (2/N) Xᵀ(Xw − y)
```

**Vectorized implementation.**

```python
# -------------------------------------------------------
# B.2 Batch gradient descent for linear regression
# -------------------------------------------------------

def mse_loss(w, X, y):
    """Mean squared error. w:(D,), X:(N,D), y:(N,) → scalar."""
    residual = X @ w - y              # shape (N,)
    return np.mean(residual ** 2)

def mse_gradient(w, X, y):
    """∇_w MSE = (2/N) Xᵀ(Xw−y). Returns shape (D,)."""
    N = X.shape[0]
    residual = X @ w - y              # shape (N,)
    return (2.0 / N) * (X.T @ residual)   # shape (D,)

def train_linear_regression(
    X, y,
    lr: float = 0.01,
    max_epochs: int = 500,
    tol: float = 1e-6,
    verbose: bool = True,
):
    """
    Batch gradient descent for MSE linear regression.

    Returns
    -------
    w         : final weight vector, shape (D,)
    loss_hist : list of loss values per epoch
    """
    N, D = X.shape
    w = np.zeros(D)          # initialise at zero
    loss_hist = []

    for epoch in range(max_epochs):
        loss = mse_loss(w, X, y)
        loss_hist.append(loss)

        grad = mse_gradient(w, X, y)
        w    = w - lr * grad         # gradient descent step

        # Convergence check: stop if gradient norm is tiny
        if np.linalg.norm(grad) < tol:
            if verbose:
                print(f"Converged at epoch {epoch+1}")
            break

        if verbose and (epoch % 50 == 0 or epoch == max_epochs - 1):
            print(f"Epoch {epoch:4d} | loss = {loss:.6f} | ‖grad‖ = {np.linalg.norm(grad):.2e}")

    return w, loss_hist

# Train
w_gd, loss_hist = train_linear_regression(X_aug, y_reg, lr=0.05, max_epochs=500)
print(f"\nLearned weights: {w_gd}")
print(f"True    weights: {w_aug_true}")
print(f"Weight error ‖w_gd − w*‖: {np.linalg.norm(w_gd - w_aug_true):.4f}")

# Plot loss curve
plt.figure(figsize=(7, 4))
plt.semilogy(loss_hist)
plt.xlabel("Epoch")
plt.ylabel("MSE Loss (log scale)")
plt.title("Linear Regression — Gradient Descent Convergence")
plt.grid(True)
plt.tight_layout()
plt.savefig("linear_regression_loss.png", dpi=120)
plt.show()
```

### B.3 Analytical Closed-Form Solution

For linear regression there exists an exact solution (the **Normal Equation**):

```
w* = (XᵀX)⁻¹ Xᵀy
```

**Derivation.** Set `∇L = 0`:

```
(2/N) Xᵀ(Xw − y) = 0
XᵀXw = Xᵀy
w* = (XᵀX)⁻¹ Xᵀy      ← if XᵀX is invertible
```

```python
# -------------------------------------------------------
# B.3 Normal equation
# -------------------------------------------------------

def normal_equation(X, y):
    """
    Closed-form solution: w* = (XᵀX)⁻¹ Xᵀy.

    Warning: O(D³) inversion — infeasible for D > ~10,000.
    Also fails if XᵀX is singular (collinear features).
    """
    XtX = X.T @ X             # (D, D)
    Xty = X.T @ y             # (D,)
    return np.linalg.solve(XtX, Xty)   # numerically stable; avoids explicit inv

w_analytical = normal_equation(X_aug, y_reg)
print(f"Analytical weights: {w_analytical}")
print(f"GD vs analytical:   ‖Δw‖ = {np.linalg.norm(w_gd - w_analytical):.2e}")

# -------------------------------------------------------
# B.4 When the analytical solution fails
# -------------------------------------------------------

# Singular XᵀX occurs when columns are linearly dependent (multicollinearity)
X_singular = np.hstack([X_aug, X_aug[:, [0]]])   # duplicate column 0
XtX_sing   = X_singular.T @ X_singular
print(f"\nSingular matrix? rank = {np.linalg.matrix_rank(XtX_sing)}")
# np.linalg.solve(XtX_sing, ...) will raise LinAlgError

# Fix: use pseudo-inverse (least-norm solution), ridge regression, or remove duplicate
w_lstsq, *_ = np.linalg.lstsq(X_singular, y_reg, rcond=None)
print(f"lstsq succeeds on singular system: {w_lstsq}")
# lstsq uses SVD internally — always numerically safe
```

**Decision rule for analytical vs iterative:**

| Condition | Use |
|---|---|
| D ≤ 10,000, N fits in RAM | Normal equation (`np.linalg.solve`) |
| D > 10,000 or N too large | Gradient descent or stochastic GD |
| Collinear features | `np.linalg.lstsq` or ridge regression |
| Online / streaming data | Mini-batch SGD |

---

## Part C — Logistic Regression from Scratch

### C.1 Sigmoid Gradient Derivation

**Sigmoid function:**
```
σ(z) = 1 / (1 + e^{−z})
```

**Key identity** (derive via quotient rule):
```
dσ/dz = σ(z) · (1 − σ(z))
```

*Proof:*
```
dσ/dz = d/dz [ (1 + e^{−z})^{−1} ]
       = − (1 + e^{−z})^{−2} · (−e^{−z})
       = e^{−z} / (1 + e^{−z})²
       = [1/(1+e^{−z})] · [e^{−z}/(1+e^{−z})]
       = σ(z) · (1 − σ(z))   ✓
```

### C.2 Binary Cross-Entropy Gradient Derivation

**Model:** `ŷᵢ = σ(xᵢᵀw)` where `w` includes the bias in the augmented `x`.

**Loss (binary cross-entropy / log loss):**
```
L(w) = −(1/N) Σᵢ [ yᵢ log ŷᵢ + (1−yᵢ) log(1−ŷᵢ) ]
```

**Gradient (step by step):**

Let `zᵢ = xᵢᵀw` and `ŷᵢ = σ(zᵢ)`. Apply chain rule:

```
∂L/∂w = (1/N) Σᵢ [ ∂L/∂ŷᵢ · ∂ŷᵢ/∂zᵢ · ∂zᵢ/∂w ]

∂L/∂ŷᵢ = −[ yᵢ/ŷᵢ − (1−yᵢ)/(1−ŷᵢ) ]
         = (ŷᵢ − yᵢ) / [ŷᵢ(1−ŷᵢ)]

∂ŷᵢ/∂zᵢ = ŷᵢ(1−ŷᵢ)           ← sigmoid gradient

∂zᵢ/∂w  = xᵢ

Multiplying:
∂L/∂w = (1/N) Σᵢ (ŷᵢ − yᵢ) xᵢ
       = (1/N) Xᵀ(ŷ − y)       ← vectorised form
```

The elegant result: the gradient of logistic regression is structurally identical to linear regression — just replace the residual `(Xw − y)` with `(σ(Xw) − y)`.

### C.3 Implementation

```python
# -------------------------------------------------------
# C.3 Logistic regression from scratch
# -------------------------------------------------------

def sigmoid(z):
    """Numerically stable sigmoid."""
    # Clip z to avoid overflow in exp; sigmoid(±500) ≈ 0 or 1 anyway
    z = np.clip(z, -500, 500)
    return np.where(z >= 0,
                    1.0 / (1.0 + np.exp(-z)),
                    np.exp(z) / (1.0 + np.exp(z)))

def bce_loss(w, X, y, eps=1e-15):
    """Binary cross-entropy loss."""
    y_hat = sigmoid(X @ w)
    y_hat = np.clip(y_hat, eps, 1 - eps)   # avoid log(0)
    return -np.mean(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat))

def bce_gradient(w, X, y):
    """∇L = (1/N) Xᵀ(σ(Xw) − y)."""
    N = X.shape[0]
    y_hat = sigmoid(X @ w)
    return (1.0 / N) * (X.T @ (y_hat - y))

def accuracy(w, X, y):
    """Binary classification accuracy."""
    y_hat = sigmoid(X @ w) >= 0.5
    return np.mean(y_hat == y)

def train_logistic_regression(
    X_tr, y_tr, X_te, y_te,
    lr: float = 0.1,
    batch_size: int = 32,
    max_epochs: int = 100,
    verbose: bool = True,
):
    """
    Mini-batch SGD for logistic regression.
    """
    N, D = X_tr.shape
    w         = np.zeros(D)
    loss_hist = []
    acc_hist  = []
    idx       = np.arange(N)

    for epoch in range(max_epochs):
        # Shuffle training data
        np.random.default_rng(epoch).shuffle(idx)

        for start in range(0, N, batch_size):
            batch = idx[start : start + batch_size]
            X_b, y_b = X_tr[batch], y_tr[batch]
            grad = bce_gradient(w, X_b, y_b)
            w    = w - lr * grad

        loss = bce_loss(w, X_te, y_te)
        acc  = accuracy(w, X_te, y_te)
        loss_hist.append(loss)
        acc_hist.append(acc)

        if verbose and (epoch % 20 == 0 or epoch == max_epochs - 1):
            print(f"Epoch {epoch:3d} | test loss = {loss:.4f} | test acc = {acc:.3f}")

    return w, loss_hist, acc_hist

w_cls, loss_hist_cls, acc_hist_cls = train_logistic_regression(
    X_tr, y_tr, X_te, y_te,
    lr=0.3, batch_size=32, max_epochs=100,
)
print(f"\nFinal test accuracy: {acc_hist_cls[-1]:.3f}")

# -------------------------------------------------------
# C.4 Decision boundary visualisation
# -------------------------------------------------------

def plot_decision_boundary(w, X, y, title="Decision Boundary"):
    """
    For 2-D data (3 weights including bias), plot the boundary.
    Decision boundary: σ(w₀x₀ + w₁x₁ + w₂) = 0.5
    → w₀x₀ + w₁x₁ + w₂ = 0
    → x₁ = -(w₀x₀ + w₂) / w₁
    """
    x0_range = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 200)
    x1_boundary = -(w[0] * x0_range + w[2]) / w[1]

    plt.figure(figsize=(6, 5))
    plt.scatter(X[y == 0, 0], X[y == 0, 1], c="steelblue", s=15, label="Class 0", alpha=0.7)
    plt.scatter(X[y == 1, 0], X[y == 1, 1], c="tomato",    s=15, label="Class 1", alpha=0.7)
    plt.plot(x0_range, x1_boundary, "k--", lw=2, label="Decision boundary")
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig("logistic_boundary.png", dpi=120)
    plt.show()

plot_decision_boundary(
    w_cls,
    X_cls_aug[te_idx],      # test set (original 2-D coords + bias)
    y_te,
    title="Logistic Regression Decision Boundary",
)
```

---

## Part D — PyTorch Re-Implementation

### D.1 Mapping NumPy → PyTorch (Side by Side)

| NumPy | PyTorch | Notes |
|---|---|---|
| `np.zeros(D)` | `torch.zeros(D, requires_grad=True)` | Marks for autograd |
| `X @ w` | `X @ w` | Both support `@` (matmul) |
| `np.mean(...)` | `torch.mean(...)` | Same semantics |
| `grad = (2/N) * X.T @ (X @ w - y)` | `loss.backward()` then `w.grad` | Autograd computes this |
| `w -= lr * grad` | `with torch.no_grad(): w -= lr * w.grad` | Must be inside no_grad block |

### D.2 Linear Regression in PyTorch

```python
import torch

# Convert NumPy arrays to PyTorch tensors (float64 for numerical precision)
X_t = torch.from_numpy(X_aug).double()    # (500, 3)
y_t = torch.from_numpy(y_reg).double()    # (500,)

# Learnable weights — must be a leaf with requires_grad=True
w_pt = torch.zeros(3, dtype=torch.float64, requires_grad=True)

lr_pt = 0.05
loss_hist_pt = []

for epoch in range(300):
    # Forward pass
    y_hat = X_t @ w_pt               # shape (500,)
    loss  = torch.mean((y_hat - y_t) ** 2)   # MSE scalar

    # Backward pass — builds gradients in w_pt.grad
    loss.backward()

    # Gradient descent step — must be inside no_grad to avoid tracking this op
    with torch.no_grad():
        w_pt -= lr_pt * w_pt.grad

    # CRITICAL: zero gradients before next backward (they accumulate otherwise)
    w_pt.grad.zero_()

    loss_hist_pt.append(loss.item())   # .item() converts scalar tensor → Python float

print(f"PyTorch weights: {w_pt.detach().numpy()}")
print(f"NumPy GD weights: {w_gd}")
print(f"‖PyTorch − NumPy‖: {np.linalg.norm(w_pt.detach().numpy() - w_gd):.2e}")
```

### D.3 Gradient Comparison Test — The Most Important Validation

The key test: ensure that `loss.backward()` computes exactly the same gradient as your hand-derived formula.

```python
# -------------------------------------------------------
# D.3 Gradient agreement test
# -------------------------------------------------------

def numpy_mse_gradient(w_np, X_np, y_np):
    """Hand-derived MSE gradient."""
    N = X_np.shape[0]
    return (2.0 / N) * (X_np.T @ (X_np @ w_np - y_np))

# Use a random weight vector (not zero, so gradient is nonzero)
w_test_np = np.array([0.5, -0.3, 0.1])
w_test_pt = torch.tensor(w_test_np, dtype=torch.float64, requires_grad=True)

# NumPy gradient
grad_numpy = numpy_mse_gradient(w_test_np, X_aug, y_reg)

# PyTorch gradient
X_t2 = torch.from_numpy(X_aug).double()
y_t2 = torch.from_numpy(y_reg).double()
loss_pt = torch.mean((X_t2 @ w_test_pt - y_t2) ** 2)
loss_pt.backward()
grad_pytorch = w_test_pt.grad.numpy()

# Compare
max_diff = np.max(np.abs(grad_numpy - grad_pytorch))
print(f"Max gradient difference (NumPy vs PyTorch): {max_diff:.2e}")
assert max_diff < 1e-10, f"Gradients disagree! diff = {max_diff}"
print("PASSED: gradients agree to within 1e-10")

# -------------------------------------------------------
# D.4 Logistic regression gradient comparison
# -------------------------------------------------------

def numpy_bce_gradient(w_np, X_np, y_np):
    N = X_np.shape[0]
    y_hat = sigmoid(X_np @ w_np)
    return (1.0 / N) * (X_np.T @ (y_hat - y_np))

w_cls_test_np = np.array([0.4, 0.6, -0.1])
w_cls_test_pt = torch.tensor(w_cls_test_np, dtype=torch.float64, requires_grad=True)

X_c  = torch.from_numpy(X_tr).double()
y_c  = torch.from_numpy(y_tr).double()

# PyTorch BCE loss
y_hat_pt = torch.sigmoid(X_c @ w_cls_test_pt)
eps = 1e-15
bce_pt   = -torch.mean(y_c * torch.log(y_hat_pt + eps) +
                        (1 - y_c) * torch.log(1 - y_hat_pt + eps))
bce_pt.backward()
grad_cls_pt = w_cls_test_pt.grad.numpy()

# NumPy gradient
grad_cls_np = numpy_bce_gradient(w_cls_test_np, X_tr, y_tr)

diff_cls = np.max(np.abs(grad_cls_np - grad_cls_pt))
print(f"\nLogistic BCE gradient diff: {diff_cls:.2e}")
assert diff_cls < 1e-8
print("PASSED: logistic gradients agree")
```

### D.4 Using `torch.nn` — The Idiomatic Way

```python
import torch.nn as nn
import torch.optim as optim

# Linear regression with torch.nn
class LinearModel(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, 1, bias=False)
        # bias=False because we already include bias in X_aug column 3

    def forward(self, x):
        return self.linear(x).squeeze(-1)

# Note: nn.Linear includes bias=True by default.
# Our augmented X already has a bias column, so we set bias=False.

model_pt = LinearModel(in_features=3).double()
optimizer_pt = optim.SGD(model_pt.parameters(), lr=0.05)
criterion_pt = nn.MSELoss()

X_tt = torch.from_numpy(X_aug).double()
y_tt = torch.from_numpy(y_reg).double()

for epoch in range(300):
    model_pt.train()
    optimizer_pt.zero_grad()
    preds = model_pt(X_tt)
    loss  = criterion_pt(preds, y_tt)
    loss.backward()
    optimizer_pt.step()

w_nn = model_pt.linear.weight.detach().numpy().flatten()
print(f"nn.Linear weights: {w_nn}")
```

---

## Part E — L2 Regularization

### E.1 Bayesian Derivation: MAP = Regularization

**Likelihood** (linear regression with Gaussian noise σ²):
```
p(y | X, w) = N(Xw, σ²I)
```

**Prior** (isotropic Gaussian on weights):
```
p(w) = N(0, τ²I)
```

**MAP estimate** maximizes the posterior:
```
w_MAP = argmax_w  log p(w | y, X)
       = argmax_w  [ log p(y | X, w) + log p(w) ]
```

Substituting:
```
log p(y | X, w) = −(1/2σ²) ‖y − Xw‖²  +  const
log p(w)        = −(1/2τ²) ‖w‖²        +  const
```

Sum:
```
log posterior ∝ −(1/2σ²) ‖y − Xw‖² − (1/2τ²) ‖w‖²
```

Minimizing the negative log-posterior:
```
L_ridge(w) = (1/N) ‖y − Xw‖² + λ‖w‖²,     λ = σ²/Nτ²
```

This is **ridge regression** — the L2 penalty is literally the Gaussian prior on weights.

**Gradient with L2 penalty:**
```
∇L_ridge = (2/N) Xᵀ(Xw − y) + 2λw
```

**Normal equation for ridge:**
```
w* = (XᵀX + λNI)⁻¹ Xᵀy
```

The added `λNI` term makes the matrix full-rank even when `XᵀX` is singular — regularization solves the collinearity problem.

### E.2 Implementation

```python
# -------------------------------------------------------
# E.2 Ridge regression — NumPy implementation
# -------------------------------------------------------

def ridge_loss(w, X, y, lam):
    mse = np.mean((X @ w - y) ** 2)
    return mse + lam * np.dot(w, w)

def ridge_gradient(w, X, y, lam):
    N = X.shape[0]
    mse_grad = (2.0 / N) * (X.T @ (X @ w - y))
    l2_grad  = 2 * lam * w
    return mse_grad + l2_grad

def train_ridge(X, y, lam, lr=0.05, max_epochs=500, tol=1e-7):
    N, D = X.shape
    w    = np.zeros(D)
    for epoch in range(max_epochs):
        grad = ridge_gradient(w, X, y, lam)
        w    = w - lr * grad
        if np.linalg.norm(grad) < tol:
            break
    return w

# Analytical ridge solution for comparison
def ridge_normal_equation(X, y, lam):
    N, D = X.shape
    A = X.T @ X + lam * N * np.eye(D)
    b = X.T @ y
    return np.linalg.solve(A, b)

# Compare OLS vs ridge at several λ values
lambdas     = [0.0, 0.01, 0.1, 1.0, 10.0]
weight_norms = []

print(f"\n{'λ':>8} | {'‖w‖':>10} | {'MSE':>10}")
print("-" * 35)
for lam in lambdas:
    w_r = ridge_normal_equation(X_aug, y_reg, lam)
    mse = mse_loss(w_r, X_aug, y_reg)
    norm = np.linalg.norm(w_r)
    weight_norms.append(norm)
    print(f"{lam:8.3f} | {norm:10.4f} | {mse:10.6f}")

# As λ increases: weight norm shrinks (regularization), MSE increases (bias)
# The optimal λ balances variance reduction vs bias introduction

# Plot weight norm vs λ (regularization path)
plt.figure(figsize=(6, 4))
plt.semilogx(lambdas[1:], weight_norms[1:], "o-")
plt.xlabel("λ (log scale)")
plt.ylabel("‖w‖ (L2 norm)")
plt.title("Ridge Regularization Path: weights shrink with larger λ")
plt.grid(True)
plt.tight_layout()
plt.savefig("ridge_path.png", dpi=120)
plt.show()
```

---

## Evaluation Criteria

### What "Good" Looks Like

**Part A — Data generation:**
- `y_reg` residuals have std ≈ 0.5 (check: `np.std(y_reg - X_aug @ w_aug_true) ≈ 0.5`)
- Classification class balance ≈ 50/50
- Two clearly separated Gaussian clusters visible in scatter plot

**Part B — Linear regression:**
- Final MSE < 0.3 (true noise variance is 0.25, so irreducible error sets the floor)
- Learned weights within ±0.1 of `[3.0, -2.0, 1.0]`
- GD weights agree with analytical solution to < 1e-4
- Loss curve is monotonically decreasing and flattens (if zigzagging: LR too high)

**Part C — Logistic regression:**
- Test accuracy ≥ 85% (two well-separated Gaussians; perfect data allows ~95%)
- Decision boundary roughly bisects the two clusters at `x₁ + x₂ = 0`
- Loss decreases monotonically (if increasing: LR too high or numerical overflow)

**Part D — PyTorch:**
- Gradient agreement test passes to < 1e-10
- Final loss matches Part B/C to < 1e-4 with the same number of epochs and LR

**Part E — L2 regularization:**
- Weight norm decreases monotonically as λ increases
- MSE increases for very large λ (over-regularized model underfits)
- Regularized normal equation succeeds even on the singular X_singular from Part B

---

## Common Mistakes and How to Check

| Mistake | How to detect | Fix |
|---|---|---|
| Forgot bias column in X | Weights can't fit the intercept; MSE stays high | Add `np.ones((N,1))` before `np.hstack` |
| LR too large | Loss oscillates or diverges | Halve LR; check gradient norm per step |
| LR too small | Loss barely decreases after 500 epochs | Double LR; check gradient norm — if very small, already converged |
| Forgot `.grad.zero_()` | Gradients double each step; weights explode | Zero grads at start of every training step |
| Using Python `sum()` on NumPy array | Correct but 375× slower | Use `.sum()` method or `np.sum()` |
| Numerical overflow in sigmoid | NaN in y_hat | Use the clipped `sigmoid()` implementation from Part C |
| Wrong broadcasting in gradient | Shape error or silent wrong answer | Print shapes of `X.T @ residual` vs `w` — must match |
| Regularizing the bias | Bias should not be penalized | Set `w_reg = w[:-1]` for L2 term; keep `w[-1]` unregularized |
| Dividing by wrong N in gradient | GD takes too small or large steps | N is the batch size, not total dataset size |

---

## Extension Ideas

### Add Momentum (SGD with Momentum)

```python
# SGD + momentum update rule:
# v ← γv + η·∇L
# w ← w − v
velocity = np.zeros_like(w)
gamma    = 0.9

for epoch in range(max_epochs):
    grad      = mse_gradient(w, X_aug, y_reg)
    velocity  = gamma * velocity + lr * grad
    w         = w - velocity
```

Momentum accumulates velocity in consistent gradient directions and dampens oscillations — especially helpful in loss surfaces with high curvature in one direction.

### Adam Optimizer from Scratch

```python
# Adam: adaptive learning rates per parameter
beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
m, v = np.zeros_like(w), np.zeros_like(w)  # first/second moment estimates

for t in range(1, max_epochs + 1):
    g = mse_gradient(w, X_aug, y_reg)
    m = beta1 * m + (1 - beta1) * g          # biased first moment
    v = beta2 * v + (1 - beta2) * g**2       # biased second moment
    m_hat = m / (1 - beta1**t)               # bias correction
    v_hat = v / (1 - beta2**t)               # bias correction
    w = w - lr * m_hat / (np.sqrt(v_hat) + eps_adam)
```

### Real Dataset

Replace the synthetic data with a real one:

```python
from sklearn.datasets import load_boston, load_breast_cancer
X_real, y_real = load_breast_cancer(return_X_y=True)
# Standardise features — important for gradient descent convergence
from sklearn.preprocessing import StandardScaler
X_real = StandardScaler().fit_transform(X_real)
```

### Softmax Regression (Multiclass)

Extend logistic regression to K classes by replacing sigmoid with softmax and binary cross-entropy with categorical cross-entropy. Gradient takes the same elegant form: `(1/N) Xᵀ(P − Y)` where `P` is the softmax probability matrix and `Y` is the one-hot label matrix.

---

## Further Reading

- [The Matrix Cookbook](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) — matrix derivatives reference
- [CS229 Lecture Notes (Andrew Ng)](https://cs229.stanford.edu/main_notes.pdf) — §1 linear regression, §2 logistic regression
- [Jake VanderPlas: Python Data Science Handbook](https://jakevdp.github.io/PythonDataScienceHandbook/) — NumPy and matplotlib
- [PyTorch Autograd Tutorial](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)
- Murphy: *Probabilistic Machine Learning* (2022) — Chapter 11 for MAP/regularization connections
- *Pattern Recognition and Machine Learning* (Bishop) — Chapter 3 for Bayesian linear regression

---

## Related Topics

- [§1.1 Linear Algebra](01-linear-algebra.md) — matrix multiplication, inverses, SVD (lstsq uses SVD)
- [§1.2 Probability & Statistics](02-probability-statistics.md) — MLE vs MAP, Gaussian distributions
- [§1.4 Calculus & Optimization](04-calculus-optimization.md) — gradient descent, convergence, learning rates
- [§1.5 Python ML Stack](05-python-ml-stack.md) — NumPy and PyTorch patterns used throughout
- [Part 2: Classical ML](../part-2-classical-ml/README.md) — logistic regression, SVM, decision trees in scikit-learn
- [Part 3: Deep Learning](../part-3-deep-learning/README.md) — neural networks are stacked logistic regressions with nonlinearities
