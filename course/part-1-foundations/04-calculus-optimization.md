# 1.4 Calculus & Optimization

> [← Part 1 index](README.md) · [Course home](../README.md)

**TL;DR.** Training a neural network is an optimization problem: find parameters $\theta$ that minimize a loss $L(\theta)$. Calculus provides the tools — gradients tell you the direction of steepest increase, so you step the opposite way; the chain rule lets you propagate gradients through composed functions (backpropagation); the Hessian captures curvature (second-order information). In practice, first-order methods dominate: SGD with momentum, Adam (adaptive learning rates per parameter), and AdamW (Adam with properly decoupled weight decay) are the workhorses of modern deep learning. Transformers are typically trained with AdamW + cosine LR schedule + linear warmup, because Adam's early variance estimates are unreliable without warmup. Numerical stability matters everywhere: catastrophic cancellation in float32 can silently corrupt gradients; mixed-precision (BF16/FP32) training requires careful loss scaling; and gradient clipping prevents exploding gradients that otherwise collapse training. Understanding the math of optimization is not academic — it's the difference between training runs that converge and ones that diverge.

---

## Definition

**Gradient** of a scalar-valued function $L: \mathbb{R}^n \to \mathbb{R}$ at point $\theta$:

$$\nabla_\theta L = \left[\frac{\partial L}{\partial \theta_1}, \frac{\partial L}{\partial \theta_2}, \ldots, \frac{\partial L}{\partial \theta_n}\right]^\top \in \mathbb{R}^n$$

**Gradient descent update rule:**

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)$$

where $\eta > 0$ is the learning rate.

**Chain rule** (scalar composition):

$$\frac{dL}{dx} = \frac{dL}{dy}\cdot\frac{dy}{dx}$$

**Chain rule** (vector composition, $f: \mathbb{R}^m \to \mathbb{R}^k$, $g: \mathbb{R}^n \to \mathbb{R}^m$):

$$\frac{\partial (f \circ g)}{\partial x} = \frac{\partial f}{\partial g}\cdot\frac{\partial g}{\partial x} \quad \text{(Jacobian product)}$$

**Jacobian** of $f: \mathbb{R}^n \to \mathbb{R}^m$:

$$J_f = \begin{bmatrix} \frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial f_m}{\partial x_1} & \cdots & \frac{\partial f_m}{\partial x_n} \end{bmatrix} \in \mathbb{R}^{m \times n}$$

**Hessian** of $L: \mathbb{R}^n \to \mathbb{R}$:

$$H_L = \begin{bmatrix} \frac{\partial^2 L}{\partial \theta_1^2} & \cdots & \frac{\partial^2 L}{\partial \theta_1 \partial \theta_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial^2 L}{\partial \theta_n \partial \theta_1} & \cdots & \frac{\partial^2 L}{\partial \theta_n^2} \end{bmatrix} \in \mathbb{R}^{n \times n}$$

**Adam optimizer** (Kingma & Ba, 2014):

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t \quad \text{(1st moment / mean)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2 \quad \text{(2nd moment / variance)}$$
$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t} \quad \text{(bias correction)}$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon}\hat{m}_t$$

---

## Intuition

### Gradient as the Steepest Ascent Direction

Imagine standing on a hilly terrain in fog — you can only feel the slope under your feet. The gradient $\nabla L$ points in the direction of the steepest *uphill* slope from where you're standing. Gradient descent says: take a step downhill. The learning rate $\eta$ controls step size — too large and you overshoot valleys, too small and you crawl.

**Key insight:** The gradient points perpendicular to the loss contours (level sets). Moving along a contour costs you nothing in loss; moving against the gradient costs you the most.

### Chain Rule as the Bookkeeping of Influence

When $y = f(g(x))$, how does $x$ influence $y$? Through $g$: $x$ changes $g(x)$, which changes $f$. The chain rule tracks this:

$$\frac{dy}{dx} = \frac{dy}{dg} \cdot \frac{dg}{dx}$$

Backpropagation is just the chain rule applied to a computational graph, computed in reverse (from output to input). Each layer computes its local gradient, and these multiply together to give the gradient at the input.

### Why Adam Works

Plain gradient descent treats all parameters the same — one learning rate for everyone. But parameters have very different scales and sensitivities. Adam tracks, for each parameter:
- **How large the gradient typically is** ($\sqrt{v_t}$ — the RMS of recent gradients)
- **What direction it's been going** ($m_t$ — the running average)

Then it normalizes by RMS: parameters with consistently small gradients get larger effective learning rates; parameters with large gradients get smaller rates. This is "adaptive" learning.

**Why LLMs need warmup:** In early training, $v_t$ is estimated from very few gradient samples and is unreliable. With small $v_t$, the update $\eta/\sqrt{v_t}$ can be enormous. Linear warmup suppresses $\eta$ during the first few thousand steps until $v_t$ stabilizes.

---

## The Math

### 1. Partial Derivatives and the Jacobian

For $f: \mathbb{R}^n \to \mathbb{R}$, the partial derivative with respect to $x_i$ measures sensitivity:

$$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}$$

**Directional derivative** in direction $\mathbf{u}$ (unit vector):

$$D_{\mathbf{u}} f = \nabla f \cdot \mathbf{u} = \|\nabla f\|\cos\theta$$

where $\theta$ is the angle between $\nabla f$ and $\mathbf{u}$. This is maximized when $\mathbf{u} = \nabla f / \|\nabla f\|$ — confirming the gradient is the steepest ascent direction.

**Worked example:** $L(\theta_1, \theta_2) = \theta_1^2 + 2\theta_2^2 - \theta_1\theta_2$

$$\frac{\partial L}{\partial \theta_1} = 2\theta_1 - \theta_2, \quad \frac{\partial L}{\partial \theta_2} = 4\theta_2 - \theta_1$$

$$\nabla L = \begin{bmatrix}2\theta_1 - \theta_2 \\ 4\theta_2 - \theta_1\end{bmatrix}$$

At $\theta = [1, 1]^\top$: $\nabla L = [1, 3]^\top$. Gradient descent step with $\eta = 0.1$:

$$\theta_\text{new} = [1, 1]^\top - 0.1[1, 3]^\top = [0.9, 0.7]^\top$$

### 2. Hessian and Curvature

The Hessian captures how the gradient itself changes — second-order information:

$$H_{ij} = \frac{\partial^2 L}{\partial \theta_i \partial \theta_j}$$

For the example above:

$$H = \begin{bmatrix}2 & -1 \\ -1 & 4\end{bmatrix}$$

**Interpretation of eigenvalues:**
- All eigenvalues $> 0$: local minimum (bowl shape)
- All eigenvalues $< 0$: local maximum
- Mixed signs: **saddle point** (one direction climbs, another descends)

**Why saddle points are mostly harmless in deep learning:** In high-dimensional spaces ($n \sim 10^9$), the probability of all eigenvalues having the same sign at a critical point is exponentially small. Most critical points are saddle points, but gradient noise and the high dimensionality mean optimizers quickly escape them in practice.

### 3. Taylor Expansion and Why Newton's Method Works

Second-order Taylor expansion around current point $\theta_0$:

$$L(\theta) \approx L(\theta_0) + \nabla L(\theta_0)^\top(\theta - \theta_0) + \frac{1}{2}(\theta - \theta_0)^\top H(\theta_0)(\theta - \theta_0)$$

**Newton's method** minimizes this quadratic approximation:

$$\theta_* = \theta_0 - H(\theta_0)^{-1}\nabla L(\theta_0)$$

Convergence is quadratic near a minimum, but:
- Computing $H^{-1}$ costs $O(n^3)$ — infeasible for $n = 10^9$
- Hessian is not positive definite in non-convex settings
- Adam approximates the diagonal of $H^{-1}$ via $1/\sqrt{v_t}$ — the key insight connecting Adam to second-order methods

### 4. Backpropagation: 2-Layer Network Derivation

Consider a 2-layer network with one hidden layer:

**Forward pass:**

$$\mathbf{z}^{(1)} = W^{(1)}\mathbf{x} + \mathbf{b}^{(1)}$$

$$\mathbf{a}^{(1)} = \sigma(\mathbf{z}^{(1)})$$

$$\mathbf{z}^{(2)} = W^{(2)}\mathbf{a}^{(1)} + \mathbf{b}^{(2)}$$

$$\hat{\mathbf{y}} = \text{softmax}(\mathbf{z}^{(2)})$$

$$L = -\sum_k y_k \log \hat{y}_k \quad \text{(cross-entropy)}$$

**Backward pass (chain rule, working backward):**

**Step 1:** Gradient of $L$ w.r.t. $\mathbf{z}^{(2)}$ (output logits):

From the information theory chapter: $\frac{\partial L}{\partial z^{(2)}_k} = \hat{y}_k - y_k$

So: $\delta^{(2)} = \hat{\mathbf{y}} - \mathbf{y}$ (this is the residual — predicted minus true)

**Step 2:** Gradients w.r.t. $W^{(2)}$ and $\mathbf{b}^{(2)}$:

$$\frac{\partial L}{\partial W^{(2)}} = \delta^{(2)} \otimes \mathbf{a}^{(1)\top} \quad \text{(outer product, shape: } n_\text{out} \times n_\text{hidden}\text{)}$$

$$\frac{\partial L}{\partial \mathbf{b}^{(2)}} = \delta^{(2)} \quad \text{(shape: } n_\text{out}\text{)}$$

**Step 3:** Propagate gradient back through layer 2:

$$\frac{\partial L}{\partial \mathbf{a}^{(1)}} = W^{(2)\top} \delta^{(2)} \quad \text{(shape: } n_\text{hidden}\text{)}$$

**Step 4:** Gradient through the activation $\sigma$:

$$\frac{\partial L}{\partial \mathbf{z}^{(1)}} = \frac{\partial L}{\partial \mathbf{a}^{(1)}} \odot \sigma'(\mathbf{z}^{(1)}) \quad \text{(element-wise)}$$

$$\delta^{(1)} = (W^{(2)\top}\delta^{(2)}) \odot \sigma'(\mathbf{z}^{(1)})$$

**Step 5:** Gradients w.r.t. $W^{(1)}$ and $\mathbf{b}^{(1)}$:

$$\frac{\partial L}{\partial W^{(1)}} = \delta^{(1)} \otimes \mathbf{x}^\top$$

$$\frac{\partial L}{\partial \mathbf{b}^{(1)}} = \delta^{(1)}$$

**The pattern:** Each layer's "error signal" $\delta$ = (gradient from above) $\odot$ (local activation derivative). This is why the choice of activation function directly impacts gradient flow.

### 5. Vanishing and Exploding Gradients

**Vanishing gradients** occur when $|\sigma'(z)| < 1$ everywhere, and we multiply many such terms:

$$\delta^{(1)} = W^{(2)\top}\delta^{(2)} \odot \sigma'(\mathbf{z}^{(1)})$$

For sigmoid: $\sigma'(z) = \sigma(z)(1-\sigma(z)) \leq 0.25$. After $L$ layers:

$$\|\delta^{(1)}\| \leq \|W\|^{L-1} \cdot 0.25^{L-1} \cdot \|\delta^{(L)}\|$$

If $\|W\| \cdot 0.25 < 1$, gradients vanish exponentially with depth. For a 20-layer sigmoid network: $0.25^{20} \approx 10^{-12}$ — the first layer gets essentially zero gradient signal.

**ReLU** ($\sigma(z) = \max(0,z)$) fixes this: $\sigma'(z) = \mathbb{1}[z > 0]$, either 0 or 1. No squashing for positive inputs — gradients flow freely.

**Dead ReLU problem:** If a ReLU unit's input is always negative (due to poor initialization or a bad update), $\sigma'(z) = 0$ and gradient never flows through it. Leaky ReLU ($\sigma'(z) = \alpha$ for $z < 0$, typically $\alpha = 0.01$) avoids this.

**Exploding gradients** occur when $\|W\| > 1$ in recurrent networks, causing gradients to grow exponentially. Fix: **gradient clipping**.

$$g \leftarrow g \cdot \min\left(1, \frac{\tau}{\|g\|}\right)$$

where $\tau$ is the clip threshold (typically 1.0). This preserves the gradient direction but caps its magnitude.

### 6. Convexity and Non-Convexity

A function $L$ is **convex** if for all $\theta_1, \theta_2$ and $\lambda \in [0,1]$:

$$L(\lambda\theta_1 + (1-\lambda)\theta_2) \leq \lambda L(\theta_1) + (1-\lambda)L(\theta_2)$$

For convex $L$: gradient descent converges to the global minimum. Logistic regression loss is convex.

Deep neural networks are **non-convex**: multiple local minima, saddle points. But empirically, different local minima often have similar loss values (the "lottery ticket" hypothesis suggests many parameter configurations work equally well). Modern large models generalize despite non-convexity because:
1. Overparameterization means many equivalent optima exist
2. SGD noise acts as regularization, avoiding sharp minima
3. High dimensions make true local minima (as opposed to saddle points) extremely rare

### 7. SGD, Momentum, Adam — Full Derivations

**Vanilla SGD:**

$$\theta_{t+1} = \theta_t - \eta g_t, \quad g_t = \nabla_\theta L(\theta_t; \mathcal{B}_t)$$

Disadvantage: oscillates in ravines (one direction has steep curvature, another is flat).

**SGD with Momentum (Polyak, 1964):**

$$m_t = \mu m_{t-1} + g_t$$
$$\theta_{t+1} = \theta_t - \eta m_t$$

Momentum $\mu \in [0,1)$, typically 0.9. Accumulates velocity in the consistent gradient direction, damps oscillations. Note: this is "heavy ball" momentum; Nesterov momentum (used in some implementations) looks ahead:

$$g_t = \nabla_\theta L(\theta_t - \mu\eta m_{t-1}; \mathcal{B}_t)$$

**RMSProp (Hinton, 2012):**

$$v_t = \rho v_{t-1} + (1-\rho)g_t^2$$
$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{v_t} + \epsilon}g_t$$

Adapts learning rate per parameter based on running RMS of gradients.

**Adam (Kingma & Ba, 2014):** Combines momentum + RMSProp.

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t \quad \text{(biased 1st moment estimate)}$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2 \quad \text{(biased 2nd moment estimate)}$$

**Bias correction:** At step $t=1$, $m_1 = (1-\beta_1)g_1$ — much smaller than $g_1$ because $\beta_1 \approx 0.9$ means $m_1 = 0.1 g_1$. Bias correction amplifies early estimates:

$$\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t}$$

At $t=1$: $1-\beta_1^1 = 0.1$, so $\hat{m}_1 = m_1/0.1 = g_1$. At $t=\infty$: correction → 1.

$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon}\hat{m}_t$$

Default hyperparameters: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\eta = 10^{-3}$.

**AdamW (Loshchilov & Hutter, 2019):** In Adam, $L_2$ regularization $\lambda\|\theta\|^2$ does NOT give true weight decay. Proof:

With $L_2$: $g_t = \nabla L + \lambda\theta_t$. Adam update: $\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t}+\epsilon}(\nabla L + \lambda\theta_t)$.

The $\lambda\theta_t$ term is divided by $\sqrt{\hat{v}_t}$, which scales it non-uniformly. AdamW applies weight decay *separately*:

$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t}+\epsilon}\hat{m}_t - \eta\lambda\theta_t$$

The weight decay $\lambda\theta_t$ is decoupled from the adaptive scaling. This is crucial for regularization: all parameters decay at the same rate regardless of their gradient history.

### 8. Lion Optimizer (Chenglei Si et al., 2023)

Lion uses only the *sign* of the gradient, making it memory-efficient:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$$
$$\theta_{t+1} = \theta_t - \eta\cdot\text{sign}(\beta_2 m_{t-1} + (1-\beta_2)g_t) - \eta\lambda\theta_t$$

Note: the sign operation uses a *look-ahead* combination of the old moment and new gradient (not the updated moment). This reduces memory by storing only the moment vector (not the squared gradient vector). Empirically matches or beats AdamW on many tasks with 3-4× less memory for optimizer state.

### 9. Learning Rate Schedules

**Constant LR:** $\eta_t = \eta$. Simple but suboptimal — too large risks divergence, too small is slow.

**Step decay:** $\eta_t = \eta_0 \cdot \gamma^{\lfloor t/k \rfloor}$. Multiply by $\gamma < 1$ every $k$ steps.

**Cosine annealing (Loshchilov & Hutter, 2016):**

$$\eta_t = \eta_\text{min} + \frac{1}{2}(\eta_\text{max} - \eta_\text{min})\left(1 + \cos\frac{\pi t}{T}\right)$$

where $T$ is the total number of steps. Smoothly decays from $\eta_\text{max}$ to $\eta_\text{min}$.

**Cosine with warm restarts (SGDR):** After reaching $\eta_\text{min}$ at step $T_1$, restart from $\eta_\text{max}$ and repeat with $T_2 = 2T_1$, etc.

**Linear warmup + cosine decay** (standard for transformers):

$$\eta_t = \begin{cases}\eta_\text{max} \cdot \frac{t}{T_\text{warmup}} & t \leq T_\text{warmup} \\[4pt] \eta_\text{min} + \frac{\eta_\text{max}-\eta_\text{min}}{2}\left(1 + \cos\frac{\pi(t-T_\text{warmup})}{T-T_\text{warmup}}\right) & t > T_\text{warmup}\end{cases}$$

Typical $T_\text{warmup}$: 1000–4000 steps. $\eta_\text{max}$: $1\text{e-}3$ to $3\text{e-}4$. $\eta_\text{min}$: $10\times$ smaller than $\eta_\text{max}$.

### 10. Gradient Accumulation

When batch size is limited by GPU memory, simulate a larger effective batch:

$$\theta_{t+1} = \theta_t - \eta \cdot \frac{1}{K}\sum_{k=1}^K g_{t,k}$$

where $K$ mini-batches are accumulated before each update. Memory usage is the same as one mini-batch, but gradient is averaged over $K$. Used to train with effective batch sizes of 256–4096 on limited hardware.

**Caveat:** Batch normalization statistics are computed per mini-batch, not per accumulated batch — gradient accumulation doesn't help batch norm quality. LayerNorm (used in transformers) doesn't have this issue.

### 11. Mixed-Precision Training

Modern LLMs train in FP16 or BF16 to reduce memory and increase throughput. Key concern: **underflow** in gradient magnitudes.

**FP16:** 1 sign bit, 5 exponent bits, 10 mantissa bits. Range: $\pm 65504$. Underflow below $\approx 6\times 10^{-8}$.

**BF16:** 1 sign bit, 8 exponent bits, 7 mantissa bits. Same range as FP32 ($\pm 3.4\times 10^{38}$), less precision. Better for training — no overflow.

**Automatic loss scaling:** Gradients are computed in FP16 (fast), then cast to FP32 for optimizer step (precise). A scaling factor $s$ is multiplied into the loss before backward pass to prevent underflow:

$$\tilde{L} = s \cdot L, \quad \tilde{g} = s \cdot g \quad \text{(compute in FP16)}$$
$$\theta \leftarrow \theta - \frac{\eta}{s}\tilde{g} \quad \text{(divide out scale, update in FP32)}$$

If any gradient is `inf` or `nan` (overflow), skip the update and halve $s$. Otherwise periodically double $s$.

### 12. Numerical Stability: Catastrophic Cancellation

In floating point, adding a large number and a small number can lose precision:

$$(\text{1000000.0} + 1\text{e-}10) - 1000000.0 = 0.0 \quad \text{(float32)}$$

This is catastrophic cancellation. It affects:
- Gradient computations: if a gradient is $10^{-7}$ and parameters are $O(1)$, float32 may represent $\theta + \eta g = \theta$ (no change!)
- Summations: `sum([1e-7] * 1000000)` loses precision in float32 (use Kahan summation or float64)
- Normalization: subtract mean before computing variance (numerically stable)

**When to use float64:** debugging gradients (numerical gradient check), numerical optimizers (scipy), covariance matrices in statistics. For deep learning forward/backward pass, BF16 + gradient scaling is preferred over float64 (too slow).

---

## Code

```python
"""
Calculus and Optimization for Deep Learning.
Covers: gradient checks, backprop by hand, Adam from scratch,
        LR scheduling, gradient clipping, mixed precision.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from typing import Callable, List, Tuple

# -----------------------------------------------------------------
# 1. NUMERICAL GRADIENT CHECK — Essential Debugging Tool
# -----------------------------------------------------------------

def numerical_gradient(f: Callable, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """
    Compute numerical gradient of scalar function f at point x
    using central differences: df/dx_i ≈ (f(x+eps*e_i) - f(x-eps*e_i)) / (2*eps)
    
    Central differences are O(eps^2) accurate, vs one-sided O(eps).
    This is your ground-truth gradient — if autograd gives a different answer,
    there's a bug in your backward pass.
    
    Args:
        f: function R^n -> R
        x: point at which to evaluate gradient, shape (n,)
        eps: finite difference step size (1e-5 is a good default)
    Returns:
        numerical gradient, shape (n,)
    """
    x = np.asarray(x, dtype=np.float64)  # MUST use float64 for accuracy
    grad = np.zeros_like(x)
    
    for i in range(x.size):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus.flat[i] += eps
        x_minus.flat[i] -= eps
        
        # Central difference
        grad.flat[i] = (f(x_plus) - f(x_minus)) / (2 * eps)
    
    return grad


def gradient_check(f: Callable, x: np.ndarray, analytic_grad: np.ndarray,
                   eps: float = 1e-5, tolerance: float = 1e-5) -> bool:
    """
    Compare analytic gradient to numerical gradient.
    Relative error = ||grad_num - grad_analytic|| / (||grad_num|| + ||grad_analytic||)
    Should be < 1e-5 for correct implementations.
    """
    num_grad = numerical_gradient(f, x, eps)
    
    numerator = np.linalg.norm(num_grad - analytic_grad)
    denominator = np.linalg.norm(num_grad) + np.linalg.norm(analytic_grad)
    
    relative_error = numerator / (denominator + 1e-10)  # +eps to avoid /0
    
    print(f"Numerical gradient:  {num_grad}")
    print(f"Analytic gradient:   {analytic_grad}")
    print(f"Relative error:      {relative_error:.2e}  {'PASS' if relative_error < tolerance else 'FAIL'}")
    
    return relative_error < tolerance


# Example: check gradient of L(theta) = theta_1^2 + 2*theta_2^2 - theta_1*theta_2
def loss_example(theta):
    return theta[0]**2 + 2*theta[1]**2 - theta[0]*theta[1]

def grad_example(theta):
    # Analytic: dL/dtheta_1 = 2*theta_1 - theta_2
    #           dL/dtheta_2 = 4*theta_2 - theta_1
    return np.array([2*theta[0] - theta[1], 4*theta[1] - theta[0]])

theta_test = np.array([1.5, 2.3])
print("=== Gradient Check ===")
gradient_check(loss_example, theta_test, grad_example(theta_test))


# -----------------------------------------------------------------
# 2. BACKPROP BY HAND — 2-Layer Network
# -----------------------------------------------------------------

class TwoLayerNet:
    """
    2-layer neural network with ReLU hidden layer.
    Implements forward and backward pass from scratch (no PyTorch autograd).
    
    Architecture: x -> Linear(D_in, H) -> ReLU -> Linear(H, D_out) -> Softmax
    Loss: cross-entropy
    """
    
    def __init__(self, D_in: int, H: int, D_out: int, seed: int = 42):
        rng = np.random.RandomState(seed)
        
        # He initialization for ReLU: scale by sqrt(2/fan_in)
        self.W1 = rng.randn(H, D_in) * np.sqrt(2.0 / D_in)
        self.b1 = np.zeros(H)
        self.W2 = rng.randn(D_out, H) * np.sqrt(2.0 / H)
        self.b2 = np.zeros(D_out)
        
        # Cache for backward pass
        self._cache = {}
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass.
        Args:
            x: input, shape (N, D_in)
        Returns:
            probabilities, shape (N, D_out)
        """
        # Layer 1
        z1 = x @ self.W1.T + self.b1           # (N, H)
        a1 = np.maximum(0, z1)                  # ReLU, (N, H)
        
        # Layer 2
        z2 = a1 @ self.W2.T + self.b2           # (N, D_out)
        
        # Numerically stable softmax
        z2_shifted = z2 - z2.max(axis=1, keepdims=True)
        exp_z2 = np.exp(z2_shifted)
        probs = exp_z2 / exp_z2.sum(axis=1, keepdims=True)  # (N, D_out)
        
        # Save for backward
        self._cache = {'x': x, 'z1': z1, 'a1': a1, 'z2': z2, 'probs': probs}
        
        return probs
    
    def compute_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        """
        Cross-entropy loss.
        Args:
            probs: softmax output, (N, D_out)
            y: integer class labels, (N,)
        Returns:
            scalar loss
        """
        N = len(y)
        # Select log-probability of the correct class for each sample
        correct_logprobs = -np.log(probs[range(N), y] + 1e-10)
        return float(np.mean(correct_logprobs))
    
    def backward(self, y: np.ndarray) -> dict:
        """
        Backward pass: compute gradients for all parameters.
        Returns dict of gradients.
        
        Step-by-step derivation (matches The Math section):
        """
        x = self._cache['x']
        z1 = self._cache['z1']
        a1 = self._cache['a1']
        probs = self._cache['probs']
        N = len(y)
        
        # Step 1: dL/dz2 = probs - y_onehot (proved in info theory chapter)
        delta2 = probs.copy()                   # (N, D_out)
        delta2[range(N), y] -= 1               # subtract 1 at correct class
        delta2 /= N                             # average over batch
        
        # Step 2: Gradients for layer 2
        dW2 = delta2.T @ a1                     # (D_out, H)
        db2 = delta2.sum(axis=0)                # (D_out,)
        
        # Step 3: Propagate gradient through W2 to hidden layer
        da1 = delta2 @ self.W2                  # (N, H)
        
        # Step 4: Gradient through ReLU: sigma'(z) = 1 if z > 0 else 0
        dz1 = da1 * (z1 > 0).astype(float)     # (N, H)  element-wise
        
        # Step 5: Gradients for layer 1
        dW1 = dz1.T @ x                         # (H, D_in)
        db1 = dz1.sum(axis=0)                   # (H,)
        
        return {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}
    
    def update(self, grads: dict, lr: float):
        """SGD update."""
        self.W1 -= lr * grads['W1']
        self.b1 -= lr * grads['b1']
        self.W2 -= lr * grads['W2']
        self.b2 -= lr * grads['b2']


# Verify with gradient check
print("\n=== Backprop Gradient Check ===")
np.random.seed(0)
D_in, H, D_out, N = 4, 8, 3, 5
x_test = np.random.randn(N, D_in)
y_test = np.random.randint(0, D_out, N)

net = TwoLayerNet(D_in, H, D_out)

def loss_fn_for_check(flat_params):
    """Unpack flat params, run forward/backward, return loss."""
    net.W1 = flat_params[:H*D_in].reshape(H, D_in)
    net.b1 = flat_params[H*D_in:H*D_in+H]
    net.W2 = flat_params[H*D_in+H:H*D_in+H+D_out*H].reshape(D_out, H)
    net.b2 = flat_params[H*D_in+H+D_out*H:]
    probs = net.forward(x_test)
    return net.compute_loss(probs, y_test)

# Run forward+backward at current params
probs = net.forward(x_test)
grads = net.backward(y_test)

# Flatten params and grads for check
params_flat = np.concatenate([net.W1.ravel(), net.b1, net.W2.ravel(), net.b2])
grads_flat = np.concatenate([grads['W1'].ravel(), grads['b1'], grads['W2'].ravel(), grads['b2']])

gradient_check(loss_fn_for_check, params_flat, grads_flat, tolerance=1e-5)


# -----------------------------------------------------------------
# 3. ADAM FROM SCRATCH — Full Implementation
# -----------------------------------------------------------------

class AdamOptimizer:
    """
    Adam optimizer from scratch.
    
    Implements: Kingma & Ba (2014), Algorithm 1.
    Includes bias correction and epsilon for numerical stability.
    """
    
    def __init__(self, params: list, lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8, weight_decay: float = 0.0):
        """
        Args:
            params: list of parameter arrays (numpy)
            lr: learning rate (step size)
            beta1: decay rate for 1st moment (typically 0.9)
            beta2: decay rate for 2nd moment (typically 0.999)
            eps: numerical stability constant (typically 1e-8)
            weight_decay: if > 0, applies AdamW-style decoupled weight decay
        """
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        
        # Initialize moment estimates to zero
        self.m = [np.zeros_like(p) for p in params]  # 1st moment
        self.v = [np.zeros_like(p) for p in params]  # 2nd moment
        self.t = 0  # timestep counter
    
    def step(self, grads: list):
        """
        Perform one Adam update step.
        
        Args:
            grads: list of gradient arrays, same structure as params
        """
        self.t += 1
        
        for i, (param, g) in enumerate(zip(self.params, grads)):
            # Update biased first moment estimate
            # m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            
            # Update biased second moment estimate
            # v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g ** 2)
            
            # Bias-corrected moment estimates
            # m_hat = m_t / (1 - beta1^t)
            # v_hat = v_t / (1 - beta2^t)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            
            # Compute effective learning rate per parameter
            # Adapts: params with high gradient variance get smaller LR
            effective_lr = self.lr / (np.sqrt(v_hat) + self.eps)
            
            # Parameter update
            if self.weight_decay > 0:
                # AdamW: weight decay is decoupled from gradient scaling
                param -= self.lr * self.weight_decay * param   # decay
            param -= effective_lr * m_hat                       # Adam step
            # NOTE: param is modified in-place (numpy arrays are mutable)


# Train 2-layer net using Adam
print("\n=== Training with Adam from Scratch ===")
np.random.seed(42)

# Simple dataset: XOR problem (non-linearly separable)
X_train = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=np.float64)
y_train = np.array([0, 1, 1, 0])  # XOR labels

net = TwoLayerNet(D_in=2, H=16, D_out=2)
optimizer = AdamOptimizer(
    params=[net.W1, net.b1, net.W2, net.b2],
    lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8
)

losses = []
for step in range(2000):
    probs = net.forward(X_train)
    loss = net.compute_loss(probs, y_train)
    grads = net.backward(y_train)
    
    optimizer.step([grads['W1'], grads['b1'], grads['W2'], grads['b2']])
    
    if step % 200 == 0:
        preds = np.argmax(probs, axis=1)
        acc = (preds == y_train).mean()
        print(f"Step {step:4d}: loss={loss:.4f}, accuracy={acc:.2f}")
    losses.append(loss)

print(f"Final predictions: {np.argmax(net.forward(X_train), axis=1)} (expected: {y_train})")


# -----------------------------------------------------------------
# 4. LEARNING RATE SCHEDULE: COSINE WITH WARMUP
# -----------------------------------------------------------------

import torch
from torch.optim.lr_scheduler import LambdaLR

def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    eta_min_ratio: float = 0.1,
    last_epoch: int = -1
) -> LambdaLR:
    """
    Linear warmup + cosine decay schedule.
    Standard for transformer training (GPT, BERT, T5, LLaMA, etc.)
    
    During warmup: lr increases linearly from 0 to max_lr
    After warmup: lr follows cosine curve from max_lr to eta_min
    
    Args:
        optimizer: PyTorch optimizer (AdamW typically)
        num_warmup_steps: number of linear warmup steps (e.g., 2000)
        num_training_steps: total training steps (e.g., 100000)
        eta_min_ratio: min_lr / max_lr ratio (e.g., 0.1 means 10x decay)
    """
    def lr_lambda(current_step: int) -> float:
        # WARMUP PHASE: linear ramp from 0 to 1 (multiplier)
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        # COSINE PHASE: from 1 down to eta_min_ratio
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        # Cosine formula: 0.5 * (1 + cos(pi * progress)) goes from 1 to 0
        cosine_factor = 0.5 * (1.0 + np.cos(np.pi * progress))
        
        # Scale to [eta_min_ratio, 1.0]
        return eta_min_ratio + (1.0 - eta_min_ratio) * cosine_factor
    
    return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)


# Demonstrate the schedule shape
dummy_model = nn.Linear(10, 10)
optimizer = torch.optim.AdamW(dummy_model.parameters(), lr=3e-4)
scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=1000,
    num_training_steps=10000,
    eta_min_ratio=0.1
)

print("\n=== LR Schedule (warmup + cosine decay) ===")
lr_trace = []
for step in range(10000):
    current_lr = optimizer.param_groups[0]['lr']
    lr_trace.append(current_lr)
    optimizer.step()
    scheduler.step()

print(f"Step 0:     lr = {lr_trace[0]:.2e}  (start of warmup)")
print(f"Step 500:   lr = {lr_trace[500]:.2e}  (mid warmup)")
print(f"Step 1000:  lr = {lr_trace[1000]:.2e}  (end of warmup = max lr)")
print(f"Step 5000:  lr = {lr_trace[5000]:.2e}  (midpoint cosine)")
print(f"Step 9999:  lr = {lr_trace[9999]:.2e}  (end = min lr)")


# -----------------------------------------------------------------
# 5. GRADIENT CLIPPING DEMONSTRATION
# -----------------------------------------------------------------

def demonstrate_gradient_clipping():
    """
    Show the effect of gradient clipping on a simple model.
    Without clipping: gradients can be arbitrarily large.
    With clipping: gradient direction preserved, magnitude capped.
    """
    torch.manual_seed(42)
    
    model = nn.Sequential(
        nn.Linear(10, 50),
        nn.ReLU(),
        nn.Linear(50, 1)
    )
    
    # Simulate a "bad" batch that causes large gradients
    # (e.g., extreme input values)
    x = torch.randn(8, 10) * 100   # extreme inputs
    y = torch.randn(8, 1)
    
    pred = model(x)
    loss = F.mse_loss(pred, y)
    loss.backward()
    
    # Collect gradient norms before clipping
    total_norm_before = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm_before += p.grad.data.norm(2).item() ** 2
    total_norm_before = total_norm_before ** 0.5
    
    # Apply gradient clipping
    max_norm = 1.0
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    
    # Collect gradient norms after clipping
    total_norm_after = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm_after += p.grad.data.norm(2).item() ** 2
    total_norm_after = total_norm_after ** 0.5
    
    print(f"\n=== Gradient Clipping ===")
    print(f"Total gradient norm before clipping: {total_norm_before:.4f}")
    print(f"Total gradient norm after clipping:  {total_norm_after:.4f}")
    print(f"Max norm threshold:                  {max_norm:.4f}")
    print(f"Clipping applied: {total_norm_before > max_norm}")
    
    # Verify direction is preserved
    # The clipped gradient should be: g * (max_norm / total_norm) if norm > max_norm
    expected_scale = min(1.0, max_norm / total_norm_before)
    print(f"Scale factor applied:                {total_norm_after/total_norm_before:.4f}  (expected: {expected_scale:.4f})")

demonstrate_gradient_clipping()


# -----------------------------------------------------------------
# 6. MIXED PRECISION TRAINING SNIPPET
# -----------------------------------------------------------------

def train_step_mixed_precision(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    x: torch.Tensor,
    y: torch.Tensor
) -> float:
    """
    One training step with automatic mixed precision (AMP).
    
    Key idea:
    - Forward pass: run in FP16/BF16 (fast)
    - Backward pass: compute FP16 gradients, scale to prevent underflow
    - Optimizer step: cast to FP32 for numerical precision
    
    Returns:
        loss value (float)
    """
    optimizer.zero_grad()
    
    # Automatic mixed precision context:
    # - Inside: computations run in float16 (or bfloat16)
    # - Weights are stored in float32, but compute is float16
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        output = model(x)
        loss = F.cross_entropy(output, y)
    
    # Scale the loss to prevent gradient underflow in float16.
    # GradScaler maintains a scale factor S such that:
    #   - loss * S is computed in float16
    #   - gradients * S are in float16
    # Then it divides by S before the optimizer step.
    scaler.scale(loss).backward()
    
    # Unscale gradients to float32, then clip
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    # Step optimizer (skips if any gradient is inf/nan due to overflow)
    scaler.step(optimizer)
    
    # Update scale factor:
    # - If overflow detected: scale *= 0.5 (prevent future overflow)
    # - Otherwise: scale *= 2 every 2000 steps (increase precision)
    scaler.update()
    
    return loss.item()


# NOTE: GradScaler requires a CUDA GPU. Showing the pattern without running it.
print("\n=== Mixed Precision Pattern ===")
print("GradScaler usage pattern:")
print("  scaler = torch.cuda.amp.GradScaler()")
print("  with torch.autocast('cuda', dtype=torch.float16): ...")
print("  scaler.scale(loss).backward()")
print("  scaler.step(optimizer)")
print("  scaler.update()")
print("BF16 alternative (no loss scaling needed):")
print("  with torch.autocast('cuda', dtype=torch.bfloat16): ...")
```

---

## Diagrams

![Gradient Descent Loss Landscape](../../assets/part1-gradient-descent.svg)

*Figure 1: Gradient descent on a non-convex loss landscape. The gradient points toward steepest ascent; optimizer steps in the opposite direction. The learning rate controls step size — too large overshoots valleys, too small converges slowly. Saddle points (mixed curvature) are common in high dimensions but rarely trap modern optimizers due to gradient noise.*

![Adam Optimizer Mechanics](../../assets/part1-adam-optimizer.svg)

*Figure 2: Adam maintains two running estimates: $m_t$ (exponential moving average of gradients — momentum) and $v_t$ (exponential moving average of squared gradients — adaptive scaling). The effective learning rate per parameter is $\eta / (\sqrt{v_t} + \epsilon)$: parameters that have been oscillating or have large gradients get smaller effective learning rates. AdamW adds decoupled weight decay applied after the adaptive step.*

---

## Best Practices & How to Improve

### 1. Learning Rate is the Most Important Hyperparameter

Before tuning anything else, get the learning rate right. A practical procedure:
1. Run a **learning rate range test** (Smith, 2015): sweep LR from $10^{-7}$ to $10^{-1}$ over one epoch; pick the LR just before loss starts to diverge
2. Use **linear warmup** for transformers: 1000–4000 steps, starting from $10^{-7}$
3. Apply **cosine decay** with min LR = $\eta_\text{max}/10$

Typical values for transformer LLMs: $\eta_\text{max} \in [10^{-4}, 3\times10^{-3}]$, decreasing with model size.

### 2. Always Use Gradient Clipping for Transformers

Clip to `max_norm=1.0` using `torch.nn.utils.clip_grad_norm_`. Monitor the raw gradient norm during training — sudden spikes indicate instability. If you see persistent high norms, reduce learning rate or increase batch size.

### 3. AdamW for Transformers, SGD for Vision

For language models: AdamW with $\beta_1=0.9$, $\beta_2=0.95$–$0.999$, weight decay $10^{-2}$–$10^{-1}$.

For convolutional vision models (ResNet, ConvNet): SGD with momentum 0.9, weight decay $10^{-4}$, cosine LR schedule often outperforms Adam — the adaptive scaling is less necessary for convolutions.

### 4. Use BF16 Not FP16 When Possible

BF16 has the same dynamic range as FP32, eliminating overflow concerns. No loss scaling needed. Modern NVIDIA GPUs (A100, H100) and Google TPUs have native BF16 support. FP16 requires loss scaling and is more error-prone. On H100: BF16 training is roughly 3–4× faster than FP32.

### 5. Gradient Accumulation for Memory-Limited Training

If your GPU can only fit batch size 8, but you want effective batch 128: accumulate for 16 steps, then update:

```python
for i, (x, y) in enumerate(dataloader):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = model(x, y) / accumulation_steps   # IMPORTANT: divide here
    scaler.scale(loss).backward()
    
    if (i + 1) % accumulation_steps == 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

The division by `accumulation_steps` ensures gradients are properly averaged, not summed.

### 6. Numerical Gradient Check Before Large Runs

Before scaling training to hundreds of GPU-hours, verify your backward pass with numerical gradients (see Code section). A 10-minute check can save days of debugging. Common failure modes:
- Forgot to include a term in the loss
- Used `log(x)` instead of `log(x + eps)` causing `-inf`
- Incorrect broadcasting in the Jacobian

---

## Common Pitfalls & Debugging

### Pitfall 1: Loss is NaN from the First Step

**Causes:**
- Learning rate too high (LR > 0.1 with Adam on raw logits)
- `log(0)` in the loss (missing `eps` or `label_smoothing`)
- Uninitialized weights causing extreme activations

**Debug:** Print the loss at step 0 (before any update). If it's already `nan`, the initialization is the problem. Check for `inf` in parameter norms.

### Pitfall 2: Loss Decreases Then Plateaus

**Causes:**
- Learning rate too small
- Stuck in a flat region near initialization ("lazy training")
- Batch size too small (high gradient variance)

**Debug:** Check the gradient norm — if it's near zero, increase LR or use warmup. Plot the gradient norm histogram per layer.

### Pitfall 3: Loss Oscillates Without Decreasing

**Causes:**
- Learning rate too large
- Gradient clipping threshold too loose
- Bad data ordering (all same class in a batch)

**Debug:** Reduce LR by 10×. Apply gradient clipping at 1.0.

### Pitfall 4: "Dead" ReLU Units

**Symptom:** A layer's activations are all zero; gradient norm for that layer is 0.

**Cause:** Weights drove all inputs to negative (ReLU dead zone). Often from too-large LR early in training.

**Fix:** Use Leaky ReLU or GELU. Use proper weight initialization (He init for ReLU, Xavier for Tanh). Reduce LR.

### Pitfall 5: Gradient Explodes in RNNs

**Symptom:** Loss jumps to `nan` or `inf` suddenly.

**Cause:** Recurrent weights $W$ with $\|W\| > 1$ — gradients are multiplied by $W^\top$ at each timestep, growing exponentially.

**Fix:** Always clip gradients. Alternatively, use transformers instead of RNNs.

### Pitfall 6: Adam Doesn't Converge as Well as SGD (Vision)

**Cause:** Adam's adaptive scaling can hurt generalization for over-parameterized models on simple tasks. SGD with momentum often finds flatter, more generalizable minima.

**Fix:** Switch to SGD + cosine schedule for pure vision models. Use AdamW for transformers.

### Pitfall 7: Weight Decay Applied to Biases and LayerNorm

**Cause:** Applying weight decay to biases, embedding tables, and LayerNorm weights is incorrect — these parameters don't benefit from L2 regularization, and it hurts performance.

**Fix:** Use a parameter group split:

```python
decay_params = [p for n, p in model.named_parameters() if 'bias' not in n and 'norm' not in n]
nodecay_params = [p for n, p in model.named_parameters() if 'bias' in n or 'norm' in n]
optimizer = torch.optim.AdamW([
    {'params': decay_params, 'weight_decay': 0.1},
    {'params': nodecay_params, 'weight_decay': 0.0},
], lr=3e-4)
```

---

## 2026 State of the Art

> *Numbers below are snapshots as of mid-2026 and move rapidly.*

### Optimizer Comparison (as of mid-2026)

| Optimizer | Memory overhead | Convergence | Typical use |
|---|---|---|---|
| SGD + Momentum | $1\times$ (just momentum) | Good for vision | ResNet, ConvNets |
| Adam | $2\times$ (m + v vectors) | Fast early | General use |
| AdamW | $2\times$ | Best all-round | Transformers, LLMs |
| Lion | $1\times$ (just m vector) | Competitive, faster | Memory-constrained |
| Sophia | $2\times$ + Hessian samples | Better loss, slower | Research |
| Adan | $3\times$ | Strong for CV | Vision transformers |
| Muon | $1\times$ | State-of-art for MLP | Recent (2025) |

### Learning Rate Recipes for LLMs (2026)

- **GPT-4 class:** AdamW, $\eta_\text{max} = 3\times10^{-4}$, warmup 4000 steps, cosine to $3\times10^{-5}$
- **LLaMA-3:** AdamW $\beta_1=0.9$, $\beta_2=0.95$, weight decay 0.1, max LR $3\times10^{-4}$, 2000 warmup steps
- **Gemini:** Adafactor (memory-efficient Adam approximation), no bias correction term
- **Chinchilla scaling laws** (Hoffmann et al., 2022): optimal token count $\approx 20\times$ model parameters; optimal LR scales $\propto \text{batch\_size}^{0.5}$ (linear scaling rule)

### Emerging Techniques

- **Muon optimizer** (Kosson et al., 2025): momentum orthogonalized by Nesterov update — strong results for MLP blocks in transformers with lower memory than Adam
- **Schedule-free optimizers** (Defazio et al., 2024): no LR schedule needed; maintain iterate average during training
- **Gradient checkpointing**: trade compute for memory; recompute activations during backward instead of storing them. Enables training models 5-10× larger than VRAM would normally allow
- **ZeRO-3 (DeepSpeed)**: partition optimizer states, gradients, and parameters across GPUs — linear memory reduction with number of GPUs
- **Flash Attention 3** (2024): fused attention kernels reduce memory bandwidth, enabling longer context without approximation

---

## Hands-On Exercise

### Exercise 1: Gradient Check Your Custom Layer

Implement a custom activation function (e.g., Swish: $\sigma(x) = x \cdot \text{sigmoid}(x)$) and verify its gradient with numerical differences. Then implement it as a `torch.autograd.Function` with a custom backward pass.

```python
# Starter:
class Swish(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * torch.sigmoid(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        # TODO: derive and implement dSwish/dx
        ...
```

Hint: $\frac{d}{dx}[x \sigma(x)] = \sigma(x) + x\sigma(x)(1-\sigma(x))$

### Exercise 2: Learning Rate Finder

Implement the learning rate range test (LR finder) from scratch:
1. Start with LR = $10^{-7}$, train for one mini-batch
2. Multiply LR by a factor $q = (10^{-1}/10^{-7})^{1/100} \approx 1.14$ each step
3. Record (LR, loss) for 100 steps
4. Plot loss vs LR; the optimal LR is just before the loss starts increasing sharply
5. Apply to training a small ResNet on CIFAR-10 and verify the found LR gives good training

### Exercise 3: Implement Lion Optimizer

Implement the Lion optimizer from scratch and compare it to AdamW on training a 2-layer MLP on MNIST:

```python
class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)
    
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                # TODO: implement Lion update
                # update = sign(beta2 * m + (1-beta2) * g)
                # m = beta1 * m + (1-beta1) * g
                ...
```

Compare: training loss curves, final accuracy, and optimizer state memory.

---

## Further Reading

| Paper / Resource | Authors | Year | Why Read It |
|---|---|---|---|
| [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) | Kingma & Ba | 2014 | The Adam paper — Algorithm 1 is worth reading carefully |
| [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | Loshchilov & Hutter | 2019 | AdamW — why L2 != weight decay in Adam |
| [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675) | Chen et al. | 2023 | Lion optimizer — sign-based, memory efficient |
| [Sophia: A Scalable Stochastic Second-order Optimizer](https://arxiv.org/abs/2305.14342) | Liu et al. | 2023 | Second-order Adam approximation |
| [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) | Loshchilov & Hutter | 2016 | Cosine annealing with restarts |
| [Cyclical Learning Rates for Training Neural Networks](https://arxiv.org/abs/1506.01186) | Smith | 2015 | LR range test and cyclical LR |
| [Training Neural Networks with Mixed Precision](https://arxiv.org/abs/1710.03740) | Micikevicius et al. | 2018 | The AMP paper — loss scaling explained |
| [Chinchilla: Training Compute-Optimal Language Models](https://arxiv.org/abs/2203.15556) | Hoffmann et al. | 2022 | Optimal LR/batch scaling with model size |
| Deep Learning (textbook) | Goodfellow, Bengio, Courville | 2016 | Chapter 8 — optimization methods |
| [The Marginal Value of Momentum for Small LR SGD](https://arxiv.org/abs/1704.04861) | Shallue et al. | 2018 | When SGD beats Adam |

---

## Related Topics

- [1.1 Linear Algebra](01-linear-algebra.md) — Jacobians are matrices; backprop multiplies Jacobians together; the Hessian is a symmetric matrix whose eigenvalues determine curvature
- [1.3 Information Theory](03-information-theory.md) — the loss function we're optimizing is cross-entropy; its gradient is $\hat{p} - y$ (proven in the Math section of that chapter)
- [1.5 Python ML Stack](05-python-ml-stack.md) — PyTorch autograd, `torch.optim.AdamW`, `torch.cuda.amp.GradScaler`
- [Part 3: Deep Learning](../part-3-deep-learning/README.md) — applies all of this to deep networks: batch norm, residual connections, initialization
- [Part 4: Transformers & LLMs](../part-4-transformers-llms/README.md) — transformer training recipe: AdamW + cosine + warmup + gradient clipping; how attention gradients flow
- [Part 5: Training & Alignment](../part-5-training-alignment/README.md) — RLHF requires a custom optimizer configuration; PPO-clip objective has its own gradient properties
