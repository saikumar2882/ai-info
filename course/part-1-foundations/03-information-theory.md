# 1.3 Information Theory

> [← Part 1 index](README.md) · [Course home](../README.md)

**TL;DR.** Information theory gives us the mathematical language for quantifying uncertainty, surprise, and the cost of compression — and it turns out that the central training objective of every large language model is a quantity from information theory: cross-entropy. Shannon entropy $H(p)$ measures the average surprise of a distribution; cross-entropy $H(p,q)$ measures how many extra bits you pay for using the wrong model $q$ when nature is $p$; KL divergence $D_\text{KL}(p\|q) = H(p,q) - H(p)$ is the "extra cost" above the theoretical minimum. Perplexity $\text{PPL} = e^{H(p,q)}$ converts nats to an interpretable scale. These quantities appear everywhere in modern ML: cross-entropy is the NLL loss for classification and language modeling, KL divergence penalizes VAE latent spaces and anchors RLHF/PPO fine-tuning, mutual information drives feature selection and contrastive learning, and the ELBO in variational inference is a direct function of KL. Understanding information theory from first principles unlocks the ability to read papers, debug training runs, and design better objectives.

---

## Definition

| Concept | Formula | Units |
|---|---|---|
| Self-information | $I(x) = -\log p(x)$ | bits (log₂) or nats (ln) |
| Shannon Entropy | $H(p) = -\sum_x p(x)\log p(x) = \mathbb{E}_p[I(x)]$ | bits or nats |
| Cross-Entropy | $H(p,q) = -\sum_x p(x)\log q(x)$ | bits or nats |
| KL Divergence | $D_\text{KL}(p\|q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$ | bits or nats |
| Conditional Entropy | $H(X\|Y) = \sum_y p(y) H(X\|Y=y)$ | bits or nats |
| Mutual Information | $I(X;Y) = H(X) - H(X\|Y)$ | bits or nats |
| Perplexity | $\text{PPL}(p,q) = e^{H(p,q)}$ or $2^{H(p,q)}$ | — |
| Jensen-Shannon Div. | $\text{JSD}(p\|q) = \frac{1}{2}D_\text{KL}(p\|m) + \frac{1}{2}D_\text{KL}(q\|m),\; m=\frac{p+q}{2}$ | bits or nats |

**Key properties:**
- $H(p) \geq 0$ always; equality iff $p$ is deterministic (one outcome has probability 1)
- $H(p) \leq \log|\mathcal{X}|$; maximum achieved by the uniform distribution
- $D_\text{KL}(p\|q) \geq 0$ always (Gibbs' inequality); equality iff $p = q$ almost everywhere
- KL divergence is **not** symmetric: $D_\text{KL}(p\|q) \neq D_\text{KL}(q\|p)$ in general
- Cross-entropy decomposes: $H(p,q) = H(p) + D_\text{KL}(p\|q)$

---

## Intuition

### The Surprise Metaphor

Imagine you get news updates. "The sun rose this morning" is zero surprise — $p \approx 1$, so $I = -\log(1) = 0$ bits. "An earthquake just hit downtown" is high surprise — $p \approx 0.0001$, so $I = -\log(0.0001) = 13.3$ bits. **Self-information is the number of yes/no questions you need to ask to locate that event in a codebook.**

Shannon entropy $H(p)$ is the *average* surprise across all possible messages. A fair coin ($p = 0.5$) gives maximum surprise per bit — 1 bit of entropy. A loaded coin that lands heads 99% of the time is nearly deterministic — you rarely learn anything from a flip.

### The Compression Metaphor

Entropy = minimum average codeword length needed to encode messages from distribution $p$. A source with $H(p) = 3$ bits/symbol cannot be compressed below 3 bits/symbol on average (Shannon's source coding theorem). Cross-entropy $H(p,q)$ is the average codeword length if you design your codebook assuming distribution $q$, but messages actually come from $p$. KL divergence is the *wasted* bits — the overhead above the theoretical minimum.

### Why This IS the LLM Training Loss

When you train GPT on text, you are minimizing:

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log q_\theta(x_i)$$

where $x_i$ are tokens and $q_\theta$ is your model. If the "true" distribution $p$ assigns probability 1 to each observed token (one-hot), then:

$$H(p, q_\theta) = -\sum_x p(x)\log q_\theta(x) = -\log q_\theta(x_\text{true})$$

This is exactly negative log-likelihood. **Minimizing cross-entropy = minimizing NLL = maximum likelihood estimation.**

---

## The Math

### 1. Self-Information and the Log Choice

For event $x$ with probability $p(x)$, self-information is:

$$I(x) = -\log_b p(x)$$

The base $b$ determines units:
- $b = 2$: **bits** (binary information units) — used in compression theory
- $b = e$: **nats** (natural units) — used in ML/calculus (derivative of $\ln$ is clean)
- $b = 10$: **hartleys** (rare)

Conversion: $1 \text{ nat} = \log_2 e \approx 1.4427$ bits.

**Why the negative sign?** We need $I(x) \geq 0$, and $\log p(x) \leq 0$ for $p \in (0,1]$. The log also ensures the additivity property: for independent events $A, B$:

$$I(A \cap B) = -\log p(A)p(B) = -\log p(A) - \log p(B) = I(A) + I(B)$$

Information from independent sources is additive.

### 2. Shannon Entropy — Worked Example: Fair Coin

$$H(p) = -\sum_{x \in \mathcal{X}} p(x) \log_2 p(x)$$

For a fair coin, $\mathcal{X} = \{H, T\}$, $p(H) = p(T) = 0.5$:

$$H = -\Big[p(H)\log_2 p(H) + p(T)\log_2 p(T)\Big]$$

$$= -\Big[0.5 \cdot \log_2(0.5) + 0.5 \cdot \log_2(0.5)\Big]$$

$$= -\Big[0.5 \cdot (-1) + 0.5 \cdot (-1)\Big] = -[-0.5 - 0.5] = 1 \text{ bit}$$

**Interpretation:** On average, a fair coin flip carries exactly 1 bit of information. You need exactly 1 bit to encode it (0 = heads, 1 = tails). This is optimal.

### 3. Loaded Coin — Worked Example ($p = 0.9$)

$$H = -\Big[0.9 \log_2(0.9) + 0.1 \log_2(0.1)\Big]$$

Step by step:
- $\log_2(0.9) = \ln(0.9)/\ln(2) = -0.10536/0.6931 = -0.15200$
- $\log_2(0.1) = \ln(0.1)/\ln(2) = -2.30259/0.6931 = -3.32193$
- $0.9 \times (-0.15200) = -0.13680$
- $0.1 \times (-3.32193) = -0.33219$
- $H = -(-0.13680 - 0.33219) = 0.46900$ bits

**Interpretation:** The loaded coin carries only 0.469 bits on average — much less than the fair coin's 1 bit. This makes sense: you already know the outcome will likely be heads, so each flip reveals little new information.

| Distribution | $H$ (bits) | Compression ratio vs raw |
|---|---|---|
| Fair coin ($p=0.5$) | 1.000 | 1.00× |
| Loaded coin ($p=0.9$) | 0.469 | 2.13× |
| Deterministic ($p=1.0$) | 0.000 | ∞× |
| 4-sided fair die | 2.000 | 1.00× |

### 4. Maximum Entropy Principle

**Claim:** Given only the constraint $\sum_x p(x) = 1$, the distribution that maximizes entropy is the **uniform distribution**.

**Proof via Lagrange multipliers:**

Maximize $H(p) = -\sum_x p(x)\ln p(x)$ subject to $\sum_x p(x) = 1$.

Lagrangian: $\mathcal{L} = -\sum_x p(x)\ln p(x) - \lambda\left(\sum_x p(x) - 1\right)$

Taking derivative w.r.t. $p(x_i)$ and setting to zero:

$$\frac{\partial \mathcal{L}}{\partial p(x_i)} = -\ln p(x_i) - 1 - \lambda = 0$$

$$\implies \ln p(x_i) = -1 - \lambda \implies p(x_i) = e^{-1-\lambda} = \text{const}$$

Since all $p(x_i)$ are equal and sum to 1: $p(x_i) = 1/|\mathcal{X}|$ — the uniform distribution. $\square$

**Extension:** If you add constraints like $\mathbb{E}[x] = \mu$ and $\mathbb{E}[x^2] = \sigma^2 + \mu^2$, the maximum-entropy distribution is the Gaussian. This is the deep reason Gaussians appear everywhere in nature.

### 5. Cross-Entropy and the LLM Loss

$$H(p, q) = -\sum_x p(x)\log q(x) = H(p) + D_\text{KL}(p\|q)$$

**Proof of the decomposition:**

$$H(p,q) = -\sum_x p(x)\log q(x)$$

$$= -\sum_x p(x)\log q(x) + \sum_x p(x)\log p(x) - \sum_x p(x)\log p(x)$$

$$= \underbrace{-\sum_x p(x)\log p(x)}_{H(p)} + \underbrace{\sum_x p(x)\log\frac{p(x)}{q(x)}}_{D_\text{KL}(p\|q)}$$

So $H(p,q) = H(p) + D_\text{KL}(p\|q)$. Since $H(p)$ is fixed (it's a property of nature), **minimizing cross-entropy is equivalent to minimizing KL divergence.**

### 6. Why Cross-Entropy = NLL for One-Hot Targets

In classification, the "true" label for sample $i$ is one-hot: $p = \mathbf{e}_{y_i}$ where $(\mathbf{e}_{y_i})_k = \mathbb{1}[k = y_i]$.

$$H(p, q) = -\sum_k p(k)\log q(k) = -\sum_k \mathbb{1}[k=y_i]\log q(k) = -\log q(y_i)$$

This is exactly the negative log-probability of the correct class — NLL. The one-hot assumption makes entropy $H(p) = 0$, so cross-entropy equals KL divergence. In language modeling, replacing one-hot with empirical n-gram distributions gives a softer version (label smoothing).

### 7. Gradient of Cross-Entropy w.r.t. Logits

This computation appears in every backpropagation pass. Let $z_k$ be the logit (pre-softmax score) for class $k$, and let $\hat{p}_k = \text{softmax}(z)_k = e^{z_k}/\sum_j e^{z_j}$.

Loss: $L = -\sum_k y_k \log \hat{p}_k$ where $y_k$ is the one-hot label (1 if $k$ is correct, 0 otherwise).

**Step 1:** $\frac{\partial L}{\partial \hat{p}_k} = -\frac{y_k}{\hat{p}_k}$

**Step 2:** Softmax Jacobian. For $i \neq j$: $\frac{\partial \hat{p}_i}{\partial z_j} = -\hat{p}_i\hat{p}_j$. For $i = j$: $\frac{\partial \hat{p}_i}{\partial z_i} = \hat{p}_i(1-\hat{p}_i)$.

**Step 3:** By chain rule:

$$\frac{\partial L}{\partial z_j} = \sum_k \frac{\partial L}{\partial \hat{p}_k}\cdot\frac{\partial \hat{p}_k}{\partial z_j}$$

$$= -\sum_k \frac{y_k}{\hat{p}_k}\cdot\frac{\partial \hat{p}_k}{\partial z_j}$$

$$= -\frac{y_j}{\hat{p}_j}\hat{p}_j(1-\hat{p}_j) + \sum_{k\neq j}\frac{y_k}{\hat{p}_k}\hat{p}_k\hat{p}_j$$

$$= -y_j(1-\hat{p}_j) + \sum_{k\neq j} y_k\hat{p}_j$$

$$= -y_j + y_j\hat{p}_j + \hat{p}_j\sum_{k\neq j}y_k$$

$$= -y_j + \hat{p}_j\underbrace{\sum_k y_k}_{=1}$$

$$\boxed{\frac{\partial L}{\partial z_j} = \hat{p}_j - y_j}$$

**This beautiful result** — gradient is just "predicted minus actual" — is why cross-entropy with softmax is so computationally efficient. No division by tiny probabilities, no numerical instability.

### 8. KL Divergence — Non-Negativity (Gibbs' Inequality)

$$D_\text{KL}(p\|q) = \sum_x p(x)\log\frac{p(x)}{q(x)} \geq 0$$

**Proof using $\ln x \leq x - 1$ for all $x > 0$:**

$$-D_\text{KL}(p\|q) = \sum_x p(x)\log\frac{q(x)}{p(x)} \leq \sum_x p(x)\left(\frac{q(x)}{p(x)} - 1\right) = \sum_x q(x) - \sum_x p(x) = 1 - 1 = 0$$

Therefore $D_\text{KL}(p\|q) \geq 0$. Equality holds iff $p = q$ a.e. $\square$

### 9. Asymmetry of KL — A Concrete Example

Let $p = [0.9, 0.1]$ and $q = [0.1, 0.9]$. Then:

$$D_\text{KL}(p\|q) = 0.9\log\frac{0.9}{0.1} + 0.1\log\frac{0.1}{0.9}$$

$$= 0.9\ln(9) + 0.1\ln(1/9) = 0.9 \times 2.197 + 0.1 \times (-2.197) = 1.758 \text{ nats}$$

$$D_\text{KL}(q\|p) = 0.1\log\frac{0.1}{0.9} + 0.9\log\frac{0.9}{0.1} = 1.758 \text{ nats}$$

In this symmetric case they happen to be equal, but for $p = [0.99, 0.01]$, $q = [0.5, 0.5]$:

$$D_\text{KL}(p\|q) = 0.99\ln(1.98) + 0.01\ln(0.02) \approx 0.673 + (-0.039) = 0.634 \text{ nats}$$
$$D_\text{KL}(q\|p) = 0.5\ln(0.505) + 0.5\ln(50.5) \approx -0.342 + 1.97 = 1.624 \text{ nats}$$

The asymmetry matters practically: "forward KL" $D_\text{KL}(p\|q)$ (used in VAE decoder) forces $q$ to cover all modes of $p$ (mode-covering); "reverse KL" $D_\text{KL}(q\|p)$ (used in VI posterior) forces $q$ to concentrate on one mode of $p$ (mode-seeking).

### 10. Conditional Entropy and the Chain Rule

$$H(X|Y) = -\sum_{x,y} p(x,y)\log p(x|y) = \mathbb{E}_Y[H(X|Y=y)]$$

**Chain rule of entropy:**

$$H(X_1, X_2, \ldots, X_n) = \sum_{i=1}^n H(X_i | X_1, \ldots, X_{i-1})$$

This is directly analogous to the chain rule of probability:

$$p(x_1,\ldots,x_n) = \prod_{i=1}^n p(x_i|x_1,\ldots,x_{i-1})$$

Language models exploit this: $H(\text{text}) = \sum_t H(\text{token}_t | \text{token}_1, \ldots, \text{token}_{t-1})$. A perfect language model would achieve $H = $ true entropy of human language (estimated ~1.3 bits/char for English).

### 11. Mutual Information

$$I(X;Y) = H(X) - H(X|Y) = H(Y) - H(Y|X) = H(X) + H(Y) - H(X,Y)$$

Equivalently (and most usefully):

$$I(X;Y) = D_\text{KL}(p(x,y)\|p(x)p(y))$$

This form reveals: mutual information measures how far the joint distribution is from the product of marginals (independence). $I(X;Y) = 0$ iff $X \perp Y$.

**Data Processing Inequality:** If $X \to Y \to Z$ form a Markov chain, then:

$$I(X;Z) \leq I(X;Y)$$

Processing data can only destroy information, never create it. This has deep implications: any transformation of features (including neural network layers) cannot increase the mutual information with the target. This is the information-theoretic basis for the **information bottleneck theory** of deep learning.

### 12. Jensen-Shannon Divergence

JSD is a symmetrized, smoothed version of KL:

$$\text{JSD}(p\|q) = \frac{1}{2}D_\text{KL}\left(p\Big\|\frac{p+q}{2}\right) + \frac{1}{2}D_\text{KL}\left(q\Big\|\frac{p+q}{2}\right)$$

Properties:
- $0 \leq \text{JSD}(p\|q) \leq \ln 2$ nats (or 1 bit with log₂)
- Always finite, even when supports don't overlap (unlike KL, which is $\infty$ if $q(x) = 0$ where $p(x) > 0$)
- $\sqrt{\text{JSD}}$ is a proper metric (satisfies triangle inequality)

GANs (Goodfellow et al., 2014) minimize JSD in their original formulation — this is why the original GAN objective has mode collapse issues (JSD saturates when distributions don't overlap).

### 13. F-Divergences

KL and JSD are special cases of the broader **f-divergence** family:

$$D_f(p\|q) = \sum_x q(x) f\!\left(\frac{p(x)}{q(x)}\right)$$

where $f$ is a convex function with $f(1) = 0$.

| Name | $f(t)$ |
|---|---|
| KL ($p\|q$) | $t\log t$ |
| Reverse KL ($q\|p$) | $-\log t$ |
| Total variation | $\frac{1}{2}|t-1|$ |
| Hellinger | $(\sqrt{t}-1)^2$ |
| Jensen-Shannon | $t\log\frac{2t}{t+1} + \log\frac{2}{t+1}$ |

f-GAN (Nowozin et al., 2016) showed you can train GANs with any f-divergence.

### 14. The ELBO (Evidence Lower Bound) — VAEs

In variational inference, we want to fit $q_\phi(z|x) \approx p(z|x)$ (posterior). The ELBO is:

$$\mathcal{L}(\theta, \phi; x) = \mathbb{E}_{q_\phi(z|x)}\left[\log p_\theta(x|z)\right] - D_\text{KL}\left(q_\phi(z|x)\|p(z)\right)$$

where $p(z) = \mathcal{N}(0, I)$ is the prior.

**Derivation from the log-evidence:**

$$\log p(x) = \log \int p_\theta(x|z)p(z)\,dz$$

$$= \log \int \frac{q_\phi(z|x)}{q_\phi(z|x)}p_\theta(x|z)p(z)\,dz$$

$$= \log \mathbb{E}_{q_\phi(z|x)}\left[\frac{p_\theta(x|z)p(z)}{q_\phi(z|x)}\right]$$

By Jensen's inequality ($\log$ is concave, so $\log \mathbb{E}[\cdot] \geq \mathbb{E}[\log(\cdot)]$):

$$\geq \mathbb{E}_{q_\phi}\left[\log\frac{p_\theta(x|z)p(z)}{q_\phi(z|x)}\right] = \underbrace{\mathbb{E}_{q_\phi}[\log p_\theta(x|z)]}_{\text{reconstruction}} - \underbrace{D_\text{KL}(q_\phi(z|x)\|p(z))}_{\text{regularization}}$$

So $\log p(x) \geq \mathcal{L}$, and the gap is $D_\text{KL}(q_\phi\|p_\theta) \geq 0$. Maximizing ELBO tightens this gap.

**The KL term** penalizes the approximate posterior from deviating from the prior — it's the information bottleneck forcing compression of $x$ into $z$.

### 15. RLHF and PPO: KL Penalty

In RLHF fine-tuning, the objective is:

$$\max_{\pi_\theta}\,\mathbb{E}_{x\sim\mathcal{D},\, y\sim\pi_\theta(y|x)}\left[r(x,y) - \beta\,D_\text{KL}\left(\pi_\theta(y|x)\,\|\,\pi_\text{ref}(y|x)\right)\right]$$

The $\beta \cdot D_\text{KL}$ term prevents the model from collapsing to reward-hacking behaviors that are far from the reference policy. In practice, you compute it token-by-token:

$$D_\text{KL}(\pi_\theta\|\pi_\text{ref}) = \sum_t \log\frac{\pi_\theta(y_t|x,y_{<t})}{\pi_\text{ref}(y_t|x,y_{<t})}$$

Typical $\beta$ values range 0.01–0.1. Too high → model barely moves from reference (underfit reward). Too low → reward hacking, model degenerates.

### 16. DPO Objective

Direct Preference Optimization (Rafailov et al., 2023) avoids the RL loop entirely. Its objective is:

$$\mathcal{L}_\text{DPO} = -\mathbb{E}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w|x)}{\pi_\text{ref}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_\text{ref}(y_l|x)}\right)\right]$$

where $y_w$ is the preferred response and $y_l$ the dispreferred. DPO implicitly minimizes:

$$D_\text{KL}\left(\pi_\theta\;\Big\|\;\frac{\pi_\text{ref}\,e^{r/\beta}}{Z}\right)$$

The closed-form optimal policy is $\pi^* \propto \pi_\text{ref}\,e^{r/\beta}$. DPO directly optimizes towards this without computing $r$ explicitly.

### 17. Perplexity and Bits-Per-Byte

**Perplexity:** $\text{PPL} = e^{H(p,q)}$ (with natural log). Equivalently:

$$\text{PPL} = e^{-\frac{1}{N}\sum_{i=1}^N \log q(x_i)}$$

Interpretation: a model with perplexity 50 is (roughly) as uncertain as if it were choosing uniformly among 50 options at each token.

**Bits-per-byte (BPB):** More useful for comparing models with different tokenizers:

$$\text{BPB} = \frac{H(p,q)}{\ln 2 \cdot \text{bytes-per-token}}$$

This normalizes by the compression ratio of the tokenizer. Current state-of-the-art LLMs achieve ~0.9–1.1 BPB on standard benchmarks.

| Model | Perplexity (WikiText-103) | BPB |
|---|---|---|
| GPT-2 (2019) | 18.3 | ~1.7 |
| GPT-3 175B (2020) | 7.5 | ~1.3 |
| LLaMA-2-70B (2023) | 3.3 | ~1.1 |
| GPT-4 (est. 2024) | <3 | ~0.9 |

*(Numbers are approximate snapshots — evolve rapidly)*

### 18. Numerical Stability: The Log-Sum-Exp Trick

A critical implementation pattern. Computing softmax naively:

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

fails for large $|z|$. If $z = [1000, 1001]$, `np.exp(1000)` = `inf`.

**The fix:** subtract the maximum before exponentiating.

$$\text{softmax}(z)_i = \frac{e^{z_i - c}}{\sum_j e^{z_j - c}}, \quad c = \max_j z_j$$

This doesn't change the value (numerator and denominator both multiply by $e^{-c}$) but prevents overflow.

For log-sum-exp:

$$\log\sum_j e^{z_j} = c + \log\sum_j e^{z_j - c}$$

This is used in:
- Computing log-probabilities from logits
- Summing probabilities in log-space (for HMMs, language model inference)
- Numerically stable cross-entropy computation

**The catastrophic underflow case:** For large negative logits, $e^{z_j}$ underflows to 0. The same trick (subtracting $c = \max z$) handles this — at least one term becomes $e^0 = 1$.

---

## Code

```python
"""
Information Theory from scratch.
Covers: self-information, entropy, cross-entropy, KL divergence,
        mutual information, perplexity, log-sum-exp stability.
All functions implement both naive and numerically-stable versions
to illustrate why stability matters.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import entr  # For validation only

# ─────────────────────────────────────────────────────────────
# 1. SELF-INFORMATION AND ENTROPY
# ─────────────────────────────────────────────────────────────

def self_information(p: float, base: float = 2) -> float:
    """
    I(x) = -log_b(p(x))
    
    Args:
        p: probability of event x, must be in (0, 1]
        base: logarithm base (2 = bits, e = nats, 10 = hartleys)
    """
    assert 0 < p <= 1, "Probability must be in (0, 1]"
    return -np.log(p) / np.log(base)

# Worked examples
print("=== Self-Information ===")
print(f"P(sun rises)=0.9999: {self_information(0.9999):.4f} bits")   # near 0
print(f"P(fair coin )=0.5:   {self_information(0.5):.4f} bits")      # exactly 1
print(f"P(earthquake)=0.0001:{self_information(0.0001):.4f} bits")   # ~13.3


def entropy(p: np.ndarray, base: float = 2) -> float:
    """
    Shannon entropy: H(p) = -sum p(x) log p(x)
    Convention: 0 * log(0) = 0 (handled by np.where)
    
    Args:
        p: probability distribution (must sum to ~1)
        base: log base
    """
    p = np.asarray(p, dtype=np.float64)
    assert np.allclose(p.sum(), 1.0, atol=1e-6), f"p must sum to 1, got {p.sum()}"
    assert np.all(p >= 0), "All probabilities must be non-negative"
    
    # Avoid log(0): 0 * log(0) is defined as 0 in information theory
    # np.where ensures we never actually call log(0)
    log_p = np.where(p > 0, np.log(p) / np.log(base), 0.0)
    return -np.sum(p * log_p)

# Worked example: fair coin (should be 1.0 bit)
p_fair = np.array([0.5, 0.5])
print(f"\n=== Entropy ===")
print(f"Fair coin H = {entropy(p_fair):.6f} bits  (expected: 1.0)")

# Worked example: loaded coin p=0.9
p_loaded = np.array([0.9, 0.1])
print(f"Loaded coin (p=0.9) H = {entropy(p_loaded):.6f} bits  (expected: ~0.469)")

# Maximum entropy: uniform over 8 outcomes = 3 bits
p_uniform8 = np.ones(8) / 8
print(f"Uniform(8) H = {entropy(p_uniform8):.6f} bits  (expected: 3.0)")

# Entropy curve: how H changes with p for binary distribution
p_range = np.linspace(0.001, 0.999, 1000)
H_values = np.array([entropy([p, 1-p]) for p in p_range])
print(f"Max entropy (binary) at p=0.5: {H_values.max():.6f}")
print(f"Argmax p: {p_range[H_values.argmax()]:.3f}")


# ─────────────────────────────────────────────────────────────
# 2. CROSS-ENTROPY — NAIVE VS NUMERICALLY STABLE
# ─────────────────────────────────────────────────────────────

def cross_entropy_naive(p: np.ndarray, q: np.ndarray) -> float:
    """
    H(p,q) = -sum p(x) log q(x)
    NAIVE: will produce -inf or nan when q has zeros or near-zeros.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return -np.sum(p * np.log(q))  # DANGER: log(0) = -inf


def cross_entropy_stable(p: np.ndarray, q: np.ndarray,
                          eps: float = 1e-10) -> float:
    """
    H(p,q) = -sum p(x) log q(x)
    STABLE: clip q away from zero before taking log.
    Clipping introduces a tiny bias but prevents numerical explosions.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    q_clipped = np.clip(q, eps, 1.0)  # prevent log(0)
    return -np.sum(p * np.log(q_clipped))


def cross_entropy_from_logits(p: np.ndarray, logits: np.ndarray) -> float:
    """
    THE BEST WAY: compute H(p, softmax(logits)) using the log-sum-exp trick.
    
    log softmax(z)_i = z_i - log sum_j exp(z_j)
                     = z_i - (c + log sum_j exp(z_j - c))   [stable]
    where c = max(z)
    
    This avoids computing softmax explicitly.
    """
    p = np.asarray(p, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)
    
    # Log-sum-exp trick for numerical stability
    c = z.max()
    log_sum_exp = c + np.log(np.sum(np.exp(z - c)))
    log_softmax = z - log_sum_exp  # shape: (K,)
    
    return -np.sum(p * log_softmax)


# Demonstration: all three methods on a normal input
p_true = np.array([0.0, 1.0, 0.0, 0.0])   # one-hot: class 1
logits = np.array([1.0, 3.0, 0.5, 1.5])

# Convert logits to probabilities manually for naive/stable
z_c = logits - logits.max()
q_model = np.exp(z_c) / np.exp(z_c).sum()

print("\n=== Cross-Entropy Comparison ===")
print(f"q_model:      {q_model}")
print(f"Naive:        {cross_entropy_naive(p_true, q_model):.6f}")
print(f"Stable:       {cross_entropy_stable(p_true, q_model):.6f}")
print(f"From logits:  {cross_entropy_from_logits(p_true, logits):.6f}")

# Demonstrate numerical failure of naive approach
print("\n--- Numerical instability demo ---")
logits_extreme = np.array([1000.0, 1001.0, 999.0, 998.0])  # extreme values
q_overflow = np.exp(logits_extreme) / np.exp(logits_extreme).sum()  # Will be nan/inf
print(f"q_overflow:   {q_overflow}  ← overflow!")
print(f"From logits (stable): {cross_entropy_from_logits(p_true, logits_extreme):.6f}  ← correct!")


# ─────────────────────────────────────────────────────────────
# 3. LOG-SUM-EXP TRICK — CORE IMPLEMENTATION
# ─────────────────────────────────────────────────────────────

def log_sum_exp(z: np.ndarray) -> float:
    """
    Compute log(sum(exp(z))) stably using the max subtraction trick.
    
    Derivation:
        log sum_j exp(z_j) = log sum_j exp(z_j - c + c)
                           = c + log sum_j exp(z_j - c)
        
        With c = max(z), all (z_j - c) <= 0, so exp(z_j - c) in [0,1].
        No overflow. At least one term = exp(0) = 1, so no underflow.
    """
    c = np.max(z)
    return c + np.log(np.sum(np.exp(z - c)))


def log_softmax(z: np.ndarray) -> np.ndarray:
    """log(softmax(z)) computed stably."""
    return z - log_sum_exp(z)


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    return np.exp(log_softmax(z))


# Test with extreme values
test_cases = [
    np.array([1.0, 2.0, 3.0]),           # normal
    np.array([1000.0, 1001.0, 999.0]),    # large positive — would overflow
    np.array([-1000.0, -999.0, -1001.0]), # large negative — would underflow
]

print("\n=== Log-Sum-Exp Stability ===")
for z in test_cases:
    lse = log_sum_exp(z)
    sm = softmax(z)
    print(f"z={z}, log_sum_exp={lse:.4f}, softmax={sm}")


# ─────────────────────────────────────────────────────────────
# 4. KL DIVERGENCE — WITH ASYMMETRY DEMONSTRATION
# ─────────────────────────────────────────────────────────────

def kl_divergence(p: np.ndarray, q: np.ndarray,
                  base: float = np.e) -> float:
    """
    D_KL(p||q) = sum p(x) log p(x)/q(x)
    
    NOTE: KL is undefined if q(x)=0 and p(x)>0.
    We handle this by adding eps to q (slight approximation).
    
    Returns:
        KL divergence in nats (base=e) or bits (base=2)
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    
    eps = 1e-10
    q_safe = np.clip(q, eps, 1.0)
    p_safe = np.clip(p, eps, 1.0)
    
    # Only sum over support of p (where p > 0)
    mask = p > 0
    return np.sum(p[mask] * (np.log(p_safe[mask]) - np.log(q_safe[mask]))) / np.log(base)


# Asymmetry demonstration
p = np.array([0.99, 0.01])
q = np.array([0.5, 0.5])

print("\n=== KL Divergence Asymmetry ===")
print(f"p = {p}, q = {q}")
kl_fwd = kl_divergence(p, q)  # D_KL(p||q): forward KL
kl_rev = kl_divergence(q, p)  # D_KL(q||p): reverse KL
print(f"D_KL(p||q) = {kl_fwd:.4f} nats  (forward / mean-seeking)")
print(f"D_KL(q||p) = {kl_rev:.4f} nats  (reverse / mode-seeking)")
print(f"Cross-entropy check: H(p,q) = H(p) + D_KL(p||q)")
print(f"  H(p,q) = {cross_entropy_stable(p, q):.4f}")
print(f"  H(p) + D_KL = {entropy(p, base=np.e):.4f} + {kl_fwd:.4f} = {entropy(p, base=np.e) + kl_fwd:.4f}")


# ─────────────────────────────────────────────────────────────
# 5. PERPLEXITY — GPT-STYLE EVALUATION
# ─────────────────────────────────────────────────────────────

def perplexity_from_token_logprobs(log_probs: list) -> float:
    """
    Compute perplexity from per-token log probabilities (base e).
    
    PPL = exp(-1/N * sum log p(x_i))
    
    This matches how GPT-style models report perplexity:
    - Run model on a text
    - Collect log p(token_i | context) for each token
    - Compute mean NLL, exponentiate
    
    Args:
        log_probs: list of log p(token_i | all previous tokens), natural log
    Returns:
        perplexity (float >= 1)
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)
    nll = -np.mean(log_probs)  # mean negative log-likelihood
    return float(np.exp(nll))


# Simulated GPT evaluation on a short sequence
# (In real code, these would come from model forward pass)
# Example: model assigns these log-probs to each token in "The cat sat"
simulated_log_probs = [
    np.log(0.05),   # "The"  — common word, medium probability
    np.log(0.12),   # "cat"  — given "The", plausible
    np.log(0.08),   # "sat"  — given "The cat", plausible
    np.log(0.02),   # "on"   — could be many things here
    np.log(0.15),   # "the"  — common after "sat on"
    np.log(0.04),   # "mat"  — specific noun, lower prob
]

ppl = perplexity_from_token_logprobs(simulated_log_probs)
mean_log_prob = np.mean(simulated_log_probs)
print(f"\n=== Perplexity Calculation ===")
print(f"Mean log-prob: {mean_log_prob:.4f}")
print(f"Perplexity:    {ppl:.2f}")
print(f"Interpretation: model is as uncertain as choosing uniformly among ~{ppl:.0f} tokens")

# Bits-per-byte conversion
# Assume average 4 bytes per token (rough for GPT tokenizers)
bytes_per_token = 4.0
bpb = (-mean_log_prob / np.log(2)) / bytes_per_token
print(f"Bits-per-byte: {bpb:.3f}")


# ─────────────────────────────────────────────────────────────
# 6. MUTUAL INFORMATION — ESTIMATION FROM JOINT DISTRIBUTION
# ─────────────────────────────────────────────────────────────

def mutual_information(p_joint: np.ndarray) -> float:
    """
    I(X;Y) = sum_{x,y} p(x,y) log p(x,y) / (p(x) p(y))
           = D_KL(p(x,y) || p(x)p(y))
    
    Args:
        p_joint: 2D array, p_joint[i,j] = P(X=i, Y=j)
    Returns:
        mutual information in nats
    """
    p_joint = np.asarray(p_joint, dtype=np.float64)
    assert np.allclose(p_joint.sum(), 1.0, atol=1e-6)
    
    p_x = p_joint.sum(axis=1, keepdims=True)  # marginal P(X)
    p_y = p_joint.sum(axis=0, keepdims=True)  # marginal P(Y)
    
    p_independent = p_x * p_y  # outer product: P(X)P(Y)
    
    # D_KL(p_joint || p_independent), avoiding log(0)
    mask = p_joint > 0
    mi = np.sum(p_joint[mask] * np.log(p_joint[mask] / p_independent[mask]))
    return float(mi)


def entropy_2d(p_joint: np.ndarray) -> tuple:
    """Return H(X), H(Y), H(X,Y), H(X|Y), H(Y|X), I(X;Y)."""
    p_x = p_joint.sum(axis=1)
    p_y = p_joint.sum(axis=0)
    
    H_X = entropy(p_x, base=np.e)
    H_Y = entropy(p_y, base=np.e)
    H_XY = entropy(p_joint.flatten(), base=np.e)
    H_X_given_Y = H_XY - H_Y    # chain rule
    H_Y_given_X = H_XY - H_X    # chain rule
    MI = H_X - H_X_given_Y       # definition
    
    return H_X, H_Y, H_XY, H_X_given_Y, H_Y_given_X, MI


# Example: weather vs mood
# X = weather: {sunny, rainy}
# Y = mood:    {happy, sad}
# Strong positive correlation
p_joint_correlated = np.array([
    [0.40, 0.05],   # sunny: happy=0.40, sad=0.05
    [0.10, 0.45],   # rainy: happy=0.10, sad=0.45
])

H_X, H_Y, H_XY, H_X_Y, H_Y_X, MI = entropy_2d(p_joint_correlated)
print(f"\n=== Mutual Information (Correlated) ===")
print(f"H(weather):         {H_X:.4f} nats")
print(f"H(mood):            {H_Y:.4f} nats")
print(f"H(weather, mood):   {H_XY:.4f} nats")
print(f"H(weather|mood):    {H_X_Y:.4f} nats")
print(f"I(weather;mood):    {MI:.4f} nats")
print(f"Reduction in weather uncertainty from knowing mood: {H_X - H_X_Y:.4f} nats")

# Independent case: MI should be 0
p_joint_independent = np.array([
    [0.25, 0.25],
    [0.25, 0.25],
])
MI_indep = mutual_information(p_joint_independent)
print(f"\n=== Mutual Information (Independent) ===")
print(f"I(X;Y) when independent: {MI_indep:.6f} nats  (expected ~0)")
```

---

## Diagrams

![Cross-Entropy as the LLM Training Loss](../../assets/part1-cross-entropy.svg)

*Figure 1: Cross-entropy $H(p,q)$ decomposes into irreducible entropy $H(p)$ (the best any model can do) and KL divergence $D_\text{KL}(p\|q)$ (the gap between your model and optimal). Training a language model minimizes the second term.*

![KL Divergence Asymmetry: Forward vs Reverse](../../assets/part1-kl-divergence.svg)

*Figure 2: KL divergence is asymmetric. Forward KL $D_\text{KL}(p\|q)$ is mode-covering — $q$ must put mass wherever $p$ has mass. Reverse KL $D_\text{KL}(q\|p)$ is mode-seeking — $q$ concentrates on the single best mode of $p$. VAE decoders use forward KL; variational inference posteriors use reverse KL.*

---

## Best Practices & How to Improve

### 1. Always Use Logit-Space Cross-Entropy

Never compute `softmax` and then `log` separately. Use `log_softmax` directly:

```python
# BAD: two-step is numerically unstable
loss = -torch.log(torch.softmax(logits, dim=-1))[range(N), targets]

# GOOD: fused, stable
loss = torch.nn.functional.cross_entropy(logits, targets)
# Internally: loss = -log_softmax(logits)[targets] = -(logits - log_sum_exp(logits))[targets]
```

PyTorch's `F.cross_entropy` takes raw logits and applies log-sum-exp internally.

### 2. Label Smoothing as Entropy Regularization

Instead of one-hot targets ($H(p) = 0$), use:

$$\tilde{p}(k) = (1-\varepsilon)\mathbb{1}[k=y] + \frac{\varepsilon}{K}$$

This adds $\varepsilon$ bits of entropy to the target distribution, preventing overconfident predictions. Hyperinote Noisy Student training and modern LLMs typically use $\varepsilon = 0.1$. In PyTorch: `F.cross_entropy(logits, targets, label_smoothing=0.1)`.

### 3. Monitor KL in VAEs

During VAE training, track the KL term separately from the reconstruction loss. Common pathology: **posterior collapse** — the encoder ignores $x$ and $q(z|x) \approx p(z)$, making KL → 0 but reconstruction loss stays high. Fixes: KL annealing (warm up $\beta$ from 0 to 1), or free bits (set a minimum KL per dimension).

### 4. Choosing KL Direction for RL Fine-Tuning

- **Forward KL $D_\text{KL}(\pi_\text{new}\|\pi_\text{ref})$** (used in PPO): forces the new policy to be zero wherever reference is zero — conservative
- **Reverse KL $D_\text{KL}(\pi_\text{ref}\|\pi_\text{new})$**: more permissive, can allow larger deviations
- RLHF papers (InstructGPT, Anthropic's HH) use forward KL

### 5. Perplexity Is Not Everything

Perplexity measures how well a model predicts a held-out corpus, but:
- A model can have low perplexity while generating incoherent text (it just needs to assign high probability to the right next token)
- RLHF-tuned models often have *higher* perplexity than base models, but much better quality
- BPB is more comparable across tokenizers; use it when comparing architectures
- For generation quality, prefer human eval, MMLU, or task-specific benchmarks

### 6. Information-Theoretic Regularization

Mutual information regularizers can improve representation quality:
- **InfoNCE loss** (used in CLIP, SimCLR): $\mathcal{L} = -\log\frac{\exp(\text{sim}(z_i, z_j^+)/\tau)}{\sum_k \exp(\text{sim}(z_i, z_k)/\tau)}$ — this is a lower bound on $I(X;Y)$
- **VIB (Variational Information Bottleneck)**: minimize $I(Z;X)$ while maximizing $I(Z;Y)$ — forces compressed, task-relevant representations

---

## Common Pitfalls & Debugging

### Pitfall 1: NaN Loss from log(0)

**Symptom:** Loss becomes `nan` after a few steps.
**Cause:** Model outputs a logit that goes to $-\infty$ after softmax, then `log(0) = -inf`.
**Fix:** Use `F.cross_entropy(logits, targets)` (never `log(softmax(...))`); add label smoothing; check for dead neurons in the output layer.

### Pitfall 2: KL Going Negative

**Symptom:** You compute KL divergence and get a small negative number like $-0.00001$.
**Cause:** Floating point errors, especially when $p \approx q$.
**Fix:** Clip the result: `max(0, kl)`. Alternatively, use `scipy.special.kl_div` which computes element-wise KL stably. The theoretical guarantee of $D_\text{KL} \geq 0$ only holds in exact arithmetic.

### Pitfall 3: Perplexity > Vocabulary Size

**Symptom:** Reported PPL is 50,000 on a 32,000-token vocabulary — worse than uniform random.
**Cause:** Evaluating on out-of-domain data, or the model has never seen the test set format, or a BOS/EOS token is included in the loss calculation incorrectly.
**Fix:** Ensure the test data matches training distribution; exclude padding tokens from the loss; verify tokenization is consistent.

### Pitfall 4: Asymmetric KL in the Wrong Direction

**Symptom:** VAE latent space is very diffuse (poor generation) or collapsed (poor reconstruction).
**Cause:** Used reverse KL where forward KL was appropriate, or vice versa.
**Fix:** For VAE: use forward KL to push $q(z|x)$ toward $\mathcal{N}(0,I)$. For RL fine-tuning: use forward KL $D_\text{KL}(\pi_\text{new}\|\pi_\text{ref})$ to penalize deviation.

### Pitfall 5: Entropy of Non-Normalized Distribution

**Symptom:** Entropy is negative, or much larger than $\log|\mathcal{X}|$.
**Cause:** The input array doesn't sum to 1 (e.g., you passed logits instead of probabilities).
**Fix:** Always assert `abs(p.sum() - 1) < 1e-6` before computing entropy. Pass logits through `softmax` first.

### Pitfall 6: Comparing Perplexity Across Tokenizers

**Symptom:** Model A reports PPL=20, model B reports PPL=30, but B generates better text.
**Cause:** Model A uses a smaller vocabulary or byte-level tokenizer, so each "token" carries more information.
**Fix:** Convert to bits-per-byte (BPB), which normalizes out tokenizer differences.

---

## 2026 State of the Art

> *Numbers below are snapshots as of mid-2026 and move rapidly — treat as approximate benchmarks rather than fixed facts.*

### Language Model Perplexity

| Model | WikiText-103 PPL | BPB (approx) |
|---|---|---|
| GPT-2 (2019) | 18.34 | 1.7 |
| GPT-3 175B (2020) | 7.50 | 1.3 |
| LLaMA-2-70B (2023) | 3.31 | 1.1 |
| Gemini Ultra (2024) | <3.0 | ~0.9 |
| Claude 3 Opus (2024) | <3.0 | ~0.9 |
| LLaMA-3.1-405B (2024) | ~2.8 | ~0.87 |
| GPT-4-class (2025 est.) | ~2.5 | ~0.82 |

The gap between best models and estimated human entropy (~0.7–0.9 BPB for English) is narrowing rapidly.

### KL Divergence in Alignment

- **DPO** has largely replaced PPO-based RLHF for instruction tuning in the open-source ecosystem (2024–2025) due to stability and simplicity
- **SimPO** (Meng et al., 2024) removes the reference model from DPO, implicitly using sequence-length-normalized reward
- **GRPO** (DeepSeek-R1, 2025) uses group-relative policy optimization without a separate reward model
- **KL regularization $\beta$**: modern training recipes use $\beta \in [0.01, 0.1]$; too high kills learning, too low causes reward hacking

### Mutual Information in Self-Supervised Learning

- **CLIP** (Radford et al., 2021) and its successors (SigLIP, EVA-CLIP) use InfoNCE as a lower bound on $I(\text{image};\text{text})$
- **DINO v2** (Oquab et al., 2023) uses a self-distillation objective interpretable as entropy maximization
- **Information Bottleneck** interpretation of deep learning (Tishby et al.) remains debated but influential

### Emerging Objectives

- **Focal loss** (Lin et al., 2017): $\mathcal{L} = -(1-\hat{p}_y)^\gamma \log \hat{p}_y$ — down-weights easy examples, focuses on hard negatives. Standard in detection.
- **Symmetric cross-entropy** (Wang et al., 2019): $\mathcal{L} = \alpha H(p,q) + \beta H(q,p)$ — robust to label noise
- **Self-play fine-tuning (SPIN)** and **RLAIF** use increasingly sophisticated KL-regularized objectives

---

## Hands-On Exercise

### Exercise 1: Entropy Calculator and Maximum Entropy Verification

Implement a function that, given a set of constraints (mean = $\mu$, variance = $\sigma^2$), finds the maximum-entropy distribution over a discrete grid numerically. Verify that the result matches the Gaussian for mean/variance constraints.

```python
# Starter code:
from scipy.optimize import minimize

def max_entropy_discrete(x_grid, constraints_fn, n_constraints):
    """Find max-entropy distribution over x_grid satisfying constraints."""
    # Hint: minimize -H(p) subject to constraints_fn(p) = 0 and sum(p)=1
    # Use scipy.optimize.minimize with method='SLSQP'
    ...
```

### Exercise 2: LLM Perplexity on Real Text

1. Load GPT-2 from HuggingFace: `from transformers import GPT2LMHeadModel, GPT2Tokenizer`
2. Run it on a paragraph of text and extract per-token log probabilities
3. Compute perplexity and BPB
4. Compare perplexity on: (a) standard English prose, (b) Python code, (c) random shuffled words
5. Observe how perplexity reflects domain mismatch

### Exercise 3: KL Divergence Geometry

Plot the "KL ball" around a fixed distribution $p = [0.7, 0.2, 0.1]$:
- For a grid of distributions $q$ (Dirichlet random samples)
- Color each point by $D_\text{KL}(p\|q)$ and by $D_\text{KL}(q\|p)$
- Observe the asymmetry: how the "forward KL ball" and "reverse KL ball" differ in shape
- Draw the simplex (all valid distributions for 3 classes) and overlay contours

---

## Further Reading

| Paper / Book | Authors | Year | Why Read It |
|---|---|---|---|
| [A Mathematical Theory of Communication](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) | Shannon | 1948 | The original paper — surprisingly readable |
| Elements of Information Theory | Cover & Thomas | 2006 | The definitive textbook |
| [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) | Kingma & Welling | 2013 | VAE paper — ELBO derivation |
| [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) | Ouyang et al. | 2022 | InstructGPT / RLHF — KL penalty in practice |
| [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) | Rafailov et al. | 2023 | DPO — implicit KL minimization |
| [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002) | Lin et al. | 2017 | Beyond standard cross-entropy |
| [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) | Oord et al. | 2018 | InfoNCE — mutual information lower bound |
| [The Information Bottleneck Method](https://arxiv.org/abs/physics/0004057) | Tishby et al. | 1999/2000 | Foundational MI theory for deep learning |

---

## Related Topics

- [1.1 Linear Algebra](01-linear-algebra.md) — dot products are the building block of attention; probability distributions live in simplices (linear constraints)
- [1.2 Probability & Statistics](02-probability-statistics.md) — entropy, KL, mutual information require a solid probability foundation
- [1.4 Calculus & Optimization](04-calculus-optimization.md) — gradient of cross-entropy w.r.t. logits; Adam optimizer; learning rate scheduling
- [1.5 Python ML Stack](05-python-ml-stack.md) — PyTorch `F.cross_entropy`, `torch.distributions.kl_divergence`
- [Part 3: Deep Learning](../part-3-deep-learning/README.md) — backpropagation through cross-entropy loss; VAE architecture
- [Part 4: Transformers & LLMs](../part-4-transformers-llms/README.md) — language modeling loss is cross-entropy; perplexity as evaluation metric
- [Part 5: Training & Alignment](../part-5-training-alignment/README.md) — RLHF, PPO KL penalty, DPO, reward modeling
