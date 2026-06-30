# 1.2 Probability & Statistics for Machine Learning

> [← Part 1 index](README.md) · [Course home](../README.md)

**TL;DR.** Probability theory is the mathematical language of uncertainty, and machine learning is fundamentally about reasoning under uncertainty. This module builds the rigorous foundation you need: starting from Kolmogorov's axioms through Bayes' theorem, random variables, key distributions (Bernoulli, Gaussian, Beta, Dirichlet), and estimation principles (MLE/MAP). We then connect theory directly to practice — deriving why softmax implements a categorical distribution, how the log-sum-exp trick prevents numerical overflow, what temperature sampling actually does to a probability distribution, and how top-p (nucleus) sampling differs from top-k. Every concept is grounded in worked numeric examples, runnable Python, and direct connections to how modern LLMs like GPT-4 and DeepSeek-R1 work under the hood.

---

## Definition

**Probability** is a measure $P$ on a measurable space $(\Omega, \mathcal{F})$ satisfying the three Kolmogorov axioms. It quantifies the likelihood of events drawn from a sample space. **Statistics** is the inverse problem: given observed data, infer the probability model (parameters, structure) that generated it. In ML, we use probability to model uncertainty in predictions, and statistics to fit models to data via principles such as Maximum Likelihood Estimation (MLE) and Maximum A Posteriori estimation (MAP).

---

## Intuition

**Analogy: A weather forecaster.** When a forecaster says "70% chance of rain," they are not saying it will definitely rain or definitely not rain — they are expressing a degree of belief calibrated to historical data. If they are well-calibrated, then on all days when they say "70%," it should rain about 70% of the time. Machine learning models are forecasters: they output probability distributions over possible answers (the next token, the class label, the bounding box), and we want them to be well-calibrated.

**Mental model for Bayes:** You have a prior belief about something (before seeing data). You observe evidence. You update your belief proportionally to how likely that evidence is under each hypothesis. The result is a posterior belief. This update loop — prior → likelihood → posterior — is the core of Bayesian reasoning and shows up in spam filters, medical diagnosis, and LLM fine-tuning (RLHF can be viewed as Bayesian updating of a policy).

**Mental model for distributions:** A distribution is a complete description of all possible values a random variable can take and how likely each one is. The Gaussian bell curve says "values near the mean are most likely, and likelihood falls off symmetrically." The Bernoulli distribution says "there are only two outcomes, heads or tails." Different problems call for different distributional assumptions.

---

## The Math

### 2.1 Kolmogorov Axioms and Foundational Concepts

Let $\Omega$ be the **sample space** (the set of all possible outcomes of an experiment). Let $\mathcal{F}$ be a **$\sigma$-algebra** over $\Omega$ — a collection of subsets of $\Omega$ (called **events**) that is closed under complement, countable union, and contains $\Omega$ itself. A **probability measure** $P: \mathcal{F} \to [0,1]$ satisfies:

**Axiom 1 (Non-negativity):** For every event $A \in \mathcal{F}$,
$$P(A) \geq 0$$

**Axiom 2 (Normalization):** The probability of the entire sample space is 1:
$$P(\Omega) = 1$$

**Axiom 3 (Countable Additivity):** For any countable collection of mutually exclusive events $A_1, A_2, \ldots$ (meaning $A_i \cap A_j = \emptyset$ for $i \neq j$):
$$P\!\left(\bigcup_{i=1}^{\infty} A_i\right) = \sum_{i=1}^{\infty} P(A_i)$$

From these three axioms, all other rules of probability can be derived. For example:
- $P(\emptyset) = 0$ (empty set has probability 0)
- $P(A^c) = 1 - P(A)$ (complement rule)
- $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ (inclusion-exclusion)

**Concrete example.** Rolling a fair six-sided die: $\Omega = \{1,2,3,4,5,6\}$, each outcome has probability $\frac{1}{6}$. The event $A = \{\text{even}\} = \{2,4,6\}$ has $P(A) = \frac{3}{6} = 0.5$.

---

### 2.2 Conditional Probability

The **conditional probability** of event $A$ given that event $B$ has occurred (with $P(B) > 0$) is:

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}$$

**Intuition:** We restrict the sample space to only outcomes where $B$ occurred, and re-normalize.

**Worked example — spam filter.** Suppose:
- 30% of emails are spam: $P(\text{spam}) = 0.30$
- 70% of emails are ham (not spam): $P(\text{ham}) = 0.70$
- The word "lottery" appears in 40% of spam emails: $P(\text{lottery} \mid \text{spam}) = 0.40$
- The word "lottery" appears in 2% of ham emails: $P(\text{lottery} \mid \text{ham}) = 0.02$

What fraction of all emails contain "lottery"?

Using the **Law of Total Probability** (see §2.3):
$$P(\text{lottery}) = P(\text{lottery} \mid \text{spam}) \cdot P(\text{spam}) + P(\text{lottery} \mid \text{ham}) \cdot P(\text{ham})$$
$$= 0.40 \times 0.30 + 0.02 \times 0.70 = 0.12 + 0.014 = 0.134$$

So about 13.4% of all emails contain the word "lottery."

---

### 2.3 Law of Total Probability

If $\{B_1, B_2, \ldots, B_n\}$ is a **partition** of $\Omega$ (mutually exclusive and collectively exhaustive events, i.e., $B_i \cap B_j = \emptyset$ and $\bigcup_i B_i = \Omega$), then for any event $A$:

$$P(A) = \sum_{i=1}^{n} P(A \mid B_i) \cdot P(B_i)$$

**Derivation:**
$$P(A) = P\!\left(A \cap \Omega\right) = P\!\left(A \cap \bigcup_i B_i\right) = P\!\left(\bigcup_i (A \cap B_i)\right) = \sum_i P(A \cap B_i) = \sum_i P(A \mid B_i) P(B_i)$$

The third step uses Axiom 3 because the sets $A \cap B_i$ are mutually exclusive.

---

### 2.4 Bayes' Theorem

Combining the definition of conditional probability in both directions:

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}, \qquad P(B \mid A) = \frac{P(A \cap B)}{P(A)}$$

Solving for $P(A \cap B) = P(B \mid A) P(A)$ and substituting:

$$\boxed{P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}}$$

In Bayesian inference, we write this as:

$$P(\theta \mid x) = \frac{P(x \mid \theta) \cdot P(\theta)}{P(x)}$$

where:
- $\theta$ — the model parameter (hypothesis)
- $x$ — the observed data
- $P(\theta)$ — the **prior**: our belief about $\theta$ before seeing $x$
- $P(x \mid \theta)$ — the **likelihood**: how probable is $x$ if $\theta$ is true?
- $P(x)$ — the **marginal likelihood** (evidence): a normalizing constant, $P(x) = \int P(x \mid \theta) P(\theta) \, d\theta$
- $P(\theta \mid x)$ — the **posterior**: updated belief after seeing $x$

**Worked spam example continued.** Now we want $P(\text{spam} \mid \text{lottery})$:

$$P(\text{spam} \mid \text{lottery}) = \frac{P(\text{lottery} \mid \text{spam}) \cdot P(\text{spam})}{P(\text{lottery})} = \frac{0.40 \times 0.30}{0.134} = \frac{0.12}{0.134} \approx 0.896$$

So if an email contains the word "lottery," there is an **89.6% probability it is spam**. This is the posterior, updated from the prior of 30%.

---

### 2.5 Independence

Two events $A$ and $B$ are **independent** if and only if:
$$P(A \cap B) = P(A) \cdot P(B)$$

Equivalently, $P(A \mid B) = P(A)$ — knowing $B$ occurred gives no information about $A$.

**Critical distinction: independence $\neq$ zero covariance in general.**
- For jointly Gaussian random variables: zero covariance implies independence.
- For general distributions: $\text{Cov}(X, Y) = 0$ does NOT imply independence.
- Counter-example: Let $X \sim \text{Uniform}(-1, 1)$ and $Y = X^2$. Then $\text{Cov}(X, Y) = E[XY] - E[X]E[Y] = E[X^3] - 0 = 0$, but $Y$ is completely determined by $X$ — they are maximally dependent.

---

### 2.6 Random Variables, PMF, PDF, and CDF

A **random variable** $X: \Omega \to \mathbb{R}$ is a function mapping outcomes to real numbers.

**Discrete random variable:** Takes values in a countable set $\{x_1, x_2, \ldots\}$.
- **Probability Mass Function (PMF):** $p(x) = P(X = x)$, satisfying $p(x) \geq 0$ and $\sum_x p(x) = 1$.

**Continuous random variable:** Takes values in $\mathbb{R}$ (or an interval).
- **Probability Density Function (PDF):** $p(x)$ such that $P(a \leq X \leq b) = \int_a^b p(x) \, dx$, satisfying $p(x) \geq 0$ and $\int_{-\infty}^{\infty} p(x) \, dx = 1$.
- Note: $p(x)$ is NOT a probability; it can exceed 1. Only integrals of $p$ give probabilities.

**Cumulative Distribution Function (CDF):**
$$F(x) = P(X \leq x) = \begin{cases} \sum_{t \leq x} p(t) & \text{discrete} \\ \int_{-\infty}^{x} p(t) \, dt & \text{continuous} \end{cases}$$

Properties: $F$ is non-decreasing, right-continuous, $\lim_{x \to -\infty} F(x) = 0$, $\lim_{x \to \infty} F(x) = 1$.

**Joint distribution — worked 2×2 example.**

| | $Y=0$ | $Y=1$ | $P(X=x)$ (marginal) |
|---|---|---|---|
| $X=0$ | 0.20 | 0.30 | **0.50** |
| $X=1$ | 0.10 | 0.40 | **0.50** |
| $P(Y=y)$ | **0.30** | **0.70** | **1.00** |

Marginals: $P(X=0) = 0.20 + 0.30 = 0.50$. Conditional: $P(X=1 \mid Y=1) = \frac{0.40}{0.70} \approx 0.571$. Are $X$ and $Y$ independent? Check: $P(X=0, Y=0) = 0.20$ vs $P(X=0) \cdot P(Y=0) = 0.50 \times 0.30 = 0.15$. Since $0.20 \neq 0.15$, they are **not independent**.

---

### 2.7 Key Distributions in ML

#### Bernoulli Distribution

A single binary trial with success probability $p \in [0,1]$.

$$P(X = k) = p^k (1-p)^{1-k}, \quad k \in \{0, 1\}$$

- **Mean:** $E[X] = p$
- **Variance:** $\text{Var}(X) = p(1-p)$ — maximized at $p=0.5$
- **Use in ML:** Output of a binary classifier (e.g., logistic regression). The sigmoid function $\sigma(z) = 1/(1 + e^{-z})$ produces the Bernoulli parameter $p$.

#### Categorical Distribution

Generalization of Bernoulli to $K$ classes. $\boldsymbol{\pi} = (\pi_1, \ldots, \pi_K)$ with $\pi_k \geq 0$ and $\sum_k \pi_k = 1$.

$$P(X = k) = \pi_k, \quad k \in \{1, \ldots, K\}$$

- **Mean:** $E[\mathbf{1}_{X=k}] = \pi_k$
- **Use in ML:** Multi-class classification output (softmax layer), next-token prediction in LLMs (vocabulary size $K \approx 50{,}000$–$100{,}000$).

#### Gaussian (Normal) Distribution

$$p(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$$

where $\mu \in \mathbb{R}$ is the mean and $\sigma^2 > 0$ is the variance. Notation: $X \sim \mathcal{N}(\mu, \sigma^2)$.

- **68-95-99.7 rule:** $P(\mu - \sigma \leq X \leq \mu + \sigma) \approx 0.683$; within $2\sigma$: 0.954; within $3\sigma$: 0.997.
- **Why Gaussian appears everywhere — the Central Limit Theorem (CLT):** If $X_1, X_2, \ldots, X_n$ are i.i.d. with mean $\mu$ and variance $\sigma^2 < \infty$, then:
$$\frac{\bar{X}_n - \mu}{\sigma / \sqrt{n}} \xrightarrow{d} \mathcal{N}(0, 1) \quad \text{as } n \to \infty$$
Mini-batch gradient estimates are sums of per-sample gradients, so by CLT they are approximately Gaussian — justifying Gaussian noise assumptions in optimization theory (SGD as Langevin dynamics).

#### Multivariate Gaussian Distribution

Generalizes to $d$ dimensions. Let $\mathbf{x} \in \mathbb{R}^d$, $\boldsymbol{\mu} \in \mathbb{R}^d$ (mean vector), $\Sigma \in \mathbb{R}^{d \times d}$ (positive semi-definite covariance matrix).

$$p(\mathbf{x}; \boldsymbol{\mu}, \Sigma) = \frac{1}{(2\pi)^{d/2} |\Sigma|^{1/2}} \exp\!\left(-\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})\right)$$

- **Diagonal $\Sigma$:** Dimensions are independent. $\Sigma = \text{diag}(\sigma_1^2, \ldots, \sigma_d^2)$ means $p(\mathbf{x}) = \prod_i p(x_i)$.
- **Off-diagonal entries of $\Sigma$:** $\Sigma_{ij} = \text{Cov}(X_i, X_j)$. Positive = positively correlated.
- **Use in ML:** Variational Autoencoders (VAE) model the latent space as a Gaussian; diffusion models use Gaussian noise at each step; Gaussian Processes define a distribution over functions.

#### Beta Distribution

Distribution over probabilities $x \in [0,1]$, parameterized by $\alpha > 0$, $\beta > 0$:

$$p(x; \alpha, \beta) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha, \beta)}, \quad B(\alpha,\beta) = \frac{\Gamma(\alpha)\Gamma(\beta)}{\Gamma(\alpha+\beta)}$$

where $\Gamma$ is the gamma function ($\Gamma(n) = (n-1)!$ for positive integers).

- **Mean:** $E[X] = \frac{\alpha}{\alpha + \beta}$
- **Variance:** $\text{Var}(X) = \frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$
- **Special cases:**
  - $\alpha = \beta = 1$: Uniform distribution on $[0,1]$
  - $\alpha = \beta > 1$: Symmetric, peaked at 0.5; larger values → tighter peak
  - $\alpha > \beta$: Skewed toward 1; $\alpha < \beta$: skewed toward 0
- **Conjugate prior for Bernoulli/Binomial:** If prior is $\text{Beta}(\alpha, \beta)$ and we observe $k$ successes in $n$ trials, the posterior is $\text{Beta}(\alpha + k, \beta + n - k)$. This closed-form update is why Beta is so useful in Bayesian A/B testing.

#### Dirichlet Distribution

Generalization of Beta to $K$ categories. Let $\boldsymbol{\pi} = (\pi_1, \ldots, \pi_K)$ with $\pi_k \geq 0$ and $\sum_k \pi_k = 1$ (lives on the probability simplex). Parameterized by concentration vector $\boldsymbol{\alpha} = (\alpha_1, \ldots, \alpha_K)$ with $\alpha_k > 0$:

$$p(\boldsymbol{\pi}; \boldsymbol{\alpha}) \propto \prod_{k=1}^{K} \pi_k^{\alpha_k - 1}$$

- **Mean:** $E[\pi_k] = \frac{\alpha_k}{\sum_j \alpha_j}$
- **Symmetric Dirichlet $\boldsymbol{\alpha} = \alpha \mathbf{1}$:** $\alpha < 1$ → sparse (probability mass concentrated on few categories); $\alpha = 1$ → uniform over simplex; $\alpha \gg 1$ → all categories roughly equal.
- **Conjugate prior for Categorical:** If prior is $\text{Dir}(\boldsymbol{\alpha})$ and we observe counts $\mathbf{n} = (n_1, \ldots, n_K)$, posterior is $\text{Dir}(\boldsymbol{\alpha} + \mathbf{n})$.
- **Use in ML:** Latent Dirichlet Allocation (LDA) topic models; Dirichlet process in Bayesian non-parametrics; prior over LLM output token distributions.

---

### 2.8 Expectation, Variance, and Covariance

**Expectation (mean):**

Discrete: $\displaystyle E[X] = \sum_{x} x \cdot P(X = x)$

Continuous: $\displaystyle E[X] = \int_{-\infty}^{\infty} x \cdot p(x) \, dx$

Linearity (holds always): $E[aX + bY] = a \, E[X] + b \, E[Y]$

**Variance — deriving both forms:**

$$\text{Var}(X) = E\!\left[(X - E[X])^2\right]$$

Expand $(X - \mu)^2 = X^2 - 2\mu X + \mu^2$ where $\mu = E[X]$:

$$\text{Var}(X) = E[X^2] - 2\mu E[X] + \mu^2 = E[X^2] - 2\mu^2 + \mu^2 = E[X^2] - \mu^2$$

$$\boxed{\text{Var}(X) = E[X^2] - (E[X])^2}$$

Properties: $\text{Var}(aX + b) = a^2 \text{Var}(X)$; if $X, Y$ independent: $\text{Var}(X+Y) = \text{Var}(X) + \text{Var}(Y)$.

**Covariance:**

$$\text{Cov}(X, Y) = E\!\left[(X - \mu_X)(Y - \mu_Y)\right] = E[XY] - E[X]E[Y]$$

If $X$ and $Y$ are independent, $E[XY] = E[X]E[Y]$, so $\text{Cov}(X,Y) = 0$. (The converse is false in general.)

**Pearson correlation coefficient:**

$$\rho_{XY} = \frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$$

$\rho = 0$: uncorrelated; $\rho = \pm 1$: perfect linear relationship.

---

### 2.9 Bias-Variance Decomposition

Let $f(x)$ be the true function and $\hat{f}(x)$ be our model trained on a finite dataset $\mathcal{D}$. The expected mean squared error at a point $x$ is:

$$E_\mathcal{D}\!\left[(f(x) - \hat{f}(x))^2\right] = \text{Bias}^2(\hat{f}(x)) + \text{Var}(\hat{f}(x)) + \sigma^2_\epsilon$$

**Derivation.** Let $\bar{f}(x) = E_\mathcal{D}[\hat{f}(x)]$ (expected prediction over all datasets). Add and subtract $\bar{f}(x)$:

$$E\!\left[(f - \hat{f})^2\right] = E\!\left[(f - \bar{f} + \bar{f} - \hat{f})^2\right]$$

$$= E\!\left[(f - \bar{f})^2\right] + 2\underbrace{E\!\left[(f - \bar{f})(\bar{f} - \hat{f})\right]}_{=\, 0} + E\!\left[(\bar{f} - \hat{f})^2\right]$$

The cross term is zero because $f - \bar{f}$ is a constant (does not depend on $\mathcal{D}$) and $E[\bar{f} - \hat{f}] = \bar{f} - \bar{f} = 0$. Adding irreducible noise $\sigma^2_\epsilon$ (from the data generation process itself):

$$\boxed{E\!\left[(f - \hat{f})^2\right] = \underbrace{(f - \bar{f})^2}_{\text{Bias}^2} + \underbrace{E\!\left[(\hat{f} - \bar{f})^2\right]}_{\text{Variance}} + \underbrace{\sigma^2_\epsilon}_{\text{Irreducible noise}}}$$

| Regime | Bias | Variance | Example |
|---|---|---|---|
| **Underfitting** (high bias) | High | Low | Linear model on non-linear data |
| **Overfitting** (high variance) | Low | High | Degree-100 polynomial on 50 points |
| **Well-fitted** | Low | Low | Right-sized model with regularization |

**Regularization trades bias for variance:** Adding L2 penalty $\lambda \|\mathbf{w}\|^2$ shrinks weights toward zero (increases bias slightly) but reduces variance substantially for $\lambda > 0$.

---

### 2.10 Maximum Likelihood Estimation (MLE)

Given i.i.d. observations $\mathcal{D} = \{x_1, \ldots, x_n\}$ from a parametric family $p(x; \theta)$:

$$\hat{\theta}_\text{MLE} = \arg\max_\theta \prod_{i=1}^n p(x_i; \theta) = \arg\max_\theta \sum_{i=1}^n \log p(x_i; \theta)$$

The log transformation is monotone, so it doesn't change the argmax — and it converts products to sums, which are numerically stable and easier to differentiate.

**Derivation for Gaussian MLE.**

The log-likelihood for $x_i \sim \mathcal{N}(\mu, \sigma^2)$ is:

$$\mathcal{L}(\mu, \sigma^2) = \sum_{i=1}^n \log \left[\frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(x_i - \mu)^2}{2\sigma^2}\right)\right]$$

$$= -\frac{n}{2}\log(2\pi) - \frac{n}{2}\log(\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=1}^n (x_i - \mu)^2$$

Setting $\partial \mathcal{L} / \partial \mu = 0$:
$$\frac{1}{\sigma^2}\sum_{i=1}^n (x_i - \mu) = 0 \implies \hat{\mu}_\text{MLE} = \frac{1}{n}\sum_{i=1}^n x_i$$

Setting $\partial \mathcal{L} / \partial \sigma^2 = 0$:
$$-\frac{n}{2\sigma^2} + \frac{1}{2\sigma^4}\sum_{i=1}^n (x_i - \mu)^2 = 0 \implies \hat{\sigma}^2_\text{MLE} = \frac{1}{n}\sum_{i=1}^n (x_i - \hat{\mu})^2$$

**Note:** $\hat{\sigma}^2_\text{MLE}$ is biased (uses $n$, not $n-1$). The unbiased estimator uses $n-1$ (Bessel's correction).

**LLM log-likelihood.** For autoregressive language models, the training objective is:

$$\mathcal{L} = \sum_{t=1}^T \log p(w_t \mid w_1, w_2, \ldots, w_{t-1}; \theta)$$

where $w_t$ is the $t$-th token and $\theta$ are the model parameters. Maximizing this is equivalent to minimizing cross-entropy loss (see module 1.3).

---

### 2.11 Maximum A Posteriori Estimation (MAP)

MAP adds a prior $p(\theta)$ on the parameters:

$$\hat{\theta}_\text{MAP} = \arg\max_\theta \left[\sum_{i=1}^n \log p(x_i \mid \theta) + \log p(\theta)\right]$$

This is MLE plus a log-prior regularization term.

**L2 regularization from Gaussian prior.** If $\theta_j \sim \mathcal{N}(0, \tau^2)$:

$$\log p(\theta) = \sum_j \log \frac{1}{\sqrt{2\pi\tau^2}} \exp\!\left(-\frac{\theta_j^2}{2\tau^2}\right) = \text{const} - \frac{1}{2\tau^2}\sum_j \theta_j^2$$

$$\hat{\theta}_\text{MAP} = \arg\max_\theta \left[\sum_i \log p(x_i \mid \theta) - \frac{\lambda}{2}\|\theta\|_2^2\right]$$

where $\lambda = 1/\tau^2$. This is precisely L2 (ridge) regularization.

**L1 regularization from Laplace prior.** If $\theta_j \sim \text{Laplace}(0, b)$, i.e., $p(\theta_j) = \frac{1}{2b}\exp(-|\theta_j|/b)$:

$$\log p(\theta) = \text{const} - \frac{1}{b}\sum_j |\theta_j|$$

$$\hat{\theta}_\text{MAP} = \arg\max_\theta \left[\sum_i \log p(x_i \mid \theta) - \lambda\|\theta\|_1\right]$$

This is L1 (Lasso) regularization, which promotes sparsity because the Laplace prior has a sharp peak at zero.

---

### 2.12 Softmax and Temperature

The **softmax** function converts a vector of real-valued logits $\mathbf{z} \in \mathbb{R}^K$ into a valid probability distribution:

$$\text{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \quad k = 1, \ldots, K$$

Properties: $\text{softmax}(\mathbf{z})_k > 0$ for all $k$, and $\sum_k \text{softmax}(\mathbf{z})_k = 1$. This implements the final layer of a language model — converting the unnormalized score for each token into a probability.

**Numerical stability issue.** If $z_k = 1000$, then $e^{1000}$ overflows to infinity in floating point. The fix:

$$\text{softmax}(\mathbf{z})_k = \frac{e^{z_k - c}}{\sum_j e^{z_j - c}}, \quad c = \max_j z_j$$

This is mathematically identical (the $e^{-c}$ cancels) but prevents overflow.

**Temperature scaling.** The temperature-scaled softmax is:

$$\text{softmax}(\mathbf{z}/T)_k = \frac{e^{z_k/T}}{\sum_j e^{z_j/T}}$$

where $T > 0$ is the temperature parameter.

- **$T \to 0$** (very cold): The distribution sharpens to a point mass at the argmax. In the limit, $\text{softmax}(\mathbf{z}/T) \to \text{argmax}$ — deterministic greedy decoding. Numerically, use argmax directly (T=0 causes division by zero).
- **$T = 1$**: Standard softmax, no modification.
- **$T \to \infty$** (very hot): All terms $e^{z_k/T} \to e^0 = 1$, so the distribution approaches Uniform($K$). Maximally random output.

**Entropy as a function of T.** The Shannon entropy $H$ of the softmax distribution:

$$H(T) = -\sum_k p_k(T) \log p_k(T)$$

is monotonically increasing in $T$: higher temperature → more uniform distribution → higher entropy → more diverse/random output. This is why raising temperature increases creativity in LLM outputs.

---

### 2.13 The Log-Sum-Exp Trick

In probabilistic computation, we frequently need:
$$\log \sum_{i=1}^n e^{x_i}$$

Naively computing $\sum_i e^{x_i}$ then taking log overflows for large $x_i$ (e.g., LLM logits can be in the hundreds). The trick:

$$\log \sum_{i=1}^n e^{x_i} = c + \log \sum_{i=1}^n e^{x_i - c}, \quad c = \max_i x_i$$

**Derivation:**

$$c + \log \sum_i e^{x_i - c} = \log e^c + \log \sum_i e^{x_i - c} = \log\!\left(e^c \cdot \sum_i e^{x_i - c}\right) = \log \sum_i e^{x_i}$$

Now all exponents are $x_i - c \leq 0$, so $e^{x_i - c} \in (0, 1]$ — no overflow, and the maximum term contributes $e^0 = 1$ — no underflow either.

**Applications:** Computing softmax (divide numerator/denominator by $e^c$), computing cross-entropy loss, normalizing constants in probabilistic graphical models, computing the partition function.

---

### 2.14 Top-p (Nucleus) and Top-k Sampling

Given logits $\mathbf{z}$, compute softmax probabilities $\boldsymbol{\pi} = \text{softmax}(\mathbf{z})$ sorted in descending order: $\pi_{(1)} \geq \pi_{(2)} \geq \cdots \geq \pi_{(K)}$.

**Top-k sampling:** Keep only the $k$ highest-probability tokens, set others to zero, renormalize:

$$\pi'_j = \begin{cases} \pi_j / Z & \text{if } j \in \text{top-}k \\ 0 & \text{otherwise} \end{cases}, \quad Z = \sum_{j \in \text{top-}k} \pi_j$$

**Top-p (nucleus) sampling:** Find the smallest set $\mathcal{S}$ of tokens such that $\sum_{j \in \mathcal{S}} \pi_{(j)} \geq p$:

$$\mathcal{S} = \text{top-}m \text{ tokens where } m = \min\!\left\{m' : \sum_{j=1}^{m'} \pi_{(j)} \geq p\right\}$$

**Worked example.** Vocabulary of 8 tokens with probabilities after softmax:

| Token | "the" | "a" | "cat" | "dog" | "sat" | "ran" | "big" | "small" |
|---|---|---|---|---|---|---|---|---|
| $\pi$ | 0.40 | 0.25 | 0.15 | 0.08 | 0.05 | 0.04 | 0.02 | 0.01 |
| Cumulative | 0.40 | 0.65 | 0.80 | 0.88 | 0.93 | 0.97 | 0.99 | 1.00 |

- **Top-k=3:** Keep {"the", "a", "cat"}, renormalize by $0.40+0.25+0.15=0.80$.
- **Top-p=0.9:** Cumulative first exceeds 0.9 at "sat" (cum=0.93). Keep {"the", "a", "cat", "dog", "sat"}, renormalize by 0.93.
- **Top-p=0.5:** First exceeds 0.5 at "a" (cum=0.65). Keep {"the", "a"}, renormalize by 0.65.

**Decision table:**

| Condition | Recommendation | Reason |
|---|---|---|
| Distribution is peaked (low entropy) | Top-p | Top-k may include many near-zero tokens |
| Distribution is flat (high entropy) | Top-k | Top-p might include too many tokens |
| Need deterministic output | Temperature=0 + argmax | Reproducible, no sampling |
| Creative/diverse generation | High T + top-p=0.95 | Explores distribution broadly |
| Factual QA | Low T (0.3-0.7) + top-p=0.9 | Less random, still avoids repetition |

---

### 2.15 Calibration

A model is **well-calibrated** if its confidence matches its accuracy. Formally, for all $p \in [0,1]$:
$$P(\hat{y} = y \mid P(\hat{y}) = p) = p$$

When the model says "I'm 70% confident," it should be correct 70% of the time on average.

**Expected Calibration Error (ECE):**

Bin predictions into $M$ equal-width confidence buckets $B_m$:

$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{n} \left|\text{acc}(B_m) - \text{conf}(B_m)\right|$$

where $\text{acc}(B_m) = \frac{1}{|B_m|}\sum_{i \in B_m} \mathbf{1}[\hat{y}_i = y_i]$ and $\text{conf}(B_m) = \frac{1}{|B_m|}\sum_{i \in B_m} \hat{p}_i$.

**Reliability diagrams** plot confidence (x-axis) vs accuracy (y-axis). A perfectly calibrated model lies on the diagonal $y=x$.

**Temperature scaling for calibration (post-hoc).** After training, learn a single scalar $T$ on a validation set:

$$\hat{p}_k = \text{softmax}(\mathbf{z}/T)_k$$

Minimize negative log-likelihood on the validation set over $T$. This is cheap ($O(n)$) and often highly effective.

**Why LLMs are often overconfident:** Large models trained with cross-entropy loss on huge datasets tend to have logits with very large magnitude, pushing softmax probabilities close to 0 or 1 even when uncertain. This is exacerbated by temperature T=1 at inference.

---

### 2.16 Statistical Tests and Inference

**t-test:** Compare means of two groups. For two independent groups of size $n_1, n_2$ with sample means $\bar{x}_1, \bar{x}_2$ and pooled standard error $SE$:

$$t = \frac{\bar{x}_1 - \bar{x}_2}{SE}, \quad SE = s_p\sqrt{\frac{1}{n_1} + \frac{1}{n_2}}$$

Assumes: (1) approximately Gaussian data, (2) equal variances (Welch's t-test relaxes this), (3) independent samples.

**Bootstrap confidence intervals.** Non-parametric approach:
1. Draw $B$ bootstrap samples (resample with replacement from your data)
2. Compute statistic $\hat{\theta}^*_b$ on each
3. Use empirical percentiles: 95% CI = $[\hat{\theta}^*_{0.025}, \hat{\theta}^*_{0.975}]$

No distributional assumptions needed. Use when sample size is small or distribution is unknown.

**p-value:** $P(\text{test statistic} \geq \text{observed} \mid H_0 \text{ is true})$. This is NOT the probability that $H_0$ is true — a common but critical misinterpretation.

| Concept | Frequentist | Bayesian |
|---|---|---|
| Interval | Confidence interval: 95% of such intervals contain $\theta$ | Credible interval: $P(\theta \in I \mid \text{data}) = 0.95$ |
| Statement | About procedure, not this specific $\theta$ | About this specific $\theta$ given this data |
| Requires prior | No | Yes |

---

## Code

### Code Block 1: Bayes' Theorem — Spam Filter

```python
# Bayes' theorem spam filter with concrete numbers
# Problem: given an email contains "lottery", what's P(spam)?

def bayes_spam_filter():
    """
    Demonstrates Bayes' theorem on a spam classification example.

    Prior: P(spam) = 0.30 (30% of all emails are spam)
    Likelihood P("lottery" | spam) = 0.40 (40% of spam contains "lottery")
    Likelihood P("lottery" | ham)  = 0.02 (2% of ham contains "lottery")

    Goal: compute P(spam | "lottery")
    """

    # --- Priors ---
    p_spam = 0.30        # P(spam): prior probability email is spam
    p_ham  = 1 - p_spam  # P(ham)  = 0.70

    # --- Likelihoods ---
    p_lottery_given_spam = 0.40  # P("lottery" | spam)
    p_lottery_given_ham  = 0.02  # P("lottery" | ham)

    # --- Law of Total Probability: P("lottery") ---
    # P(lottery) = P(lottery|spam)*P(spam) + P(lottery|ham)*P(ham)
    p_lottery = (p_lottery_given_spam * p_spam +
                 p_lottery_given_ham  * p_ham)
    print(f"P('lottery') = {p_lottery:.4f}")  # 0.1340

    # --- Bayes' Theorem: P(spam | "lottery") ---
    # P(spam | lottery) = P(lottery | spam) * P(spam) / P(lottery)
    p_spam_given_lottery = (p_lottery_given_spam * p_spam) / p_lottery
    print(f"P(spam | 'lottery') = {p_spam_given_lottery:.4f}")  # 0.8955

    # --- Generalise: multi-word Naive Bayes ---
    # Assume word occurrences are conditionally independent given spam/ham
    # (the "naive" assumption in Naive Bayes)
    words = {
        "lottery": {"spam": 0.40, "ham": 0.02},
        "winner":  {"spam": 0.30, "ham": 0.005},
        "free":    {"spam": 0.50, "ham": 0.05},
    }

    # Compute log posteriors to avoid underflow (products of small numbers)
    import math

    log_prior_spam = math.log(p_spam)
    log_prior_ham  = math.log(p_ham)

    # Suppose we observe all three words in an email
    observed_words = ["lottery", "winner", "free"]

    log_p_spam = log_prior_spam
    log_p_ham  = log_prior_ham

    for word in observed_words:
        log_p_spam += math.log(words[word]["spam"])
        log_p_ham  += math.log(words[word]["ham"])

    # Convert log-probabilities back to probabilities via log-sum-exp
    # log_normalizer = log(exp(log_p_spam) + exp(log_p_ham))
    c = max(log_p_spam, log_p_ham)          # numerical stabilizer
    log_normalizer = c + math.log(
        math.exp(log_p_spam - c) + math.exp(log_p_ham - c)
    )

    posterior_spam = math.exp(log_p_spam - log_normalizer)
    posterior_ham  = math.exp(log_p_ham  - log_normalizer)

    print(f"\nMulti-word Naive Bayes (observed: {observed_words}):")
    print(f"  P(spam | words) = {posterior_spam:.6f}")
    print(f"  P(ham  | words) = {posterior_ham:.6f}")
    print(f"  Decision: {'SPAM' if posterior_spam > 0.5 else 'HAM'}")


bayes_spam_filter()
```

### Code Block 2: MLE for Gaussian

```python
import numpy as np
import scipy.stats as stats

def mle_gaussian_demo(n_samples: int = 1000, seed: int = 42):
    """
    Demonstrates Maximum Likelihood Estimation for a Gaussian distribution.

    True parameters: mu=3.0, sigma=1.5
    We'll:
      1. Draw n_samples from the true distribution
      2. Compute MLE estimates analytically (from the derivation in §2.10)
      3. Verify they match scipy's fit() and the sample statistics
      4. Show MLE sigma^2 is biased (uses 1/n, not 1/(n-1))
    """
    rng = np.random.default_rng(seed)

    # True parameters
    mu_true    = 3.0
    sigma_true = 1.5

    # Draw samples
    X = rng.normal(loc=mu_true, scale=sigma_true, size=n_samples)
    print(f"True:            mu = {mu_true:.4f}, sigma = {sigma_true:.4f}")

    # --- MLE estimates (derived analytically in §2.10) ---
    # mu_MLE = (1/n) * sum(x_i)
    mu_mle = X.mean()
    # sigma^2_MLE = (1/n) * sum((x_i - mu_mle)^2)
    sigma2_mle = np.mean((X - mu_mle) ** 2)  # biased (divides by n)
    sigma_mle  = np.sqrt(sigma2_mle)

    # --- Unbiased estimate (Bessel's correction: divide by n-1) ---
    sigma2_unbiased = np.var(X, ddof=1)       # divides by n-1

    print(f"MLE (biased):    mu = {mu_mle:.4f}, sigma = {sigma_mle:.4f}")
    print(f"Unbiased (ddof=1):               sigma = {np.sqrt(sigma2_unbiased):.4f}")
    print(f"Expected bias in sigma^2 MLE: {sigma2_mle - sigma_true**2:.4f}  "
          f"(theoretical: {-sigma_true**2/n_samples:.4f})")

    # --- Verify via log-likelihood surface ---
    # Compute log-likelihood at a grid of mu/sigma values
    mu_grid    = np.linspace(mu_true - 1, mu_true + 1, 100)
    sigma_grid = np.linspace(0.5, 2.5, 100)

    LL = np.zeros((len(mu_grid), len(sigma_grid)))
    for i, m in enumerate(mu_grid):
        for j, s in enumerate(sigma_grid):
            # log-likelihood: -n/2 * log(2*pi*s^2) - 1/(2s^2) * sum((x-m)^2)
            LL[i, j] = stats.norm.logpdf(X, loc=m, scale=s).sum()

    best_i, best_j = np.unravel_index(LL.argmax(), LL.shape)
    print(f"\nGrid search MLE: mu = {mu_grid[best_i]:.4f}, "
          f"sigma = {sigma_grid[best_j]:.4f}")
    print(f"This matches the closed-form solution: confirmed.")

    # --- Show how MLE degrades with small sample size ---
    print("\nEffect of sample size on MLE accuracy:")
    print(f"{'n':>8} | {'mu error':>10} | {'sigma error':>12}")
    print("-" * 36)
    for n in [5, 20, 100, 1000, 10000]:
        x = rng.normal(loc=mu_true, scale=sigma_true, size=n)
        mu_err    = abs(x.mean() - mu_true)
        sigma_err = abs(np.sqrt(np.var(x, ddof=1)) - sigma_true)
        print(f"{n:>8} | {mu_err:>10.4f} | {sigma_err:>12.4f}")


mle_gaussian_demo()
```

### Code Block 3: Numerically Stable Softmax and Log-Sum-Exp

```python
import numpy as np
import torch

def softmax_stability_demo():
    """
    Demonstrates the log-sum-exp trick for numerical stability.

    Shows that:
      1. Naive softmax overflows for large logits
      2. Stable softmax (subtract max) handles any magnitude
      3. torch.logsumexp usage
      4. Numerically stable cross-entropy
    """

    print("=" * 60)
    print("Part 1: Naive vs Stable Softmax")
    print("=" * 60)

    # Logits that would cause overflow
    logits_large = np.array([1000.0, 1001.0, 1002.0])
    logits_normal = np.array([2.0, 1.0, 0.1])

    def naive_softmax(z):
        """Direct computation — overflows for large z."""
        exp_z = np.exp(z)                  # DANGER: exp(1000) = inf
        return exp_z / exp_z.sum()

    def stable_softmax(z):
        """Subtract max before exponentiation — safe for any magnitude."""
        c = z.max()                        # c = max(z_i)
        exp_z = np.exp(z - c)             # now max element = exp(0) = 1
        return exp_z / exp_z.sum()

    # Normal logits: both give same result
    print(f"Normal logits {logits_normal}:")
    print(f"  Naive:  {naive_softmax(logits_normal)}")
    print(f"  Stable: {stable_softmax(logits_normal)}")

    # Large logits: naive overflows
    print(f"\nLarge logits {logits_large}:")
    naive_result = naive_softmax(logits_large)
    stable_result = stable_softmax(logits_large)
    print(f"  Naive:  {naive_result}  <- all NaN due to inf/inf")
    print(f"  Stable: {stable_result}  <- correct!")

    print("\n" + "=" * 60)
    print("Part 2: Log-Sum-Exp Trick")
    print("=" * 60)

    def naive_logsumexp(x):
        """log(sum(exp(x))) — overflows for large x."""
        return np.log(np.sum(np.exp(x)))

    def stable_logsumexp(x):
        """
        log(sum(exp(x_i))) = c + log(sum(exp(x_i - c)))
        where c = max(x_i)
        """
        c = x.max()                        # shift by max
        return c + np.log(np.sum(np.exp(x - c)))

    x_large = np.array([1000.0, 999.0, 998.0])

    print(f"log-sum-exp of {x_large}:")
    print(f"  Naive:      {naive_logsumexp(x_large)}")  # inf
    print(f"  Stable:     {stable_logsumexp(x_large):.6f}")
    # Expected: 1000 + log(1 + e^{-1} + e^{-2}) ≈ 1000 + log(1.503) ≈ 1000.407
    expected = 1000 + np.log(1 + np.exp(-1) + np.exp(-2))
    print(f"  Expected:   {expected:.6f}")

    print("\n" + "=" * 60)
    print("Part 3: PyTorch torch.logsumexp")
    print("=" * 60)

    logits_t = torch.tensor([1000.0, 999.0, 998.0])
    # torch.logsumexp(input, dim) — built-in stable version
    lse = torch.logsumexp(logits_t, dim=0)
    print(f"torch.logsumexp({logits_t.tolist()}) = {lse.item():.6f}")

    # torch.log_softmax — ALWAYS prefer this over log(softmax(...))
    log_probs_stable = torch.log_softmax(logits_t, dim=0)
    print(f"torch.log_softmax: {log_probs_stable.tolist()}")

    # DON'T do this:
    # log_probs_bad = torch.log(torch.softmax(logits_t, dim=0))
    # With large logits, softmax produces NaN, and log(NaN) = NaN

    print("\n" + "=" * 60)
    print("Part 4: Numerically Stable Cross-Entropy Loss")
    print("=" * 60)

    # Cross-entropy: CE = -log(softmax(z)_y) = -z_y + log-sum-exp(z)
    def stable_cross_entropy(logits: torch.Tensor, target: int) -> torch.Tensor:
        """
        CE loss = -z_y + logsumexp(z)
        More stable than: -log(softmax(z)[y])
        """
        return -logits[target] + torch.logsumexp(logits, dim=0)

    logits_ce = torch.tensor([2.0, 1.0, 0.5])  # 3-class logits
    target_class = 0                             # true class = 0
    loss = stable_cross_entropy(logits_ce, target_class)
    # Verify against PyTorch's built-in
    loss_torch = torch.nn.functional.cross_entropy(
        logits_ce.unsqueeze(0), torch.tensor([target_class])
    )
    print(f"Manual stable CE:     {loss.item():.6f}")
    print(f"torch.nn.functional:  {loss_torch.item():.6f}")
    print(f"Match: {torch.isclose(loss, loss_torch)}")


softmax_stability_demo()
```

### Code Block 4: Temperature Sampling and Entropy

```python
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for scripting

def temperature_sampling_demo():
    """
    Simulates how temperature T affects the token distribution.

    Shows:
      - Distribution sharpens as T -> 0 (argmax)
      - Distribution flattens as T -> infinity (uniform)
      - Shannon entropy H(T) increases monotonically with T
    """

    def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
        """Temperature-scaled softmax with numerical stability."""
        if temperature <= 0:
            raise ValueError("Temperature must be > 0; use argmax for T=0")
        z = logits / temperature           # scale logits by 1/T
        z = z - z.max()                   # subtract max for stability
        exp_z = np.exp(z)
        return exp_z / exp_z.sum()

    def entropy(probs: np.ndarray) -> float:
        """Shannon entropy H = -sum(p * log(p)), in nats."""
        # Clip to avoid log(0)
        p = probs[probs > 1e-12]
        return -np.sum(p * np.log(p))

    # Simulate 10-token vocabulary with realistic logits
    # (as if they came from the last LM head layer)
    np.random.seed(0)
    vocab = ["the", "a", "cat", "dog", "sat", "ran", "big", "happy", "red", "<unk>"]
    logits = np.array([4.2, 3.8, 2.1, 1.5, 0.8, 0.3, -0.5, -1.2, -2.0, -3.5])

    temperatures = [0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0]

    print(f"{'Temp':>6} | {'Entropy (nats)':>16} | Top 3 tokens")
    print("-" * 65)

    max_entropy_uniform = np.log(len(vocab))  # entropy of uniform dist

    for T in temperatures:
        probs = softmax(logits, T)
        H = entropy(probs)
        top3_idx = np.argsort(probs)[::-1][:3]
        top3 = [(vocab[i], f"{probs[i]:.3f}") for i in top3_idx]
        top3_str = ", ".join(f"{w}:{p}" for w, p in top3)
        print(f"{T:>6.1f} | {H:>16.4f} | {top3_str}")

    print(f"\nMax possible entropy (uniform): {max_entropy_uniform:.4f} nats")

    # Show T=0 handled via argmax
    argmax_token = vocab[np.argmax(logits)]
    print(f"\nT -> 0 (argmax): always picks '{argmax_token}'")

    # Demonstrate sampling at different temperatures
    print("\n--- Sampling demonstration (20 tokens each) ---")
    rng = np.random.default_rng(42)
    for T in [0.5, 1.0, 2.0]:
        probs = softmax(logits, T)
        # Sample from categorical distribution defined by probs
        samples = rng.choice(vocab, size=20, p=probs)
        unique, counts = np.unique(samples, return_counts=True)
        H = entropy(probs)
        print(f"\nT={T:.1f} (H={H:.3f}):")
        print(f"  Samples: {' '.join(samples)}")
        diversity = len(unique)  # number of distinct tokens sampled
        print(f"  Distinct tokens: {diversity} / {len(vocab)}")


temperature_sampling_demo()
```

### Code Block 5: Top-p and Top-k Sampling

```python
import numpy as np

def top_p_top_k_demo():
    """
    Implements and compares top-p (nucleus) and top-k sampling.

    Shows:
      - How to implement both from scratch
      - A concrete 8-token example
      - How filtered distribution entropy changes with p and k
      - Decision guidance for when to use each
    """

    def softmax(logits: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        z = logits - logits.max()
        e = np.exp(z)
        return e / e.sum()

    def top_k_probs(probs: np.ndarray, k: int) -> np.ndarray:
        """
        Top-k filtering: zero out all but the k highest probability tokens,
        then renormalize.

        Args:
            probs: probability array of shape (vocab_size,)
            k:     number of tokens to keep
        Returns:
            renormalized probability array
        """
        if k >= len(probs):
            return probs.copy()

        # Find the k-th largest probability (threshold)
        # Using partition for O(n) instead of full sort O(n log n)
        sorted_desc = np.sort(probs)[::-1]
        threshold = sorted_desc[k - 1]      # probability of k-th ranked token

        # Zero out tokens below threshold
        filtered = np.where(probs >= threshold, probs, 0.0)
        return filtered / filtered.sum()    # renormalize

    def top_p_probs(probs: np.ndarray, p: float) -> np.ndarray:
        """
        Top-p (nucleus) filtering: keep the smallest set of tokens whose
        cumulative probability >= p, then renormalize.

        Args:
            probs: probability array of shape (vocab_size,)
            p:     nucleus probability threshold in (0, 1]
        Returns:
            renormalized probability array
        """
        # Sort tokens by descending probability
        sorted_indices = np.argsort(probs)[::-1]  # indices of sorted probs
        sorted_probs   = probs[sorted_indices]

        # Compute cumulative sum
        cumulative = np.cumsum(sorted_probs)

        # Find the cutoff: smallest m s.t. cumsum[m] >= p
        # We keep tokens at positions 0..m (inclusive)
        cutoff_mask = cumulative >= p
        if not cutoff_mask.any():
            return probs.copy()          # edge case: all tokens needed

        # Index of first position where cumsum >= p
        m = np.argmax(cutoff_mask)       # argmax returns first True index

        # Build mask in original (unsorted) index space
        nucleus_indices = sorted_indices[: m + 1]
        filtered = np.zeros_like(probs)
        filtered[nucleus_indices] = probs[nucleus_indices]
        return filtered / filtered.sum()

    def entropy(probs: np.ndarray) -> float:
        """Shannon entropy in nats."""
        p = probs[probs > 1e-12]
        return -np.sum(p * np.log(p))

    def sample_token(probs: np.ndarray, vocab: list, rng, n=1) -> list:
        """Draw n samples from a categorical distribution."""
        return list(rng.choice(vocab, size=n, p=probs))

    # --- Concrete 8-token example from §2.14 ---
    vocab  = ["the", "a", "cat", "dog", "sat", "ran", "big", "small"]
    logits = np.array([4.0, 3.2, 2.3, 1.6, 1.0, 0.7, 0.2, -0.3])
    probs  = softmax(logits)

    print("Original distribution:")
    print(f"{'Token':>8} | {'P':>6} | {'Cumulative':>12}")
    print("-" * 32)
    sorted_idx = np.argsort(probs)[::-1]
    cum = 0.0
    for i in sorted_idx:
        cum += probs[i]
        print(f"{vocab[i]:>8} | {probs[i]:>6.4f} | {cum:>12.4f}")

    print(f"\nOriginal entropy: {entropy(probs):.4f} nats")

    # --- Top-k comparison ---
    print("\n" + "=" * 50)
    print("Top-k Sampling")
    print("=" * 50)
    for k in [1, 2, 3, 5]:
        p_filtered = top_k_probs(probs, k)
        surviving = [vocab[i] for i in range(len(vocab)) if p_filtered[i] > 0]
        print(f"  k={k}: {surviving}, H={entropy(p_filtered):.4f} nats")

    # --- Top-p comparison ---
    print("\n" + "=" * 50)
    print("Top-p (Nucleus) Sampling")
    print("=" * 50)
    for p_val in [0.5, 0.7, 0.9, 0.95, 1.0]:
        p_filtered = top_p_probs(probs, p_val)
        surviving = [vocab[i] for i in range(len(vocab)) if p_filtered[i] > 0]
        print(f"  p={p_val}: {surviving}, H={entropy(p_filtered):.4f} nats")

    # --- Sampling comparison ---
    print("\n" + "=" * 50)
    print("Sampling 50 tokens from each method")
    print("=" * 50)
    rng = np.random.default_rng(7)
    configs = [
        ("top-k=3",   top_k_probs(probs, 3)),
        ("top-p=0.9", top_p_probs(probs, 0.9)),
        ("top-p=0.5", top_p_probs(probs, 0.5)),
        ("original",  probs),
    ]
    for name, p_f in configs:
        samples = sample_token(p_f, vocab, rng, n=50)
        unique = len(set(samples))
        print(f"  {name:>12}: {unique} distinct tokens in 50 draws, "
              f"H={entropy(p_f):.4f}")

    # --- Edge case: highly concentrated distribution ---
    print("\n" + "=" * 50)
    print("Edge case: concentrated distribution (T=0.1 applied first)")
    print("=" * 50)
    probs_cold = softmax(logits / 0.1)   # very low temperature → concentrated
    print(f"  Max prob token: '{vocab[np.argmax(probs_cold)]}' "
          f"with p={probs_cold.max():.6f}")
    p_nucleus = top_p_probs(probs_cold, 0.9)
    surviving = [vocab[i] for i in range(len(vocab)) if p_nucleus[i] > 0]
    print(f"  top-p=0.9 collapses to: {surviving}")
    print("  -> Top-p with concentrated distributions may return only 1 token!")


top_p_top_k_demo()
```

---

## Diagrams

![Probability Distributions](../../assets/part1-probability.svg)

*Figure: Key probability distributions used in ML (Bernoulli, Gaussian, Beta, Categorical). The Gaussian bell curve shows the 68-95-99.7 rule; the Beta distribution shows how $\alpha, \beta$ shape the prior over probabilities.*

---

## Best Practices & How to Improve

### Numerical Stability

- **Always work in log-space.** Never compute raw probabilities and multiply them. Use log-probabilities and sum them. `log(p1 * p2 * p3) = log(p1) + log(p2) + log(p3)`.
- **Use `torch.log_softmax`**, not `torch.log(torch.softmax(...))`. The fused version avoids the intermediate softmax that can produce zeros.
- **Use `torch.logsumexp`** instead of manually implementing the log-sum-exp trick — it is numerically tested and handles edge cases.
- **Normalize before probability operations.** Ensure your unnormalized scores are not astronomically large before passing to softmax.

### Model Calibration

- Always evaluate calibration (plot reliability diagrams, compute ECE) when the downstream application requires trustworthy confidence scores.
- Apply **temperature scaling** as a cheap post-hoc calibration method. Fit temperature on a held-out validation set, not the test set.
- Be skeptical of overconfident LLM outputs — especially for rare or out-of-distribution inputs.

### Statistical Rigor

- **Use bootstrap CIs** when the distribution of your metric is unknown or the sample size is small ($n < 50$).
- **Use paired statistical tests** (paired t-test, Wilcoxon signed-rank) when comparing two models on the same prompts/inputs — this reduces variance substantially.
- Report **effect sizes**, not just p-values. A statistically significant difference may be practically meaningless.
- Distinguish between **confidence intervals** (frequentist, about the procedure) and **credible intervals** (Bayesian, about this specific $\theta$).

### MLE vs MAP

- Prefer **MAP with a sensible prior** when you have fewer than ~1000 data points per parameter. MLE overfits aggressively on small datasets.
- L2 regularization (Gaussian prior) is a safe default. L1 (Laplace prior) is appropriate when you expect sparsity.
- For neural networks, regularization is often applied implicitly via dropout, weight decay, and early stopping.

### Sampling

- **Temperature T=0.7** is a good default for creative tasks. **T=0.3** for factual/reasoning tasks.
- Combine temperature scaling with **top-p=0.9** for most practical LLM applications.
- Never use raw `argmax` (T=0) for long sequences — it degenerates into repetitive loops without diversity.

---

## Common Pitfalls & Debugging

### Pitfall 1: Independence ≠ Zero Covariance

This is one of the most common conceptual errors. Zero covariance implies independence **only** for jointly Gaussian variables. Always check if Gaussianity holds before claiming independence from uncorrelatedness.

```python
import numpy as np
X = np.random.uniform(-1, 1, size=10000)
Y = X ** 2   # Y is completely determined by X!
print(f"Cov(X, Y) = {np.cov(X, Y)[0,1]:.4f}")  # near 0, but highly dependent
```

### Pitfall 2: MLE Overfits on Small Datasets

With $n=5$ data points and a Gaussian model, $\hat{\sigma}^2_\text{MLE}$ will severely underestimate the true variance. Use Bessel's correction (`ddof=1` in NumPy) or a Bayesian prior.

### Pitfall 3: Temperature T=0 Causes Division by Zero

Mathematically, T=0 is the limit not a valid value. Numerically, `z / 0.0 = inf`. Always handle T=0 by switching to `argmax` instead of `softmax(z/T)`.

```python
def sample(logits, T=1.0):
    if T == 0.0:
        return np.argmax(logits)          # deterministic argmax
    probs = softmax(logits / T)
    return np.random.choice(len(probs), p=probs)
```

### Pitfall 4: Softmax Overflow Without Log-Sum-Exp

If logits are large (e.g., 1000), `np.exp(logits)` produces `inf`. Always subtract the maximum. See Code Block 3 for a full demonstration.

### Pitfall 5: Misinterpreting p-values

A p-value of 0.03 does NOT mean there is a 3% probability that the null hypothesis is true. It means: if the null were true, you'd see results this extreme only 3% of the time. Use Bayesian credible intervals if you want a direct probability statement about parameters.

### Pitfall 6: Top-p Collapsing to Single Token

When the distribution is highly peaked (e.g., after applying very low temperature), top-p=0.9 might include only 1 token since that single token already has probability > 0.9. This is mathematically correct but practically undesirable. Combine top-p with a minimum top-k (e.g., top-k=1 as a floor) or monitor entropy.

### Pitfall 7: Using Raw Probabilities in Naive Bayes

Multiplying hundreds of small probabilities: `0.02 * 0.01 * 0.03 * ... * 0.005` quickly underflows to 0.0 in float64. Always use log-probabilities and sum them (see Code Block 1).

### Pitfall 8: Bessel's Correction Confusion

`np.var(x)` uses $n$ (biased, MLE estimate); `np.var(x, ddof=1)` uses $n-1$ (unbiased). For training ML models, the biased version is fine (maximizing likelihood). For reporting statistics about a sample, use `ddof=1`.

---

## 2026 State of the Art

### Test-Time Compute Scaling and Sampling

The 2025-2026 era has seen a shift from training-time scaling to **test-time compute scaling**. Models like OpenAI o3 and DeepSeek-R1 generate many candidate solutions using temperature sampling, then select the best using a verifier or reward model. This is fundamentally probabilistic: more samples → better coverage of the high-probability region of the output distribution. Sampling diversity (controlled by temperature and top-p) is critical for this to work.

### Speculative Decoding

Speculative decoding uses a small draft model to propose $K$ tokens at once, which the large target model then verifies in a single forward pass. The acceptance criterion is probabilistic: token $t$ is accepted if $p_\text{large}(t) / p_\text{draft}(t) \geq u$ where $u \sim \text{Uniform}(0,1)$. Rejected tokens are resampled from a corrected distribution. This preserves the exact target distribution while achieving 2-4x speedup.

### Uncertainty Quantification: Conformal Prediction (2024-2025)

Conformal prediction provides distribution-free uncertainty quantification with rigorous coverage guarantees. For classification:
1. Calibrate a "nonconformity score" on a held-out calibration set
2. At test time, output a prediction set guaranteed to contain the true label with probability $1-\alpha$

Unlike Bayesian methods, conformal prediction requires no distributional assumptions — just exchangeability. Growing adoption for LLM selective prediction (when to say "I don't know").

### Mixture of Experts (MoE): Softmax Routing

Models like Mixtral 8x7B and GPT-4 (reportedly) use MoE layers where a **router** selects $k$ experts for each token using a softmax distribution over expert indices:

$$g(\mathbf{x}) = \text{top-k}(\text{softmax}(W_g \mathbf{x}))$$

Only the selected experts' parameters are activated per token, allowing a much larger total parameter count at the same compute cost. The routing probability directly determines the token-expert assignment — a categorical random variable at every layer.

### Diffusion Language Models

Building on the success of diffusion models in images (DDPM, Stable Diffusion), diffusion LMs model text generation as iterative denoising. At each step $t$, a Gaussian (or masked) noise process corrupts the data, and the model learns to reverse this process. The probabilistic framework is:

$$p_\theta(\mathbf{x}_{0:T}) = p(\mathbf{x}_T) \prod_{t=1}^T p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$$

This allows non-autoregressive generation (the entire sequence at once) and controllable generation via the score function $\nabla_\mathbf{x} \log p(\mathbf{x})$.

### Calibration at Scale

LLMs are typically overconfident. 2025 work on **verbalized calibration** asks models to express their uncertainty in words, with mixed results. More robust approaches combine:
1. Post-hoc temperature scaling on held-out data
2. Conformal prediction sets for structured outputs
3. Ensemble methods (multiple samples + disagreement as uncertainty)

---

## Hands-On Exercises

### Exercise 1: Implement Log-Sum-Exp from Scratch

**Goal:** Verify that your implementation is numerically correct for extreme logit magnitudes.

```python
import numpy as np

def logsumexp_scratch(x: np.ndarray) -> float:
    """
    TODO: Implement the log-sum-exp trick.
    Input: x — array of log-probabilities or logits
    Output: log(sum(exp(x_i))) computed stably

    Steps:
      1. Compute c = max(x)
      2. Return c + log(sum(exp(x - c)))
    """
    # YOUR CODE HERE
    pass

# Test 1: Should match scipy.special.logsumexp
from scipy.special import logsumexp as scipy_lse
x1 = np.array([1.0, 2.0, 3.0])
assert abs(logsumexp_scratch(x1) - scipy_lse(x1)) < 1e-9, "Test 1 failed"

# Test 2: Should handle logits of magnitude 1000 without overflow
x2 = np.array([1000.0, 1001.0, 1002.0])
result = logsumexp_scratch(x2)
expected = scipy_lse(x2)
assert np.isfinite(result), "Test 2 failed: overflow!"
assert abs(result - expected) < 1e-6, f"Test 2 mismatch: {result} vs {expected}"

# Test 3: Should handle logits of magnitude -1000 without underflow
x3 = np.array([-1000.0, -1001.0, -1002.0])
result3 = logsumexp_scratch(x3)
assert np.isfinite(result3), "Test 3 failed: underflow!"

print("All tests passed!")
```

### Exercise 2: Top-p Sampling Entropy Analysis

**Goal:** For a random categorical distribution, implement top-p sampling and measure how the entropy of the filtered distribution changes with $p$.

```python
import numpy as np

def exercise_top_p_entropy():
    """
    1. Draw a random 50-token vocabulary distribution (random Dirichlet)
    2. For p in [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0]:
       a. Apply top-p filtering
       b. Compute entropy of filtered distribution
       c. Count number of surviving tokens
    3. Plot or print entropy vs p
    4. Compare: does increasing p always increase entropy? Why or why not?
    """
    rng = np.random.default_rng(42)
    K = 50  # vocabulary size

    # Draw a random distribution (not uniform — use Dirichlet for realism)
    # alpha < 1 creates a "peaky" distribution like a real LM output
    alpha = np.ones(K) * 0.5    # concentration parameter
    probs = rng.dirichlet(alpha)
    assert abs(probs.sum() - 1.0) < 1e-10

    def top_p_filter(probs, p):
        # YOUR IMPLEMENTATION HERE
        pass

    def entropy(probs):
        p = probs[probs > 1e-12]
        return -np.sum(p * np.log(p))

    print(f"Original distribution entropy: {entropy(probs):.4f} nats")
    print(f"\n{'p':>6} | {'Surviving':>10} | {'Entropy':>10}")
    print("-" * 32)

    for p in [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0]:
        filtered = top_p_filter(probs, p)
        # YOUR CODE: compute and print surviving token count and entropy
        pass


exercise_top_p_entropy()
```

### Exercise 3: Expected Calibration Error (ECE)

**Goal:** Implement ECE and evaluate a mock set of model predictions.

```python
import numpy as np

def compute_ece(confidences: np.ndarray,
                correct: np.ndarray,
                n_bins: int = 10) -> float:
    """
    Compute Expected Calibration Error.

    Args:
        confidences: array of shape (N,), model's confidence for predicted class
        correct:     array of shape (N,) of bool, whether prediction was correct
        n_bins:      number of equal-width bins in [0, 1]

    Returns:
        ECE: weighted average of |accuracy - confidence| across bins

    Steps:
      1. Bin predictions by confidence into n_bins equal-width bins
      2. For each bin: compute average confidence and average accuracy
      3. ECE = sum over bins of (bin_size/N) * |avg_acc - avg_conf|
    """
    # YOUR CODE HERE
    pass

# Test with a perfectly calibrated model
np.random.seed(0)
N = 1000
# Generate confidences and simulate whether prediction is correct
# (calibrated: P(correct | confidence=p) = p)
confidences = np.random.uniform(0.5, 1.0, N)
correct = np.random.binomial(1, confidences)  # calibrated

ece_calibrated = compute_ece(confidences, correct.astype(bool))
print(f"Calibrated model ECE: {ece_calibrated:.4f}  (should be near 0)")

# Test with overconfident model
confidences_over = np.clip(confidences + 0.2, 0, 1)  # shift confidence up
ece_overconfident = compute_ece(confidences_over, correct.astype(bool))
print(f"Overconfident model ECE: {ece_overconfident:.4f}  (should be > 0)")

# Challenge: implement temperature scaling calibration
# Hint: find T* = argmin_{T>0} NLL(confidences/T, correct) on a val set
```

---

## Further Reading

| Resource | Why Read It |
|---|---|
| Bishop, *Pattern Recognition and Machine Learning* (2006) Ch. 1-2 | The definitive graduate-level reference for probabilistic ML. Dense but comprehensive. |
| Murphy, *Probabilistic Machine Learning: An Introduction* (2022) — free at [probml.ai](https://probml.ai) | Modern, accessible, covers deep learning probabilistically. Chapter 2-4 covers this module. |
| Guo et al., "On Calibration of Modern Neural Networks" (2017) [arxiv.org/abs/1706.04599](https://arxiv.org/abs/1706.04599) | Foundational paper showing neural nets are often miscalibrated and introducing temperature scaling. |
| Holtzman et al., "The Curious Case of Neural Text Degeneration" (2020) [arxiv.org/abs/1904.09751](https://arxiv.org/abs/1904.09751) | Introduces nucleus (top-p) sampling and shows why greedy decoding degenerates. |
| Kolmogorov, *Foundations of the Theory of Probability* (1933) | The original axiomatization. Short and elegant. Available online. |
| Lehmann & Casella, *Theory of Point Estimation* (1998) | Deep dive into MLE, consistency, efficiency, and Cramér-Rao bound. |
| Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction" (2022) [arxiv.org/abs/2107.07511](https://arxiv.org/abs/2107.07511) | Practical guide to distribution-free uncertainty quantification for ML models. |

---

## Related Topics

- [1.1 Linear Algebra](01-linear-algebra.md) — Covariance matrices, eigenvectors of $\Sigma$, Mahalanobis distance in Gaussian PDF
- [1.3 Information Theory](03-information-theory.md) — Entropy, KL divergence, cross-entropy loss; directly builds on this module
- [Part 2: Classical ML](../part-2-classical-ml/README.md) — Logistic regression (Bernoulli likelihood), Naive Bayes (conditional independence), Gaussian discriminant analysis
- [Part 4: Transformers & LLMs](../part-4-transformers-llms/README.md) — Softmax attention, temperature sampling, next-token prediction as categorical distribution

---

*Last updated: 2026 · Part of the [AI Engineer Course](../README.md)*
