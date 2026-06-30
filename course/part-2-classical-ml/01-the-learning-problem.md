# 2.1 The Learning Problem

> [← Part 2 index](README.md) · [Course home](../README.md)

**TL;DR.** Machine learning is the art of fitting a parameterized function to data such that it performs well on *unseen* inputs — not just the training examples it was shown. This chapter establishes the formal vocabulary: hypothesis class, loss function, empirical risk minimization (ERM), the train/validation/test discipline, and the generalization gap. Every ML workflow — from a logistic regression classifier to a fine-tuned LLM — is an instance of this same framework.

---

## Definition

**Machine learning** is the problem of selecting a function $f_\theta : \mathcal{X} \to \mathcal{Y}$ from a *hypothesis class* $\mathcal{H}$ such that the *expected loss* (true risk) over the data-generating distribution $p(x, y)$ is minimized:

$$R(f_\theta) = \mathbb{E}_{(x,y)\sim p}\bigl[\mathcal{L}(f_\theta(x),\, y)\bigr]$$

Because $p(x,y)$ is unknown, we approximate it with a finite training set $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$ and minimize **empirical risk**:

$$\hat{R}(f_\theta) = \frac{1}{N}\sum_{i=1}^{N} \mathcal{L}(f_\theta(x_i),\, y_i)$$

**The three main learning regimes:**

| Regime | Inputs | Goal |
|---|---|---|
| **Supervised** | Labeled pairs $(x, y)$ | Predict $y$ from $x$ |
| **Unsupervised** | Unlabeled $x$ only | Find structure/patterns |
| **Reinforcement** | States, actions, rewards | Maximize cumulative reward |
| **Self-supervised** | Unlabeled $x$, auto-labels | Representation learning (pretraining LLMs) |

---

## Intuition

Imagine a student studying for an exam. The *training set* is the practice problems they work through. The *test set* is the real exam — questions they have never seen. A student who memorizes every practice problem verbatim (without understanding) will fail the exam: they've *overfit*. A student who studies only vaguely will fail too: they've *underfit*.

The whole game in ML is the same: we want the model to *learn the underlying pattern*, not memorize the specific examples. This tension between fitting the training data and generalizing to new data is the central challenge, and it motivates every technique in this part — regularization, cross-validation, ensembles.

**A useful mental model:** think of the hypothesis class $\mathcal{H}$ as a family of curves you're allowed to draw through your data. A linear model is a straight line — limited flexibility, can't fit complex shapes, but also can't contort itself wildly to memorize noise. A deep neural network is an arbitrarily curvy function — enormously flexible, but requires data and regularization to avoid memorizing noise.

---

## The Math

### Empirical Risk Minimization (ERM)

The learning algorithm solves:

$$\hat{\theta} = \arg\min_{\theta \in \Theta}\; \frac{1}{N}\sum_{i=1}^{N} \mathcal{L}(f_\theta(x_i),\, y_i)$$

Common loss functions:

| Task | Loss | Formula |
|---|---|---|
| Regression | MSE | $\frac{1}{N}\sum (y_i - \hat{y}_i)^2$ |
| Binary classification | Binary cross-entropy | $-\frac{1}{N}\sum [y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i)]$ |
| Multi-class | Categorical cross-entropy | $-\frac{1}{N}\sum_i \sum_k y_{ik}\log \hat{p}_{ik}$ |
| Ranking / ordinal | Hinge loss | $\frac{1}{N}\sum \max(0,\, 1 - y_i \cdot f_\theta(x_i))$ |

### PAC Learning and Sample Complexity

The **Probably Approximately Correct (PAC)** framework gives formal guarantees. For a finite hypothesis class $|\mathcal{H}|$ and $\epsilon, \delta > 0$, if you want $P(R(\hat{f}) - R(f^*) > \epsilon) < \delta$, you need at least:

$$N \geq \frac{1}{2\epsilon^2}\ln\frac{|\mathcal{H}|}{\delta}$$

samples. For infinite hypothesis classes (parameterized by a real vector), the *VC dimension* $d_{VC}$ replaces $\log|\mathcal{H}|$, and the bound becomes:

$$R(f_\theta) \leq \hat{R}(f_\theta) + \sqrt{\frac{d_{VC}\bigl(\ln\frac{2N}{d_{VC}} + 1\bigr) + \ln\frac{4}{\delta}}{N}}$$

This tells us two things practically:
1. More data → smaller generalization gap.
2. More complex models (higher VC dimension) → need more data to maintain the same gap.

### Train / Validation / Test Split

The canonical protocol:

```
Full dataset
├─ Training set (60–80%):   fit model parameters
├─ Validation set (10–20%): tune hyperparameters, select model
└─ Test set (10–20%):       report final performance (touched ONCE)
```

The validation set is used to prevent **hyperparameter overfitting**: if you tune on the test set, your reported numbers are optimistic and the model may fail in production. The test set is a sacred estimate of real-world performance.

### The Generalization Gap

$$\text{Generalization gap} = R_{\text{test}} - R_{\text{train}}$$

- **Large gap, low train error** → overfitting. Fix: more data, regularization, simpler model.
- **High train *and* test error** → underfitting. Fix: more complex model, better features.
- **Small gap, acceptable error** → well-generalized model.

### No Free Lunch Theorem

For any learning algorithm $A$, there exists a distribution over which $A$ performs no better than random guessing. In other words, no single algorithm is universally best — domain knowledge and inductive biases matter. This is *why* we have many algorithms (linear, tree-based, neural) and why choosing the right one for a given data distribution is a skill.

---

## Code

```python
"""
Demonstrates the core ML pipeline:
- Generating labeled data
- Splitting into train/val/test
- Fitting a model
- Measuring empirical vs true risk
"""

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score

# 1. Simulate data from a known distribution
np.random.seed(42)
X, y = make_moons(n_samples=1000, noise=0.25, random_state=42)

# 2. Three-way split: 60% train, 20% val, 20% test
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval
)
print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

# 3. Fit: empirical risk minimization via logistic regression
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)

# 4. Empirical risk (train loss) vs generalization risk (test loss)
train_loss = log_loss(y_train, clf.predict_proba(X_train))
val_loss   = log_loss(y_val,   clf.predict_proba(X_val))
test_loss  = log_loss(y_test,  clf.predict_proba(X_test))

print(f"Train loss (empirical risk):    {train_loss:.4f}")
print(f"Val   loss (used for tuning):   {val_loss:.4f}")
print(f"Test  loss (true risk proxy):   {test_loss:.4f}")
print(f"Generalization gap (val-train): {val_loss - train_loss:.4f}")

# 5. Demonstrate overfitting: use a very high-degree polynomial model
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

# Overfit model (degree 15 polynomial features, no regularization)
overfit_clf = make_pipeline(
    PolynomialFeatures(degree=15, include_bias=False),
    LogisticRegression(C=1e5, max_iter=5000, random_state=42)
)
overfit_clf.fit(X_train, y_train)
of_train_loss = log_loss(y_train, overfit_clf.predict_proba(X_train))
of_test_loss  = log_loss(y_test,  overfit_clf.predict_proba(X_test))
print(f"\nOverfit model — train: {of_train_loss:.4f}  test: {of_test_loss:.4f}")
print(f"Overfit gap: {of_test_loss - of_train_loss:.4f}  (much larger!)")

# 6. Underfit model: just a constant prediction
from sklearn.dummy import DummyClassifier
underfit = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
uf_train_loss = log_loss(y_train, underfit.predict_proba(X_train))
uf_test_loss  = log_loss(y_test,  underfit.predict_proba(X_test))
print(f"\nUnderfit model — train: {uf_train_loss:.4f}  test: {uf_test_loss:.4f}")
# Gap is small, but both are bad — this is underfitting
```

---

## Diagrams

![The Learning Problem — Generalization Gap](../../assets/part2-learning-problem.svg)

The diagram shows data sampled from a true distribution $p(x,y)$. The training set is used to fit parameters; the test set (a separate sample from the same distribution) measures real-world performance. The "generalization gap" $R_{\text{test}} - R_{\text{train}}$ is what we are minimizing through regularization and proper model selection.

---

## Best Practices & How to Improve

**Strict train/test hygiene — the single most important rule**

Any transformation (scaling, imputation, encoding, dimensionality reduction) that is fit on data must be fit *only on training data* and then applied to validation/test. Fitting on the whole dataset before splitting is the most common form of **data leakage** and inflates performance metrics. In scikit-learn, always use `Pipeline` objects so transforms are contained.

**Stratified splits for class imbalance**

Always use `stratify=y` in `train_test_split` so every split preserves the class ratio. On a 1% positive-rate dataset, a random 80/20 split can accidentally put all positives in train.

**Use a validation set for model selection, test set for final reporting**

If you ever choose between models based on test-set performance, your "test set" has become a second validation set. Hold it out absolutely. For small datasets where you cannot afford separate val and test, use nested cross-validation: outer CV for performance estimation, inner CV for hyperparameter tuning.

**Separate problems cleanly: supervised vs unsupervised**

When labels are expensive, consider a semi-supervised or self-supervised approach: use unlabeled data to learn representations (like BERT pretraining), then fine-tune on a small labeled set. This is exactly the recipe used for modern LLMs.

**Know your loss function and what it optimizes**

MSE optimizes average squared error — it is very sensitive to outliers (a single extreme $y$ can dominate the gradient). MAE is more robust. Huber loss combines both. For classification, log-loss/cross-entropy is differentiable and provides well-calibrated probabilities. If you care about ranking (e.g., fraud detection, RAG retrieval scoring), consider pairwise or listwise losses.

**Classical ML as baseline for LLM systems**

Before reaching for a neural solution, always fit a logistic regression or gradient-boosted baseline first. In many LLM engineering workflows (intent classification, routing, safety filtering, retrieval re-ranking), a well-engineered classical model on TF-IDF or embedding features is fast, cheap, interpretable, and nearly as accurate as a fine-tuned neural model. This also sets the performance floor for evaluating deep/LLM approaches.

---

## Common Pitfalls & Debugging

**Pitfall 1: Test set contamination**  
You accidentally used `X.mean()` or `StandardScaler().fit(X)` on the full dataset before splitting. Your reported accuracy is optimistic. *Fix:* always split first, then fit any preprocessor only on training data.

**Pitfall 2: Multiple test set looks**  
You tuned thresholds, picked the model, compared architectures — all using the same "test" set. Now your test accuracy is biased. *Fix:* use a validation set for all decisions; keep the test set for one final report.

**Pitfall 3: Wrong loss for the problem**  
Using accuracy on an imbalanced dataset (99% negative class) — your model predicts all negatives and gets 99% accuracy. *Fix:* use F1, precision-recall AUC, or Cohen's kappa for imbalanced tasks.

**Pitfall 4: Ignoring temporal structure**  
For time-series data (stock prices, user activity logs), a random 80/20 split means the model trains on future data to predict the past. This leaks future information. *Fix:* use time-based splits — train on the past, evaluate on the future.

**Pitfall 5: Forgetting the baseline**  
Always compute a trivial baseline: most-frequent class, mean prediction, last-observation carry-forward. If your model barely beats the baseline, something is wrong.

**Diagnosing overfitting vs underfitting:**

| Symptom | Diagnosis | Action |
|---|---|---|
| Train loss low, test loss high | Overfitting | Add regularization, more data, simpler model |
| Train loss high, test loss ≈ train | Underfitting | More features, more complex model |
| Both losses low | Generalized well | Done — report test metrics |
| Train loss 0, test loss very high | Severe overfitting / memorization | Strong regularization, reduce model size |

---

## 2026 State of the Art

As of mid-2026, the formal learning-theoretic foundations (ERM, VC theory) remain unchanged, but several practical developments are noteworthy:

- **Foundation model pretraining as ERM at scale:** GPT-4, Gemini, Claude, and their successors can be understood as ERM over enormous corpora with next-token prediction loss. The "test set" is effectively any downstream task. The generalization gap is closed by the sheer scale of pretraining data and the universality of language modeling as a pretraining task.

- **Double descent:** For over-parameterized models (neural networks, LLMs), the classical U-shaped test error curve does not always hold. Beyond the "interpolation threshold" (where the model fits the training set perfectly), test error can *decrease* again as model size grows — the "double descent" phenomenon (Belkin et al., 2019). This partially explains why larger LLMs generalize better despite extreme over-parameterization.

- **In-context learning as a new learning regime:** LLMs exhibit in-context learning — they generalize from a few labeled examples in the prompt without gradient updates. This is structurally similar to few-shot learning but implemented implicitly by attention.

- **Data-centric AI:** Increasingly, practitioners find that improving data quality (curation, deduplication, labeling quality) outperforms improving model architecture. The learning problem framing makes this clear: if $p(x,y)$ in the training set is corrupted or mismatched from the deployment distribution, no model can generalize.

---

## Hands-On Exercise

1. **Leakage demonstration:** Load the `breast_cancer` dataset from sklearn. Fit a `StandardScaler` on the *entire* dataset, then split. Measure test accuracy. Now split *first*, then scale using only training statistics. Compare accuracy. The difference is leakage.

2. **Vary train size:** For `make_moons(noise=0.3)`, train a `LogisticRegression` on 50, 200, 500, 1000 samples. Plot train accuracy vs test accuracy vs N. Observe the generalization gap narrowing as N grows — this is the PAC learning bound in action.

3. **Loss selection:** On an imbalanced dataset (1% positive rate via `make_classification(weights=[0.99])`), compare accuracy vs F1 vs ROC-AUC. Observe that accuracy is a misleading metric and that a DummyClassifier can achieve 99% accuracy.

---

## Further Reading

- Shalev-Shwartz & Ben-David, *Understanding Machine Learning* (Cambridge, 2014) — rigorous PAC theory
- Abu-Mostafa, Magdon-Ismail & Lin, *Learning From Data* (e-Companion lectures free at work.caltech.edu) — approachable theory
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (free PDF at web.stanford.edu/~hastie/ElemStatLearn/) — classical reference
- Belkin et al., *Reconciling modern machine learning practice and the classical bias-variance tradeoff* (PNAS 2019) — double descent
- Vapnik, *The Nature of Statistical Learning Theory* (Springer 1995) — VC dimension and SRM

---

## Related Topics

- [Supervised Learning](02-supervised-learning.md) — linear/logistic regression, kNN, SVM
- [Trees & Ensembles](03-trees-ensembles.md) — gradient boosting, random forests
- [Bias–Variance, Regularization & Evaluation](05-bias-variance-regularization-evaluation.md) — the core tradeoff
- [Deep Learning Foundations](../part-3-deep-learning/README.md) — how neural nets extend ERM
- [Training & Alignment](../part-5-training-alignment/README.md) — RLHF as reinforcement learning
