# 2.2 Supervised Learning — Linear Models, kNN, and SVMs

> [← Part 2 index](README.md) · [Course home](../README.md)

**TL;DR.** Supervised learning maps labeled inputs to outputs. This chapter covers the three classical paradigms before tree-based ensembles: linear/logistic regression (the workhorse of interpretable ML and the conceptual seed of neural networks), k-Nearest Neighbors (lazy, instance-based, and a perfect vehicle for understanding the curse of dimensionality), and Support Vector Machines (margin maximization, the kernel trick, and why they still matter for small, clean datasets). Each algorithm teaches a transferable concept that recurs throughout modern ML and LLM engineering.

---

## Definition

**Supervised learning** learns a mapping $f_\theta : \mathcal{X} \to \mathcal{Y}$ from labeled training pairs $\{(x_i, y_i)\}_{i=1}^N$ drawn i.i.d. from $p(x, y)$. Two major subtypes:

- **Regression:** $\mathcal{Y} = \mathbb{R}$ (or $\mathbb{R}^d$). Predict a continuous value.
- **Classification:** $\mathcal{Y} = \{0,1\}$ or $\{1, \ldots, K\}$. Predict a class label (or a probability over classes).

---

## Intuition

**Linear regression:** you're adjusting a straight line (or hyperplane in high dimensions) until it fits your data as closely as possible. The line is described by weights — one per input feature. Training is just finding the weights that minimize prediction error.

**Logistic regression:** same idea, but the output goes through a "squishing" function (the sigmoid) that maps any real number to $[0, 1]$, turning it into a probability. It's *not* regression despite the name — it's a linear classifier.

**k-NN:** you classify a new point by finding the $k$ most similar training examples and majority-voting their labels. No training needed — just store all the data. The catch is that "similar" becomes meaningless in high dimensions (all points are equidistant).

**SVM:** find the single hyperplane that has the *largest gap* (margin) between the two classes. Points closest to the boundary — the *support vectors* — are the ones that matter; all others can be removed without changing the model.

---

## The Math

### Linear Regression

Model: $\hat{y} = \mathbf{w}^\top \mathbf{x} + b = \sum_{j=1}^d w_j x_j + b$

**Loss:** Mean Squared Error (MSE):

$$\mathcal{L}(\mathbf{w}, b) = \frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2 = \frac{1}{N}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$$

**Closed-form solution (Ordinary Least Squares):**

Setting $\nabla_\mathbf{w}\mathcal{L} = 0$:

$$\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) = 0 \implies \hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$$

This is the **Normal Equation**. It requires $\mathbf{X}^\top\mathbf{X}$ to be invertible (full column rank), which fails when features are collinear or $N < d$.

**With L2 regularization (Ridge):**

$$\hat{\mathbf{w}}_{\text{Ridge}} = (\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$$

Adding $\lambda\mathbf{I}$ ensures the matrix is always invertible. Ridge regression has a Bayesian interpretation as the MAP estimate under a Gaussian prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \sigma^2/\lambda\,\mathbf{I})$.

### Logistic Regression

Model: $\hat{p} = \sigma(\mathbf{w}^\top\mathbf{x} + b)$ where $\sigma(z) = \frac{1}{1+e^{-z}}$

**Loss:** Binary cross-entropy (negative log-likelihood):

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^N \bigl[y_i\log\hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i)\bigr]$$

**Gradient** (for gradient descent):

$$\frac{\partial\mathcal{L}}{\partial\mathbf{w}} = \frac{1}{N}\mathbf{X}^\top(\hat{\mathbf{p}} - \mathbf{y})$$

where $\hat{\mathbf{p}} = \sigma(\mathbf{X}\mathbf{w} + b)$. Note the elegant form: the gradient is simply the prediction error times the input. This exact form appears in the output layer of every neural network.

**No closed form** — must use iterative optimization (gradient descent or BFGS/L-BFGS for small $N$).

**Multi-class:** use softmax instead of sigmoid:

$$\hat{p}_k = \frac{e^{\mathbf{w}_k^\top\mathbf{x} + b_k}}{\sum_{j=1}^K e^{\mathbf{w}_j^\top\mathbf{x} + b_j}}$$

with categorical cross-entropy loss.

### k-Nearest Neighbors (kNN)

**Prediction for a new point $x$:**

1. Compute distance $d(x, x_i)$ to all training points (typically Euclidean, but L1, cosine, etc. work)
2. Identify the $k$ nearest training points $\mathcal{N}_k(x)$
3. **Classification:** $\hat{y} = \text{mode}\{y_i : i \in \mathcal{N}_k(x)\}$
   **Regression:** $\hat{y} = \frac{1}{k}\sum_{i \in \mathcal{N}_k(x)} y_i$

**No explicit training**, but inference is $O(Nd)$ per query — impractical for large $N$. Accelerated by KD-trees (exact, $O(d\log N)$) or HNSW graphs (approximate).

**The Curse of Dimensionality**  
In $d$ dimensions, the fraction of the unit hypercube's volume within radius $\epsilon$ of a corner is:

$$V(r=\epsilon, d) = \epsilon^d \to 0 \text{ as } d \to \infty$$

This means: in high dimensions, all points are roughly the same distance apart, so "nearest neighbor" becomes meaningless. As a rule of thumb, kNN degrades badly for $d > 20$–30 without feature selection or dimensionality reduction first.

**Choosing $k$:** $k=1$ → high variance (memorizes noise), $k=N$ → high bias (predicts global mean). Use cross-validation.

### Support Vector Machines

**Hard-margin SVM** (linearly separable case):

Find $\mathbf{w}, b$ to maximize the margin $\frac{2}{\|\mathbf{w}\|}$ subject to:

$$y_i(\mathbf{w}^\top\mathbf{x}_i + b) \geq 1 \quad \forall i$$

Equivalently, minimize $\frac{1}{2}\|\mathbf{w}\|^2$ subject to the constraints. This is a **quadratic program (QP)**.

**Soft-margin SVM** (non-separable case, $C$ controls tradeoff):

$$\min_{\mathbf{w},b,\xi} \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_i \xi_i$$

subject to $y_i(\mathbf{w}^\top\mathbf{x}_i + b) \geq 1 - \xi_i$, $\xi_i \geq 0$.

Slack variables $\xi_i$ allow points to be within the margin or misclassified. Large $C$ → hard margin (few misclassifications allowed); small $C$ → wider margin, more misclassifications tolerated.

**Dual formulation:** The Lagrangian dual of the SVM QP is:

$$\max_\alpha \sum_i \alpha_i - \frac{1}{2}\sum_{i,j}\alpha_i\alpha_j y_i y_j \mathbf{x}_i^\top\mathbf{x}_j$$

subject to $0 \leq \alpha_i \leq C$, $\sum_i \alpha_i y_i = 0$.

The prediction only depends on dot products $\mathbf{x}_i^\top\mathbf{x}_j$. **Replacing dot products with a kernel function $K(x_i, x_j) = \phi(x_i)^\top\phi(x_j)$ implicitly maps data to a (potentially infinite-dimensional) feature space without computing $\phi$ explicitly.** This is the **kernel trick**.

**Common kernels:**

| Kernel | Formula | Use case |
|---|---|---|
| Linear | $K(x,x') = x^\top x'$ | Linearly separable data |
| Polynomial | $K(x,x') = (\gamma x^\top x' + r)^d$ | Text features |
| RBF (Gaussian) | $K(x,x') = \exp(-\gamma\|x-x'\|^2)$ | General non-linear problems |
| Sigmoid | $K(x,x') = \tanh(\gamma x^\top x' + r)$ | Neural-network-like |

Only **support vectors** (training points with $\alpha_i > 0$, i.e., at or inside the margin) determine the decision boundary — all other training points are irrelevant.

---

## Code

```python
"""
Full supervised learning comparison: Linear Regression, Logistic Regression, kNN, SVM.
Includes calibration, decision boundary visualization, and per-algorithm diagnostics.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_regression, make_moons
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, roc_auc_score,
    mean_squared_error, r2_score, log_loss
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

# ============================================================
# PART A: LINEAR REGRESSION
# ============================================================
np.random.seed(42)
X_reg, y_reg = make_regression(n_samples=500, n_features=10, noise=20, random_state=42)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

scaler_reg = StandardScaler()
Xr_tr_sc = scaler_reg.fit_transform(Xr_tr)   # fit on train ONLY
Xr_te_sc = scaler_reg.transform(Xr_te)        # apply to test

lr = LinearRegression()
lr.fit(Xr_tr_sc, yr_tr)
yr_pred = lr.predict(Xr_te_sc)

print("=== Linear Regression ===")
print(f"MSE: {mean_squared_error(yr_te, yr_pred):.2f}")
print(f"R²:  {r2_score(yr_te, yr_pred):.4f}")
# Top 3 most important features
top3 = np.argsort(np.abs(lr.coef_))[::-1][:3]
print(f"Largest coefs: features {top3}, coefs {lr.coef_[top3].round(2)}")


# ============================================================
# PART B: LOGISTIC REGRESSION — full diagnostic
# ============================================================
X, y = make_moons(n_samples=1000, noise=0.3, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                            random_state=42, stratify=y)

log_reg = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(C=1.0, max_iter=1000, random_state=42))
])
log_reg.fit(X_tr, y_tr)

proba  = log_reg.predict_proba(X_te)[:, 1]
pred   = (proba > 0.5).astype(int)

print("\n=== Logistic Regression ===")
print(classification_report(y_te, pred, target_names=["Class 0", "Class 1"]))
print(f"ROC-AUC: {roc_auc_score(y_te, proba):.4f}")
print(f"Log-loss: {log_loss(y_te, proba):.4f}")

# 5-fold cross-validation — honest performance estimate
cv_scores = cross_val_score(log_reg, X, y, cv=5, scoring="roc_auc")
print(f"5-fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")


# ============================================================
# PART C: kNN — curse of dimensionality demo
# ============================================================
from sklearn.neighbors import KNeighborsClassifier

print("\n=== kNN: Curse of Dimensionality ===")
for n_dim in [2, 5, 10, 20, 50]:
    # All noise features except 2 informative ones
    Xd, yd = make_classification(
        n_samples=300, n_features=n_dim, n_informative=2,
        n_redundant=0, n_repeated=0, n_clusters_per_class=1, random_state=0
    )
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.3)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(Xd_tr, yd_tr)
    acc = accuracy_score(yd_te, knn.predict(Xd_te))
    print(f"  d={n_dim:2d} features → kNN accuracy: {acc:.3f}")


# ============================================================
# PART D: SVM — compare kernels
# ============================================================
print("\n=== SVM Kernel Comparison ===")
X_sv, y_sv = make_moons(n_samples=500, noise=0.25, random_state=1)
X_sv_tr, X_sv_te, y_sv_tr, y_sv_te = train_test_split(X_sv, y_sv,
                                                        test_size=0.2, random_state=1)
sc = StandardScaler().fit(X_sv_tr)

for kernel, C, gamma in [
    ("linear", 1.0, "auto"),
    ("rbf",    1.0, "scale"),
    ("poly",   1.0, 3),
    ("rbf",   10.0, "scale"),    # higher C = smaller margin
]:
    svm = SVC(kernel=kernel, C=C, gamma=gamma, probability=True)
    svm.fit(sc.transform(X_sv_tr), y_sv_tr)
    auc = roc_auc_score(y_sv_te, svm.predict_proba(sc.transform(X_sv_te))[:, 1])
    n_sv = svm.n_support_.sum()
    print(f"  kernel={kernel:6s}  C={C:4.1f}  AUC={auc:.4f}  support_vecs={n_sv}")


# ============================================================
# PART E: Calibration check (critical for production models)
# ============================================================
# A well-calibrated model: predicted probability 0.8 → 80% of those
# predictions are actually positive.
clf_uncal = SVC(probability=False, kernel="rbf")  # SVC scores are not probabilities
clf_cal   = CalibratedClassifierCV(
    SVC(kernel="rbf"), cv=5, method="isotonic"
)
clf_cal.fit(sc.transform(X_sv_tr), y_sv_tr)
cal_proba = clf_cal.predict_proba(sc.transform(X_sv_te))[:, 1]

frac_pos, mean_pred = calibration_curve(y_sv_te, cal_proba, n_bins=10)
print("\n=== Calibration (Calibrated SVM) ===")
for mp, fp in zip(mean_pred, frac_pos):
    bar = "█" * int(fp * 20)
    print(f"  predicted={mp:.2f}  actual={fp:.2f}  {bar}")
```

---

## Diagrams

![SVM Maximum Margin Hyperplane](../../assets/part2-svm-margin.svg)

The SVM finds the hyperplane that maximizes the gap (margin = $2/\|\mathbf{w}\|$) between the two classes. Only the **support vectors** — the points closest to the boundary — influence the decision boundary. All other training points can be removed without changing the model.

---

## Best Practices & How to Improve

**Always scale features for linear models and SVMs**

Linear regression, logistic regression, and SVMs are all sensitive to feature scale. A feature on the range $[0, 1000]$ will dominate a feature on $[0, 1]$ unless you standardize. Use `StandardScaler` (zero mean, unit variance) inside a `Pipeline` so scaling is computed from training data only.

**Regularization is almost always beneficial**

For logistic regression, `C=1.0` (sklearn's default) is moderate regularization. Tune `C` via cross-validation. Higher `C` → less regularization (can overfit). Lower `C` → more regularization (can underfit). For regression, use `Ridge` or `Lasso` instead of plain `LinearRegression` on any real dataset.

**Feature engineering matters more than algorithm choice for linear models**

A linear model on well-engineered features (log transforms, interactions, bucket encodings) often beats a non-linear model on raw features. Before trying SVM or kNN, ask: can I make the problem more linearly separable?

**kNN: approximate nearest neighbors for scale**

For $N > 10{,}000$ or $d > 20$, switch from brute-force kNN to approximate nearest-neighbor indexes (HNSW via `hnswlib`, `faiss`, or `annoy`). These are the same data structures used in vector databases for RAG retrieval — kNN intuition directly transfers.

**SVM: use for small, clean, non-image/text datasets**

SVMs work best when $N < 100{,}000$, features are well-scaled, and you need a strong non-linear classifier without a lot of tuning. On text/image/tabular data with large $N$, gradient-boosted trees or neural networks will usually win.

**Model calibration in production**

Raw logistic regression probabilities are generally well-calibrated. SVM `decision_function` scores are *not* probabilities. Always apply Platt scaling or isotonic regression calibration if you need actual probabilities (e.g., to threshold by expected value, or to serve as input to downstream models). This matters acutely in LLM routing and safety scoring.

**Logistic regression as a strong baseline for LLM-powered classification**

For intent detection, topic classification, or safety filtering on top of LLM embeddings, a logistic regression on frozen embeddings is often 90–95% as good as a fine-tuned model, at a tiny fraction of the latency and cost. Always try this before fine-tuning.

**Interpretability: coefficients as feature weights**

Logistic regression coefficients give direct interpretability: the weight of feature $j$ tells you how much a one-unit increase in $x_j$ changes the log-odds. SVMs give you support vectors. kNN gives you the specific neighbors (prototype explanation). All three are more inherently interpretable than neural networks.

---

## Common Pitfalls & Debugging

**Pitfall 1: Not scaling before SVM or kNN**  
SVM with RBF kernel uses $\|x - x'\|^2$. An unscaled feature with large variance will dominate. Accuracy can be near random. *Symptom:* model performs worse than logistic regression. *Fix:* always use `StandardScaler` or `MinMaxScaler` in a Pipeline.

**Pitfall 2: Multicollinearity in linear regression**  
Highly correlated features make the Normal Equation ill-conditioned and cause extreme, unstable coefficient estimates. *Symptom:* huge, alternating-sign coefficients. *Fix:* use Ridge regression ($\lambda > 0$), remove redundant features, or use PCA preprocessing.

**Pitfall 3: kNN with the wrong distance metric for text**  
Euclidean distance on TF-IDF vectors is suboptimal — sparse, high-dimensional vectors call for cosine similarity. *Fix:* use `KNeighborsClassifier(metric="cosine")` or normalize vectors to unit norm and use Euclidean (equivalent).

**Pitfall 4: SVM memory explosion for large $N$**  
The QP solver stores an $N \times N$ kernel matrix. For $N = 100{,}000$ and float64, that's 80 GB. *Fix:* use `sklearn.svm.LinearSVC` (primal optimization, $O(N)$) for linearly separable data, or use SGD-based logistic regression (equally fast, similar accuracy).

**Pitfall 5: Predicting probabilities from SVC without calibration**  
`SVC(probability=True)` uses Platt scaling internally but with 3-fold CV — it can overfit for small datasets. For production probability estimates, use `CalibratedClassifierCV` with more folds or isotonic regression.

**Diagnosing linear model failure:**

| Observation | Likely cause | Fix |
|---|---|---|
| Train and test error both high | Linear model can't fit the pattern | Use polynomial features, kernels, or a tree model |
| Coefficients wildly large | Multicollinearity or no regularization | Ridge/Lasso |
| SVM converges but low accuracy | Wrong kernel or C | Grid search over kernel + C |
| kNN accuracy drops as d increases | Curse of dimensionality | Reduce dimensions (PCA/UMAP), select features |

---

## 2026 State of the Art

**Logistic regression remains the undefeated baseline for classification:**  
In 2026, logistic regression on top of frozen LLM embeddings (e.g., from `text-embedding-3-large` or `voyage-large-2`) achieves near-SOTA accuracy on many text classification benchmarks with millisecond inference. The combination of powerful embeddings + simple linear head is hard to beat on a cost-performance basis.

**SVMs have a niche resurgence in few-shot and low-data settings:**  
With 10–100 labeled examples, SVMs (particularly with precomputed kernel matrices from LLM embeddings) can outperform fine-tuned neural models because they generalize better under data scarcity. Research in meta-learning often uses SVMs as the few-shot classifier head.

**kNN powers modern vector search:**  
The foundation of every RAG (Retrieval-Augmented Generation) system is approximate kNN over embedding vectors. HNSW graphs, product quantization (IVF-PQ), and GPU-accelerated search (e.g., `faiss`) are direct descendants of the kNN idea. Understanding kNN — including its limitations — is essential for RAG engineering.

**Neural tangent kernel (NTK):** Recent theory (Jacot et al. 2018) shows that infinitely wide neural networks are equivalent to kernel machines with the Neural Tangent Kernel. This connects SVM/kernel theory to deep learning in a precise way.

*(Numbers above reflect mid-2026 snapshot.)*

---

## Hands-On Exercise

1. **Feature engineering challenge:** On `make_moons(noise=0.4)`, train a `LogisticRegression`. It will fail (data is not linearly separable). Now add polynomial features (`PolynomialFeatures(degree=3)`) and refit. Measure the improvement. Observe that a linear model on engineered features can solve a non-linear problem.

2. **SVM kernel sweep:** On the same `make_moons` data, compare `SVC` with `kernel="linear"`, `"rbf"`, `"poly"`. Plot decision boundaries. Observe how the RBF kernel creates a non-linear boundary.

3. **Embed + classify:** Download a small text classification dataset (e.g., 20newsgroups). Extract TF-IDF features. Compare logistic regression vs kNN vs SVM. Then extract embeddings from a sentence-transformer model and re-run logistic regression. Observe the jump in accuracy from better features vs better algorithms.

---

## Further Reading

- Bishop, *Pattern Recognition and Machine Learning* (Springer 2006) — Chapter 4 (linear models), Chapter 7 (SVMs)
- Cortes & Vapnik, *Support-Vector Networks* (Machine Learning 1995) — original SVM paper
- Cover & Hart, *Nearest Neighbor Pattern Classification* (IEEE Trans. 1967) — kNN convergence theorems
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (free PDF) — Chapters 3–5, 12
- Platt, *Probabilistic Outputs for SVMs* (Advances in Large Margin Classifiers 1999) — calibration

---

## Related Topics

- [The Learning Problem](01-the-learning-problem.md) — ERM, generalization gap
- [Trees & Ensembles](03-trees-ensembles.md) — when non-linear models dominate tabular data
- [Bias–Variance, Regularization & Evaluation](05-bias-variance-regularization-evaluation.md) — regularization theory
- [Unsupervised Learning](04-unsupervised-learning.md) — kNN's cousin: approximate nearest-neighbor search for embeddings
- [Deep Learning Foundations](../part-3-deep-learning/README.md) — logistic regression is a 1-layer neural network
