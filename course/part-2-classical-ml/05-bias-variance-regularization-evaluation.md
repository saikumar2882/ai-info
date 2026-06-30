# 2.5 Bias–Variance, Regularization, and Evaluation

> [← Part 2 index](README.md) · [Course home](../README.md)

**TL;DR.** The bias–variance tradeoff is the most important conceptual framework in all of machine learning: every modeling decision is a negotiation between error from being too simple (bias) and error from being too sensitive to training noise (variance). Regularization controls this tradeoff by constraining model complexity. Cross-validation gives an honest, low-variance estimate of generalization. Choosing the right evaluation metric — not just accuracy — is what separates rigorous ML practitioners from optimistic ones. These ideas transfer directly to evaluating RAG pipelines, safety classifiers, and fine-tuned LLMs.

---

## Definition

The **bias–variance decomposition** states that the expected test error of any estimator $\hat{f}$ on a new input $x$ decomposes as:

$$\mathbb{E}\bigl[(y - \hat{f}(x))^2\bigr] = \underbrace{\bigl(\mathbb{E}[\hat{f}(x)] - f^*(x)\bigr)^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}\bigl[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2\bigr]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{Irreducible noise}}$$

where $f^*(x)$ is the true function and the expectation is over training sets drawn from $p(x,y)$.

**Regularization** adds a penalty on model complexity to the loss function to control this tradeoff. **Cross-validation** estimates expected test error without a separate test set. **Evaluation metrics** quantify quality for the specific task and business objective.

---

## Intuition

**Bias:** you're consistently wrong in the same direction. A linear model trying to fit a curved relationship always under/over-predicts at the extremes — no matter how much data you throw at it. That systematic error is bias.

**Variance:** your model is wildly sensitive to which specific training points you happened to see. Train on one random sample and you get one model; train on a slightly different sample and you get a completely different model. The inconsistency is variance.

**The tradeoff:** imagine throwing darts at a target. High bias = darts always land in the same wrong spot (consistent, but wrong). High variance = darts scatter all over the board (different every time). The goal is darts that cluster tightly around the bullseye (low bias *and* low variance). Regularization shrinks the scatter at the cost of a small shift in center.

**Regularization as a prior:** from a Bayesian perspective, L2 regularization is equivalent to placing a Gaussian prior on the weights. The MAP estimate is the posterior mode. This is deeply connected to the PAC-Bayes framework and explains why regularization is not just a hack — it encodes genuine prior beliefs about how complex the true function is likely to be.

---

## The Math

### Bias–Variance Decomposition (Regression)

**Setup:** true relationship $y = f^*(x) + \epsilon$ where $\epsilon \sim \mathcal{N}(0, \sigma^2)$ is irreducible noise. We fit $\hat{f}$ on a training set $\mathcal{D}$ of $N$ samples.

**Expected MSE at a point $x$:**

$$\mathbb{E}_{\mathcal{D},\epsilon}\bigl[(y - \hat{f}(x))^2\bigr] = \text{Bias}^2[\hat{f}(x)] + \text{Var}[\hat{f}(x)] + \sigma^2$$

**Proof:**

$$\mathbb{E}[(y - \hat{f})^2] = \mathbb{E}[(y - f^* + f^* - \bar{f} + \bar{f} - \hat{f})^2]$$

where $\bar{f}(x) = \mathbb{E}_\mathcal{D}[\hat{f}(x)]$ (expected prediction over all training sets). Cross terms vanish because $\epsilon$ is independent of $\hat{f}$:

$$= \underbrace{(f^*(x) - \bar{f}(x))^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}[(\hat{f}(x) - \bar{f}(x))^2]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{Noise}}$$

**Key insight:** Bias and variance cannot both be zero simultaneously for any finite-parameter model (unless the model exactly equals the true function). Reducing one tends to increase the other — this is the tradeoff.

**Bias–variance for classification:** the decomposition is more subtle (loss is 0-1, not MSE), but the intuition holds: complex models have lower bias, higher variance; simple models have higher bias, lower variance.

### Double Descent

For over-parameterized models (parameters $\gg$ training samples), the classical U-shaped test error curve breaks down. Belkin et al. (2019) showed that test error exhibits **double descent**:

1. Classical regime ($\text{params} < N$): U-shaped curve
2. **Interpolation threshold** ($\text{params} = N$): model exactly fits training data, variance spikes
3. **Over-parameterized regime** ($\text{params} \gg N$): test error *decreases* again as parameters grow

The reason: with enough parameters, the interpolating solution is "smooth" (minimum-norm solution) and generalizes well. This explains why large neural networks and LLMs can memorize training data *and* generalize — they find the smoothest interpolant.

### Regularization

**L2 Regularization (Ridge):**

$$\mathcal{L}_{\text{Ridge}} = \frac{1}{N}\sum_i (y_i - \hat{y}_i)^2 + \lambda\|\mathbf{w}\|_2^2$$

Closed-form: $\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$

- Shrinks all weights proportionally toward zero
- Never sets any weight exactly to zero
- **Bayesian interpretation:** MAP estimate with $\mathbf{w} \sim \mathcal{N}(0, \frac{1}{\lambda}\mathbf{I})$
- Reduces variance at the cost of a small increase in bias

**L1 Regularization (Lasso):**

$$\mathcal{L}_{\text{Lasso}} = \frac{1}{N}\sum_i (y_i - \hat{y}_i)^2 + \lambda\|\mathbf{w}\|_1$$

- No closed form — solved by coordinate descent or ISTA/FISTA
- **Sparsity:** drives many weights exactly to zero → automatic feature selection
- **Bayesian interpretation:** MAP estimate with $\mathbf{w} \sim \text{Laplace}(0, \frac{1}{\lambda})$
- Especially useful when $d \gg N$ (more features than samples)

**Why L1 induces sparsity (geometric intuition):**  
The L1 unit ball is a diamond (4 corners in 2D, 8 in 3D). When the loss contours are ellipsoidal, the minimum under L1 constraint is typically at a corner of the diamond — which corresponds to some coordinates being exactly zero.

**Elastic Net** combines both:

$$\mathcal{L}_{\text{EN}} = \frac{1}{N}\sum_i (y_i - \hat{y}_i)^2 + \lambda_1\|\mathbf{w}\|_1 + \lambda_2\|\mathbf{w}\|_2^2$$

Useful when correlated features exist (L1 randomly picks one; Elastic Net selects both).

**Deep learning regularizers:**

| Regularizer | Mechanism | When to use |
|---|---|---|
| **Dropout** | Randomly zero activations during training | Any neural network |
| **Weight decay** | L2 on weights (same as Ridge for NNs) | Default for most NNs |
| **Early stopping** | Stop training when val loss stops improving | Always |
| **Data augmentation** | Expand training set with synthetic variants | Images, audio, NLP |
| **Batch normalization** | Normalize layer inputs | Deep networks |
| **Label smoothing** | Replace $y \in \{0,1\}$ with $\{0.1, 0.9\}$ | Classification |

### Cross-Validation

**k-Fold Cross-Validation:**

1. Split data into $k$ equal folds $F_1, \ldots, F_k$
2. For $i = 1, \ldots, k$: train on $\bigcup_{j \neq i} F_j$, evaluate on $F_i$
3. Report: $\text{CV\_score} = \frac{1}{k}\sum_{i=1}^k \text{metric}(F_i)$

**Bias–variance of the CV estimator:**
- Small $k$ (e.g., $k=5$): biased (less training data per fold) but lower variance (more stable)
- Large $k$ (e.g., $k=N$, leave-one-out): nearly unbiased but high variance and expensive
- **Standard recommendation: $k=5$ or $k=10$**

**Stratified k-Fold:** ensures each fold has the same class distribution as the original. Mandatory for imbalanced datasets.

**Time series CV (walk-forward):** for time-ordered data, always use a *causal* split — train on the past, evaluate on the future. Never use random splits.

```
Walk-forward CV (gap=1 day):
Fold 1: train [day1..100], test [day101..110]
Fold 2: train [day1..110], test [day111..120]
...
```

**Nested CV:** for unbiased evaluation when hyperparameter tuning is involved:
- **Outer loop:** $k$-fold for performance estimation
- **Inner loop:** $k$-fold for hyperparameter selection within each outer fold

Without nesting, test performance is optimistic because the test fold was used indirectly to select hyperparameters.

### Evaluation Metrics

#### Classification Metrics

**Confusion matrix** for binary classification:

|  | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | TP (true positive) | FN (false negative) |
| **Actual Negative** | FP (false positive) | TN (true negative) |

**Precision:** of all predicted positives, what fraction are correct?
$$P = \frac{TP}{TP + FP}$$

**Recall (Sensitivity / TPR):** of all actual positives, what fraction did we catch?
$$R = \frac{TP}{TP + FN}$$

**F1 score:** harmonic mean of precision and recall:
$$F_1 = 2 \cdot \frac{P \cdot R}{P + R} = \frac{2\,TP}{2\,TP + FP + FN}$$

**Why F1 over accuracy?** On a dataset with 99% negative samples, predicting all-negative gives 99% accuracy but 0% recall and 0% F1. F1 forces the model to make some positive predictions.

**Fbeta score:** $F_\beta = (1 + \beta^2) \cdot \frac{P \cdot R}{\beta^2 P + R}$ — $\beta > 1$ weights recall higher (e.g., safety filtering where missing a positive is costly); $\beta < 1$ weights precision higher.

**ROC Curve and AUC:**  
Plot TPR (recall) vs FPR (= $FP/(FP+TN)$) at every possible threshold. Area Under the Curve (AUC) = probability that a random positive is ranked higher than a random negative by the model.

$$\text{AUC} = P(\hat{p}(x_+) > \hat{p}(x_-))$$

AUC = 0.5: random classifier. AUC = 1.0: perfect classifier. AUC is **threshold-independent** and **scale-invariant** — it measures ranking quality, not calibration.

**Precision-Recall Curve and Average Precision:**  
Plot Precision vs Recall at every threshold. **Average Precision (AP)** = area under the P-R curve:

$$\text{AP} = \sum_n (R_n - R_{n-1}) P_n$$

**Prefer PR-AUC over ROC-AUC for imbalanced data.** With 99% negatives, ROC-AUC can be near 1.0 even for poor models (because TN dominates FPR). PR-AUC is more informative when the positive class is rare.

**Multi-class metrics:**

| Averaging | Formula | When to use |
|---|---|---|
| Macro | Mean of per-class metric | Equal weight to each class |
| Micro | Compute TP/FP/FN globally | Weight by class frequency |
| Weighted | Weight macro by class support | Imbalanced classes |

#### Regression Metrics

| Metric | Formula | Sensitivity |
|---|---|---|
| **MSE** | $\frac{1}{N}\sum(y_i - \hat{y}_i)^2$ | High: penalizes large errors quadratically |
| **RMSE** | $\sqrt{\text{MSE}}$ | Same as MSE, interpretable units |
| **MAE** | $\frac{1}{N}\sum|y_i - \hat{y}_i|$ | Robust to outliers |
| **MAPE** | $\frac{100}{N}\sum\frac{|y_i - \hat{y}_i|}{y_i}$ | Relative error; undefined for $y_i = 0$ |
| **$R^2$** | $1 - \frac{\text{SSres}}{\text{SStot}}$ | Fraction of variance explained |
| **Huber** | $\frac{1}{2}\delta^2$ (if $|r|<\delta$) else $\delta|r|-\frac{1}{2}\delta^2$ | Hybrid MSE/MAE |

#### LLM Evaluation Metrics

The same principles apply to LLM evaluation:

| LLM task | Metric | Analogy |
|---|---|---|
| Classification (intent, safety) | F1, AUC | Standard binary/multi-class |
| Retrieval (RAG) | Recall@k, MRR, NDCG | Ranking metrics |
| Generation quality | BLEU, ROUGE, BERTScore | Text overlap / semantic similarity |
| Calibration | Expected calibration error (ECE) | Reliability diagram |
| Human preference | Win rate vs baseline | Pairwise A/B evaluation |

### Model Calibration

A model is **well-calibrated** if predicted probability $\hat{p}$ matches empirical frequency: among all examples where the model predicts $\hat{p} = 0.7$, approximately 70% should be positive.

**Expected Calibration Error (ECE):**

$$\text{ECE} = \sum_{b=1}^B \frac{|B_b|}{N}\bigl|\text{acc}(B_b) - \text{conf}(B_b)\bigr|$$

where $B_b$ are bins of predicted probabilities, $\text{acc}(B_b)$ is the fraction correct, and $\text{conf}(B_b)$ is the mean predicted probability.

**Calibration methods:**
- **Platt scaling:** fit a logistic regression on top of raw model scores (using a held-out calibration set)
- **Isotonic regression:** non-parametric monotone calibration
- **Temperature scaling:** scale logits by $T$ before softmax — single parameter, often sufficient for neural networks

---

## Code

```python
"""
Comprehensive bias-variance, regularization, and evaluation notebook.
- Bias-variance curves
- L1/L2/ElasticNet comparison
- K-fold and nested CV
- All major classification and regression metrics
- Calibration
- Metric selection guide
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import (
    train_test_split, KFold, StratifiedKFold,
    cross_val_score, GridSearchCV
)
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
    LogisticRegression, RidgeClassifier
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score,
    log_loss, brier_score_loss, fbeta_score
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)


# ================================================================
# PART A: Bias-Variance tradeoff — empirical demonstration
# ================================================================
print("=== Bias–Variance Empirical Demo ===")
# True function: sin(2πx)
n_test = 500
x_test = np.linspace(0, 1, n_test)
y_test_true = np.sin(2 * np.pi * x_test)

# Run many experiments with small training sets
n_train = 30
n_experiments = 100
degrees = [1, 3, 9, 15]

results = {d: [] for d in degrees}
for _ in range(n_experiments):
    x_tr = np.sort(np.random.rand(n_train))
    y_tr = np.sin(2 * np.pi * x_tr) + np.random.randn(n_train) * 0.2
    for d in degrees:
        pipe = Pipeline([
            ("poly", PolynomialFeatures(degree=d, include_bias=False)),
            ("lr",   LinearRegression())
        ])
        pipe.fit(x_tr.reshape(-1, 1), y_tr)
        y_hat = pipe.predict(x_test.reshape(-1, 1))
        results[d].append(y_hat)

print(f"{'Degree':>8}  {'Bias²':>10}  {'Variance':>10}  {'Total_Err':>10}")
for d in degrees:
    preds = np.array(results[d])  # shape (n_experiments, n_test)
    mean_pred = preds.mean(axis=0)
    bias2    = np.mean((mean_pred - y_test_true)**2)
    variance = np.mean(preds.var(axis=0))
    noise    = 0.04  # σ² = 0.2² (known)
    total    = bias2 + variance + noise
    print(f"{d:>8}  {bias2:>10.5f}  {variance:>10.5f}  {total:>10.5f}")


# ================================================================
# PART B: L1 / L2 / Elastic Net comparison
# ================================================================
print("\n=== L1 vs L2 vs Elastic Net (feature selection) ===")
X_reg, y_reg = make_regression(
    n_samples=200, n_features=50, n_informative=10, noise=10, random_state=42
)
X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.3, random_state=42)
sc = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

for name, model, alpha in [
    ("OLS",        LinearRegression(),         None),
    ("Ridge",      Ridge(alpha=1.0),            1.0),
    ("Lasso",      Lasso(alpha=0.5),            0.5),
    ("ElasticNet", ElasticNet(alpha=0.5, l1_ratio=0.5), 0.5),
]:
    model.fit(X_tr_s, y_tr)
    y_hat = model.predict(X_te_s)
    rmse = np.sqrt(mean_squared_error(y_te, y_hat))
    coef = model.coef_
    n_nonzero = np.sum(np.abs(coef) > 1e-4)
    coef_norm = np.linalg.norm(coef)
    print(f"  {name:12s}  RMSE={rmse:.2f}  non-zero_coefs={n_nonzero:2d}  ||w||={coef_norm:.2f}")


# ================================================================
# PART C: Cross-validation strategies
# ================================================================
print("\n=== Cross-Validation Strategies ===")
X_cls, y_cls = make_classification(
    n_samples=1000, n_features=20, n_informative=10,
    n_classes=2, weights=[0.8, 0.2], random_state=42
)

clf = LogisticRegression(max_iter=1000, random_state=42)

# Standard k-fold (not stratified — can be bad for imbalanced data)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
kf_scores = cross_val_score(clf, X_cls, y_cls, cv=kf, scoring="roc_auc")
print(f"5-fold KFold AUC:              {kf_scores.mean():.4f} ± {kf_scores.std():.4f}")

# Stratified k-fold (preserves class ratio in each fold)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
skf_scores = cross_val_score(clf, X_cls, y_cls, cv=skf, scoring="roc_auc")
print(f"5-fold StratifiedKFold AUC:    {skf_scores.mean():.4f} ± {skf_scores.std():.4f}")

# Nested CV: inner 3-fold for tuning, outer 5-fold for evaluation
from sklearn.model_selection import cross_validate
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

param_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
gcv = GridSearchCV(LogisticRegression(max_iter=1000), param_grid,
                   cv=inner_cv, scoring="roc_auc", n_jobs=-1)
nested_scores = cross_val_score(gcv, X_cls, y_cls, cv=outer_cv,
                                scoring="roc_auc", n_jobs=-1)
print(f"Nested CV AUC (unbiased):      {nested_scores.mean():.4f} ± {nested_scores.std():.4f}")


# ================================================================
# PART D: Classification metrics — full suite
# ================================================================
print("\n=== Classification Metrics ===")
X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    X_cls, y_cls, test_size=0.2, stratify=y_cls, random_state=42
)
clf.fit(X_tr_c, y_tr_c)
proba   = clf.predict_proba(X_te_c)[:, 1]
pred    = (proba > 0.5).astype(int)

print(classification_report(y_te_c, pred, target_names=["Negative", "Positive"]))

# At different thresholds (important for cost-sensitive applications)
print("Threshold analysis:")
print(f"{'Threshold':>10}  {'Precision':>10}  {'Recall':>10}  {'F1':>8}  {'F2':>8}")
for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
    p_t = (proba > thresh).astype(int)
    pp = precision_score(y_te_c, p_t, zero_division=0)
    rr = recall_score(y_te_c, p_t)
    f1 = f1_score(y_te_c, p_t)
    f2 = fbeta_score(y_te_c, p_t, beta=2)
    print(f"{thresh:>10.1f}  {pp:>10.4f}  {rr:>10.4f}  {f1:>8.4f}  {f2:>8.4f}")

# AUC metrics
roc_auc = roc_auc_score(y_te_c, proba)
pr_auc  = average_precision_score(y_te_c, proba)
print(f"\nROC-AUC: {roc_auc:.4f}  (use for balanced data)")
print(f"PR-AUC:  {pr_auc:.4f}   (use for imbalanced data — here 80/20 split)")


# ================================================================
# PART E: Regression metrics
# ================================================================
print("\n=== Regression Metrics ===")
X_r, y_r = make_regression(n_samples=300, n_features=10, noise=20, random_state=42)
X_rtr, X_rte, y_rtr, y_rte = train_test_split(X_r, y_r, test_size=0.2)
reg = Ridge(alpha=1.0).fit(X_rtr, y_rte[:len(X_rtr)])   # demo only

# Add an outlier to demonstrate MSE vs MAE sensitivity
y_rte_outlier = y_rte.copy()
y_rte_outlier[0] = y_rte_outlier[0] + 1000.0

yrhat = np.zeros_like(y_rte) + y_rte.mean()  # constant prediction

print("Impact of a single outlier on regression metrics:")
for label, y_target in [("No outlier", y_rte), ("With outlier", y_rte_outlier)]:
    mse  = mean_squared_error(y_target, yrhat)
    mae  = mean_absolute_error(y_target, yrhat)
    rmse = np.sqrt(mse)
    print(f"  {label:12s}  RMSE={rmse:.1f}  MAE={mae:.1f}  (RMSE/MAE ratio = {rmse/mae:.1f}x)")


# ================================================================
# PART F: Calibration
# ================================================================
print("\n=== Calibration Analysis ===")
# Compare uncalibrated vs calibrated classifier
X_cal, y_cal = make_classification(n_samples=5000, n_features=15,
                                    n_informative=8, weights=[0.85, 0.15],
                                    random_state=7)
X_ctr, X_cte, y_ctr, y_cte = train_test_split(X_cal, y_cal, test_size=0.3,
                                                stratify=y_cal, random_state=7)

from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

models = {
    "LogReg (usually well-calibrated)": LogisticRegression(max_iter=1000),
    "Random Forest (often overconfident)": RandomForestClassifier(n_estimators=100,
                                                                    random_state=42),
    "Naive Bayes (often underconfident)": GaussianNB(),
}

print(f"{'Model':45s}  {'Brier':>6}  {'Log-loss':>9}  {'ECE approx':>10}")
for name, m in models.items():
    m.fit(X_ctr, y_ctr)
    pp = m.predict_proba(X_cte)[:, 1]
    brier = brier_score_loss(y_cte, pp)
    ll    = log_loss(y_cte, pp)
    # Approximate ECE with 10 bins
    frac_pos, mean_pred = calibration_curve(y_cte, pp, n_bins=10)
    ece = np.average(np.abs(frac_pos - mean_pred),
                     weights=np.histogram(pp, bins=10)[0] + 1)
    print(f"  {name:43s}  {brier:>6.4f}  {ll:>9.4f}  {ece:>10.4f}")

# Calibrate Random Forest with isotonic regression
rf_uncal = RandomForestClassifier(n_estimators=100, random_state=42)
rf_cal   = CalibratedClassifierCV(
    RandomForestClassifier(n_estimators=100, random_state=42),
    cv=5, method="isotonic"
)
rf_uncal.fit(X_ctr, y_ctr)
rf_cal.fit(X_ctr, y_ctr)

pp_uncal = rf_uncal.predict_proba(X_cte)[:, 1]
pp_cal   = rf_cal.predict_proba(X_cte)[:, 1]

frac_unc, mean_unc = calibration_curve(y_cte, pp_uncal, n_bins=10)
frac_cal, mean_cal = calibration_curve(y_cte, pp_cal,   n_bins=10)

print("\nRandom Forest calibration (before vs after isotonic regression):")
print(f"  Before calibration — Brier={brier_score_loss(y_cte, pp_uncal):.4f}")
print(f"  After calibration  — Brier={brier_score_loss(y_cte, pp_cal):.4f}")
```

---

## Diagrams

![Bias–Variance Tradeoff Curve](../../assets/part2-bias-variance-curve.svg)

The curve shows the classic U-shape for test error. Train error (blue) decreases monotonically with model complexity. Test error (red) has a minimum at the optimal complexity — to the left is underfitting (high bias), to the right is overfitting (high variance). The horizontal dashed line is the irreducible noise floor $\sigma^2$.

![ROC and Precision-Recall Curves](../../assets/part2-roc-pr-curves.svg)

---

## Best Practices & How to Improve

**Start with the simplest reasonable model**

A logistic regression is a better starting point than a 500-tree XGBoost ensemble. Fit the simple model first to establish a performance floor and understand the problem. Only add complexity when the simpler model is clearly insufficient.

**Never tune on the test set**

This is the cardinal rule of ML evaluation. Every decision made by looking at test set performance — threshold selection, feature engineering, algorithm choice — inflates your reported numbers. Use a validation set or cross-validation for all such decisions.

**Choose your metric before fitting any model**

The metric should reflect business value. In fraud detection, a missed fraud (false negative) costs much more than a false alarm (false positive): use Recall@95%Precision or F2. In recommendation, what matters is the quality of the top 10 results: use NDCG@10. Setting the metric after seeing results is p-hacking.

**Always plot the confusion matrix for classification**

The confusion matrix tells you *where* the model fails. A model with 90% accuracy might be failing almost exclusively on the most important class. The confusion matrix reveals this; a single number doesn't.

**Always calibrate models that output probabilities used for decisions**

If your model's output is used to calculate expected value (e.g., bid price = predicted P(conversion) × revenue), it must be calibrated. Platt scaling or isotonic regression on a held-out calibration set are fast and effective.

**Report confidence intervals, not point estimates**

A single cross-validation mean is not reliable. Always report mean ± std, or use a bootstrap confidence interval. When comparing models, use a statistical significance test (McNemar's test for classification, Wilcoxon for regression).

**Proper evaluation applies to LLM systems too**

The same CV discipline applies to:
- **RAG retrieval:** evaluate Recall@k and MRR on a held-out question set (not the queries used to tune chunking parameters)
- **LLM classifiers:** use a proper test split; don't tune prompts on the examples you'll report
- **Safety filters:** the recall/precision tradeoff is critical — a filter with 99% recall at 1% false positive rate on the training distribution may fail at 80% recall in production if the distribution shifts

**Feature leakage checklist:**

Before reporting final numbers, audit your pipeline for these leakage sources:
1. Scaling/imputation fit on full dataset before split
2. Target encoding computed on all data before split
3. Feature derived from the target variable (e.g., using future sales to predict today's)
4. Training set includes time periods after the test period
5. Deduplication not done before splitting (near-duplicate test examples in train)

---

## Common Pitfalls & Debugging

**Pitfall 1: Accuracy on imbalanced data is meaningless**  
On 95/5 positive/negative split, predicting all-negative gives 95% accuracy. *Symptom:* high accuracy, 0% recall. *Fix:* use F1, PR-AUC, or balanced accuracy. Always check class distribution first.

**Pitfall 2: Threshold = 0.5 is almost never optimal**  
The default threshold gives equal weight to false positives and false negatives. Most real problems have asymmetric costs. *Fix:* plot the P-R curve, compute cost at each threshold, pick the cost-minimizing threshold on the validation set.

**Pitfall 3: Data leakage from future information**  
Adding a feature like "whether the user churned in the next 30 days" to predict churn today. *Symptom:* near-perfect train/test accuracy that collapses in production. *Fix:* audit every feature for temporal validity; add a strict "feature must be available before the prediction date" requirement.

**Pitfall 4: Multiple hypothesis testing ("CV fishing")**  
Running 50 feature engineering experiments and reporting the best 5 via cross-validation. The best results are overfit to noise. *Fix:* correct for multiple comparisons (Bonferroni), or use a strict hold-out test set for final comparison.

**Pitfall 5: Ignoring computational cost in metric optimization**  
AUC = 0.93 on a model that takes 10 seconds per prediction is useless for real-time applications. *Fix:* define latency and cost constraints as hard requirements, not afterthoughts. Evaluate on the Pareto frontier of accuracy × latency × cost.

**Diagnosing model problems by examining bias/variance:**

| Training loss | Test loss | Diagnosis | Action |
|---|---|---|---|
| High | High | Underfitting (high bias) | More complex model, better features |
| Low | High | Overfitting (high variance) | Regularize, more data, simpler model |
| Low | Low | Well-generalized | Deploy; monitor for drift |
| Oscillates | Oscillates | Optimization instability | Lower learning rate, check data |

---

## 2026 State of the Art

**Evaluation methodology for LLMs (mid-2026 snapshot):**  
The same bias-variance and evaluation principles apply to LLM benchmarks, but with new failure modes. Model contamination (test data appearing in pretraining) inflates benchmark numbers. The field is moving toward:
- **Dynamic evaluation datasets** (LLM Eval Harness with fresh questions each run)
- **Human preference evaluation** (LMSYS Chatbot Arena Elo ratings)
- **Task-specific automated evaluation** (G-Eval, LLM-as-judge frameworks)

**Calibration of LLMs:**  
Large LLMs (70B+ parameters) are generally better calibrated than small ones, but post-RLHF models tend to be overconfident. Temperature scaling (dividing logits by $T$) is the primary calibration tool. ECE of GPT-4-class models is roughly 5–10% on knowledge-intensive tasks (mid-2026 estimate).

**AutoML for bias-variance control:**  
Tools like AutoGluon, H2O AutoML, and FLAML automatically balance bias and variance by:
- Fitting multiple model families
- Using nested CV for hyperparameter tuning
- Stacking the best models
These tools often match expert-level performance with minimal configuration.

**Distribution shift as a bias-variance analogue:**  
When the test distribution $p_{\text{test}}(x,y)$ differs from the training distribution $p_{\text{train}}(x,y)$, all performance estimates are biased. Domain adaptation, importance weighting, and robust training (training on diverse data) are the 2026 approaches for handling covariate shift.

---

## Hands-On Exercise

1. **Bias–variance curve:** Generate $y = \sin(2\pi x) + \epsilon$ ($\epsilon \sim \mathcal{N}(0, 0.3)$). Fit polynomial regression models of degrees 1–15 using 30 training points. For each degree, repeat 200 times with different random training sets. Compute empirical bias², variance, and total error. Plot all three vs degree. Observe the classic tradeoff.

2. **Regularization path:** On a dataset with $d = 100$ features and only 10 informative ones, fit Lasso with `alpha` from 0.001 to 10.0. Plot the number of non-zero coefficients vs alpha. Observe the automatic feature selection. Identify the alpha that selects approximately 10 features.

3. **Evaluation audit:** Take any Kaggle competition dataset. Build a simple model. Then deliberately introduce each of the 5 leakage types listed above. Measure how each inflates your CV score. This builds intuition for what leakage-inflated scores look like.

---

## Further Reading

- Geman, Bienenstock & Doursat, *Neural networks and the bias/variance dilemma* (Neural Computation 1992) — original formal decomposition
- Belkin et al., *Reconciling modern machine-learning practice and the classical bias-variance trade-off* (PNAS 2019) — double descent
- Tibshirani, *Regression Shrinkage and Selection via the Lasso* (JRSS-B 1996)
- Hoerl & Kennard, *Ridge Regression: Biased Estimation for Nonorthogonal Problems* (Technometrics 1970)
- Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* (free PDF) — Ch. 7 (model assessment and selection)
- Arlot & Celisse, *A survey of cross-validation procedures for model selection* (Statistics Surveys 2010)
- Guo et al., *On Calibration of Modern Neural Networks* (ICML 2017)

---

## Related Topics

- [The Learning Problem](01-the-learning-problem.md) — ERM, generalization gap
- [Supervised Learning](02-supervised-learning.md) — Ridge/Lasso on linear models
- [Trees & Ensembles](03-trees-ensembles.md) — bagging reduces variance; boosting reduces bias
- [Unsupervised Learning](04-unsupervised-learning.md) — model selection for clustering
- [Deep Learning Foundations](../part-3-deep-learning/README.md) — dropout, weight decay, early stopping as deep learning regularizers
- [Training & Alignment](../part-5-training-alignment/README.md) — overfitting in fine-tuning, evaluation of RLHF
