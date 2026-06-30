# 2.3 Trees & Ensembles — Decision Trees, Bagging, Boosting, XGBoost/LightGBM

> [← Part 2 index](README.md) · [Course home](../README.md)

**TL;DR.** Decision trees are interpretable if/else classifiers that overfit aggressively on their own. Ensemble methods fix this via two complementary ideas: **bagging** (Random Forest) reduces variance by averaging many trees trained on bootstrap samples, and **boosting** (XGBoost, LightGBM, CatBoost) reduces bias by sequentially fitting each tree to the residuals of the previous ensemble. In 2026, gradient-boosted trees remain the state-of-the-art algorithm for tabular/structured data — beating deep learning on the majority of Kaggle tabular competitions and industry datasets. Understanding *why* is essential for every ML practitioner.

---

## Definition

A **decision tree** is a binary tree where each internal node tests a feature threshold ($x_j < c$), each branch is a yes/no answer, and each leaf predicts a value (regression) or a class distribution (classification). The tree is learned greedily by recursively splitting the training set to maximize **purity** of the resulting subsets.

An **ensemble** combines many individual models (often trees) to produce a more accurate and robust prediction than any single model.

---

## Intuition

**Decision tree:** imagine a doctor's flowchart for diagnosing a disease — "Is age > 50? → Is blood pressure high? → Is cholesterol elevated? → ...". Each question splits the patient population into more homogeneous groups. A tree with too many questions memorizes every patient (overfitting); one with too few misses patterns (underfitting).

**Random Forest (bagging):** ask 500 different doctors, each trained on a slightly different (bootstrapped) patient population, to vote. Even if each doctor is noisy, the consensus is reliable. The noise cancels; the signal compounds.

**Gradient Boosting:** hire a sequence of doctors. The first makes a rough prediction. The second focuses on the cases the first got wrong. The third corrects the remaining errors. Each specialist covers the gaps of the ones before. After enough specialists, the committee is highly accurate. The catch: if any specialist is too aggressive (high learning rate), the committee can overfit.

---

## The Math

### Decision Tree Splits

**Gini impurity** of a node with $K$ classes, where $p_k$ = fraction of class $k$:

$$G = 1 - \sum_{k=1}^K p_k^2$$

$G = 0$ means the node is perfectly pure (all one class). $G = 0.5$ for a binary node with 50/50 split.

**Entropy** (information-theoretic impurity):

$$H = -\sum_{k=1}^K p_k \log_2 p_k$$

**Information gain** of a split on feature $j$ at threshold $c$, splitting node $t$ into left $t_L$ and right $t_R$:

$$\text{IG}(t, j, c) = I(t) - \frac{|t_L|}{|t|} I(t_L) - \frac{|t_R|}{|t|} I(t_R)$$

where $I(\cdot)$ is the impurity measure (Gini or entropy). The algorithm searches all features and all threshold values to maximize IG at each node.

**Regression trees** minimize squared error or MAE instead of Gini/entropy.

**Computational complexity:** finding the best split at a node with $N$ samples and $d$ features is $O(Nd\log N)$ (sort each feature once). Building a full tree of depth $D$ is $O(Nd\log N \cdot D)$.

### Bagging and Random Forest

**Bootstrap sampling:** given $N$ training points, sample $N$ points *with replacement* to create a bootstrap dataset $\mathcal{D}^*_b$. Each bootstrap sample contains ~63.2% unique training points (the rest are duplicates). The remaining ~36.8% are the **out-of-bag (OOB)** samples — a free validation set.

**Bagged prediction** (average over $B$ trees):

$$\hat{f}(x) = \frac{1}{B}\sum_{b=1}^B f_b(x)$$

**Bias-variance decomposition of the ensemble:**

$$\text{Var}\left[\frac{1}{B}\sum_b f_b(x)\right] = \rho \cdot \sigma^2 + \frac{1-\rho}{B} \cdot \sigma^2$$

where $\sigma^2$ is the variance of a single tree and $\rho$ is the pairwise correlation between trees. As $B \to \infty$, the second term vanishes but the first ($\rho \cdot \sigma^2$) remains. **The key insight: reducing correlation $\rho$ between trees reduces variance even when $B$ is finite.**

**Random Forest** achieves this by using only a random subset of $m = \sqrt{d}$ features at each split (feature bagging). This de-correlates the trees while keeping each tree reasonably accurate.

### Gradient Boosting (the key algorithm)

**Additive model:** $F_M(x) = F_0(x) + \sum_{m=1}^M \gamma_m h_m(x)$

where each $h_m$ is a shallow regression tree.

**Algorithm (Friedman 2001):**

1. **Initialize:** $F_0(x) = \arg\min_\gamma \sum_i \mathcal{L}(y_i, \gamma)$. For MSE loss, $F_0 = \bar{y}$; for log-loss, $F_0 = \log\frac{\bar{p}}{1-\bar{p}}$.

2. **For $m = 1, 2, \ldots, M$:**

   a. Compute **pseudo-residuals** (negative gradient of loss w.r.t. current predictions):
   $$r_{im} = -\left[\frac{\partial \mathcal{L}(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{m-1}}$$

   b. Fit a regression tree $h_m$ to the pseudo-residuals: $\{(x_i, r_{im})\}_{i=1}^N$

   c. Find the optimal step size (leaf value) $\gamma_m$:
   $$\gamma_m = \arg\min_\gamma \sum_i \mathcal{L}(y_i, F_{m-1}(x_i) + \gamma h_m(x_i))$$
   In practice, XGBoost solves this per leaf using a second-order Taylor expansion.

   d. Update: $F_m(x) = F_{m-1}(x) + \eta \cdot \gamma_m h_m(x)$

**Why pseudo-residuals = gradient descent in function space:**  
The loss we want to minimize is $\mathcal{L}(F) = \sum_i \mathcal{L}(y_i, F(x_i))$, viewed as a function of the prediction vector $\mathbf{F} = (F(x_1), \ldots, F(x_N))$. The negative gradient is $-\nabla_\mathbf{F}\mathcal{L}$, which is exactly the pseudo-residual vector. Fitting a tree to these residuals is the closest tree to the gradient direction. So boosting is gradient descent, but the "parameters" are functions, not vectors.

**Pseudo-residuals for common losses:**

| Loss | $\mathcal{L}(y, F)$ | Pseudo-residual $r_i$ |
|---|---|---|
| MSE | $\frac{1}{2}(y - F)^2$ | $y_i - F(x_i)$ |
| MAE | $|y - F|$ | $\text{sign}(y_i - F(x_i))$ |
| Log-loss | $-y\log p - (1-y)\log(1-p)$, $p=\sigma(F)$ | $y_i - \sigma(F(x_i))$ |
| Poisson deviance | $F - y\log F$ | $y_i/F(x_i) - 1$ |

**XGBoost second-order improvement:**  
Standard gradient boosting uses only the first-order gradient. XGBoost approximates the loss with a second-order Taylor expansion:

$$\mathcal{L} \approx \sum_i \left[g_i f_m(x_i) + \frac{1}{2}h_i f_m(x_i)^2\right] + \Omega(f_m)$$

where $g_i = \partial_{F}\mathcal{L}|_{F_{m-1}}$ (gradient), $h_i = \partial^2_F\mathcal{L}|_{F_{m-1}}$ (Hessian), and $\Omega(f_m) = \gamma T + \frac{\lambda}{2}\sum_j w_j^2$ is a regularization term ($T$ = number of leaves, $w_j$ = leaf values). The optimal leaf value for leaf $j$ is then:

$$w_j^* = -\frac{\sum_{i \in j} g_i}{\sum_{i \in j} h_i + \lambda}$$

This gives faster convergence and better generalization than first-order-only boosting.

### Why Gradient Boosting Wins on Tabular Data

1. **Invariance to monotone feature transforms:** trees split on rank order, not value. You don't need to normalize, log-transform, or scale — the algorithm handles it.

2. **Handles missing values natively:** XGBoost and LightGBM learn which direction to send missing values at each split. No imputation needed.

3. **Robust to irrelevant features:** if a feature has no predictive power, it simply never gets used in any split.

4. **Captures non-linear interactions automatically:** a tree with depth 3 captures 3-way feature interactions without manual feature engineering.

5. **Resistance to outliers (with robust losses):** MAE-based boosting or Huber loss is resistant to extreme label values.

6. **Fast inference:** prediction is a series of binary if/else operations, implementable in microseconds.

Deep learning on tabular data typically struggles because:
- There is no spatial/sequential inductive bias (unlike images/text)
- Feature scales and distributions vary wildly
- Datasets are often small (thousands, not millions of rows)
- Regularization is harder to tune
- Neural nets cannot handle missing values natively

---

## Code

```python
"""
Complete trees-and-ensembles tutorial:
- Decision tree with visualization
- Random Forest with OOB error
- Gradient Boosting (sklearn, XGBoost, LightGBM)
- Hyperparameter tuning with Optuna
- SHAP explanations
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    BaggingClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import warnings
warnings.filterwarnings("ignore")

# ================================================================
# PART A: SINGLE DECISION TREE — depth vs. performance
# ================================================================
data = load_breast_cancer()
X, y = data.data, data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                            random_state=42, stratify=y)

print("=== Decision Tree: Depth vs. Train/Test AUC ===")
for depth in [1, 2, 3, 5, 8, 15, None]:
    dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
    dt.fit(X_tr, y_tr)
    tr_auc = roc_auc_score(y_tr, dt.predict_proba(X_tr)[:, 1])
    te_auc = roc_auc_score(y_te, dt.predict_proba(X_te)[:, 1])
    print(f"  depth={str(depth):4s}  leaves={dt.get_n_leaves():4d}  "
          f"train_AUC={tr_auc:.4f}  test_AUC={te_auc:.4f}")

# Print tree structure for depth=3 (human-readable)
dt3 = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_tr, y_tr)
print("\n--- Decision Tree (depth=3) text representation ---")
print(export_text(dt3, feature_names=list(data.feature_names), max_depth=3))


# ================================================================
# PART B: RANDOM FOREST — OOB error and feature importance
# ================================================================
print("\n=== Random Forest ===")
rf = RandomForestClassifier(
    n_estimators=300,       # number of trees
    max_features="sqrt",    # sqrt(d) features per split = default
    max_depth=None,         # grow full trees
    min_samples_leaf=1,
    oob_score=True,         # free validation using OOB samples
    n_jobs=-1,
    random_state=42
)
rf.fit(X_tr, y_tr)

print(f"OOB score (free estimate, no val set needed): {rf.oob_score_:.4f}")
print(f"Test AUC: {roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1]):.4f}")

# Feature importance (mean decrease in impurity — MDI)
feat_imp = pd.Series(rf.feature_importances_, index=data.feature_names)
print("\nTop 5 features (MDI importance):")
print(feat_imp.nlargest(5).round(4).to_string())


# ================================================================
# PART C: GRADIENT BOOSTING (sklearn baseline)
# ================================================================
print("\n=== sklearn GradientBoosting ===")
gb = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,   # shrinkage — smaller is more regularized
    max_depth=3,         # shallow trees preferred (3-5)
    subsample=0.8,       # stochastic GB: sample 80% rows per tree
    min_samples_leaf=10,
    random_state=42
)
gb.fit(X_tr, y_tr)
print(f"Test AUC: {roc_auc_score(y_te, gb.predict_proba(X_te)[:, 1]):.4f}")


# ================================================================
# PART D: XGBoost (faster, usually better than sklearn GB)
# ================================================================
try:
    import xgboost as xgb
    print("\n=== XGBoost ===")
    xgb_clf = xgb.XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,      # feature subsampling like RF
        reg_alpha=0.1,             # L1 regularization
        reg_lambda=1.0,            # L2 regularization (default)
        eval_metric="auc",
        early_stopping_rounds=30,  # stop if no improvement for 30 rounds
        random_state=42,
        verbosity=0
    )
    xgb_clf.fit(
        X_tr, y_tr,
        eval_set=[(X_te, y_te)],   # use test set for early stopping display
        verbose=False
    )
    print(f"Test AUC: {roc_auc_score(y_te, xgb_clf.predict_proba(X_te)[:, 1]):.4f}")
    print(f"Best iteration: {xgb_clf.best_iteration}")
except ImportError:
    print("xgboost not installed — skip (pip install xgboost)")


# ================================================================
# PART E: LightGBM (fastest for large datasets)
# ================================================================
try:
    import lightgbm as lgb
    print("\n=== LightGBM ===")
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,             # controls complexity (not max_depth)
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    cv_aucs = cross_val_score(
        lgb_clf, X, y,
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="roc_auc", n_jobs=-1
    )
    print(f"5-fold CV AUC: {cv_aucs.mean():.4f} ± {cv_aucs.std():.4f}")
except ImportError:
    print("lightgbm not installed — skip (pip install lightgbm)")


# ================================================================
# PART F: SHAP explanations (model interpretability)
# ================================================================
try:
    import shap
    print("\n=== SHAP Feature Explanations (XGBoost) ===")
    explainer = shap.TreeExplainer(xgb_clf)
    shap_values = explainer.shap_values(X_te)

    # Global feature importance via mean |SHAP|
    mean_shap = np.abs(shap_values).mean(axis=0)
    shap_imp = pd.Series(mean_shap, index=data.feature_names)
    print("Top 5 features by mean |SHAP|:")
    print(shap_imp.nlargest(5).round(4).to_string())

    # SHAP for a single prediction (local explanation)
    i = 0
    print(f"\nLocal explanation for test sample {i} (actual label: {y_te[i]}):")
    top_i = np.argsort(np.abs(shap_values[i]))[::-1][:3]
    for feat_idx in top_i:
        print(f"  {data.feature_names[feat_idx]:35s}  "
              f"value={X_te[i, feat_idx]:.3f}  SHAP={shap_values[i, feat_idx]:+.4f}")
except (ImportError, NameError):
    print("shap/xgboost not installed — skip (pip install shap xgboost)")


# ================================================================
# PART G: Stacking (meta-ensemble)
# ================================================================
print("\n=== Stacking Ensemble ===")
base_estimators = [
    ("rf",  RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ("gb",  GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                       max_depth=3, random_state=42)),
    ("dt",  DecisionTreeClassifier(max_depth=5, random_state=42)),
]
stacking = StackingClassifier(
    estimators=base_estimators,
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5,
    stack_method="predict_proba",
    n_jobs=-1
)
stacking.fit(X_tr, y_tr)
print(f"Stacking test AUC: "
      f"{roc_auc_score(y_te, stacking.predict_proba(X_te)[:, 1]):.4f}")
```

---

## Diagrams

![Decision Tree Structure](../../assets/part2-decision-tree-split.svg)

![Gradient Boosting — Sequential Residual Fitting](../../assets/part2-gradient-boosting.svg)

---

## Best Practices & How to Improve

**Start with gradient boosting on any tabular problem**

The default workflow for a new tabular dataset in 2026 is: (1) clean data, (2) fit LightGBM or XGBoost with early stopping on a validation fold, (3) evaluate. If this doesn't meet your accuracy target, investigate data quality and feature engineering before switching to a neural model. Tabular deep learning (TabNet, FT-Transformer, etc.) occasionally wins but adds significant complexity.

**Use early stopping, not a fixed `n_estimators`**

Specify `early_stopping_rounds=50` and pass a validation set. XGBoost/LightGBM will stop when the validation metric doesn't improve. This prevents overfitting and removes the need to tune `n_estimators` as a separate hyperparameter.

**Prefer LightGBM for speed, XGBoost for compatibility, CatBoost for categoricals**

| Framework | Best for | Key differentiator |
|---|---|---|
| **XGBoost** | General use, broad support | 2nd-order gradients, exact split finding |
| **LightGBM** | Large datasets ($N > 100{,}000$) | Histogram binning, leaf-wise growth, GOSS |
| **CatBoost** | Native categorical features | Ordered boosting, no one-hot encoding needed |
| **sklearn GB** | Learning/prototyping | Pure Python, no C++ dependency |

**Hyperparameters that matter most:**

1. `learning_rate` (try 0.01–0.3) — lower = more trees needed, usually better
2. `max_depth` / `num_leaves` — controls complexity (depth 3–6 usually optimal)
3. `subsample` + `colsample_bytree` (0.6–0.9) — stochastic boosting, reduces variance
4. `reg_alpha` (L1) + `reg_lambda` (L2) — tree regularization, prevents large leaf values
5. `min_child_weight` — minimum sum of hessian in a leaf (prevents very small splits)

**Automated tuning with Optuna (recommended):**

```python
# Pseudocode — requires: pip install optuna lightgbm
import optuna
def objective(trial):
    params = {
        "learning_rate":    trial.suggest_float("lr",  0.01, 0.3, log=True),
        "num_leaves":       trial.suggest_int("leaves", 16, 128),
        "max_depth":        trial.suggest_int("depth", 3, 8),
        "subsample":        trial.suggest_float("ss",  0.5, 1.0),
        "colsample_bytree": trial.suggest_float("col", 0.5, 1.0),
    }
    # 5-fold CV AUC
    return cross_val_score(lgb.LGBMClassifier(**params), X, y,
                           cv=5, scoring="roc_auc").mean()
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100)
```

**Feature engineering for trees:**

Trees cannot extrapolate outside the training range and cannot represent linear relationships more efficiently than a single split. For this reason, feature transformations that *separate the classes* are still useful:
- Log-transform skewed numerical features (reduces the effect of outliers)
- Ratio features (spend / income, clicks / impressions)
- Target encoding for high-cardinality categoricals (with CatBoost or manual with CV)
- Temporal features: day-of-week, hour, days-since-event

**SHAP for model explanation and debugging**

Always compute SHAP values on your best model before deploying. SHAP (SHapley Additive exPlanations) gives a theoretically grounded, per-prediction feature attribution. Use it to:
1. Sanity-check that the model uses the right features (not proxies for leakage)
2. Identify surprising interactions
3. Fulfill model explainability requirements (regulation, stakeholder trust)
4. Debug poor predictions on specific examples

**Gradient boosting as a router in LLM systems**

In production LLM systems (2026), gradient-boosted classifiers are commonly used as fast, cheap routing layers:
- **Query classification:** route "simple" queries to a small LLM, complex ones to a large LLM (cost savings of 50–70%)
- **Safety pre-filter:** fast classifier blocks obviously unsafe inputs before they reach the LLM
- **Intent detection:** classify user intent before entering an agent loop
These routers are trained on LLM embedding features or TF-IDF and often achieve 95%+ accuracy at sub-millisecond latency.

---

## Common Pitfalls & Debugging

**Pitfall 1: Overfitting with high `max_depth` and no early stopping**  
A tree with `max_depth=None` and `n_estimators=1000` will memorize the training set. Train AUC = 1.0, test AUC = 0.5. *Fix:* use `early_stopping_rounds`, keep `max_depth ≤ 6`, use subsampling.

**Pitfall 2: Data leakage in feature engineering**  
Target encoding (replacing a categorical with the mean target value for that category) must be computed *within* each CV fold to avoid leakage. Computing it on the full dataset first is a subtle but common error. *Fix:* use CatBoost's built-in ordered target statistics, or sklearn's `TargetEncoder` inside a pipeline.

**Pitfall 3: Using MDI (Mean Decrease Impurity) for feature importance with high-cardinality features**  
MDI is biased toward high-cardinality numerical features and features with many unique values. An irrelevant feature with 1000 unique values can appear important. *Fix:* use permutation importance or SHAP importance instead.

**Pitfall 4: Comparing models without the same validation protocol**  
Comparing XGBoost with early stopping (which implicitly uses the validation set) to a Random Forest with fixed hyperparameters creates an unfair comparison. *Fix:* use a nested CV or hold out a completely separate test set for final comparison.

**Pitfall 5: Ignoring class imbalance**  
With 1% positive rate, the tree will almost never split to create pure positive leaves unless you set `scale_pos_weight` (XGBoost) or `class_weight` (sklearn). *Fix:* set `scale_pos_weight = neg_count / pos_count` in XGBoost, or use `class_weight="balanced"`.

---

## 2026 State of the Art

**Gradient boosting remains SOTA on tabular data (mid-2026 snapshot):**

- The 2023 paper "Why tree-based models still outperform deep learning on tabular data" (Grinsztajn et al., NeurIPS 2022) conclusively showed GBDTs outperform deep models on 45 real-world datasets.
- AutoML frameworks (AutoGluon, H2O AutoML) default to gradient boosting + stacking.
- In Kaggle tabular competitions, ~80% of top solutions use LightGBM, XGBoost, or CatBoost.

**Emerging challenges to dominance:**

- **TabPFN** (Hollmann et al., 2023): a small Transformer fine-tuned as a "tabular prior" that achieves competitive results on small datasets ($N < 10{,}000$) with zero tuning.
- **FT-Transformer** and **SAINT**: Transformer architectures that encode tabular features as tokens and attend over both rows and columns. Competitive with GBDTs on some benchmarks, especially with large $N$.
- **TabICL**: in-context learning for tabular data using LLMs, showing that LLM reasoning can compress feature interactions without explicit training. Still slower and more expensive than GBDTs.

**The verdict:** for $N < 1{,}000{,}000$ and most industry tabular problems, use LightGBM/XGBoost. For $N > 1{,}000{,}000$ and sufficient compute, neural approaches become competitive. For very small datasets ($N < 1{,}000$), TabPFN or SVMs may outperform boosting.

---

## Hands-On Exercise

1. **Overfitting curve:** On `load_breast_cancer`, train `DecisionTreeClassifier` with `max_depth` from 1 to 20. Plot train AUC and test AUC vs depth. Identify the sweet spot. Observe how a single tree overfits badly at high depth while an ensemble (RF) remains stable.

2. **XGBoost vs neural net on tabular data:** Download the Higgs boson dataset (or any Kaggle tabular set). Train XGBoost and a 3-layer MLP (scikit-learn `MLPClassifier`). Compare AUC, training time, and required preprocessing. Observe that XGBoost requires no scaling and handles categoricals better.

3. **SHAP local explanation:** Train XGBoost on `load_breast_cancer`. For 3 misclassified test samples, compute their SHAP waterfall plots. Identify which features drove the wrong prediction. This exercises the debugging workflow you'd use in production.

---

## Further Reading

- Breiman, *Random Forests* (Machine Learning 2001)
- Friedman, *Greedy Function Approximation: A Gradient Boosting Machine* (Annals of Statistics 2001) — foundational paper
- Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System* (arXiv:1603.02754, KDD 2016)
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree* (NeurIPS 2017)
- Prokhorenkova et al., *CatBoost: unbiased boosting with categorical features* (NeurIPS 2018)
- Grinsztajn et al., *Why tree-based models still outperform deep learning on tabular data* (NeurIPS 2022)
- Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP, NeurIPS 2017)

---

## Related Topics

- [The Learning Problem](01-the-learning-problem.md) — ERM framework
- [Supervised Learning](02-supervised-learning.md) — linear models as weak learners
- [Bias–Variance, Regularization & Evaluation](05-bias-variance-regularization-evaluation.md) — bagging reduces variance; boosting reduces bias
- [Deep Learning Foundations](../part-3-deep-learning/README.md) — when neural nets beat trees
- [Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — gradient boosting as an LLM routing layer
