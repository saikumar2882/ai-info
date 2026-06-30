# Part 2 Project — End-to-End Tabular ML Pipeline

> [← Part 2 index](README.md) · [Course home](../README.md)

**TL;DR.** This project builds a complete, production-quality supervised learning pipeline on a real tabular dataset: rigorous EDA, leak-free preprocessing, baseline through boosting models, disciplined cross-validation, honest test evaluation, feature importance analysis, and model calibration. By the end you will have implemented — and understood — every step of the workflow that a data scientist would use in industry, plus extensions for using the model as a routing component in an LLM system.

---

## Project Overview

**Goal:** predict whether a passenger survived the Titanic shipwreck — a binary classification problem on structured/tabular data.

**Why Titanic?** It's a well-understood dataset, small enough to iterate quickly, has a mix of feature types (numeric, categorical, ordinal, with missing values), and the ground truth is known — making it ideal for understanding the full pipeline without dataset procurement.

**What you'll build:**
1. Exploratory Data Analysis (EDA) with survival pattern discovery
2. Feature engineering and leak-free preprocessing pipeline
3. Baseline (majority class, logistic regression)
4. Random Forest and XGBoost/LightGBM with proper CV
5. Hyperparameter tuning with Optuna
6. Honest test-set evaluation: ROC/PR curves, confusion matrix, F1
7. Model explanation with SHAP
8. Model calibration and deployment readiness check
9. **Extension:** use the calibrated model as a routing layer in a mock LLM system

**Time estimate:** 4–6 hours for the core pipeline; 2–3 additional hours for the extensions.

---

## Dataset

```python
# Option 1: Download directly from Kaggle (requires API key)
# kaggle competitions download -c titanic -p data/titanic/

# Option 2: Load via seaborn (bundled, no download needed)
import seaborn as sns
titanic = sns.load_dataset("titanic")
print(titanic.head())
print(titanic.dtypes)
print(titanic.isnull().sum())
```

**Features:**
- `survived` — target: 0 = died, 1 = survived
- `pclass` — ticket class (1st, 2nd, 3rd)
- `sex` — male/female
- `age` — continuous (177 missing values)
- `sibsp` — # siblings/spouses aboard
- `parch` — # parents/children aboard
- `fare` — ticket price (continuous)
- `embarked` — port of embarkation (C=Cherbourg, Q=Queenstown, S=Southampton; 2 missing)
- `deck` — cabin deck letter (much missing)

---

## Step 1 — Exploratory Data Analysis

```python
"""
Step 1: Exploratory Data Analysis (EDA)
Goal: understand the data, find patterns, identify leakage risks.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load data
df = sns.load_dataset("titanic")
print(f"Dataset shape: {df.shape}")
print(f"\nSurvival rate: {df['survived'].mean():.3f} ({df['survived'].sum()} survivors)")

# ── 1.1 Target distribution ────────────────────────────────────
print("\n=== Target Distribution ===")
vc = df['survived'].value_counts()
print(vc)
print(f"Class imbalance ratio: {vc[0]/vc[1]:.2f}:1 (not severe — but prefer F1 over accuracy)")

# ── 1.2 Survival rate by key features ─────────────────────────
print("\n=== Survival Rates by Feature ===")
for col in ['sex', 'pclass', 'embarked']:
    print(f"\n{col}:")
    print(df.groupby(col)['survived'].agg(['mean', 'count']).round(3))

# ── 1.3 Age distribution and missingness ─────────────────────
print("\n=== Age Analysis ===")
print(f"Missing ages: {df['age'].isnull().sum()} ({df['age'].isnull().mean():.1%})")
print(f"Age stats: mean={df['age'].mean():.1f}  median={df['age'].median():.1f}  "
      f"std={df['age'].std():.1f}")

# Is missingness in age random, or correlated with survival?
print("\nSurvival rate — age missing vs present:")
print(df.groupby(df['age'].isnull())['survived'].mean())
# If missing age correlates with survival, we should add a "age_missing" indicator feature

# ── 1.4 Fare distribution ──────────────────────────────────────
print("\n=== Fare Analysis ===")
print(f"Fare: min={df['fare'].min():.2f}  median={df['fare'].median():.2f}  "
      f"max={df['fare'].max():.2f}  skewness={stats.skew(df['fare'].dropna()):.2f}")
print("→ Highly skewed — will apply log transform")

# ── 1.5 Correlation matrix ────────────────────────────────────
numeric_cols = ['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare']
corr = df[numeric_cols].corr()
print("\nCorrelation with target:")
print(corr['survived'].sort_values(ascending=False).round(3))

# ── 1.6 Feature interaction: pclass × sex ────────────────────
print("\nSurvival rate by pclass × sex:")
print(df.pivot_table(values='survived', index='pclass', columns='sex', aggfunc='mean').round(3))

# ── 1.7 LEAKAGE AUDIT ─────────────────────────────────────────
print("\n=== Leakage Audit ===")
print("Features to DROP (not available at prediction time or proxies for target):")
print("  'alive' — direct string version of 'survived' → DROP")
print("  'adult_male' — derived from sex+age → DROP (redundant, not leakage)")
print("  'who' — derived from sex+age+pclass → DROP (too derived)")
print("  'embark_town' — string version of 'embarked' → DROP (duplicate)")
print("  'class' — string version of 'pclass' → DROP (duplicate)")
print("  'deck' — 77% missing; too correlated with cabin price → KEEP with indicator")
```

---

## Step 2 — Feature Engineering and Leak-Free Preprocessing

```python
"""
Step 2: Feature engineering and preprocessing pipeline.
CRITICAL: all transforms must be fit on TRAINING DATA ONLY.
We use sklearn Pipeline + ColumnTransformer to guarantee this.
"""

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin

# ── 2.1 Load and clean ────────────────────────────────────────
df = sns.load_dataset("titanic")

# Drop leakage/duplicate columns
LEAK_COLS = ["alive", "adult_male", "who", "embark_town", "class"]
df = df.drop(columns=LEAK_COLS, errors="ignore")

# ── 2.2 Feature engineering (before pipeline — pure transformations) ──
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new features. These are deterministic — no data leakage."""
    df = df.copy()

    # Family size (synergy of sibsp + parch)
    df["family_size"] = df["sibsp"] + df["parch"] + 1  # +1 for self

    # Is alone
    df["is_alone"] = (df["family_size"] == 1).astype(int)

    # Fare per person (ticket may cover family)
    df["fare_per_person"] = df["fare"] / df["family_size"]

    # Age missingness indicator (age is informative when missing)
    df["age_missing"] = df["age"].isnull().astype(int)

    # Age groups (more robust to outliers than raw age)
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["child", "teen", "adult", "middle", "senior"],
        right=True
    ).astype("object").fillna("unknown")

    # Deck: extract from cabin, or mark missing
    if "cabin" in df.columns:
        df["deck"] = df["cabin"].str[0].fillna("Unknown")
    else:
        df["deck"] = "Unknown"

    # Log-transform fare (reduce skewness)
    df["log_fare"] = np.log1p(df["fare"])

    # Pclass × sex interaction (strongest survival predictor)
    df["pclass_sex"] = df["pclass"].astype(str) + "_" + df["sex"].astype(str)

    return df

df = engineer_features(df)

# ── 2.3 Define feature sets ───────────────────────────────────
TARGET = "survived"
y = df[TARGET]
X = df.drop(columns=[TARGET])

NUMERIC_FEATURES = [
    "age", "sibsp", "parch", "fare", "family_size",
    "fare_per_person", "log_fare"
]
ORDINAL_FEATURES = ["pclass"]
BINARY_FEATURES  = ["is_alone", "age_missing"]
CATEGORICAL_FEATURES = ["sex", "embarked", "age_group", "deck", "pclass_sex"]

# ── 2.4 Train / Validation / Test split ──────────────────────
# ALWAYS split before fitting ANY preprocessor
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.15, random_state=42, stratify=y_trainval
)

print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
print(f"Survival rate — train: {y_train.mean():.3f}  val: {y_val.mean():.3f}  test: {y_test.mean():.3f}")

# ── 2.5 Preprocessing pipeline ────────────────────────────────
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),    # fill missing age, fare
    ("scaler",  StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer([
    ("num",  numeric_pipe,  NUMERIC_FEATURES),
    ("bin",  "passthrough", BINARY_FEATURES),
    ("ord",  OrdinalEncoder(), ORDINAL_FEATURES),
    ("cat",  categorical_pipe, CATEGORICAL_FEATURES),
], remainder="drop")

# Fit ONLY on training data
preprocessor.fit(X_train)
X_train_pp = preprocessor.transform(X_train)
X_val_pp   = preprocessor.transform(X_val)
X_test_pp  = preprocessor.transform(X_test)

print(f"Preprocessed feature shape: {X_train_pp.shape}")
```

---

## Step 3 — Baseline Models

```python
"""
Step 3: Baseline models.
ALWAYS establish baselines before complex models.
"""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, average_precision_score,
    classification_report
)

# ── 3.1 Majority class baseline ──────────────────────────────
majority = DummyClassifier(strategy="most_frequent")
majority.fit(X_train_pp, y_train)
dum_pred = majority.predict(X_val_pp)
print("=== Majority Class Baseline ===")
print(f"Accuracy: {accuracy_score(y_val, dum_pred):.4f}")
print(f"F1:       {f1_score(y_val, dum_pred, zero_division=0):.4f}  (note: 0 because no positive predictions!)")

# ── 3.2 Logistic Regression baseline ──────────────────────────
logreg = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
logreg.fit(X_train_pp, y_train)
lr_proba = logreg.predict_proba(X_val_pp)[:, 1]
lr_pred  = (lr_proba > 0.5).astype(int)

print("\n=== Logistic Regression Baseline ===")
print(classification_report(y_val, lr_pred, target_names=["Died", "Survived"]))
print(f"ROC-AUC: {roc_auc_score(y_val, lr_proba):.4f}")
print(f"PR-AUC:  {average_precision_score(y_val, lr_proba):.4f}")

# ── 3.3 Coefficients: which features matter most? ─────────────
# Get feature names after OHE expansion
try:
    feat_names = (
        NUMERIC_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES
        + list(preprocessor.named_transformers_["cat"]
               .named_steps["ohe"].get_feature_names_out(CATEGORICAL_FEATURES))
    )
    coef_series = pd.Series(np.abs(logreg.coef_[0]), index=feat_names)
    print("\nTop 10 features by |coefficient|:")
    print(coef_series.nlargest(10).round(4).to_string())
except Exception as e:
    print(f"Feature name extraction failed: {e}")
```

---

## Step 4 — Random Forest and Gradient Boosting

```python
"""
Step 4: Ensemble models with proper cross-validation.
Use StratifiedKFold + early stopping for honest evaluation.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

# ── 4.1 Random Forest (with OOB validation) ──────────────────
rf = RandomForestClassifier(
    n_estimators=500,
    max_features="sqrt",
    max_depth=10,
    min_samples_leaf=5,
    oob_score=True,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)
rf.fit(X_train_pp, y_train)

rf_proba_val = rf.predict_proba(X_val_pp)[:, 1]
print("=== Random Forest ===")
print(f"OOB AUC (free estimate):  {roc_auc_score(y_train, rf.oob_decision_function_[:, 1]):.4f}")
print(f"Validation AUC:           {roc_auc_score(y_val, rf_proba_val):.4f}")
print(f"Validation PR-AUC:        {average_precision_score(y_val, rf_proba_val):.4f}")

# ── 4.2 XGBoost with early stopping ──────────────────────────
try:
    import xgboost as xgb

    xgb_clf = xgb.XGBClassifier(
        n_estimators=1000,         # will be cut short by early stopping
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        eval_metric="auc",
        early_stopping_rounds=40,
        random_state=42,
        verbosity=0
    )
    xgb_clf.fit(
        X_train_pp, y_train,
        eval_set=[(X_val_pp, y_val)],
        verbose=False
    )

    xgb_proba_val = xgb_clf.predict_proba(X_val_pp)[:, 1]
    print(f"\n=== XGBoost (best iter={xgb_clf.best_iteration}) ===")
    print(f"Validation AUC:    {roc_auc_score(y_val, xgb_proba_val):.4f}")
    print(f"Validation PR-AUC: {average_precision_score(y_val, xgb_proba_val):.4f}")

except ImportError:
    print("XGBoost not installed — pip install xgboost")

# ── 4.3 5-fold stratified CV on full trainval set ─────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Refit preprocessor on full trainval within each fold (proper CV)
# For simplicity here we use preprocessed features — in production, wrap in Pipeline
X_trainval_pp = preprocessor.transform(X_trainval)  # NOTE: preprocessor was fit on X_train

# More correct: use Pipeline so preprocessing is inside CV
from sklearn.pipeline import Pipeline as skPipeline
full_pipe_rf = skPipeline([
    ("prep", preprocessor),   # will refit on each fold's training data
    ("clf",  RandomForestClassifier(n_estimators=300, oob_score=False,
                                     class_weight="balanced", n_jobs=-1, random_state=42))
])
# But preprocessor was already fit, so refit with clone
from sklearn.base import clone
fresh_prep = clone(preprocessor)
full_pipe_rf2 = skPipeline([
    ("prep", fresh_prep),
    ("clf",  RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                     n_jobs=-1, random_state=42))
])
cv_results = cross_validate(
    full_pipe_rf2, X_trainval, y_trainval,
    cv=skf, scoring=["roc_auc", "average_precision"],
    n_jobs=-1, return_train_score=True
)
print("\n=== 5-Fold CV (Random Forest, preprocessing inside CV) ===")
print(f"Train AUC: {cv_results['train_roc_auc'].mean():.4f} ± {cv_results['train_roc_auc'].std():.4f}")
print(f"Val   AUC: {cv_results['test_roc_auc'].mean():.4f} ± {cv_results['test_roc_auc'].std():.4f}")
print(f"Val   PR-AUC: {cv_results['test_average_precision'].mean():.4f} ± "
      f"{cv_results['test_average_precision'].std():.4f}")
```

---

## Step 5 — Hyperparameter Tuning with Optuna

```python
"""
Step 5: Automated hyperparameter tuning with Optuna.
More efficient than grid search (Bayesian optimization).
"""

try:
    import optuna
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def lgb_objective(trial):
        params = {
            "n_estimators":        trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate":       trial.suggest_float("lr", 0.01, 0.3, log=True),
            "num_leaves":          trial.suggest_int("leaves", 10, 100),
            "max_depth":           trial.suggest_int("depth", 3, 8),
            "min_child_samples":   trial.suggest_int("min_child", 5, 50),
            "subsample":           trial.suggest_float("ss", 0.5, 1.0),
            "colsample_bytree":    trial.suggest_float("col", 0.5, 1.0),
            "reg_alpha":           trial.suggest_float("l1", 1e-3, 10.0, log=True),
            "reg_lambda":          trial.suggest_float("l2", 1e-3, 10.0, log=True),
            "class_weight":        "balanced",
            "n_jobs":              -1,
            "random_state":        42,
            "verbose":             -1,
        }
        clf = lgb.LGBMClassifier(**params)
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        return cross_val_score(
            clf, X_trainval_pp, y_trainval,
            cv=cv, scoring="roc_auc", n_jobs=-1
        ).mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(lgb_objective, n_trials=50, show_progress_bar=False)

    print("=== Optuna Tuning Results ===")
    print(f"Best CV AUC: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    # Refit with best params
    best_lgb = lgb.LGBMClassifier(**study.best_params, class_weight="balanced",
                                    n_jobs=-1, random_state=42, verbose=-1)
    best_lgb.fit(X_trainval_pp, y_trainval)
    lgb_proba_test = best_lgb.predict_proba(X_test_pp)[:, 1]
    print(f"Test AUC (best LightGBM): {roc_auc_score(y_test, lgb_proba_test):.4f}")

except ImportError:
    print("optuna/lightgbm not installed — pip install optuna lightgbm")
```

---

## Step 6 — Honest Test Set Evaluation

```python
"""
Step 6: Final evaluation on the held-out test set.
This is the ONLY time we look at the test set. Do this once.
"""

from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay, PrecisionRecallDisplay
)
import matplotlib.pyplot as plt

# Use the best model: Random Forest (or XGBoost if available)
# Re-fit on all of trainval (not just train)
preprocessor_final = clone(preprocessor)
preprocessor_final.fit(X_trainval)
X_trainval_pp_f = preprocessor_final.transform(X_trainval)
X_test_pp_f     = preprocessor_final.transform(X_test)

rf_final = RandomForestClassifier(
    n_estimators=500, max_features="sqrt", max_depth=10,
    min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42
)
rf_final.fit(X_trainval_pp_f, y_trainval)

final_proba = rf_final.predict_proba(X_test_pp_f)[:, 1]

# Find optimal threshold using F1 on validation set
thresholds = np.linspace(0.1, 0.9, 81)
val_proba_final = rf_final.predict_proba(preprocessor_final.transform(X_val))[:, 1]
f1_scores = [f1_score(y_val, (val_proba_final > t).astype(int)) for t in thresholds]
best_threshold = thresholds[np.argmax(f1_scores)]
print(f"Optimal threshold (by val F1): {best_threshold:.2f}")

final_pred = (final_proba > best_threshold).astype(int)

print("\n" + "="*55)
print("FINAL TEST SET RESULTS (touched for the first time)")
print("="*55)
print(classification_report(y_test, final_pred, target_names=["Died", "Survived"]))
print(f"ROC-AUC:  {roc_auc_score(y_test, final_proba):.4f}")
print(f"PR-AUC:   {average_precision_score(y_test, final_proba):.4f}")
print(f"F1:       {f1_score(y_test, final_pred):.4f}")

# Confusion matrix
cm = confusion_matrix(y_test, final_pred)
print("\nConfusion Matrix:")
print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
print(f"  FN={cm[1,0]}  TP={cm[1,1]}")

# Detailed cost analysis
cost_fp = 1    # cost of false alarm
cost_fn = 5    # missed survivor costs 5x more than a false alarm
total_cost = cm[0,1] * cost_fp + cm[1,0] * cost_fn
print(f"\nCost analysis (FP_cost={cost_fp}, FN_cost={cost_fn}):")
print(f"  Total cost: {total_cost}  (vs {(y_test == 0).sum() * cost_fp} for predict-all-survived)")
```

---

## Step 7 — SHAP Explanations

```python
"""
Step 7: SHAP feature importance and local explanations.
"""

try:
    import shap
    # Use a simpler tree model directly on named features for better SHAP display
    from sklearn.ensemble import RandomForestClassifier as RFC

    # Build a simple RF on raw engineered features for interpretability
    df_eng = engineer_features(sns.load_dataset("titanic")).drop(
        columns=["alive","adult_male","who","embark_town","class","cabin","survived"],
        errors="ignore"
    )

    # Quick dirty preprocessing for SHAP demo
    df_enc = pd.get_dummies(df_eng, columns=["sex","embarked","age_group","deck","pclass_sex"],
                             drop_first=False, dummy_na=True)
    df_enc = df_enc.fillna(df_enc.median(numeric_only=True))

    y_all = sns.load_dataset("titanic")["survived"]
    X_all = df_enc

    Xtr_s, Xte_s, ytr_s, yte_s = train_test_split(X_all, y_all, test_size=0.2,
                                                    random_state=42, stratify=y_all)
    rf_shap = RFC(n_estimators=300, random_state=42, n_jobs=-1)
    rf_shap.fit(Xtr_s, ytr_s)

    explainer = shap.TreeExplainer(rf_shap)
    shap_vals = explainer.shap_values(Xte_s)

    # shap_vals is a list [class0_shap, class1_shap] for binary classification
    sv_survived = shap_vals[1] if isinstance(shap_vals, list) else shap_vals

    # Global feature importance
    mean_shap = np.abs(sv_survived).mean(axis=0)
    shap_imp = pd.Series(mean_shap, index=Xte_s.columns)
    print("=== Top 10 Features by Mean |SHAP| ===")
    print(shap_imp.nlargest(10).round(4).to_string())

    # Local explanation for 3 individuals
    print("\n=== Local Explanations (first 3 test samples) ===")
    for i in range(3):
        top_feats = np.argsort(np.abs(sv_survived[i]))[::-1][:3]
        actual = yte_s.iloc[i]
        predicted_prob = rf_shap.predict_proba(Xte_s.iloc[[i]])[0, 1]
        print(f"\nSample {i}: actual={'Survived' if actual else 'Died'}  "
              f"predicted_prob={predicted_prob:.3f}")
        for fi in top_feats:
            fname = Xte_s.columns[fi]
            fval  = Xte_s.iloc[i, fi]
            sval  = sv_survived[i, fi]
            print(f"  {fname:35s} = {fval:6.2f}   SHAP = {sval:+.4f}")

except ImportError:
    print("shap not installed — pip install shap")
```

---

## Step 8 — Model Calibration

```python
"""
Step 8: Calibration check and correction.
Critical if probabilities are used for decision-making.
"""

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

# Calibrate the final RF
rf_cal = CalibratedClassifierCV(
    RandomForestClassifier(n_estimators=500, max_depth=10, n_jobs=-1, random_state=42),
    cv=5, method="isotonic"
)
rf_cal.fit(X_trainval_pp_f, y_trainval)
cal_proba = rf_cal.predict_proba(X_test_pp_f)[:, 1]

print("=== Calibration Comparison ===")
print(f"Uncalibrated RF — Brier={brier_score_loss(y_test, final_proba):.4f}  "
      f"Log-loss={log_loss(y_test, final_proba):.4f}")
print(f"Calibrated RF   — Brier={brier_score_loss(y_test, cal_proba):.4f}  "
      f"Log-loss={log_loss(y_test, cal_proba):.4f}")

# Calibration plot data
frac_uncal, mean_uncal = calibration_curve(y_test, final_proba, n_bins=8)
frac_cal, mean_cal     = calibration_curve(y_test, cal_proba, n_bins=8)

print("\nCalibration Reliability Diagram:")
print(f"{'Pred prob':>12}  {'Actual (uncal)':>14}  {'Actual (cal)':>12}")
for m_u, f_u, f_c in zip(mean_uncal, frac_uncal, frac_cal):
    bar_u = "█" * int(f_u * 20)
    bar_c = "█" * int(f_c * 20)
    print(f"  {m_u:>6.2f}     {f_u:>6.2f} {bar_u:<20}   {f_c:>6.2f} {bar_c}")
```

---

## Step 9 (Extension) — Model as LLM Router

```python
"""
Step 9 (Extension): Use the calibrated classifier as a routing component
in a mock LLM system.

Scenario: a Titanic-era help assistant that routes queries:
- "simple historical fact" → cheap small model
- "nuanced historical analysis" → expensive large model
- "survival probability calculation" → use our ML model + explain

This demonstrates how classical ML serves as a routing/gating layer.
"""

import re

# Simulate query classification using our calibrated survival model output
def route_query(query: str, passenger_features: dict, model, preprocessor,
                simple_threshold: float = 0.3, complex_threshold: float = 0.7) -> dict:
    """
    Route an LLM query based on complexity indicators and ML model confidence.

    Args:
        query: user's question
        passenger_features: features of the passenger being asked about
        model: calibrated survival model
        preprocessor: fitted preprocessor
        simple_threshold: below this confidence -> use simple model
        complex_threshold: above this confidence -> high confidence answer

    Returns:
        routing decision dict
    """
    # Classify query intent
    query_lower = query.lower()
    is_calculation = any(w in query_lower for w in ["probability", "chance", "predict", "likely"])
    is_factual     = any(w in query_lower for w in ["did", "was", "when", "where", "who"])
    is_analytical  = any(w in query_lower for w in ["why", "explain", "analyze", "compare", "impact"])

    if is_calculation:
        # Use ML model for probability estimation
        pdf = pd.DataFrame([passenger_features])
        pdf = engineer_features(pdf)
        X_passenger = preprocessor.transform(pdf)
        prob = model.predict_proba(X_passenger)[0, 1]

        route = {
            "type": "ml_calculation",
            "survival_probability": float(prob),
            "route_to": "ml_model",
            "confidence": "high" if abs(prob - 0.5) > 0.3 else "medium",
            "llm_hint": f"The ML model predicts {prob:.1%} survival probability."
        }
    elif is_factual:
        route = {
            "type": "factual",
            "route_to": "small_llm",   # fast, cheap
            "llm_hint": "Answer from factual knowledge base."
        }
    elif is_analytical:
        route = {
            "type": "analytical",
            "route_to": "large_llm",   # slow, expensive, high quality
            "llm_hint": "Requires nuanced reasoning."
        }
    else:
        route = {
            "type": "unknown",
            "route_to": "small_llm",
            "llm_hint": "Default routing."
        }

    return route

# Example routing decisions
test_queries = [
    ("What was Rose's survival probability given she was a 1st class female?",
     {"pclass": 1, "sex": "female", "age": 17, "sibsp": 0, "parch": 1, "fare": 100.0,
      "embarked": "S", "cabin": "C85"}),
    ("Did Jack Dawson really die in the sinking?",
     {}),
    ("Explain why 3rd-class passengers had lower survival rates than 1st-class.",
     {}),
]

print("=== LLM Routing Decisions ===")
for query, features in test_queries:
    if features:
        try:
            result = route_query(query, features, rf_cal, preprocessor_final)
        except Exception:
            result = {"type": "error", "route_to": "small_llm"}
    else:
        result = {"type": "factual" if "Did" in query else "analytical",
                  "route_to": "small_llm" if "Did" in query else "large_llm"}

    print(f"\nQuery: {query[:60]}...")
    print(f"  Route to: {result['route_to']}")
    if "survival_probability" in result:
        print(f"  ML prediction: {result['survival_probability']:.1%}")
    print(f"  Hint: {result.get('llm_hint', 'N/A')}")
```

---

## Evaluation Criteria

When submitting or reviewing this project, verify the following:

| Criterion | Check |
|---|---|
| **No leakage** | Preprocessor fit on train only, confirmed in code |
| **Stratified splits** | All splits use `stratify=y` |
| **Baseline exists** | DummyClassifier and LogReg baselines computed |
| **CV with preprocessing inside fold** | Pipeline wraps preprocessor |
| **Test set touched once** | Final results section is clearly demarcated |
| **Multiple metrics reported** | AUC, PR-AUC, F1, confusion matrix |
| **Threshold optimization** | Threshold chosen on validation, applied to test |
| **Feature importance analysis** | SHAP or MDI importance computed |
| **Calibration check** | Brier score and calibration plot |
| **Code runs end-to-end** | All imports and data loads succeed |
| **Extension** | Routing layer demonstrates real-world relevance |

---

## Expected Outcomes

After completing this project you should be able to:

1. **Recognize and prevent data leakage** in any tabular ML pipeline
2. **Implement proper CV** with preprocessing inside each fold
3. **Choose the right metric** for the business problem (not just accuracy)
4. **Interpret model predictions** using SHAP feature attributions
5. **Calibrate model probabilities** so they're trustworthy for downstream decisions
6. **Explain why gradient boosting beats deep learning** on tabular data
7. **Use a classical classifier as a router** in an LLM-based system

These are exactly the skills you'll need for:
- Building ML baselines before fine-tuning an LLM
- Evaluating RAG retrieval pipelines (same precision/recall logic)
- Implementing safety classifiers (same F1/calibration discipline)
- Routing queries to the right LLM tier (same probability threshold logic)

---

## Going Further

- **Different dataset:** Try [House Prices (Kaggle)](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) for regression or [Otto Group Product Classification](https://www.kaggle.com/c/otto-group-product-classification-challenge) for multi-class
- **AutoML comparison:** Run AutoGluon on the same Titanic data. Compare to your hand-tuned model. Understand where AutoML is better/worse.
- **LLM embedding features:** Encode free-text features (passenger names, ticket descriptions) with a sentence transformer. Add these embeddings to your XGBoost features. Measure the lift.
- **Production packaging:** Wrap your best model in a FastAPI endpoint. Add input validation, versioning, and logging. This is the minimal viable ML microservice.

---

## Related Topics

- [The Learning Problem](01-the-learning-problem.md) — ERM and the train/test protocol
- [Supervised Learning](02-supervised-learning.md) — logistic regression as baseline
- [Trees & Ensembles](03-trees-ensembles.md) — gradient boosting theory and XGBoost/LightGBM
- [Unsupervised Learning](04-unsupervised-learning.md) — UMAP for exploring feature spaces
- [Bias–Variance, Regularization & Evaluation](05-bias-variance-regularization-evaluation.md) — CV, metrics, calibration
- [Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — routing with classical classifiers
- [Production LLMOps](../part-7-production-llmops/README.md) — deploying and monitoring ML models
