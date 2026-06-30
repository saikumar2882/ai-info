# Part 2 — Classical Machine Learning

> [← Course home](../README.md)

Before deep learning, master the ideas that underlie it: the learning problem, bias–variance tradeoff, regularization, and evaluation. These are not obsolete — **gradient-boosted trees still win on tabular data in 2026**, and every concept here (overfitting, cross-validation, precision/recall, calibration) applies directly to evaluating LLMs, fine-tuning pipelines, RAG systems, and safety classifiers. This part is the foundation for all quantitative reasoning about ML quality that you will use throughout the course.

---

## Topics

| File | Section | Description |
|---|---|---|
| [01-the-learning-problem.md](01-the-learning-problem.md) | §2.1 | ERM, generalization gap, train/val/test protocol, PAC learning, No Free Lunch |
| [02-supervised-learning.md](02-supervised-learning.md) | §2.2 | Linear & logistic regression (full math + calibration), kNN and the curse of dimensionality, SVM and the kernel trick |
| [03-trees-ensembles.md](03-trees-ensembles.md) | §2.3 | Decision trees (Gini/entropy), Random Forests (bagging theory), gradient boosting (function-space gradient descent), XGBoost/LightGBM/CatBoost comparison, SHAP explanations |
| [04-unsupervised-learning.md](04-unsupervised-learning.md) | §2.4 | k-Means (Lloyd's + k-means++), hierarchical clustering, GMM and the EM algorithm, PCA (SVD derivation), t-SNE vs UMAP for LLM embedding visualization |
| [05-bias-variance-regularization-evaluation.md](05-bias-variance-regularization-evaluation.md) | §2.5 | Bias–variance decomposition (with proof), double descent, L1/L2/Elastic Net, k-fold and nested CV, precision/recall/F1/AUC/calibration, choosing the right metric |
| [99-project.md](99-project.md) | Project | End-to-End Tabular ML Pipeline on Titanic: leak-free preprocessing, baseline through XGBoost, Optuna tuning, SHAP, calibration, LLM routing extension |

---

## How This Part Connects to the Rest of the Course

- **Part 3 (Deep Learning):** neural networks are ERM with non-linear $f_\theta$; dropout and weight decay are the deep-learning equivalents of L2 regularization; the output layer of a classifier is logistic regression.
- **Part 4 (Transformers/LLMs):** attention mechanisms can be understood as learned kernel functions; LLM embeddings are visualized with UMAP.
- **Part 5 (Training & Alignment):** RLHF is reinforcement learning (§2.1 regime); fine-tuning overfitting is exactly bias-variance in disguise.
- **Part 6 (Applied LLM Engineering):** RAG retrieval uses approximate kNN; gradient-boosted classifiers serve as fast, cheap LLM routers; precision/recall evaluation of retrieval is identical to binary classification evaluation.
- **Part 7 (Production LLMOps):** monitoring for model drift uses the same statistical tools as CV evaluation; calibration of deployed models is a continuous process.

---

[← Course home](../README.md)
