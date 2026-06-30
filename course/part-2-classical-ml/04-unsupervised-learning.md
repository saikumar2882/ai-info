# 2.4 Unsupervised Learning — Clustering, GMMs, PCA, and UMAP

> [← Part 2 index](README.md) · [Course home](../README.md)

**TL;DR.** Unsupervised learning finds structure in data without labels. This chapter covers three pillars: **clustering** (k-means, hierarchical, Gaussian Mixture Models — partition data into groups), **dimensionality reduction** (PCA, t-SNE, UMAP — compress high-dimensional data to lower-dimensional representations while preserving structure), and the **EM algorithm** (a general-purpose recipe for latent-variable models). In 2026, UMAP is the standard tool for visualizing LLM embedding spaces, and PCA remains the fastest way to compress and denoise. Understanding these methods is essential for data exploration, RAG debugging, embedding quality assessment, and data curation at scale.

---

## Definition

**Unsupervised learning** discovers patterns in unlabeled data $\{x_i\}_{i=1}^N$ by:
- **Clustering:** assigning each point to a group (cluster) such that within-group points are more similar to each other than to points in other groups.
- **Density estimation:** learning the probability density $p(x)$ of the data.
- **Dimensionality reduction:** finding a low-dimensional representation $z = g(x) \in \mathbb{R}^k$ ($k \ll d$) that preserves important structure.

---

## Intuition

**k-Means:** imagine sorting a pile of mixed fruit (apples, oranges, bananas) into $k$ baskets without knowing the labels. You start by randomly placing 3 baskets, then assign each fruit to its nearest basket, then slide the baskets to the middle of their assigned pile, and repeat. The baskets converge to the natural cluster centers.

**GMM:** same idea, but instead of crisp assignments, each fruit has a *probability* of belonging to each basket, and the baskets are flexible ellipses (not just circles). A banana touching the apple pile might be 60% apple basket, 40% banana basket.

**PCA:** imagine taking a high-dimensional dataset and finding the directions along which the data varies the most. Think of a loaf of ciabatta bread — even though each atom has a 3D position, the bread is essentially flat (a 2D object) because most of the shape variation is in two directions, not three. PCA finds those two principal directions.

**UMAP:** a sophisticated dimensionality reduction that treats the data as a high-dimensional topological graph and finds a 2D/3D layout that preserves the neighborhood structure. It's like creating a "map" of a high-dimensional space. Better than t-SNE because it also preserves global structure.

---

## The Math

### k-Means (Lloyd's Algorithm)

**Objective:** minimize within-cluster sum of squared distances (WCSS):

$$J = \sum_{k=1}^K \sum_{i: c_i=k} \|x_i - \mu_k\|^2$$

where $c_i \in \{1,\ldots,K\}$ is the cluster assignment for point $i$ and $\mu_k$ is the centroid of cluster $k$.

**Algorithm (alternating minimization):**

1. **Initialize:** choose $K$ initial centroids $\mu_1, \ldots, \mu_K$ (random, or k-means++ for better convergence)
2. **Assign step (E-like):** $c_i = \arg\min_k \|x_i - \mu_k\|^2$
3. **Update step (M-like):** $\mu_k = \frac{1}{|\{i: c_i=k\}|}\sum_{i:c_i=k} x_i$
4. Repeat 2–3 until convergence (assignments stop changing)

**Properties:**
- Monotone decrease: $J$ never increases between iterations
- Converges to a local minimum (not global) — run multiple restarts with `n_init=10`
- **k-means++ initialization:** choose the first centroid uniformly at random, then each subsequent centroid with probability proportional to $d(x, \text{nearest existing centroid})^2$. Gives $O(\log K)$ approximation guarantee.
- Complexity: $O(NKd)$ per iteration, typically 10–100 iterations

**Choosing K:**
- **Elbow method:** plot WCSS vs $K$; look for a "kink" where the improvement levels off
- **Silhouette score:** for each point $i$, compute $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$ where $a(i)$ = mean intra-cluster distance, $b(i)$ = mean distance to nearest other cluster. Mean silhouette over all points ∈ [-1, 1]; higher is better.
- **BIC/AIC** (for GMM): information-theoretic criteria that penalize model complexity

### Hierarchical Clustering

**Agglomerative (bottom-up):**

1. Start: each point is its own cluster ($N$ clusters)
2. Repeat: merge the two closest clusters
3. Stop: when you have 1 cluster (full dendrogram), then cut at desired level

**Linkage criteria** (define "distance between clusters"):

| Linkage | Distance formula | Properties |
|---|---|---|
| **Single** | $\min_{i \in C_a, j \in C_b} d(i,j)$ | Tends to chain; good for elongated clusters |
| **Complete** | $\max_{i \in C_a, j \in C_b} d(i,j)$ | Compact, equal-size clusters |
| **Average (UPGMA)** | $\frac{1}{|C_a||C_b|}\sum d(i,j)$ | Balanced compromise |
| **Ward** | $\Delta J$ when merging $C_a, C_b$ | Minimizes WCSS increase; usually best for compact clusters |

**Advantages over k-Means:**
- No need to pre-specify $K$ — inspect dendrogram and cut at any level
- Works with arbitrary distance matrices (not just Euclidean)
- Reveals hierarchical structure (e.g., taxonomy, phylogeny)

**Complexity:** $O(N^2 \log N)$ for time, $O(N^2)$ for space — impractical for $N > 100{,}000$.

### Gaussian Mixture Models (GMM) and the EM Algorithm

**Model:** data is generated by a mixture of $K$ Gaussians:

$$p(x) = \sum_{k=1}^K \pi_k \,\mathcal{N}(x;\, \mu_k, \Sigma_k)$$

where $\pi_k$ are mixing weights ($\sum \pi_k = 1$), $\mu_k$ are means, $\Sigma_k$ are covariance matrices.

**Latent variable formulation:** introduce $z_i \in \{1,\ldots,K\}$ as the unobserved cluster assignment for point $i$:

$$z_i \sim \text{Categorical}(\pi_1,\ldots,\pi_K)$$
$$x_i | z_i = k \;\sim\; \mathcal{N}(\mu_k, \Sigma_k)$$

**The EM Algorithm** for GMM:

**E-step (compute posterior responsibilities):**

$$r_{ik} = P(z_i = k \mid x_i) = \frac{\pi_k\,\mathcal{N}(x_i;\,\mu_k,\Sigma_k)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i;\,\mu_j,\Sigma_j)}$$

$r_{ik}$ is the *soft* membership of point $i$ in cluster $k$: a probability in $[0, 1]$.

**M-step (update parameters):**

$$N_k = \sum_{i=1}^N r_{ik} \qquad \text{(effective cluster size)}$$

$$\mu_k = \frac{1}{N_k}\sum_i r_{ik} x_i$$

$$\Sigma_k = \frac{1}{N_k}\sum_i r_{ik}(x_i - \mu_k)(x_i - \mu_k)^\top$$

$$\pi_k = \frac{N_k}{N}$$

**Convergence:** repeat E-M until the log-likelihood $\ell = \sum_i \log p(x_i)$ stops increasing (a local maximum of the likelihood).

**EM vs k-Means:**
- k-Means is a special case of EM with hard assignments ($r_{ik} \in \{0,1\}$) and spherical equal-variance Gaussians
- EM gives probabilistic (soft) assignments and handles elliptical clusters
- EM requires specifying $K$ and covariance structure (`"full"`, `"tied"`, `"diag"`, `"spherical"`)

**The EM guarantee:** the log-likelihood is monotonically non-decreasing with each EM step. This follows from Jensen's inequality applied to the lower bound (the ELBO). The same structure appears in Variational Autoencoders (VAEs).

### PCA (Principal Component Analysis)

**Goal:** find an orthonormal basis $\{v_1, \ldots, v_k\}$ for a $k$-dimensional subspace that captures maximum variance in the data.

**Derivation via SVD:**

Center the data: $\tilde{X} = X - \bar{x}$ (subtract column means). Compute the SVD:

$$\tilde{X} = U \Sigma V^\top$$

where $U \in \mathbb{R}^{N \times N}$, $\Sigma \in \mathbb{R}^{N \times d}$ (diagonal), $V \in \mathbb{R}^{d \times d}$.

- **Principal directions** (loadings): columns of $V$ (eigenvectors of $\tilde{X}^\top\tilde{X} = \frac{1}{N-1}\text{Cov}(\tilde{X})$)
- **Principal components** (scores): $Z = \tilde{X}V = U\Sigma$ (coordinates in the new basis)
- **Variance explained by component $j$:** $\sigma_j^2 / \sum_l \sigma_l^2$ where $\sigma_j$ are singular values
- **Reconstruction:** $\hat{X} = Z_k V_k^\top + \bar{x}$ (keeping top $k$ components)
- **Reconstruction error:** $\|\tilde{X} - Z_k V_k^\top\|_F^2 = \sum_{j=k+1}^{\min(N,d)} \sigma_j^2$

**Choosing $k$:**
- **Scree plot:** plot variance explained vs component number; keep components before the "elbow"
- **Cumulative variance threshold:** keep enough components to explain 90% (or 95%, 99%) of total variance
- **For visualization:** $k=2$ or $k=3$

**Kernel PCA:** replace dot products $x_i^\top x_j$ with $K(x_i, x_j)$ (the kernel trick again) to perform PCA in a high-dimensional feature space, capturing non-linear structure.

### t-SNE

t-SNE (t-distributed Stochastic Neighbor Embedding, Maaten & Hinton 2008) constructs a probability distribution $P$ over pairs of high-dimensional points (using Gaussian similarities) and a distribution $Q$ over pairs of low-dimensional points (using Student-t similarities), then minimizes KL divergence:

$$\text{KL}(P \| Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$

The Student-t distribution has heavy tails, which creates "crowding" in the low-dimensional space only for distant points — nearby structure is preserved, distant structure is distorted.

**Limitations:**
- $O(N^2)$ computation, $O(N^2)$ memory (Barnes-Hut approximation: $O(N \log N)$)
- Stochastic — different runs give different layouts
- Distances between clusters in the 2D plot are not meaningful
- Perplexity hyperparameter must be tuned (5–50)
- Cannot project new points (no out-of-sample extension)

### UMAP

UMAP (McInnes et al., 2018) models the high-dimensional data as a weighted topological graph: edge $(i,j)$ has weight $\exp(-\max(0, d(x_i, x_j) - \rho_i)/\sigma_i)$ where $\rho_i$ is the distance to the nearest neighbor and $\sigma_i$ is a scale parameter. It then optimizes a cross-entropy between this graph and a low-dimensional equivalent:

$$\mathcal{L} = -\sum_{i,j} \left[w_{ij}\log q_{ij} + (1-w_{ij})\log(1-q_{ij})\right]$$

**Advantages over t-SNE:**
- $O(N)$ time and space (via UMAP's random projection approximation)
- Preserves global structure as well as local
- Out-of-sample extension: can project new points
- Deterministic (with fixed seed)
- Better separates clusters in practice

**Key hyperparameters:**
- `n_neighbors` (5–50): local vs. global structure tradeoff — larger → more global
- `min_dist` (0.0–0.5): how tightly to pack points in low dimensions — smaller → tighter clusters
- `metric`: cosine for embeddings, Euclidean for coordinates

---

## Code

```python
"""
Unsupervised learning: k-means, hierarchical clustering, GMM, PCA, UMAP.
Uses the MNIST digits dataset as a concrete running example.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits, make_blobs
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score

np.random.seed(42)

# Load digits: 1797 samples, 64 features (8x8 pixel images), 10 classes
digits = load_digits()
X = digits.data          # shape: (1797, 64)
y_true = digits.target   # shape: (1797,) — ground truth (only for evaluation, NOT for clustering)

print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y_true))} classes")


# ================================================================
# PART A: PCA — dimensionality reduction
# ================================================================
# Standardize features (important for PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Fit PCA and project to 2D
pca_full = PCA(n_components=None, random_state=42)
pca_full.fit(X_scaled)

cumvar = np.cumsum(pca_full.explained_variance_ratio_)
n_90 = np.searchsorted(cumvar, 0.90) + 1
n_95 = np.searchsorted(cumvar, 0.95) + 1
print(f"\n=== PCA ===")
print(f"Components needed for 90% variance: {n_90}")
print(f"Components needed for 95% variance: {n_95}")
print(f"2-component variance explained: {pca_full.explained_variance_ratio_[:2].sum():.3f}")

# Project to 2D for visualization
pca2 = PCA(n_components=2, random_state=42)
X_pca2 = pca2.fit_transform(X_scaled)

# Project to n_90 for downstream clustering
pca_high = PCA(n_components=n_90, random_state=42)
X_pca_high = pca_high.fit_transform(X_scaled)
print(f"Reduced shape for clustering: {X_pca_high.shape}")


# ================================================================
# PART B: k-Means clustering
# ================================================================
print("\n=== k-Means ===")

# Choose K using elbow (WCSS) and silhouette score
wcss = []
sil_scores = []
K_range = range(2, 16)

for k in K_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_pca_high)
    wcss.append(km.inertia_)
    sil_scores.append(silhouette_score(X_pca_high, labels, sample_size=500))

best_k = K_range.start + np.argmax(sil_scores)
print(f"Best K by silhouette: {best_k}  (silhouette={max(sil_scores):.4f})")

# Fit final k-means with k=10 (we know the ground truth is 10 digits)
km10 = KMeans(n_clusters=10, n_init=20, random_state=42)
km_labels = km10.fit_predict(X_pca_high)

# Evaluate with Adjusted Rand Index (compares to ground truth)
ari = adjusted_rand_score(y_true, km_labels)
print(f"k-Means (k=10) ARI vs ground truth: {ari:.4f}")
print(f"WCSS: {km10.inertia_:.0f}")


# ================================================================
# PART C: Hierarchical clustering (on a subset for speed)
# ================================================================
print("\n=== Hierarchical Clustering (Ward linkage) ===")
idx = np.random.choice(len(X_pca_high), size=300, replace=False)
X_sub = X_pca_high[idx]
y_sub = y_true[idx]

for linkage in ["ward", "complete", "average"]:
    hc = AgglomerativeClustering(n_clusters=10, linkage=linkage)
    hc_labels = hc.fit_predict(X_sub)
    ari_hc = adjusted_rand_score(y_sub, hc_labels)
    print(f"  linkage={linkage:8s}  ARI={ari_hc:.4f}")


# ================================================================
# PART D: Gaussian Mixture Model (EM)
# ================================================================
print("\n=== Gaussian Mixture Model ===")

# Compare covariance types
for cov_type in ["full", "tied", "diag", "spherical"]:
    gmm = GaussianMixture(
        n_components=10,
        covariance_type=cov_type,
        n_init=5,
        max_iter=200,
        random_state=42
    )
    gmm.fit(X_pca_high)
    gmm_labels = gmm.predict(X_pca_high)
    ari_gmm = adjusted_rand_score(y_true, gmm_labels)
    bic = gmm.bic(X_pca_high)
    print(f"  cov_type={cov_type:10s}  ARI={ari_gmm:.4f}  BIC={bic:.0f}  "
          f"converged={gmm.converged_}")

# GMM also gives soft assignments (probabilities)
gmm_best = GaussianMixture(n_components=10, covariance_type="full",
                            n_init=5, random_state=42)
gmm_best.fit(X_pca_high)
probs = gmm_best.predict_proba(X_pca_high)
print(f"\nSoft assignment example (point 0): top-2 probabilities:")
top2 = np.argsort(probs[0])[::-1][:2]
for c in top2:
    print(f"  cluster {c}: {probs[0, c]:.4f}")


# ================================================================
# PART E: UMAP (requires: pip install umap-learn)
# ================================================================
try:
    from umap import UMAP
    print("\n=== UMAP ===")

    # UMAP on the original 64D data (no PCA needed — UMAP handles high dims)
    umap_2d = UMAP(
        n_components=2,
        n_neighbors=15,    # local structure — lower = more local clusters
        min_dist=0.1,      # packing — lower = tighter clusters
        metric="euclidean",
        random_state=42
    )
    X_umap = umap_2d.fit_transform(X_scaled)
    print(f"UMAP output shape: {X_umap.shape}")

    # Evaluate cluster separation in UMAP space
    km_umap = KMeans(n_clusters=10, n_init=10, random_state=42)
    km_umap_labels = km_umap.fit_predict(X_umap)
    ari_umap = adjusted_rand_score(y_true, km_umap_labels)
    print(f"k-Means on UMAP 2D → ARI: {ari_umap:.4f}  "
          f"(vs k-Means on PCA-{n_90}D: {ari:.4f})")

    # Out-of-sample projection (UMAP supports this, t-SNE does not)
    X_new = X_scaled[:5]  # pretend these are new data points
    X_new_projected = umap_2d.transform(X_new)
    print(f"UMAP out-of-sample projection: {X_new.shape} → {X_new_projected.shape}")

    # Cosine metric for embedding vectors (better for NLP embeddings)
    umap_cosine = UMAP(n_components=2, metric="cosine", random_state=42)
    X_umap_cos = umap_cosine.fit_transform(X_scaled)
    km_cos = KMeans(n_clusters=10, n_init=10, random_state=42)
    ari_cos = adjusted_rand_score(y_true, km_cos.fit_predict(X_umap_cos))
    print(f"UMAP (cosine metric) + k-Means → ARI: {ari_cos:.4f}")

except ImportError:
    print("umap-learn not installed — skip (pip install umap-learn)")


# ================================================================
# PART F: Practical example — Embedding visualization for RAG debugging
# ================================================================
"""
In an LLM RAG system, you might have thousands of document chunks as embeddings.
The workflow is:
1. Encode all chunks with a sentence transformer model
2. Run UMAP(n_components=2, metric="cosine") on the embeddings
3. Color by topic/source/cluster label
4. Look for:
   - Tight clusters = similar topics (good for retrieval)
   - Outlier points = potential noise or formatting issues
   - Mixed clusters = chunks that span multiple topics (may hurt retrieval precision)

Here we simulate this with a toy multi-topic dataset:
"""
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    # Fetch 3 newsgroup categories
    cats = ["sci.space", "rec.sport.hockey", "talk.politics.guns"]
    news = fetch_20newsgroups(subset="train", categories=cats,
                              remove=("headers","footers","quotes"),
                              random_state=42)
    # TF-IDF as a proxy for embeddings (in practice: use sentence-transformers)
    tfidf = TfidfVectorizer(max_features=1000, stop_words="english")
    X_tfidf = tfidf.fit_transform(news.data).toarray()

    pca_news = PCA(n_components=50, random_state=42)
    X_tfidf_pca = pca_news.fit_transform(X_tfidf)

    km_news = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels_news = km_news.fit_predict(X_tfidf_pca)
    ari_news = adjusted_rand_score(news.target, labels_news)
    print(f"\n=== 20 Newsgroups (TF-IDF + PCA + k-Means) ===")
    print(f"ARI vs ground-truth topics: {ari_news:.4f}")
    print("(ARI close to 1.0 = clusters match actual topic categories)")
except Exception as e:
    print(f"Newsgroups example skipped: {e}")
```

---

## Diagrams

![k-Means Iterations](../../assets/part2-kmeans-iterations.svg)

![PCA Projection — 2D to 1D](../../assets/part2-pca-projection.svg)

---

## Best Practices & How to Improve

**Always run PCA before k-Means on high-dimensional data**

k-Means uses Euclidean distance, which degrades in high dimensions (curse of dimensionality). First reduce with PCA to 20–50 components (capturing 95% variance), then cluster. This is faster *and* more accurate.

**Use k-Means++ initialization (it's the sklearn default)**

Random initialization can produce poor local minima. k-Means++ selects initial centroids spread across the data, giving a $O(\log K)$ approximation guarantee. Always set `n_init=10` or more to further reduce initialization sensitivity.

**Evaluate clustering with multiple metrics, not just WCSS**

WCSS always decreases as $K$ increases — it is not a valid criterion on its own. Always check:
- **Silhouette score** (no ground truth needed)
- **ARI / NMI** (if ground truth is available)
- **BIC/AIC** (for GMM)
- **Visual inspection** via UMAP/PCA 2D plots

**GMM is better than k-Means for non-spherical clusters**

k-Means assumes equal, spherical clusters. GMM with full covariance matrices can model elliptical clusters of different sizes and orientations. Use GMM when you suspect elongated or skewed clusters.

**UMAP for visualizing LLM embedding spaces**

UMAP with `metric="cosine"` is the standard tool in 2026 for exploring:
- Document embedding distributions (RAG chunk quality)
- Token embedding geometry (finding semantic neighborhoods)
- Fine-tuning dataset coverage (identifying gaps or biases)
- Cluster analysis for de-duplication

Always use `metric="cosine"` for embedding vectors — cosine similarity is the natural metric for unit-normalized dense embeddings.

**t-SNE vs UMAP decision guide:**

| Use t-SNE | Use UMAP |
|---|---|
| $N < 5{,}000$ and you only need local cluster structure | $N > 5{,}000$ or you need global structure |
| Presentation (perplexity can be tuned for aesthetics) | Analysis (reproducible, out-of-sample) |
| Legacy pipeline already using it | New analysis, production pipeline |

**PCA as a denoising preprocessing step**

PCA discards the dimensions with the least variance — often corresponding to noise. Projecting to 50–100 components before downstream tasks (clustering, classification) can improve accuracy and speed.

**Detecting data drift with unsupervised methods**

In production ML, cluster incoming data and compare to training cluster distributions. A shift in cluster membership is an early warning signal of data drift. This is more robust than univariate statistical tests on individual features.

**Using UMAP and clustering for LLM training data curation**

Embedding all documents with a sentence transformer, clustering into K groups, and then subsampling proportionally from each cluster gives a diverse, representative training corpus. This technique (used in instruction-tuning dataset construction) prevents over-representation of certain topics or styles.

---

## Common Pitfalls & Debugging

**Pitfall 1: Running k-Means on raw high-dimensional features**  
k-Means on 1000-dimensional TF-IDF vectors or 1536-dimensional embeddings will produce poor clusters due to the curse of dimensionality. *Fix:* PCA to 20–100 components first, or use cosine k-Means (which is equivalent to spherical k-Means on L2-normalized vectors).

**Pitfall 2: Forgetting to standardize before PCA**  
PCA finds directions of maximum *variance*. A feature on the range $[0, 10^6]$ will dominate all others. *Fix:* always `StandardScaler().fit_transform(X)` before PCA. (Exception: if features are already on the same scale, e.g., pixel intensities, scaling may not help.)

**Pitfall 3: Taking UMAP distances literally**  
UMAP plots show cluster structure, but distances between clusters are not meaningful. Two clusters that appear far apart in 2D UMAP may actually be close in the original space. *Fix:* use UMAP only for qualitative exploration; use cosine similarity in the original space for quantitative comparisons.

**Pitfall 4: GMM with too many components and insufficient data**  
With $K > N/100$ components, the covariance matrices become ill-conditioned. *Fix:* use `reg_covar=1e-6` (sklearn default) to add a small diagonal term, or use `covariance_type="diag"` or `"spherical"` to reduce parameters.

**Pitfall 5: Not visualizing the dendrogram for hierarchical clustering**  
The dendrogram shows you the natural cut points. Cutting too high gives too few, poorly-separated clusters; cutting too low gives meaningless micro-clusters. Always plot the dendrogram.

**Pitfall 6: Treating PCA components as interpretable features**  
PCA components are linear combinations of all original features — they are not interpretable in most domains. For interpretability with sparse loading, use Sparse PCA or ICA.

---

## 2026 State of the Art

**UMAP is the standard embedding visualization tool (mid-2026 snapshot):**  
Every major LLM lab's internal tooling includes UMAP visualization for debugging embedding quality, exploring training data, and monitoring drift. The `umap-learn` library (McInnes et al.) is maintained and widely used.

**Parametric UMAP:** a variant that trains a neural network to approximate the UMAP embedding, enabling fast out-of-sample projection and GPU acceleration. Used by Nomic AI's Atlas platform for embedding exploration at billion-scale.

**Deep clustering:** methods like DEC (Deep Embedded Clustering, 2016) and SCAN (Van Gansbeke et al., 2020) jointly train an autoencoder and a clustering objective, often outperforming the two-step (embed → cluster) pipeline. In NLP, clustering pre-trained LLM embeddings with k-Means or GMM remains competitive and simpler.

**Scaling:** for $N > 10^6$ embedding vectors (e.g., entire corpus clustering for deduplication), approximate methods dominate:
- **MiniBatch k-Means** (sklearn): processes data in batches, $O(N)$ time
- **FAISS + k-Means** (Facebook AI): GPU-accelerated, handles $10^9$ vectors
- **Approximate UMAP** via cuML (NVIDIA RAPIDS): GPU UMAP, ~100x faster than CPU

**Self-supervised learning subsumes much of classical unsupervised learning:** methods like SimCLR, MoCo, and DINO learn powerful representations without labels, often outperforming hand-engineered features + classical clustering. LLM embeddings from models like `text-embedding-3-large` or `voyage-large-2` have largely replaced TF-IDF for NLP clustering tasks.

---

## Hands-On Exercise

1. **Elbow and silhouette:** On `load_digits`, run k-Means with $K \in \{2, 3, \ldots, 15\}$ on PCA-30 features. Plot WCSS and silhouette score vs $K$. Observe that silhouette peaks near $K=10$ (the true number of digit classes). Compare the two selection criteria.

2. **UMAP digit visualization:** Run UMAP on `load_digits` with `n_neighbors=15, min_dist=0.1`. Plot the 2D layout, coloring points by ground-truth digit label. Observe how distinct the 10 clusters are. Then try `n_neighbors=5` and `n_neighbors=50` and observe how the layout changes.

3. **RAG embedding exploration:** Encode 500 Wikipedia article summaries (use a free API or a local dataset) with a sentence transformer. Run UMAP with `metric="cosine"`. Apply k-Means with $K=20$. Look at 5 random points from each cluster — do they form coherent topics? This is the workflow for RAG corpus analysis.

---

## Further Reading

- MacQueen, *Some Methods for Classification and Analysis of Multivariate Observations* (1967) — original k-Means
- Dempster, Laird & Rubin, *Maximum Likelihood from Incomplete Data via the EM Algorithm* (JRSS-B 1977) — EM
- Jolliffe, *Principal Component Analysis* (Springer 2002) — comprehensive reference
- van der Maaten & Hinton, *Visualizing Data using t-SNE* (JMLR 2008)
- McInnes, Healy & Melville, *UMAP: Uniform Manifold Approximation and Projection* (arXiv:1802.03426, 2018)
- Ward, *Hierarchical Grouping to Optimize an Objective Function* (JASA 1963) — Ward linkage

---

## Related Topics

- [The Learning Problem](01-the-learning-problem.md) — why unsupervised methods don't need labeled data
- [Supervised Learning](02-supervised-learning.md) — kNN and distance metrics are shared concepts
- [Bias–Variance, Regularization & Evaluation](05-bias-variance-regularization-evaluation.md) — model selection for clustering
- [Deep Learning Foundations](../part-3-deep-learning/README.md) — autoencoders, VAEs extend GMM/EM ideas
- [Transformers & LLMs](../part-4-transformers-llms/README.md) — UMAP is used to visualize LLM embedding spaces
- [Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — RAG uses approximate kNN over embeddings
