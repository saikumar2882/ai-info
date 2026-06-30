# 1.1 Linear Algebra for Machine Learning

> [← Part 1 index](README.md) · [Course home](../README.md)

**TL;DR.** Linear algebra is the computational backbone of every modern machine learning system. Vectors represent data points and learned representations; matrices encode linear transformations and weight layers; tensors generalize both to batched, multi-dimensional data. Matrix multiplication drives the forward pass of neural networks, dot products power attention mechanisms, eigendecomposition explains PCA, and singular value decomposition (SVD) underpins low-rank adaptation (LoRA). Mastering these concepts — with a clear eye on numerical stability, memory layout, and vectorization — is the single highest-leverage investment you can make before studying transformers or large language models.

---

## Definition

**Scalar** — a single real (or complex) number, e.g. $x \in \mathbb{R}$. Rank-0 tensor.

**Vector** — an ordered list of $n$ scalars, written $\mathbf{x} \in \mathbb{R}^n$. Rank-1 tensor. By convention, vectors are column vectors unless stated otherwise:
$$\mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix}$$

**Matrix** — a rectangular array of scalars with $m$ rows and $n$ columns, $A \in \mathbb{R}^{m \times n}$. Rank-2 tensor. Element in row $i$, column $j$ is written $A_{ij}$ or $a_{ij}$.

**Tensor** — a generalization of scalars, vectors, and matrices to arbitrary numbers of axes (dimensions). A rank-$k$ tensor $\mathcal{T} \in \mathbb{R}^{d_1 \times d_2 \times \cdots \times d_k}$ has $k$ indices. In PyTorch and NumPy, every array is a tensor regardless of rank.

**PyTorch convention for batched sequence data:**
- Shape `(batch_size, seq_len, d_model)` is a rank-3 tensor
- `batch_size` — number of independent examples processed in parallel
- `seq_len` — number of tokens in each sequence
- `d_model` — the embedding/hidden dimension (e.g., 768 for BERT-base, 4096 for LLaMA-3-8B)

---

## Intuition

**Vectors as arrows.** Imagine a vector $\mathbf{v} = [3, 4]^T$ as an arrow in 2-D space starting at the origin and ending at the point $(3, 4)$. Its length is $\sqrt{3^2 + 4^2} = 5$. Adding two vectors is placing arrows tip-to-tail. Scaling a vector stretches or shrinks the arrow.

**Matrices as transformations.** Multiplying a vector $\mathbf{x}$ by a matrix $A$ produces a new vector $A\mathbf{x}$, which is a transformed version of the original — rotated, scaled, sheared, or projected. This is the core operation inside every fully-connected layer: the layer computes $\mathbf{y} = W\mathbf{x} + \mathbf{b}$, where $W$ is a matrix of learned weights.

**Tensors as stacked tables.** A rank-3 tensor is like a stack of matrices — one matrix per "slice" along the first axis. A batch of 32 sequences, each 512 tokens long, each token a 768-dimensional vector, is the tensor `X.shape = (32, 512, 768)`. Batching lets the GPU process all 32 sequences simultaneously using the same matrix operations.

**Dot product as similarity.** When two vectors point in the same direction, their dot product is large and positive. Orthogonal vectors have dot product 0 (completely unrelated). Opposite vectors give a large negative dot product. This is exactly why dot products power attention: $QK^T$ measures how much each query "looks like" each key.

---

## The Math

### Tensors — Formal Definition and Rank

| Object | Rank | Shape | Example |
|--------|------|-------|---------|
| Scalar | 0 | `()` | Temperature $T = 98.6$ |
| Vector | 1 | `(n,)` | Word embedding $\mathbf{e} \in \mathbb{R}^{512}$ |
| Matrix | 2 | `(m, n)` | Weight matrix $W \in \mathbb{R}^{768 \times 3072}$ |
| Tensor | 3 | `(b, s, d)` | Batch of sequences |
| Tensor | 4 | `(b, h, s, d)` | Multi-head attention, $h$ heads |

### Matrix Multiplication

Given $A \in \mathbb{R}^{m \times n}$ and $B \in \mathbb{R}^{n \times p}$, their product $C = AB \in \mathbb{R}^{m \times p}$ is defined by:

$$C_{ij} = (AB)_{ij} = \sum_{l=1}^{n} A_{il} \cdot B_{lj}$$

where:
- $i \in \{1, \ldots, m\}$ indexes rows of $A$ (and rows of $C$)
- $j \in \{1, \ldots, p\}$ indexes columns of $B$ (and columns of $C$)
- $l \in \{1, \ldots, n\}$ is the shared "inner" dimension

**Worked numeric example — $3 \times 2$ times $2 \times 3$:**

$$A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{bmatrix}, \quad B = \begin{bmatrix} 7 & 8 & 9 \\ 10 & 11 & 12 \end{bmatrix}$$

Computing $C = AB \in \mathbb{R}^{3 \times 3}$ element by element:

$$C_{11} = 1\cdot7 + 2\cdot10 = 7 + 20 = 27$$
$$C_{12} = 1\cdot8 + 2\cdot11 = 8 + 22 = 30$$
$$C_{13} = 1\cdot9 + 2\cdot12 = 9 + 24 = 33$$
$$C_{21} = 3\cdot7 + 4\cdot10 = 21 + 40 = 61$$
$$C_{22} = 3\cdot8 + 4\cdot11 = 24 + 44 = 68$$
$$C_{23} = 3\cdot9 + 4\cdot12 = 27 + 48 = 75$$
$$C_{31} = 5\cdot7 + 6\cdot10 = 35 + 60 = 95$$
$$C_{32} = 5\cdot8 + 6\cdot11 = 40 + 66 = 106$$
$$C_{33} = 5\cdot9 + 6\cdot12 = 45 + 72 = 117$$

$$C = AB = \begin{bmatrix} 27 & 30 & 33 \\ 61 & 68 & 75 \\ 95 & 106 & 117 \end{bmatrix}$$

**Matrix multiplication is NOT commutative.** In general $AB \neq BA$. Counterexample:

$$A = \begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}, \quad B = \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$$

$$AB = \begin{bmatrix} 1\cdot0+2\cdot1 & 1\cdot1+2\cdot0 \\ 0\cdot0+1\cdot1 & 0\cdot1+1\cdot0 \end{bmatrix} = \begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix}$$

$$BA = \begin{bmatrix} 0\cdot1+1\cdot0 & 0\cdot2+1\cdot1 \\ 1\cdot1+0\cdot0 & 1\cdot2+0\cdot1 \end{bmatrix} = \begin{bmatrix} 0 & 1 \\ 1 & 2 \end{bmatrix}$$

$AB \neq BA$ — different matrices entirely.

**Matrix multiplication IS associative:** $(AB)C = A(BC)$. This matters for efficiency: if $A \in \mathbb{R}^{1000 \times 2}$, $B \in \mathbb{R}^{2 \times 1000}$, $C \in \mathbb{R}^{1000 \times 1}$, then:
- $(AB)C$ costs $O(1000 \cdot 2 \cdot 1000) + O(1000 \cdot 1000 \cdot 1) = 2{,}000{,}000 + 1{,}000{,}000 = 3{,}000{,}000$ ops
- $A(BC)$ costs $O(2 \cdot 1000 \cdot 1) + O(1000 \cdot 2 \cdot 1) = 2{,}000 + 2{,}000 = 4{,}000$ ops

**Computational complexity:**
- Naive matrix multiply of two $n \times n$ matrices: $O(n^3)$
- Strassen algorithm: $O(n^{\log_2 7}) \approx O(n^{2.807})$
- Current best (Coppersmith-Winograd variants): $O(n^{2.37})$
- In practice, BLAS/cuBLAS implementations use tiled $O(n^3)$ with enormous constant-factor speedups from cache and tensor core utilization

### Dot Product

For vectors $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$, the dot product is:

$$\mathbf{a} \cdot \mathbf{b} = \mathbf{a}^T \mathbf{b} = \sum_{i=1}^{n} a_i b_i$$

It equals the product of their magnitudes and the cosine of the angle $\theta$ between them:

$$\mathbf{a} \cdot \mathbf{b} = \|\mathbf{a}\|_2 \|\mathbf{b}\|_2 \cos\theta$$

**Geometric interpretation:** The dot product $\mathbf{a} \cdot \mathbf{b}$ equals the length of the projection of $\mathbf{b}$ onto $\mathbf{a}$, scaled by $\|\mathbf{a}\|_2$. When both vectors are unit-length, $\mathbf{a} \cdot \mathbf{b} = \cos\theta$ directly.

**Why dot product IS attention.** Suppose we have a query $\mathbf{q} \in \mathbb{R}^{d_k}$ (what we're looking for) and keys $K \in \mathbb{R}^{n \times d_k}$ (what each token offers). The similarity score between the query and the $i$-th key is $\mathbf{q} \cdot \mathbf{k}_i$. Computing all similarities at once:

$$\mathbf{s} = K\mathbf{q} \in \mathbb{R}^n \quad \text{(one score per key)}$$

For a batch of queries $Q \in \mathbb{R}^{m \times d_k}$:

$$S = QK^T \in \mathbb{R}^{m \times n} \quad \text{(all pairwise similarities, in one matmul)}$$

This single matrix multiplication replaces $m \cdot n$ individual dot products.

### Norms

A **norm** $\|\cdot\|$ is a function that assigns a non-negative length to a vector (or matrix), satisfying: (1) $\|\mathbf{x}\| = 0 \Leftrightarrow \mathbf{x} = \mathbf{0}$, (2) $\|\alpha \mathbf{x}\| = |\alpha| \|\mathbf{x}\|$, (3) triangle inequality $\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$.

**L2 norm (Euclidean norm):**
$$\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^{n} x_i^2}$$
This is the standard geometric length. Used in L2 regularization (weight decay), gradient clipping, and cosine similarity.

**L1 norm (Manhattan norm):**
$$\|\mathbf{x}\|_1 = \sum_{i=1}^{n} |x_i|$$
Measures the total absolute magnitude. L1 regularization (Lasso) promotes sparsity because its gradient is $\pm 1$ for each non-zero component, driving small weights to exactly zero.

**Frobenius norm** of a matrix $A \in \mathbb{R}^{m \times n}$:
$$\|A\|_F = \sqrt{\sum_{i=1}^{m} \sum_{j=1}^{n} A_{ij}^2}$$
Equivalently, $\|A\|_F = \sqrt{\text{tr}(A^T A)} = \sqrt{\sum_i \sigma_i^2}$ where $\sigma_i$ are singular values. Used in LoRA regularization to measure how much the weight update $\Delta W = AB$ deviates from zero.

**Trace** of a square matrix $A \in \mathbb{R}^{n \times n}$:
$$\text{tr}(A) = \sum_{i=1}^{n} A_{ii}$$
The trace equals the sum of eigenvalues: $\text{tr}(A) = \sum_i \lambda_i$. It appears in the nuclear norm $\|A\|_* = \text{tr}(\sqrt{A^T A}) = \sum_i \sigma_i$ (sum of singular values), used for low-rank regularization.

### Cosine Similarity

$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2} \in [-1, 1]$$

- $\cos(\theta) = 1$: vectors point in the same direction
- $\cos(\theta) = 0$: vectors are orthogonal (unrelated)
- $\cos(\theta) = -1$: vectors point in opposite directions

**Decision table — cosine similarity vs dot product:**

| Situation | Use | Why |
|-----------|-----|-----|
| Comparing directions (embeddings) | Cosine similarity | Invariant to vector magnitude; only cares about angle |
| Raw magnitude matters (attention) | Dot product | Magnitude encodes confidence; no normalization overhead |
| Sparse, high-dimensional text | Cosine similarity | Normalizes document length differences |
| Contrastive learning | Cosine similarity | Encourages unit-sphere geometry |
| Sparsity-inducing regularization | L1 norm | Gradient constant in magnitude; drives weights to zero |
| Smooth regularization | L2 norm | Gradient proportional to weight; graceful shrinkage |
| Fine-tuning large models cheaply | LoRA (low-rank SVD) | Updates only $r \ll d$ parameters |

**Worked example:**

$$\mathbf{a} = [1, 0, 1], \quad \mathbf{b} = [1, 1, 0]$$

$$\mathbf{a} \cdot \mathbf{b} = 1\cdot1 + 0\cdot1 + 1\cdot0 = 1$$

$$\|\mathbf{a}\|_2 = \sqrt{1+0+1} = \sqrt{2}, \quad \|\mathbf{b}\|_2 = \sqrt{1+1+0} = \sqrt{2}$$

$$\cos(\theta) = \frac{1}{\sqrt{2}\cdot\sqrt{2}} = \frac{1}{2} \quad \Rightarrow \quad \theta = 60°$$

### Rank, Nullspace, and Column Space

The **column space** (range) of $A \in \mathbb{R}^{m \times n}$ is the set of all vectors expressible as $A\mathbf{x}$ for some $\mathbf{x} \in \mathbb{R}^n$.

The **nullspace** (kernel) of $A$ is $\text{null}(A) = \{\mathbf{x} : A\mathbf{x} = \mathbf{0}\}$.

The **rank** of $A$ is the dimension of its column space, i.e., the number of linearly independent columns:

$$\text{rank}(A) \leq \min(m, n)$$

A matrix with $\text{rank}(A) = \min(m, n)$ is called **full-rank**. If $\text{rank}(A) < \min(m, n)$, it is **rank-deficient** (singular if square).

**Why rank matters for LoRA:** A pre-trained weight matrix $W \in \mathbb{R}^{d \times k}$ has $\text{rank}(W) = \min(d, k)$ (typically full-rank). During fine-tuning, the empirical observation is that the *update* $\Delta W = W_{\text{fine-tuned}} - W_0$ has **intrinsically low rank** — most of the information lives in a small subspace. LoRA exploits this by constraining:

$$\Delta W = AB, \quad A \in \mathbb{R}^{d \times r},\; B \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)$$

Instead of updating $d \cdot k$ parameters, we update only $r(d + k)$ parameters. With $d = k = 4096$ and $r = 16$, this reduces the parameters from $16{,}777{,}216$ to $131{,}072$ — a 128× reduction.

### Eigenvalues and Eigenvectors

For a square matrix $A \in \mathbb{R}^{n \times n}$, a non-zero vector $\mathbf{v} \in \mathbb{R}^n$ is an **eigenvector** with **eigenvalue** $\lambda \in \mathbb{R}$ (or $\mathbb{C}$) if:

$$A\mathbf{v} = \lambda \mathbf{v}$$

**Geometric intuition:** When you apply the transformation $A$ to $\mathbf{v}$, the vector is only scaled (by $\lambda$), not rotated. Eigenvectors are the "invariant directions" of the transformation. If $\lambda > 1$, the direction is stretched; if $0 < \lambda < 1$, it is compressed; if $\lambda < 0$, it is flipped.

**Finding eigenvalues — characteristic polynomial:**

$$\det(A - \lambda I) = 0$$

The roots of this polynomial are the eigenvalues.

**Worked 2×2 example:**

$$A = \begin{bmatrix} 4 & 1 \\ 2 & 3 \end{bmatrix}$$

Characteristic polynomial:
$$\det\begin{bmatrix} 4-\lambda & 1 \\ 2 & 3-\lambda \end{bmatrix} = (4-\lambda)(3-\lambda) - 2 = 0$$
$$= \lambda^2 - 7\lambda + 12 - 2 = \lambda^2 - 7\lambda + 10 = 0$$
$$(\lambda - 5)(\lambda - 2) = 0 \quad \Rightarrow \quad \lambda_1 = 5, \; \lambda_2 = 2$$

**Eigenvector for $\lambda_1 = 5$:** Solve $(A - 5I)\mathbf{v} = \mathbf{0}$:
$$\begin{bmatrix} -1 & 1 \\ 2 & -2 \end{bmatrix} \mathbf{v} = \mathbf{0} \quad \Rightarrow \quad \mathbf{v}_1 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$

**Eigenvector for $\lambda_2 = 2$:** Solve $(A - 2I)\mathbf{v} = \mathbf{0}$:
$$\begin{bmatrix} 2 & 1 \\ 2 & 1 \end{bmatrix} \mathbf{v} = \mathbf{0} \quad \Rightarrow \quad \mathbf{v}_2 = \begin{bmatrix} 1 \\ -2 \end{bmatrix}$$

**Verification:** $A\mathbf{v}_1 = [4+1,\; 2+3]^T = [5, 5]^T = 5\mathbf{v}_1$. Correct.

**Key facts:**
- Symmetric matrices ($A = A^T$) have **real eigenvalues** and **orthogonal eigenvectors**
- $\text{tr}(A) = \sum_i \lambda_i$
- $\det(A) = \prod_i \lambda_i$
- If any $\lambda_i = 0$, $A$ is singular (rank-deficient)

**Connection to PCA:** PCA finds the eigenvectors of the data covariance matrix $\Sigma = \frac{1}{n} X^T X$. These eigenvectors are the **principal components** — the directions of maximum variance. The corresponding eigenvalues tell you how much variance each direction explains.

### Singular Value Decomposition (SVD)

Every matrix $A \in \mathbb{R}^{m \times n}$ has an SVD:

$$A = U \Sigma V^T$$

where:
- $U \in \mathbb{R}^{m \times m}$: orthogonal matrix ($U^T U = I$), columns are **left singular vectors** (form an orthonormal basis for $\mathbb{R}^m$)
- $\Sigma \in \mathbb{R}^{m \times n}$: diagonal-like matrix with **singular values** $\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_{\min(m,n)} \geq 0$ on the diagonal
- $V \in \mathbb{R}^{n \times n}$: orthogonal matrix ($V^T V = I$), columns are **right singular vectors** (form an orthonormal basis for $\mathbb{R}^n$)

**Geometric interpretation:**
1. $V^T$: rotate/reflect the input space
2. $\Sigma$: scale along each axis (stretch or compress)
3. $U$: rotate/reflect the output space

SVD decomposes any linear transformation into three simple operations.

**Low-rank approximation:** Keep only the top-$r$ singular values to get the best rank-$r$ approximation of $A$:

$$A_r = U_r \Sigma_r V_r^T = \sum_{i=1}^{r} \sigma_i \mathbf{u}_i \mathbf{v}_i^T$$

where $U_r, \Sigma_r, V_r$ are the first $r$ columns/rows of $U, \Sigma, V$.

**Eckart-Young theorem:** Among all rank-$r$ matrices $B$, the SVD truncation minimizes the approximation error:

$$A_r = \arg\min_{\text{rank}(B) = r} \|A - B\|_F = \arg\min_{\text{rank}(B) = r} \|A - B\|_2$$

The error is:
$$\|A - A_r\|_F = \sqrt{\sum_{i=r+1}^{\min(m,n)} \sigma_i^2}$$

**Percentage variance explained by top-$r$ components:**
$$\text{var}_r = \frac{\sum_{i=1}^{r} \sigma_i^2}{\sum_{i=1}^{\min(m,n)} \sigma_i^2} \times 100\%$$

**LoRA as constrained SVD.** LoRA parameterizes the weight update as:

$$\Delta W = AB, \quad A \in \mathbb{R}^{d \times r}, \; B \in \mathbb{R}^{r \times k}, \; r \ll \min(d, k)$$

This constrains $\Delta W$ to lie on the **rank-$r$ manifold** in weight space. The full forward pass becomes:

$$\mathbf{h} = (W_0 + \Delta W)\mathbf{x} = W_0 \mathbf{x} + AB\mathbf{x}$$

$W_0$ is frozen; only $A$ and $B$ are trained. Initialization: $A \sim \mathcal{N}(0, \sigma^2)$, $B = 0$ so $\Delta W = 0$ at initialization. The scaling factor $\frac{\alpha}{r}$ (where $\alpha$ is a hyperparameter) normalizes the update magnitude across different ranks.

### Broadcasting

NumPy and PyTorch use **broadcasting** to perform arithmetic on arrays with different (but compatible) shapes, without materializing copies.

**Rules (applied right-to-left along dimensions):**

1. If arrays have different numbers of dimensions, prepend 1s to the shape of the smaller array
2. Dimensions of size 1 are "stretched" to match the other array's size
3. If sizes differ and neither is 1, raise an error

**Step-by-step example:** `(3, 1) + (1, 4) → (3, 4)`

- Array $A$ has shape `(3, 1)`, array $B$ has shape `(1, 4)`
- Align right: `(3, 1)` and `(1, 4)` — already same rank
- Dim 0: sizes 3 and 1 → stretch $B$'s dim 0 to 3
- Dim 1: sizes 1 and 4 → stretch $A$'s dim 1 to 4
- Result: `(3, 4)` — no data is copied, just index arithmetic

$$A = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}, \quad B = \begin{bmatrix} 10 & 20 & 30 & 40 \end{bmatrix}$$

$$A + B = \begin{bmatrix} 11 & 21 & 31 & 41 \\ 12 & 22 & 32 & 42 \\ 13 & 23 & 33 & 43 \end{bmatrix}$$

**Broadcasting in transformers.** The attention bias mask (shape `(1, 1, seq_len, seq_len)`) is added to scores of shape `(batch, heads, seq_len, seq_len)`. Broadcasting stretches the mask across batch and head dimensions without duplication.

### Gram Matrix and Covariance

The **Gram matrix** of a data matrix $X \in \mathbb{R}^{n \times d}$ (rows are samples) is:

$$G = X^T X \in \mathbb{R}^{d \times d}$$

where $G_{ij} = \mathbf{x}_i \cdot \mathbf{x}_j$ — the dot product between features $i$ and $j$ across all samples. Alternatively, $G = X X^T \in \mathbb{R}^{n \times n}$ gives pairwise sample similarities.

**Covariance matrix:**
$$\Sigma = \frac{1}{n-1}(X - \bar{X})^T(X - \bar{X}) = \frac{1}{n-1} X_{\text{centered}}^T X_{\text{centered}}$$

Used in PCA, Linear Discriminant Analysis, and Gaussian Mixture Models.

**Applications:**
- **Style transfer:** Match Gram matrices of feature maps (captures texture statistics)
- **Kernel methods:** $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j) = \phi(\mathbf{x}_i)^T \phi(\mathbf{x}_j)$ — kernel SVM, Gaussian Process

### Orthogonality and Numerical Stability

A set of vectors $\{\mathbf{q}_1, \ldots, \mathbf{q}_n\}$ is **orthonormal** if:

$$\mathbf{q}_i \cdot \mathbf{q}_j = \delta_{ij} = \begin{cases} 1 & i = j \\ 0 & i \neq j \end{cases}$$

A matrix $Q$ with orthonormal columns satisfies $Q^T Q = I$ (and $Q Q^T = I$ if square).

**Why orthonormal bases are numerically stable:** The **condition number** of a matrix is $\kappa(A) = \sigma_{\max}/\sigma_{\min}$. For an orthogonal matrix, all singular values equal 1, so $\kappa = 1$ — the best possible. A large condition number means small errors in input are amplified enormously in the output. Solving $Ax = b$ when $\kappa(A)$ is large (ill-conditioned) is numerically dangerous.

**Catastrophic cancellation example:**

Computing $f = (1 + \epsilon) - 1$ in float32 for $\epsilon = 10^{-8}$:
- `1.0 + 1e-8` in float32 rounds to exactly `1.0` (below machine epsilon $\approx 1.2 \times 10^{-7}$)
- Result: $f = 0$ instead of $10^{-8}$ — complete loss of information

**Float formats in LLMs:**

| Format | Sign | Exponent | Mantissa | Max value | Machine $\epsilon$ | Use case |
|--------|------|----------|----------|-----------|---------------------|----------|
| float32 | 1 | 8 | 23 | $3.4 \times 10^{38}$ | $1.2 \times 10^{-7}$ | Default, inference |
| float16 | 1 | 5 | 10 | $65504$ | $9.8 \times 10^{-4}$ | Risk of overflow in attn |
| bfloat16 | 1 | 8 | 7 | $3.4 \times 10^{38}$ | $7.8 \times 10^{-3}$ | Training (preferred) |
| FP8 (E4M3) | 1 | 4 | 3 | $448$ | $0.0625$ | H100 training (2024+) |

**bfloat16** has the same exponent range as float32, so it cannot overflow where float32 cannot. float16's limited exponent range ($\max = 65504$) causes overflow in attention scores when $d_k$ is large — a key motivator for FlashAttention's numerically stable tiling.

### The Attention Formula

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

where:
- $Q \in \mathbb{R}^{n \times d_k}$: query matrix ($n$ queries, each $d_k$-dimensional)
- $K \in \mathbb{R}^{m \times d_k}$: key matrix ($m$ keys)
- $V \in \mathbb{R}^{m \times d_v}$: value matrix ($m$ values, each $d_v$-dimensional)
- $d_k$: key/query dimension (e.g., 64 = 512/8 for 8-head BERT-base)

**Dimensionality at each step:**
1. $QK^T \in \mathbb{R}^{n \times m}$: raw similarity scores
2. $\frac{QK^T}{\sqrt{d_k}} \in \mathbb{R}^{n \times m}$: scaled scores
3. $\text{softmax}(\cdot) \in \mathbb{R}^{n \times m}$: attention weights (each row sums to 1)
4. $\text{softmax}(\cdot)\, V \in \mathbb{R}^{n \times d_v}$: weighted sum of values

**Why divide by $\sqrt{d_k}$:** If $Q$ and $K$ have entries drawn from $\mathcal{N}(0,1)$, then each dot product $\mathbf{q} \cdot \mathbf{k} = \sum_{i=1}^{d_k} q_i k_i$ has variance $d_k$ (sum of $d_k$ independent unit-variance terms). Without scaling, for large $d_k$ (e.g., $d_k = 64$), the dot products can be $\sim 8 \times$ larger in magnitude, pushing the softmax into saturation — the gradient approaches zero and learning stalls. Dividing by $\sqrt{d_k}$ returns the variance to 1.

---

## Code

### Block 1: Worked Numeric Matrix Multiply

```python
import numpy as np

# ─── Define matrices ───────────────────────────────────────────────
# A is 3×2, B is 2×3 → product C will be 3×3
A = np.array([
    [1, 2],
    [3, 4],
    [5, 6],
], dtype=float)

B = np.array([
    [7,  8,  9],
    [10, 11, 12],
], dtype=float)

print(f"A shape: {A.shape}")   # (3, 2)
print(f"B shape: {B.shape}")   # (2, 3)

# ─── Manual element-by-element computation ─────────────────────────
# C[i, j] = sum_l A[i, l] * B[l, j]
m, n = A.shape            # m=3 rows, n=2 inner dim
n2, p = B.shape           # n2=2 inner dim (must match n), p=3 cols
assert n == n2, "Inner dimensions must match!"

C_manual = np.zeros((m, p))
for i in range(m):
    for j in range(p):
        total = 0.0
        for l in range(n):
            contrib = A[i, l] * B[l, j]
            print(f"  C[{i},{j}] += A[{i},{l}]={A[i,l]:.0f} × B[{l},{j}]={B[l,j]:.0f} = {contrib:.0f}")
            total += contrib
        C_manual[i, j] = total
        print(f"  → C[{i},{j}] = {total:.0f}")

print("\nC (manual):\n", C_manual)

# ─── NumPy fast multiply (uses BLAS) ────────────────────────────────
C_numpy = A @ B   # equivalent: np.matmul(A, B)
print("\nC (NumPy @ operator):\n", C_numpy)

# Verify they agree to floating-point precision
assert np.allclose(C_manual, C_numpy), "Mismatch!"
print("\nManual and NumPy results match ✓")

# ─── Non-commutativity demonstration ────────────────────────────────
X = np.array([[1, 2], [0, 1]], dtype=float)
Y = np.array([[0, 1], [1, 0]], dtype=float)

XY = X @ Y
YX = Y @ X
print(f"\nXY =\n{XY}")
print(f"YX =\n{YX}")
print(f"XY == YX: {np.allclose(XY, YX)}")   # False
```

### Block 2: Cosine Similarity with Word-Embedding-Style Vectors

```python
import numpy as np

# ─── Toy word vectors (imagine these come from an embedding table) ──
# In a real model these would be 768- or 4096-dimensional
vectors = {
    "king":  np.array([0.9, 0.1, 0.4, 0.0]),
    "queen": np.array([0.8, 0.2, 0.4, 0.1]),
    "dog":   np.array([0.1, 0.9, 0.0, 0.7]),
    "cat":   np.array([0.2, 0.8, 0.0, 0.6]),
}

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    cos(θ) = (a · b) / (||a||₂ × ||b||₂)

    Returns value in [-1, 1].
    Using np.linalg.norm internally — equivalent to sqrt(sum(x**2)).
    """
    dot = np.dot(a, b)                          # scalar
    norm_a = np.linalg.norm(a)                  # L2 norm of a
    norm_b = np.linalg.norm(b)                  # L2 norm of b
    # Guard against zero-vector edge case
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))

# ─── Pairwise similarity table ──────────────────────────────────────
words = list(vectors.keys())
print(f"{'':8s}", end="")
for w in words:
    print(f"{w:8s}", end="")
print()

for w1 in words:
    print(f"{w1:8s}", end="")
    for w2 in words:
        sim = cosine_similarity(vectors[w1], vectors[w2])
        print(f"{sim:8.3f}", end="")
    print()

# ─── Analogy: king - man + woman ≈ queen (simplified demo) ─────────
# Normally done in 300d GloVe; here just illustrates the arithmetic
man   = np.array([0.85, 0.05, 0.35, 0.0])
woman = np.array([0.8,  0.15, 0.45, 0.05])

analogy = vectors["king"] - man + woman
print("\n--- Analogy: king - man + woman ---")
for w, v in vectors.items():
    sim = cosine_similarity(analogy, v)
    print(f"  similarity to '{w}': {sim:.4f}")

# ─── Batch cosine similarity (efficient) ────────────────────────────
# Normalize all vectors to unit length, then cosine_sim = dot product
embeddings = np.stack(list(vectors.values()))   # (4, 4)
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)  # (4, 1)
unit = embeddings / norms                       # (4, 4) — unit vectors

# All pairwise cosine similarities in one matmul
sim_matrix = unit @ unit.T                      # (4, 4)
print("\nBatch cosine similarity matrix:\n", np.round(sim_matrix, 3))
```

### Block 3: Broadcasting Demonstration

```python
import numpy as np

print("=" * 55)
print("BROADCASTING RULES DEMO")
print("=" * 55)

# ─── Example 1: (3,1) + (1,4) → (3,4) ──────────────────────────────
A = np.array([[1], [2], [3]])        # shape (3, 1)
B = np.array([[10, 20, 30, 40]])     # shape (1, 4)

C = A + B                            # shape (3, 4) — no copy made
print(f"\nA shape: {A.shape}  B shape: {B.shape}  C shape: {C.shape}")
print("C =\n", C)
# Equivalent to: A tiled 4 times along axis-1, B tiled 3 times along axis-0

# ─── Example 2: Adding a bias vector to a batch ──────────────────────
# batch: (32, 768) — 32 token embeddings
# bias:  (768,)   — one bias per dimension
batch  = np.random.randn(32, 768)  # (32, 768)
bias   = np.random.randn(768)      # (768,)

# NumPy prepends 1: bias → (1, 768), then stretches to (32, 768)
result = batch + bias              # (32, 768)  ← no loop, single kernel
print(f"\nbatch {batch.shape} + bias {bias.shape} = {result.shape}")

# ─── Example 3: Transformer attention mask broadcasting ──────────────
# scores: (batch=2, heads=4, seq=5, seq=5)
# mask:   (1, 1, 5, 5) — causal mask, same for all batches/heads
import torch

seq = 5
# Causal mask: lower-triangular = 0, upper = -inf
mask = torch.triu(torch.full((seq, seq), float('-inf')), diagonal=1)
mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, 5, 5)

scores = torch.randn(2, 4, seq, seq)   # (2, 4, 5, 5)
masked = scores + mask                 # broadcasts → (2, 4, 5, 5)
print(f"\nscores {tuple(scores.shape)} + mask {tuple(mask.shape)} = {tuple(masked.shape)}")

# ─── Example 4: Common mistake — shape mismatch ─────────────────────
try:
    bad_a = np.ones((3, 4))
    bad_b = np.ones((4, 3))
    _ = bad_a + bad_b   # (3,4) vs (4,3) — dimension 0 is 3 vs 4, neither is 1
except ValueError as e:
    print(f"\nExpected error for (3,4) + (4,3): {e}")
```

### Block 4: SVD Low-Rank Approximation

```python
import numpy as np
import matplotlib.pyplot as plt

# ─── Build a synthetic "document-term" matrix ────────────────────────
np.random.seed(42)
# Rows = documents, cols = vocabulary terms
# True rank ≈ 5 (5 hidden topics)
n_docs, n_terms, true_rank = 100, 80, 5
topics    = np.random.randn(true_rank, n_terms)       # (5, 80)
doc_topic = np.random.randn(n_docs, true_rank)        # (100, 5)
A = doc_topic @ topics + 0.1 * np.random.randn(n_docs, n_terms)

print(f"A shape: {A.shape}")
print(f"A Frobenius norm: {np.linalg.norm(A, 'fro'):.4f}")

# ─── Full SVD ────────────────────────────────────────────────────────
# U: (100,100), S: (80,), Vt: (80,80)
U, S, Vt = np.linalg.svd(A, full_matrices=True)
print(f"\nU shape: {U.shape}, S shape: {S.shape}, Vt shape: {Vt.shape}")
print(f"Top-10 singular values: {S[:10].round(2)}")

# ─── Variance explained per rank ─────────────────────────────────────
total_var   = np.sum(S**2)                   # = ||A||_F^2
cumvar      = np.cumsum(S**2) / total_var * 100

print("\nRank  | Singular value | Cumulative variance explained")
print("-" * 55)
for r in [1, 2, 5, 10, 20, 40]:
    print(f"  {r:3d}  |  {S[r-1]:12.4f}  | {cumvar[r-1]:6.2f}%")

# ─── Low-rank reconstruction ─────────────────────────────────────────
def reconstruct(U, S, Vt, r):
    """Best rank-r approximation via Eckart-Young theorem."""
    # A_r = U_r @ diag(S_r) @ Vt_r
    return (U[:, :r] * S[:r]) @ Vt[:r, :]   # (n_docs, n_terms)

errors = []
ranks  = list(range(1, min(n_docs, n_terms) + 1, 2))
for r in ranks:
    A_r   = reconstruct(U, S, Vt, r)
    err   = np.linalg.norm(A - A_r, 'fro') / np.linalg.norm(A, 'fro')
    errors.append(err)

# Print key reconstruction quality stats
for r in [1, 2, 5, 10, 20]:
    A_r  = reconstruct(U, S, Vt, r)
    err  = np.linalg.norm(A - A_r, 'fro') / np.linalg.norm(A, 'fro')
    pars = r * (n_docs + n_terms)   # params in U_r + Vt_r (ignoring diag)
    orig = n_docs * n_terms
    print(f"rank={r:3d}: relative error={err:.4f}, "
          f"params={pars:6d}/{orig} ({100*pars/orig:.1f}%)")

# ─── LoRA parameter count comparison ─────────────────────────────────
d, k = 4096, 4096       # weight matrix dimensions (e.g., LLaMA attention)
print(f"\nFull weight matrix ({d}×{k}): {d*k:,} parameters")
for r in [4, 8, 16, 32, 64]:
    lora_params = r * (d + k)
    reduction   = d * k / lora_params
    print(f"  LoRA rank={r:2d}: {lora_params:>10,} params  ({reduction:.0f}× fewer)")
```

### Block 5: Scaled Dot-Product Attention

```python
import torch
import torch.nn.functional as F
import math

torch.manual_seed(0)

# ─── Hyperparameters ─────────────────────────────────────────────────
batch_size = 2
n_queries  = 6    # seq_len for queries (e.g., decoder sequence)
n_keys     = 8    # seq_len for keys/values (e.g., encoder output)
d_k        = 64   # key/query dimension  (d_model / n_heads)
d_v        = 64   # value dimension

# ─── Random Q, K, V matrices ─────────────────────────────────────────
Q = torch.randn(batch_size, n_queries, d_k)   # (2, 6, 64)
K = torch.randn(batch_size, n_keys,    d_k)   # (2, 8, 64)
V = torch.randn(batch_size, n_keys,    d_v)   # (2, 8, 64)

print("=== Scaled Dot-Product Attention ===")
print(f"Q: {tuple(Q.shape)}  — (batch, n_queries, d_k)")
print(f"K: {tuple(K.shape)}  — (batch, n_keys,    d_k)")
print(f"V: {tuple(V.shape)}  — (batch, n_keys,    d_v)")

# ─── Step 1: Raw scores QK^T ─────────────────────────────────────────
# Q @ K.transpose(-2, -1):  (2,6,64) @ (2,64,8) = (2,6,8)
scores = Q @ K.transpose(-2, -1)
print(f"\nStep 1 | QK^T:            {tuple(scores.shape)}")
print(f"         score mean={scores.mean():.4f}, std={scores.std():.4f}")

# ─── Step 2: Scale by 1/sqrt(d_k) ────────────────────────────────────
# Prevents softmax saturation for large d_k
scale   = math.sqrt(d_k)   # sqrt(64) = 8.0
scores_scaled = scores / scale
print(f"\nStep 2 | Scaled by 1/√{d_k}={scale:.1f}: {tuple(scores_scaled.shape)}")
print(f"         scaled mean={scores_scaled.mean():.4f}, std={scores_scaled.std():.4f}")

# ─── Step 3: (Optional) Apply causal mask ────────────────────────────
# For self-attention: prevent attending to future positions
# Here n_queries == n_keys for simplicity; skip if cross-attention
if n_queries == n_keys:
    causal_mask = torch.triu(
        torch.ones(n_queries, n_keys, dtype=torch.bool), diagonal=1
    )
    scores_scaled = scores_scaled.masked_fill(causal_mask, float('-inf'))
    print(f"\nStep 3 | After causal mask: {tuple(scores_scaled.shape)}")

# ─── Step 4: Softmax to get attention weights ─────────────────────────
# softmax over last dim: each query's weights sum to 1
attn_weights = F.softmax(scores_scaled, dim=-1)
print(f"\nStep 4 | Softmax weights:  {tuple(attn_weights.shape)}")
print(f"         weights sum (should be 1): {attn_weights.sum(-1).mean():.6f}")

# ─── Step 5: Weighted sum of values ──────────────────────────────────
# attn_weights @ V: (2,6,8) @ (2,8,64) = (2,6,64)
output = attn_weights @ V
print(f"\nStep 5 | Attention output: {tuple(output.shape)}")
print(f"         — (batch, n_queries, d_v) as expected ✓")

# ─── Verify with PyTorch built-in ────────────────────────────────────
# Only works when no causal mask applied (cross-attention case)
Q2 = torch.randn(batch_size, n_queries, d_k)
K2 = torch.randn(batch_size, n_keys, d_k)
V2 = torch.randn(batch_size, n_keys, d_v)

out_builtin = F.scaled_dot_product_attention(Q2, K2, V2, is_causal=False)
# Manual
s2 = (Q2 @ K2.transpose(-2,-1)) / math.sqrt(d_k)
out_manual = F.softmax(s2, dim=-1) @ V2

print(f"\nBuilt-in vs manual match: {torch.allclose(out_builtin, out_manual, atol=1e-5)}")

# ─── Intuition: effect of d_k on softmax ─────────────────────────────
print("\n--- Effect of d_k on softmax distribution ---")
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
for dk in [1, 4, 16, 64, 256]:
    s = F.softmax(x / math.sqrt(dk), dim=0)
    entropy = -(s * s.log()).sum().item()
    print(f"  d_k={dk:4d}: softmax={s.numpy().round(3)}  entropy={entropy:.3f}")
# Larger d_k → softer distribution → higher entropy → less focused attention
```

---

## Diagrams

![Vector-Matrix Multiplication](../../assets/part1-vector-matrix.svg)

---

## Best Practices & How to Improve

### Use `@` for Matrix Multiply, Not `np.dot`

The `@` operator (`__matmul__`) is unambiguous for matrix-matrix and matrix-vector products. `np.dot` has edge cases for higher-rank tensors. For 1-D vectors it computes a scalar dot product; for 2-D arrays it is matrix multiply — but for 3-D arrays it behaves differently from `@`. Prefer:

```python
C = A @ B          # clear: matmul
x = a @ b          # clear: dot product when a,b are 1-D
# Avoid: np.dot(A, B) for anything beyond 2-D
```

### Prefer Batched Ops Over Python Loops

Python loops are 10–100× slower than vectorized NumPy/PyTorch operations because loops cannot use SIMD instructions or GPU parallelism.

```python
import time, numpy as np
n, d = 1000, 512
X = np.random.randn(n, d)

# Slow: Python loop computing row norms
t0 = time.perf_counter()
norms_loop = [np.linalg.norm(X[i]) for i in range(n)]
t_loop = time.perf_counter() - t0

# Fast: vectorized
t0 = time.perf_counter()
norms_vec = np.linalg.norm(X, axis=1)     # single BLAS call
t_vec = time.perf_counter() - t0

print(f"Loop: {t_loop*1000:.2f} ms, Vectorized: {t_vec*1000:.2f} ms")
print(f"Speedup: {t_loop/t_vec:.1f}×")
```

### Use bfloat16 for Training

bfloat16 has the same 8-bit exponent as float32 (same dynamic range, $\sim 10^{38}$), but only 7 mantissa bits (vs 23). This means:
- Gradients and activations stay in-range — no overflow in attention scores
- Half the memory of float32 → fits 2× larger batch or model
- Supported natively on A100/H100 Tensor Cores with hardware accumulation in float32

```python
import torch
model = torch.nn.Linear(4096, 4096)
model = model.to(torch.bfloat16)
x = torch.randn(32, 4096, dtype=torch.bfloat16)
y = model(x)     # forward in bfloat16, accumulation in float32
```

### Check Condition Number Before Solving Linear Systems

```python
import numpy as np
A = np.random.randn(100, 100)
kappa = np.linalg.cond(A)
print(f"Condition number: {kappa:.2f}")
# If kappa > 1e6, consider regularization: (A + 1e-4*I) x = b
if kappa > 1e6:
    print("WARNING: ill-conditioned — use regularized solve or SVD pseudoinverse")
    x = np.linalg.lstsq(A, b, rcond=None)[0]
```

### Normalize Before Cosine Similarity

```python
import torch, torch.nn.functional as F
# Always normalize embeddings before computing cosine similarity
# (raw embeddings from LLMs have wildly varying magnitudes)
embeddings = torch.randn(32, 768)
unit_emb   = F.normalize(embeddings, p=2, dim=-1)  # unit L2 norm per row
# Now cosine similarity = dot product
sim_matrix = unit_emb @ unit_emb.T    # (32, 32)
```

### Use `einsum` for Complex Contractions

`torch.einsum` expresses multi-dimensional contractions cleanly and is often easier to read than a chain of `transpose`/`matmul` calls:

```python
import torch
# Multi-head attention scores: (batch, heads, seq_q, d_k) × (batch, heads, d_k, seq_k)
Q = torch.randn(2, 8, 64, 64)   # (batch, heads, seq, d_k)
K = torch.randn(2, 8, 64, 64)

# Verbose way:
scores1 = Q @ K.transpose(-2, -1)

# einsum way (explicit and readable):
scores2 = torch.einsum('bhqd,bhkd->bhqk', Q, K)

print(torch.allclose(scores1, scores2))  # True
```

### Why Orthogonal Weight Initialization Helps Training

At initialization, if weights are drawn from $\mathcal{N}(0, 1/n)$ (Glorot/Xavier) or initialized as random orthogonal matrices, the singular values of each weight matrix are close to 1. This ensures:
- Signal neither explodes nor vanishes through many layers: $\|A^L \mathbf{x}\| \approx \|\mathbf{x}\|$
- Gradients flow stably in the backward pass (no vanishing/exploding gradients from singular value compounding)

For RNNs, orthogonal initialization was historically critical; for transformers, it remains a good default.

### Linear Algebra as LLM Building Blocks

| LLM Operation | Linear Algebra Tool |
|---------------|---------------------|
| Token embedding lookup | Matrix row-indexing |
| QKV projections | Matrix multiply |
| Scaled dot-product attention | $QK^T / \sqrt{d_k}$, softmax |
| Multi-head attention | Batched matmul with head dimension |
| FFN layers | Two matrix multiplies + nonlinearity |
| Layer normalization | Norm + linear scale/shift |
| LoRA adaptation | Low-rank SVD factorization |
| PCA of activations | Eigendecomposition of covariance |

---

## Common Pitfalls & Debugging

### Shape Errors: `(N,)` vs `(N,1)` vs `(1,N)`

In NumPy, `np.array([1,2,3])` has shape `(3,)` — a 1-D array with no explicit row/column orientation. This behaves differently from `(3,1)` (column vector) or `(1,3)` (row vector) in broadcasting.

```python
import numpy as np
a = np.array([1, 2, 3])       # shape (3,)   — ambiguous
b = a.reshape(-1, 1)          # shape (3,1)  — column vector
c = a.reshape(1, -1)          # shape (1,3)  — row vector

print(a @ a)        # 14          — dot product (correct)
print(b @ c)        # (3,3)       — outer product (may surprise you)
print(c @ b)        # (1,1) = [[14]] — inner product but wrapped in 2 axes
```

**Rule of thumb:** Use `keepdims=True` in reductions and `.reshape(-1, 1)` when you need explicit column vectors.

### Non-Commutative Multiply Gotcha

`A @ B.T` and `A @ B` are completely different operations. A common mistake when implementing attention:

```python
# WRONG: forgets to transpose K
scores = Q @ K          # (batch, seq_q, seq_k) only if d_k == seq_k — usually a shape error

# CORRECT:
scores = Q @ K.transpose(-2, -1)   # (batch, seq_q, seq_k)
```

### SVD Sign Ambiguity in U and V

SVD is not unique: if $(U, \Sigma, V^T)$ is an SVD of $A$, then so is $(-U_k, \Sigma, -V_k^T)$ for any column $k$ (flipping the sign of a singular vector pair). This means:
- Do not compare singular vectors across different SVD implementations or runs without sign alignment
- Use `scipy.linalg.svd(A, check_finite=False)` consistently and apply sign alignment if needed (e.g., make the largest-magnitude component of each column positive)

### Float16 Overflow in Attention

When $d_k$ is large and inputs are not normalized, raw dot products can exceed 65504 (float16 max), producing `inf` values. Symptoms: loss is `NaN` from training step 1, or attention weights collapse to 0/1.

**Fix:** Use bfloat16 or apply FlashAttention's tiled algorithm, which computes the softmax in a numerically stable rolling-max fashion (never materializes the full $n \times n$ score matrix in fp16).

### Forgetting to Transpose: `A @ B.T` vs `A @ B`

Shape confusion between "embedding matrix times transpose" and "embedding matrix times matrix" is endemic in transformer codebases:

```python
W_emb = torch.randn(vocab_size, d_model)   # (V, D)
x     = torch.randn(batch, seq, d_model)   # (B, S, D)

# Language model head: project back to vocab logits
logits = x @ W_emb.T     # (B, S, D) @ (D, V) = (B, S, V)  ← CORRECT
# logits = x @ W_emb     # (B, S, D) @ (V, D) ← shape error: D ≠ V usually
```

### The `(N,)` Gotcha in Gradient Accumulation

When accumulating gradients, shapes that are `(N,)` instead of `(N,1)` can silently broadcast incorrectly:

```python
grad = torch.randn(512)      # (512,) — 1-D
accum = torch.zeros(512, 1)  # (512,1) — 2-D column
accum += grad                # broadcast: (512,) → (1,512), then (512,512)!
# Fix:
accum += grad.unsqueeze(-1)  # (512,1) += (512,1) — correct
```

---

## 2026 State of the Art

### FlashAttention-3 (2024)

FlashAttention-3 (Dao et al., 2024) implements IO-aware attention on Hopper (H100) GPUs. Key innovations:
- **Warp specialization:** producer warps handle async memory loads while consumer warps compute
- **Softmax-GEMM pipelining:** overlaps the softmax reduction with the next matrix multiply
- **FP8 support:** uses H100's FP8 tensor cores for 2× throughput vs FP16
- Achieves 1.5–2.0× speedup over FlashAttention-2, reaching 75% of H100's peak FP16 FLOPS

The algorithm never materializes the full $n \times n$ attention matrix. It tiles the computation into blocks that fit in SRAM ($\sim$192KB per SM on H100), computing a numerically stable rolling softmax. Memory complexity is $O(n)$ instead of $O(n^2)$.

### LoRA Variants (2024–2025)

| Method | Key Idea | Advantage |
|--------|----------|-----------|
| LoRA (Hu et al., 2021) | Freeze $W_0$, train $\Delta W = AB$ | 100× fewer params |
| DoRA (Liu et al., 2024) | Decompose into magnitude + direction components | Better weight alignment |
| LoRA+ (Hayou et al., 2024) | Different learning rates for $A$ and $B$ | Faster convergence |
| VeRA (Kopiczko et al., 2024) | Share random $A, B$; train scaling vectors only | 10–100× fewer params than LoRA |
| MoLoRA (2025) | Mixture-of-LoRA experts | Multi-task without interference |

### Tensor Parallelism (Megatron-LM)

For models too large for a single GPU, tensor parallelism splits individual weight matrices across devices. A matrix $W \in \mathbb{R}^{d \times 4d}$ is split column-wise across $k$ GPUs, each holding $W_i \in \mathbb{R}^{d \times (4d/k)}$. This requires synchronization (AllReduce) only at layer boundaries, not inside matmuls.

### FP8 Training on H100

NVIDIA H100 introduces FP8 (E4M3 and E5M2 formats) for matrix multiplications:
- Forward pass in FP8 E4M3 (higher precision mantissa)
- Backward pass in FP8 E5M2 (higher exponent range for gradients)
- Accumulation in FP32
- Requires per-tensor scaling factors to prevent overflow — the "recipe" is the key engineering challenge

FP8 doubles throughput vs BF16 while maintaining training stability comparable to BF16 (within 0.1% on standard benchmarks).

### Mamba and State-Space Models (SSMs)

Mamba (Gu & Dao, 2023) replaces the $O(n^2)$ attention matrix with structured state-space matrices that recurse in $O(n)$ time. The key matrices are:
- $A \in \mathbb{R}^{d \times d}$ (diagonal, HiPPO-initialized) — state transition
- $B \in \mathbb{R}^{d \times 1}$, $C \in \mathbb{R}^{1 \times d}$ — input/output projections
- Selective scan: $A, B$ depend on the input (unlike classical SSMs)

Mamba-2 (2024) reformulates the selective SSM as a "semiseparable matrix" — a structured matrix class that can be multiplied in $O(n \log n)$ time, bridging SSMs and linear attention.

---

## Hands-On Exercises

### Exercise 1: Matrix Multiply from Scratch

Implement matrix multiply using only Python lists (no NumPy), then verify against NumPy:

```python
def matmul_pure_python(A, B):
    """
    A: list of lists, shape (m, n)
    B: list of lists, shape (n, p)
    Returns: C as list of lists, shape (m, p)
    """
    m = len(A)
    n = len(A[0])
    p = len(B[0])
    assert len(B) == n, "Inner dimensions must match"

    C = [[0.0] * p for _ in range(m)]
    for i in range(m):
        for j in range(p):
            total = 0.0
            for l in range(n):
                total += A[i][l] * B[l][j]
            C[i][j] = total
    return C

# Test
import numpy as np
A = [[1,2],[3,4],[5,6]]
B = [[7,8,9],[10,11,12]]

C_py = matmul_pure_python(A, B)
C_np = (np.array(A) @ np.array(B)).tolist()

print("Pure Python result:", C_py)
print("NumPy result:", C_np)
print("Match:", C_py == C_np)
```

**Challenge:** Extend to support batched matmul (rank-3 tensors). Measure the speedup of NumPy vs your pure-Python implementation for 100×100 matrices.

### Exercise 2: Image Compression via SVD

```python
# Load a grayscale image and compress it at various ranks.
# Plot reconstruction quality (PSNR) vs storage cost.

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Create a synthetic "image" if you don't have one
img = np.random.randint(0, 256, (256, 256), dtype=np.uint8).astype(float)

U, S, Vt = np.linalg.svd(img, full_matrices=False)
# Note: for MxN image with M<=N, full_matrices=False gives U(M,M), S(M,), Vt(M,N)

original_pixels = img.size
print(f"Original pixels: {original_pixels}")

ranks = [1, 5, 10, 20, 50, 100]
for r in ranks:
    img_r = (U[:, :r] * S[:r]) @ Vt[:r, :]
    img_r = np.clip(img_r, 0, 255)

    # Storage: r*(M+N+1) floats instead of M*N
    storage_ratio = r * (img.shape[0] + img.shape[1]) / img.size
    mse   = np.mean((img - img_r)**2)
    psnr  = 10 * np.log10(255**2 / (mse + 1e-8))
    var_explained = np.sum(S[:r]**2) / np.sum(S**2) * 100

    print(f"rank={r:4d}: PSNR={psnr:6.2f} dB, "
          f"var={var_explained:6.2f}%, "
          f"storage={100*storage_ratio:.1f}%")
```

**Deliverable:** At what rank does reconstruction become visually acceptable (PSNR > 30 dB)? What fraction of singular values are needed to capture 99% of variance?

### Exercise 3: Scaled Dot-Product Attention from Scratch

Implement and verify:

```python
import torch, torch.nn.functional as F, math

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q: (batch, n_q, d_k)
    K: (batch, n_k, d_k)
    V: (batch, n_k, d_v)
    mask: (n_q, n_k) bool — True positions are masked (set to -inf)

    Returns: output (batch, n_q, d_v), weights (batch, n_q, n_k)
    """
    d_k     = Q.shape[-1]
    scores  = Q @ K.transpose(-2, -1) / math.sqrt(d_k)   # (B, n_q, n_k)
    if mask is not None:
        scores = scores.masked_fill(mask, float('-inf'))
    weights = F.softmax(scores, dim=-1)                    # (B, n_q, n_k)
    output  = weights @ V                                  # (B, n_q, d_v)
    return output, weights

# Test against PyTorch built-in
B, nq, nk, dk, dv = 4, 10, 10, 64, 64
Q = torch.randn(B, nq, dk)
K = torch.randn(B, nk, dk)
V = torch.randn(B, nk, dv)

out_custom, w = scaled_dot_product_attention(Q, K, V)
out_builtin   = F.scaled_dot_product_attention(Q, K, V)

print(f"Custom output shape: {tuple(out_custom.shape)}")
print(f"Matches built-in: {torch.allclose(out_custom, out_builtin, atol=1e-5)}")
print(f"Attention weights sum to 1: {torch.allclose(w.sum(-1), torch.ones(B, nq))}")
```

**Challenge:** Add multi-head support. Given `d_model=512` and `n_heads=8`, split Q, K, V into 8 heads of `d_k=64`, run attention independently on each, then concatenate and project back.

---

## Further Reading

- Goodfellow, Bengio, Courville — *Deep Learning* (2016), Chapter 2: Linear Algebra. Free at [deeplearningbook.org](https://www.deeplearningbook.org)
- Gilbert Strang — *Introduction to Linear Algebra*, 5th ed. (2016). The definitive undergraduate text; clear geometric intuition throughout
- Hu et al. — "LoRA: Low-Rank Adaptation of Large Language Models" (2021). [arxiv.org/abs/2106.09685](https://arxiv.org/abs/2106.09685)
- Dao et al. — "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision" (2024). [arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)
- Horn & Johnson — *Matrix Analysis*, 2nd ed. (2012). Graduate-level; definitive reference for eigenvalues, norms, and perturbation theory
- 3Blue1Brown — "Essence of Linear Algebra" YouTube series. Outstanding geometric intuition building
- Fast.ai — *Practical Deep Learning for Coders*, Part 2: matrix multiply implementations in pure Python → CUDA

---

## Related Topics

- [1.2 Probability & Statistics](02-probability-statistics.md)
- [1.3 Information Theory](03-information-theory.md)
- [Part 3: Deep Learning](../part-3-deep-learning/README.md)
- [Part 4: Transformers & LLMs](../part-4-transformers-llms/README.md)
