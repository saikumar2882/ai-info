# Part 1 — Mathematical & Programming Foundations

> [← Course home](../README.md)

Part 1 builds the bedrock that every subsequent part assumes. You will develop fluency with the four mathematical disciplines that underpin every modern AI system — linear algebra (tensor operations and transformations), probability and statistics (uncertainty, distributions, and inference), information theory (entropy, KL divergence, and why cross-entropy loss makes sense), and calculus with optimization (gradients, the chain rule, and why gradient descent works). You will then translate that mathematics into executable code using NumPy, PyTorch, and JAX — the three libraries you will use on every project for the rest of the course.

These foundations are not gatekeeping prerequisites; they are *the actual building blocks of large language models*. Attention is a batched matrix multiplication. Softmax is a normalised exponential with entropy roots. Backpropagation is the chain rule applied to a computation graph. Training is gradient descent on a cross-entropy loss. Every chapter in Parts 2–8 makes direct calls back to the material here.

---

## Contents

| File | Topic | One-line description |
|---|---|---|
| [01-linear-algebra.md](01-linear-algebra.md) | Linear Algebra | Vectors, matrices, eigendecomposition, SVD — the language of tensors |
| [02-probability-statistics.md](02-probability-statistics.md) | Probability & Statistics | Distributions, MLE, Bayesian inference, and the probabilistic view of ML |
| [03-information-theory.md](03-information-theory.md) | Information Theory | Entropy, cross-entropy, KL divergence — why these losses exist |
| [04-calculus-optimization.md](04-calculus-optimization.md) | Calculus & Optimization | Gradients, the chain rule, gradient descent variants, and convergence |
| [05-python-ml-stack.md](05-python-ml-stack.md) | The Python ML Stack | NumPy internals, PyTorch autograd, JAX, Hugging Face — deep and practical |
| [99-project.md](99-project.md) | Part 1 Project | Build linear + logistic regression from scratch; verify with PyTorch |

---

## How to Use This Part

### Prerequisites

| Requirement | Level needed |
|---|---|
| Python | Comfortable writing functions, classes, list comprehensions |
| High-school algebra | Solving linear equations, basic function notation |
| Calculus (optional) | §1.4 re-derives everything — prior exposure helps but is not required |
| Statistics (optional) | §1.2 re-derives everything from axioms |

If you are rusty on Python, work through the [official Python tutorial](https://docs.python.org/3/tutorial/) (sections 1–9) before starting.

### Suggested Order

Work through the topics in numerical order — each builds on the last:

```
01 → 02 → 03 → 04 → 05 → 99 (project)
```

§1.5 (Python stack) references examples from §1.1–§1.4. The project (§99) is the integration point where all five topics come together in executable code.

### Time Estimates

| Topic | Reading | Exercises | Total |
|---|---|---|---|
| §1.1 Linear Algebra | 2 h | 2 h | 4 h |
| §1.2 Probability & Statistics | 2 h | 2 h | 4 h |
| §1.3 Information Theory | 1.5 h | 1.5 h | 3 h |
| §1.4 Calculus & Optimization | 2 h | 2 h | 4 h |
| §1.5 Python ML Stack | 2.5 h | 3 h | 5.5 h |
| §99 Project | — | 6–10 h | 8–12 h |
| **Part 1 total** | | | **28–32 h** |

Spread over two weeks at 2–3 hours per day, or one intensive week.

### How to Run the Code

All code samples are self-contained Python 3.10+ and require only standard ML packages. Set up your environment once:

```bash
# Using uv (recommended — fastest)
uv venv .venv
source .venv/bin/activate
uv pip install numpy torch matplotlib scikit-learn jax transformers

# Or conda
conda create -n ai-course python=3.11
conda activate ai-course
conda install pytorch torchvision -c pytorch
pip install jax numpy matplotlib scikit-learn transformers
```

Every code block can be run in a Jupyter notebook, a plain `.py` file, or an IDE like VS Code with the Jupyter extension.

---

## What Comes Next

After completing Part 1 you are ready for:

- [Part 2: Classical ML](../part-2-classical-ml/README.md) — scikit-learn, SVMs, decision trees, ensembles, and evaluation methodology, all grounded in the probability and optimization from Part 1.
- [Part 3: Deep Learning](../part-3-deep-learning/README.md) — fully-connected networks, CNNs, RNNs, using PyTorch fluently; the autograd skills from §1.5 are used on every page.

You can also jump directly to [Part 4: Transformers & LLMs](../part-4-transformers-llms/README.md) after Part 1 if your goal is applied LLM engineering — the linear algebra, calculus, and PyTorch foundations are sufficient.

---

## A Note on Depth vs Speed

These notes go significantly deeper than most introductory ML courses. That is intentional. A surface reading of gradient descent will get you through a tutorial; a deep reading — knowing *why* gradients are Jacobian-vector products, *why* broadcasting works via stride 0, *why* L2 regularization is a Gaussian prior — is what lets you debug a training run at 3 a.m., make principled architecture decisions, and read a research paper without needing to translate every equation.

Invest the time here. Every hour spent on Part 1 saves five hours in Parts 3–8.
