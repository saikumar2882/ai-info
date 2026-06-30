# 1.5 The Python ML Stack

> [← Part 1 index](README.md) · [Course home](../README.md)

**TL;DR.** NumPy, PyTorch, and JAX are the three foundational libraries every AI engineer must understand at depth. NumPy defines the mental model (strided arrays, broadcasting, vectorized ops) that all tensor libraries share. PyTorch adds automatic differentiation, GPU execution, and a vast ecosystem — it is the default choice for research and production in 2026. JAX offers XLA-compiled, functionally pure transformations (`jit`, `vmap`, `pmap`, `grad`) that unlock near-hardware-optimal performance at Google/DeepMind scale. Learn PyTorch first, then reach for JAX when you need maximal throughput or want to compose mathematical transformations cleanly.

---

## Definition

The **Python ML stack** is the layered set of libraries that transforms Python — an interpreted, dynamically typed language — into a near-metal numerical compute environment suitable for training billion-parameter models:

| Layer | Libraries | Purpose |
|---|---|---|
| N-dimensional arrays | NumPy, CuPy | CPU/GPU buffers with typed, strided memory |
| Automatic differentiation | PyTorch (`autograd`), JAX (`grad`), TensorFlow | Symbolic or dynamic gradient computation |
| Neural network abstractions | `torch.nn`, Flax, Keras | Parameter management, layers, optimizers |
| Data loading | `torch.utils.data`, `tf.data`, WebDataset | Efficient batching and preprocessing pipelines |
| Model hubs & pretrained weights | Hugging Face `transformers`, `timm` | Reuse of billion-parameter checkpoints |
| Compilation & deployment | `torch.compile`, XLA, TorchScript, ONNX | Static graph optimization for inference |

---

## Intuition

Think of a **NumPy array** as a typed, multi-dimensional spreadsheet stored in a contiguous block of RAM. The "strides" field tells NumPy how many bytes to skip to move one step in each dimension — a cheap trick that lets slicing return a *view* (same bytes, different strides) instead of copying data.

PyTorch tensors are the same spreadsheet idea, extended with two superpowers: they can live on a GPU, and every operation records itself in a **computation graph** so gradients can flow backwards automatically.

JAX takes a purer angle: all tensors are immutable and all functions must be stateless (no hidden side effects). This restriction lets JAX's XLA compiler see your entire computation and optimize it globally — fusing kernels, rematerializing activations, tiling across devices — the same way a C compiler optimizes a tight loop.

A good mental model for the relationship:

```
NumPy  →  "here is how arrays work"
PyTorch →  "here is how to train a model"
JAX     →  "here is how to compile math"
```

---

## The Math

### Broadcasting: Formal Rules

Given two arrays with shapes `A` and `B`, NumPy aligns them from the **right** and pads with 1s on the left:

```
A: (3, 1, 4)
B:    (5, 4)   →  padded to (1, 5, 4)
```

Then, for each dimension pair `(a, b)`:
- If `a == b`: keep as-is.
- If one of them is `1`: stretch that dimension to match the other.
- Otherwise: **error** — shapes are incompatible.

Result shape: `(3, 5, 4)`.

#### Worked numeric example

```
A = [[1],   shape (2, 1)
     [2]]

B = [10, 20, 30]   shape (3,) → padded to (1, 3)

A + B:
  [[1+10, 1+20, 1+30],   →  [[11, 21, 31],
   [2+10, 2+20, 2+30]]       [12, 22, 32]]

Result shape: (2, 3)
```

Broadcasting is **not** a copy operation — no data is duplicated in memory. NumPy (and PyTorch) iterate over the "stretched" dimension with stride 0.

### Memory Layout: C-order vs Fortran-order

A 2-D array of shape `(R, C)` with `float32` (4 bytes):

- **C-order (row-major, default):** strides `(C*4, 4)` — the last axis is contiguous. A row is a contiguous slice.
- **Fortran-order (column-major):** strides `(4, R*4)` — the first axis is contiguous. A column is a contiguous slice.

Matrix multiplication of large arrays is faster when the operands are laid out so that the inner-loop dimension is contiguous — this is why calling `.contiguous()` before a matmul can matter.

### Autograd: Reverse-Mode Differentiation

For a scalar loss `L = f(x)` where `x` is a vector of parameters, backprop computes `∂L/∂xᵢ` for all `i` in a single backward pass by applying the chain rule along the computation graph.

For a node `z = g(x, y)`:

```
∂L/∂x = (∂L/∂z) · (∂z/∂x)
∂L/∂y = (∂L/∂z) · (∂z/∂y)
```

PyTorch stores the **Jacobian-vector product** (VJP) function for each operation (`grad_fn`). The backward pass chains VJPs from the loss back to the leaves.

Cost: one forward pass + one backward pass ≈ 3× the memory of just the forward activations (rule of thumb for dense models).

---

## Code

### 1. NumPy Array Internals and Broadcasting

```python
import numpy as np

# -------------------------------------------------------
# 1a. Array internals: dtype, strides, memory layout
# -------------------------------------------------------

a = np.array([[1, 2, 3],
              [4, 5, 6]], dtype=np.float32)

print(f"shape:   {a.shape}")      # (2, 3)
print(f"dtype:   {a.dtype}")      # float32
print(f"strides: {a.strides}")    # (12, 4)  — 3 cols * 4 bytes, then 4 bytes
print(f"C-contiguous: {a.flags['C_CONTIGUOUS']}")   # True

# Slicing returns a VIEW — no data copy
row0 = a[0]           # shape (3,), shares memory with a
row0[0] = 999         # mutates a too!
print(a[0, 0])        # 999.0

# Force a copy to avoid aliasing bugs
row0_copy = a[0].copy()
row0_copy[0] = 0
print(a[0, 0])        # still 999.0 — a is unchanged

# Fortran-order layout (column-major)
b = np.asfortranarray(a)
print(f"F-strides: {b.strides}")  # (4, 8) — first axis is contiguous

# -------------------------------------------------------
# 1b. Broadcasting — step by step
# -------------------------------------------------------

# Shape (4, 1) + shape (3,)  →  (4, 3)
col = np.array([[10], [20], [30], [40]])   # shape (4, 1)
row = np.array([1, 2, 3])                  # shape (3,) → (1, 3) after padding

result = col + row
print(result.shape)   # (4, 3)
# [[11, 12, 13],
#  [21, 22, 23],
#  [31, 32, 33],
#  [41, 42, 43]]

# Performance note: np.broadcast_to creates a zero-copy view with stride 0
view = np.broadcast_to(row, (4, 3))
print(view.strides)   # (0, 8) — first axis has stride 0, no data duplicated

# -------------------------------------------------------
# 1c. The danger of inadvertent views
# -------------------------------------------------------

x = np.arange(12, dtype=np.float64).reshape(3, 4)
# Transpose returns a VIEW with swapped strides
xT = x.T
print(xT.flags['C_CONTIGUOUS'])   # False — transposed is Fortran-order
# np.matmul internally calls BLAS which handles this, but custom Cython
# code may need np.ascontiguousarray(xT) first

# -------------------------------------------------------
# 1d. Vectorised vs loop — benchmark
# -------------------------------------------------------
import time

N = 10_000_000
arr = np.random.randn(N)

t0 = time.perf_counter()
total = sum(arr)          # Python loop — slow
t1 = time.perf_counter()
total_np = arr.sum()      # NumPy C loop — fast
t2 = time.perf_counter()

print(f"Python loop: {(t1-t0)*1000:.1f} ms")
print(f"NumPy sum:   {(t2-t1)*1000:.1f} ms")
# Typical: ~3000 ms vs ~8 ms — ~375× speedup
```

### 2. PyTorch Autograd — Building and Inspecting a Computation Graph

```python
import torch

# -------------------------------------------------------
# 2a. Leaf tensors and requires_grad
# -------------------------------------------------------

# Leaf tensors are the "inputs" in autograd terminology.
# They are created by the user, not by an operation.
w = torch.tensor([2.0, -1.0, 0.5], requires_grad=True)  # leaf
x = torch.tensor([1.0, 3.0, 2.0])                        # no grad — data

# -------------------------------------------------------
# 2b. Forward pass builds the graph implicitly
# -------------------------------------------------------

# dot product: z = w · x
z = (w * x).sum()           # z.grad_fn = SumBackward
# loss: L = z²
L = z ** 2                  # L.grad_fn = PowBackward

print(f"z = {z.item():.4f}")    # 2*1 + (-1)*3 + 0.5*2 = 2 - 3 + 1 = 0.0
print(f"L = {L.item():.4f}")    # 0.0²  = 0.0

# -------------------------------------------------------
# 2c. Backward pass: gradients flow from L to leaves
# -------------------------------------------------------

L.backward()        # computes ∂L/∂w for all leaves with requires_grad=True

# Analytical: ∂L/∂wᵢ = 2·z·xᵢ  (since L = z², z = Σ wᵢxᵢ)
print(f"w.grad = {w.grad}")     # tensor([0., 0., 0.]) because z=0

# Retry with a non-zero loss to see non-zero gradients
w2 = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)
z2 = (w2 * x).sum()   # 1+3+2 = 6
L2 = z2 ** 2          # 36
L2.backward()
print(f"w2.grad = {w2.grad}")   # 2·6·[1,3,2] = [12, 36, 24]

# Verify: ∂L/∂w₀ = 2·z·x₀ = 2·6·1 = 12 ✓

# -------------------------------------------------------
# 2d. Gradient accumulation — a common pitfall
# -------------------------------------------------------

# PyTorch ACCUMULATES gradients (+=), it does not reset them.
# You MUST zero them between optimizer steps.
for step in range(3):
    L2 = ((w2 * x).sum()) ** 2
    L2.backward()
    print(f"step {step}: w2.grad = {w2.grad}")   # grows each step!

w2.grad.zero_()   # in-place zero: critical before next optimizer.step()

# -------------------------------------------------------
# 2e. Detach and clone
# -------------------------------------------------------

# .detach() — get the data as a tensor with no grad history (shares storage)
log_loss = L2.detach()   # safe to log to TensorBoard — no graph retained

# .clone() — deep copy of data (still on same device)
w_snapshot = w2.detach().clone()   # safe snapshot of weights

# -------------------------------------------------------
# 2f. Reshape vs view vs contiguous
# -------------------------------------------------------

t = torch.randn(4, 3)     # shape (4,3), C-contiguous
# view requires contiguous memory
flat = t.view(-1)          # shape (12,) — zero-copy
flat2 = t.reshape(-1)      # safe alias: uses view if possible, else copies

t_nc = t.T                 # transpose — NOT contiguous
# t_nc.view(12)            # RuntimeError: non-contiguous tensor
t_nc = t_nc.contiguous()   # copy that makes it C-contiguous
flat3 = t_nc.view(-1)      # now works
```

### 3. Full Training Loop — DataLoader, Mixed Precision, Gradient Clipping

```python
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

# -------------------------------------------------------
# 3a. Custom Dataset
# -------------------------------------------------------

class SyntheticDataset(Dataset):
    """Simple y = Xw + noise regression dataset."""
    def __init__(self, n_samples: int = 2000, n_features: int = 20, seed: int = 42):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n_samples, n_features)).astype(np.float32)
        w_true = rng.standard_normal(n_features).astype(np.float32)
        noise = rng.standard_normal(n_samples).astype(np.float32) * 0.1
        y = X @ w_true + noise
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# -------------------------------------------------------
# 3b. DataLoader — key performance knobs
# -------------------------------------------------------

dataset = SyntheticDataset()
loader = DataLoader(
    dataset,
    batch_size=256,
    shuffle=True,
    num_workers=4,       # parallel workers for CPU preprocessing
    pin_memory=True,     # allocate batches in page-locked RAM → faster H2D copy
    prefetch_factor=2,   # pre-fetch 2 batches per worker in background
    persistent_workers=True,  # keep worker processes alive between epochs (avoids fork overhead)
    drop_last=True,      # skip incomplete final batch (avoids BatchNorm issues)
)

# -------------------------------------------------------
# 3c. Model with BatchNorm and Dropout (both mode-sensitive!)
# -------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, in_features: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.BatchNorm1d(hidden),   # running mean/var updated only in train mode
            nn.ReLU(),
            nn.Dropout(p=0.2),        # disabled in eval mode
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

# -------------------------------------------------------
# 3d. Device management
# -------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

model = MLP(in_features=20).to(device)   # moves all parameters and buffers to device

# Cost note: .to(device) is a one-time cost. Calling it inside the training
# loop on every batch wastes PCIe bandwidth (the most common beginner mistake).

# -------------------------------------------------------
# 3e. Optimizer, loss, GradScaler for mixed precision
# -------------------------------------------------------

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
criterion = nn.MSELoss()

# GradScaler dynamically adjusts the loss scale to prevent underflow in fp16
scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

# -------------------------------------------------------
# 3f. Training loop with mixed precision + gradient clipping
# -------------------------------------------------------

model.train()   # activates BatchNorm tracking + Dropout
losses = []

for epoch in range(10):
    epoch_loss = 0.0
    for X_batch, y_batch in loader:
        # Non-blocking transfers overlap with GPU compute on the previous batch
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        optimizer.zero_grad()   # always zero before forward — do NOT forget

        # autocast runs the forward in fp16 (CUDA) or bf16 (Ampere+)
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            preds = model(X_batch)
            loss = criterion(preds, y_batch)

        # Scale loss → backward in fp16 → unscale → clip → step
        scaler.scale(loss).backward()

        # Gradient clipping prevents exploding gradients in deep/recurrent nets
        # Must unscale BEFORE clipping so the clip threshold is in true fp32 units
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        scaler.step(optimizer)   # unscales internally if unscale_ already called
        scaler.update()          # adjusts scale factor for next iteration

        epoch_loss += loss.item()

    avg = epoch_loss / len(loader)
    losses.append(avg)
    print(f"Epoch {epoch+1:2d} | loss = {avg:.6f}")

# -------------------------------------------------------
# 3g. Eval mode — what changes
# -------------------------------------------------------

model.eval()
# Now: BatchNorm uses its frozen running_mean/running_var (not batch stats)
#      Dropout passes all activations through (p_keep = 1.0)
# This is NOT optional — omitting model.eval() for inference gives wrong results.

with torch.no_grad():         # disables grad tracking — saves memory
    # torch.inference_mode() is a stricter superset: also disables version counter
    # Use inference_mode() for pure inference; no_grad() when you might need
    # intermediate tensors for other purposes (e.g., activation logging).
    pass

# -------------------------------------------------------
# 3h. torch.compile (PyTorch 2.0+)
# -------------------------------------------------------

# torch.compile traces your model once with TorchDynamo, then passes the
# graph to TorchInductor which generates optimized Triton or C++ kernels.
# Speedup: 1.5–3× for training, higher for inference on repeated shapes.
# Caveats: first call is slow (compilation), graph breaks slow it down,
# dynamic shapes need mode="dynamic".

compiled_model = torch.compile(model, mode="reduce-overhead")
# mode="default"        — balanced compile time vs runtime
# mode="reduce-overhead" — aggressive; best for fixed shapes (inference)
# mode="max-autotune"   — searches for best kernel config (slowest compile)
```

### 4. Model Save and Load — Best Practices

```python
import torch
import torch.nn as nn
from pathlib import Path

# -------------------------------------------------------
# 4a. Save/load state_dict — THE RECOMMENDED WAY
# -------------------------------------------------------

# state_dict() is a flat OrderedDict: parameter_name → tensor
# It is:  serializable,  version-stable,  framework-agnostic (can load in C++)
# It does NOT include: optimizer state, epoch counter, RNG state

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

def save_checkpoint(model, optimizer, epoch, loss, path):
    """Save everything needed to resume training."""
    torch.save({
        "epoch":                epoch,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss":                 loss,
    }, path)
    print(f"Saved checkpoint → {path}")

def load_checkpoint(model, optimizer, path, device):
    """Load checkpoint; returns epoch and loss for resuming."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    # weights_only=True: safe against arbitrary code execution in pickled files
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint["epoch"], checkpoint["loss"]

# Usage:
model_ex = nn.Linear(10, 1)
opt_ex   = torch.optim.SGD(model_ex.parameters(), lr=0.01)

save_checkpoint(model_ex, opt_ex, epoch=5, loss=0.042,
                path=CHECKPOINT_DIR / "epoch5.pt")

# Reload on any device (CPU works even if saved on GPU):
epoch_resumed, loss_resumed = load_checkpoint(
    model_ex, opt_ex,
    path=CHECKPOINT_DIR / "epoch5.pt",
    device=torch.device("cpu"),
)
print(f"Resumed from epoch {epoch_resumed}, loss {loss_resumed}")

# -------------------------------------------------------
# 4b. DON'T do this (common mistake)
# -------------------------------------------------------

# torch.save(model, "model.pt")       ← pickles the entire class definition
#                                        breaks if you rename/move the class
#                                        version-unstable

# -------------------------------------------------------
# 4c. Export for inference: TorchScript or ONNX
# -------------------------------------------------------

# TorchScript traces + compiles to a standalone graph (no Python needed)
scripted = torch.jit.script(model_ex)
scripted.save("model_scripted.pt")

# ONNX export for cross-framework deployment (e.g., TensorRT, ONNX Runtime)
dummy_input = torch.randn(1, 10)
torch.onnx.export(model_ex, dummy_input, "model.onnx",
                  input_names=["x"], output_names=["y"],
                  dynamic_axes={"x": {0: "batch_size"}})
```

### 5. JAX — jit, vmap, grad

```python
import jax
import jax.numpy as jnp
import numpy as np

# -------------------------------------------------------
# 5a. JAX key philosophy: pure functions, immutable arrays
# -------------------------------------------------------

# jit: trace the function once, compile to XLA HLO, cache for future calls
@jax.jit
def relu(x):
    return jnp.maximum(0, x)

x = jnp.array([-1.0, 0.5, 2.0])
print(relu(x))   # first call: traces + compiles (~milliseconds overhead)
print(relu(x))   # subsequent calls: runs compiled kernel (~microseconds)

# -------------------------------------------------------
# 5b. grad: automatic differentiation of scalar functions
# -------------------------------------------------------

def mse_loss(w, X, y):
    """w: (D,), X: (N, D), y: (N,) → scalar loss."""
    residuals = X @ w - y
    return jnp.mean(residuals ** 2)

# jax.grad returns a function that computes ∂loss/∂w
grad_fn = jax.grad(mse_loss, argnums=0)   # differentiate w.r.t. first arg

key = jax.random.PRNGKey(0)   # JAX requires explicit RNG keys (no global state)
W_ex = jax.random.normal(key, shape=(5,))
X_ex = jax.random.normal(jax.random.PRNGKey(1), shape=(100, 5))
y_ex = X_ex @ W_ex + jax.random.normal(jax.random.PRNGKey(2), shape=(100,)) * 0.1

grad_w = grad_fn(W_ex, X_ex, y_ex)
print(f"grad shape: {grad_w.shape}")   # (5,)

# -------------------------------------------------------
# 5c. vmap: vectorise a function over a batch dimension
# -------------------------------------------------------

def single_prediction(w, x_i):
    """Predict for ONE sample."""
    return jnp.dot(w, x_i)

# vmap lifts single_prediction to batch over axis 0 of X_ex
# This is equivalent to a for-loop but compiles to a single kernel
batch_predict = jax.vmap(single_prediction, in_axes=(None, 0))
preds = batch_predict(W_ex, X_ex)   # shape (100,)
print(preds.shape)

# -------------------------------------------------------
# 5d. pmap: parallel execution across multiple devices (TPU pods / multi-GPU)
# -------------------------------------------------------
# (Shown conceptually — requires multiple devices to run)
# @jax.pmap
# def parallel_train_step(params, batch):
#     loss, grads = jax.value_and_grad(loss_fn)(params, batch)
#     grads = jax.lax.pmean(grads, axis_name="devices")   # allreduce
#     return loss, grads
```

### 6. Hugging Face Pipeline for Text Generation

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch

# -------------------------------------------------------
# 6a. Low-level: AutoTokenizer + AutoModel
# -------------------------------------------------------

model_name = "gpt2"   # small model for illustration; replace with llama / mistral etc.

tokenizer = AutoTokenizer.from_pretrained(model_name)
model_hf  = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,    # load weights in fp16 to save VRAM
    device_map="auto",            # auto-shard across available GPUs
)
model_hf.eval()

prompt = "The key insight about transformers is"
inputs = tokenizer(prompt, return_tensors="pt").to(model_hf.device)

with torch.inference_mode():
    output_ids = model_hf.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
print(decoded)

# -------------------------------------------------------
# 6b. High-level: pipeline API (great for quick experiments)
# -------------------------------------------------------

# pipeline() wraps tokenizer + model + postprocessing in one call
generator = pipeline(
    "text-generation",
    model=model_name,
    device=0 if torch.cuda.is_available() else -1,   # -1 = CPU
)

results = generator(
    "The key insight about transformers is",
    max_new_tokens=30,
    num_return_sequences=2,
    do_sample=True,
    temperature=0.8,
)
for r in results:
    print(r["generated_text"])

# -------------------------------------------------------
# 6c. Memory footprint reference
# -------------------------------------------------------
# GPT-2 (117M params, fp16):  ~230 MB VRAM
# LLaMA-3 8B (fp16):          ~16 GB VRAM
# LLaMA-3 70B (fp16):         ~140 GB VRAM (needs 2× A100 80GB)
# LLaMA-3 70B (4-bit NF4):    ~40 GB VRAM  (via bitsandbytes)
```

---

## Diagrams

![NumPy broadcasting rules illustrated](../../assets/numpy-broadcasting.svg)

![PyTorch autograd computation graph](../../assets/pytorch-autograd-graph.svg)

![Framework comparison: NumPy vs PyTorch vs JAX execution paths](../../assets/ml-stack-comparison.svg)

---

## Best Practices & How to Improve

### Package & Environment Management (2026)

| Tool | Use case | Notes |
|---|---|---|
| `uv` | Fast pip replacement — dependency resolution in Rust | Default for new projects; `uv pip install`, `uv venv` |
| `conda` / `mamba` | System-level deps (CUDA, cuDNN, MKL) | Use `mamba` for speed; conda-forge for latest |
| `pyproject.toml` | Project metadata + deps | PEP 621; prefer over `setup.py` |
| `uv lock` | Reproducible lock file | Equivalent to `pip freeze` but correct |

**Rule:** one virtual environment per project. Never install into system Python.

### NumPy

- Prefer `np.float32` over `float64` for ML tensors — half the memory, often same model accuracy.
- Use `np.einsum` for legible contraction notation: `np.einsum("ij,jk->ik", A, B)` is BLAS-backed.
- Avoid Python `for` loops over array elements — always find a vectorized formulation.
- Profile with `np.testing.assert_allclose` for numerical correctness in tests.
- Use `np.random.default_rng(seed)` (NumPy ≥ 1.17) — the legacy `np.random.seed` is not thread-safe.

### PyTorch

- **Zero gradients with `optimizer.zero_grad(set_to_none=True)`** — sets grads to `None` instead of tensor of zeros, saving a memset.
- Move the entire model to device once with `.to(device)`, not per-batch.
- Use `torch.autocast` (not the deprecated `torch.cuda.amp.autocast`) for AMP.
- Use `torch.inference_mode()` instead of `torch.no_grad()` for pure inference — it also disables version counters, giving a small additional speedup.
- Call `model.eval()` before every validation/inference block; call `model.train()` before every training block — a missed `model.eval()` in validation is a silent bug.
- Prefer `nn.functional` for stateless ops; reserve `nn.Module` subclasses for anything with learnable parameters or buffers.
- Profile with `torch.profiler.profile()` before optimizing — measure first, optimize second.
- For training runs > 1 hour: save checkpoints every N steps with `save_checkpoint()` pattern — resumability is a first-class concern.

### Mixed Precision

- Use `torch.float16` on NVIDIA Volta/Turing/Ampere; prefer `torch.bfloat16` on Ampere+ (A100, H100) and on Google TPUs — bf16 has the same range as fp32 and avoids loss spikes.
- Always clip gradients (`clip_grad_norm_`, max_norm=1.0) when training transformers.
- Watch for NaN losses: first check the loss scale with `scaler.get_scale()` — a rapidly decreasing scale indicates frequent overflow.

### DataLoaders

- `num_workers ≥ 4` is almost always faster for image/text datasets. Start with `min(os.cpu_count(), 8)`.
- `pin_memory=True` is a win on CUDA machines. No effect on CPU-only.
- Use `prefetch_factor=2` or `4` on fast disks; leave default on slow HDDs.
- For very large datasets that don't fit in RAM, use `webdataset` (streaming tar shards) or HuggingFace `datasets` with streaming mode.

### When NOT to use a GPU

- Model forward pass is under ~1 ms (small MLP, KNN, decision tree) — PCIe/NVLink transfer cost dominates.
- Batch size = 1 with no amortization opportunity (e.g., online inference with no batching).
- Debugging: run on CPU first — error messages are clearer, and `torch.set_anomaly_detection(True)` is less noisy.
- Unit tests: always run on CPU (`device = "cpu"`) for reproducibility and CI speed.

---

## Common Pitfalls & Debugging

| Pitfall | Symptom | Fix |
|---|---|---|
| Forgetting `optimizer.zero_grad()` | Loss oscillates or grows unboundedly | Call at the start of every training step |
| Missing `model.eval()` | Validation loss is noisy; BatchNorm/Dropout active during eval | Always wrap eval loop with `model.eval()` and `torch.no_grad()` |
| `view()` on non-contiguous tensor | `RuntimeError: view size is not compatible` | Call `.contiguous()` before `.view()` or use `.reshape()` |
| Mutating a NumPy view | Unexpected changes to original array | `.copy()` slices that you intend to modify |
| Moving tensors to device inside loop | Very slow training (PCIe bottleneck) | Move model to device once; move batches with `non_blocking=True` |
| Integer division in Python 3 | Shape calculation errors | Use `//` explicitly; avoid `/` for shapes |
| Comparing `torch.Tensor` with `==` | Returns element-wise bool tensor, not a scalar | Use `.item()` or `torch.allclose()` |
| `loss.backward()` called twice | Frees graph on first call; second call errors | Use `retain_graph=True` only when intentional |
| Forgetting `.detach()` before logging | Memory leak: growing computation graph | Always `.detach()` tensors before appending to lists |
| NaN in fp16 training | Loss explodes, grad scale collapses | Lower LR, add grad clip, switch to bf16 |

### Debugging Checklist

1. Does the loss decrease on a single overfit batch? (If no: model or optimizer bug.)
2. Are gradient norms reasonable? (`[model.named_parameters() for n,p in model.named_parameters()]`)
3. Is `model.eval()` set for validation?
4. Are all tensors on the same device? (`x.device` vs `model.device`)
5. Are dtypes consistent? (`x.dtype` — mixing fp32 and fp16 without autocast raises errors.)
6. `torch.autograd.set_detect_anomaly(True)` — prints exact op that produced NaN.

---

## 2026 State of the Art

| Area | 2026 Status |
|---|---|
| **Default framework** | PyTorch 2.4+; `torch.compile` is production-stable; most papers use it |
| **Mixed precision** | bf16 is now the default on H100/A100; GradScaler is rarely needed |
| **JAX adoption** | Google DeepMind (Gemini training), major academic labs; Flax/Equinox for nn |
| **XLA** | Powers TPU v5 pods; PJRT plugin enables XLA on non-Google hardware |
| **HuggingFace** | 1M+ models on Hub; `transformers`, `peft`, `trl`, `datasets` form a de-facto standard |
| **Quantization** | 4-bit (NF4, AWQ, GPTQ) is standard for inference; `bitsandbytes`, `llm.int8()` |
| **Distributed training** | `torch.distributed` + FSDP2 (ZeRO-3); Megatron-LM for 100B+ scale |
| **torch.compile** | Stable; `mode="reduce-overhead"` gives 2–3× on inference for fixed shapes |
| **uv** | Fastest Python package manager (2024–2026); displacing pip in most CI/CD |
| **Triton** | OpenAI Triton for custom CUDA kernels in Python; used internally by PyTorch Inductor |

**Performance benchmark (approximate, A100 80GB, batch=256, float32 → float16):**

| Operation | NumPy CPU | PyTorch CPU | PyTorch CUDA fp32 | PyTorch CUDA fp16 |
|---|---|---|---|---|
| 1024×1024 matmul | 4 ms | 3 ms | 0.08 ms | 0.04 ms |
| 10M element sum | 8 ms | 6 ms | 0.05 ms | 0.04 ms |
| Transformer block (B=32, L=512) | N/A | ~900 ms | ~12 ms | ~5 ms |

*Takeaway: GPU is ~50–180× faster than CPU for typical ML workloads at batch size ≥ 32. For batch size 1, GPU advantage shrinks to 5–10× and may be offset by transfer cost.*

---

## Hands-On Exercise

### Exercise 1 — NumPy Memory Inspector

Write a function `inspect_array(a)` that prints: shape, dtype, strides, size in MB, whether it is C-contiguous, and whether it is a view or owns its data. Test it on:
- A freshly created `(1000, 1000)` float32 array
- The same array transposed
- A slice `a[::2, ::2]`

### Exercise 2 — Custom Autograd Function

Implement the **sigmoid** activation as a custom `torch.autograd.Function` (override `forward` and `backward`). Verify your gradient against PyTorch's built-in sigmoid using `torch.autograd.gradcheck`.

### Exercise 3 — Benchmark DataLoader Configurations

On a dataset of 10,000 small tensors (e.g., `(32,)` float32), measure wall-clock time per epoch for `num_workers` ∈ {0, 1, 2, 4, 8}. Plot the result. At which point does adding workers stop helping?

### Exercise 4 — Mixed Precision Comparison

Train the MLP from Code §3 for 5 epochs in (a) fp32, (b) fp16 with GradScaler, (c) bf16 (if on Ampere+). Compare: time per epoch, final loss, peak GPU memory (`torch.cuda.max_memory_allocated()`).

### Exercise 5 — JAX vs PyTorch Gradient Agreement

Implement `mse_loss(w, X, y)` in both JAX and PyTorch. Generate identical random data, compute the gradient of the loss w.r.t. `w` in both frameworks, and assert they agree to within `1e-5`.

---

## Further Reading

- [NumPy documentation: Array internals](https://numpy.org/doc/stable/reference/internals.html)
- [PyTorch Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html)
- [PyTorch 2.0: torch.compile announcement](https://pytorch.org/get-started/pytorch-2.0/)
- [JAX: The Sharp Bits](https://jax.readthedocs.io/en/latest/notebooks/Common_Gotchas_in_JAX.html)
- [Hugging Face Course](https://huggingface.co/learn/nlp-course/chapter1/1)
- [Mixed Precision Training (Micikevicius et al., 2018)](https://arxiv.org/abs/1710.03740)
- [PyTorch Profiler Tutorial](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- *Deep Learning* (Goodfellow et al.) — Chapter 6 for backprop derivation
- [uv documentation](https://docs.astral.sh/uv/)

---

## Related Topics

- [§1.1 Linear Algebra](01-linear-algebra.md) — matrix operations, einsum, strides are all linear algebra in disguise
- [§1.4 Calculus & Optimization](04-calculus-optimization.md) — the mathematics behind autograd
- [Part 2: Classical ML](../part-2-classical-ml/README.md) — scikit-learn, which sits on top of this same NumPy substrate
- [Part 3: Deep Learning](../part-3-deep-learning/README.md) — puts everything in this chapter to work at scale
- [Part 4: Transformers & LLMs](../part-4-transformers-llms/README.md) — uses torch.compile, mixed precision, and the HuggingFace ecosystem
