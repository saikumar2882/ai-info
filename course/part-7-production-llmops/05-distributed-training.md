# §7.5 Distributed Training

> [← Part 7 index](README.md) · [Course home](../README.md)

**TL;DR.** Modern LLMs are too large to train on a single GPU: a 7-billion-parameter model with a mixed-precision Adam optimizer requires roughly 112 GB of GPU memory — more than any single consumer or datacenter GPU offers. Distributed training solves this through three complementary parallelism strategies: Data Parallelism replicates the model and splits the batch; Tensor Parallelism splits weight matrices across GPUs within a node; Pipeline Parallelism splits the model layer-stack across nodes. ZeRO (Zero Redundancy Optimizer) and PyTorch FSDP shard optimizer states, gradients, and parameters across data-parallel ranks, reducing per-GPU memory by up to $N\times$ for $N$ GPUs. Modern large-scale training combines all strategies ("3D/4D parallelism") orchestrated by frameworks like Megatron-Core, DeepSpeed, and PyTorch FSDP2. For practitioners fine-tuning on a budget, FSDP with gradient checkpointing and 4-bit quantization can train a 7B model on a single 24 GB GPU, while ZeRO Stage 3 enables multi-GPU fine-tuning across cloud spot instances at a fraction of reserved instance cost.

---

## Definition

**Distributed training** is the set of techniques that partition the computational work of training a neural network across multiple processing units (GPUs, TPUs) — potentially across multiple physical machines — so that:

1. **Memory constraints** are satisfied: no single device needs to hold the full model, optimizer state, gradients, and activations simultaneously.
2. **Throughput is maximized**: compute is parallelized across devices, reducing wall-clock training time.

The three canonical parallelism dimensions are:

- **Data Parallelism (DP):** replicate the full model on each device; each device processes a different mini-batch; gradients are synchronized via all-reduce after each backward pass.
- **Tensor Parallelism (TP):** partition individual weight matrices (and attention heads) column-wise or row-wise across devices; each device holds a shard of every layer.
- **Pipeline Parallelism (PP):** assign consecutive groups of layers to consecutive devices; micro-batches flow through the pipeline in a wavefront pattern.

These are orthogonal and combinable. Large-scale systems use all three simultaneously ("3D parallelism"). A fourth dimension, **Sequence Parallelism (SP)**, distributes the sequence dimension of attention and layer-norm activations across TP ranks to reduce activation memory.

**ZeRO (Zero Redundancy Optimizer)** and **FSDP (Fully Sharded Data Parallel)** are sharding strategies that augment data parallelism by eliminating the redundancy of replicating optimizer states, gradients, and parameters across DP ranks.

---

## Intuition

**Data Parallelism** is like having 8 identical factory workers, each with a full set of tools, each processing a different pile of raw materials. At the end of the shift they average their improvement suggestions (gradient all-reduce) and all update their tools identically. It scales batch size linearly, but everyone still needs a full set of tools (full model).

**Tensor Parallelism** is like splitting a single enormous worksheet among 8 workers. Each worker handles different columns. They must share partial results as they work (all-gather/reduce-scatter). It requires very fast communication — like workers sitting at the same table (NVLink).

**Pipeline Parallelism** is like an assembly line: station 1 does the frame, passes it to station 2 for the engine, station 3 for the body, etc. Each station only needs the blueprints for their section. The inefficiency is that when only one piece is in the factory, other stations are idle — this is the "bubble." More pieces in flight simultaneously (micro-batches) keeps the line busy.

**ZeRO** is like the workers in data parallelism deciding: "instead of each of us keeping a full backup of the master weights and optimizer statistics, let's split those among ourselves. When any worker needs a parameter update, we reconstruct it on demand from the pieces." This eliminates the 12 bytes/param overhead of optimizer state from each worker's tool bag.

The combined insight: for a 70B model you might use 8-way TP (within each 8-GPU node), 8-way PP (across 8 nodes), and 64-way DP (64 such groups) — giving you 4,096 GPUs total.

---

## The Math

### Mixed-Precision Adam Memory Breakdown

In the standard mixed-precision Adam training setup (as used in most LLM training):

Define $\Phi$ = number of parameters. Each requires:

| Component | Dtype | Bytes/param | Symbol |
|-----------|-------|-------------|--------|
| Model weights (forward/backward) | fp16/bf16 | 2 | $M_w$ |
| Gradients | fp16/bf16 | 2 | $M_g$ |
| Master weights (optimizer) | fp32 | 4 | $M_{mw}$ |
| Adam first moment $m$ | fp32 | 4 | $M_m$ |
| Adam second moment $v$ | fp32 | 4 | $M_v$ |

**Total per-GPU memory** (ZeRO Stage 0 / baseline DDP):

$$
M_{\text{total}} = \Phi \cdot (2 + 2 + 4 + 4 + 4) = 16\Phi \text{ bytes}
$$

For a 7B-parameter model:

$$
M_{\text{total}} = 16 \times 7 \times 10^9 \text{ B} = 112 \times 10^9 \text{ B} \approx 104 \text{ GiB}
$$

This exceeds an A100 80GB or H100 80GB. Even the H100 SXM 80 GB card cannot fit a 7B model in training mode at Stage 0.

**Activation memory** (not included above) depends on batch size $b$, sequence length $s$, hidden dimension $h$, and number of layers $L$. With full activation storage:

$$
M_{\text{act}} = b \cdot s \cdot h \cdot L \cdot c
$$

where $c \approx 34$ bytes per element for a standard transformer block in fp16 (accounting for all intermediate activations). With **gradient checkpointing**, only layer boundary activations are stored, reducing this to:

$$
M_{\text{act,ckpt}} \approx b \cdot s \cdot h \cdot \sqrt{L} \cdot c'
$$

at the cost of one additional forward pass per segment (roughly $33\%$ extra compute).

---

### ZeRO Stage Memory Formulas

ZeRO progressively shards redundant state across $N$ data-parallel ranks.

**Stage 1 — Shard Optimizer States:**

The 12 bytes/param of optimizer state (master weights + $m$ + $v$) is split across $N$ ranks. Each rank holds $\Phi/N$ optimizer state entries. Weights and gradients remain replicated:

$$
M_{\text{S1}} = 2\Phi + 2\Phi + \frac{12\Phi}{N} = \Phi\!\left(4 + \frac{12}{N}\right) \text{ bytes}
$$

**Stage 2 — Shard Optimizer States + Gradients:**

Gradients are also sharded (via reduce-scatter instead of all-reduce):

$$
M_{\text{S2}} = 2\Phi + \frac{2\Phi}{N} + \frac{12\Phi}{N} = \Phi\!\left(2 + \frac{14}{N}\right) \text{ bytes}
$$

**Stage 3 — Shard All (Parameters + Gradients + Optimizer States):**

Every component is sharded. Parameters are gathered on-demand during forward/backward:

$$
M_{\text{S3}} = \frac{2\Phi}{N} + \frac{2\Phi}{N} + \frac{12\Phi}{N} = \frac{16\Phi}{N} \text{ bytes}
$$

This is a factor-of-$N$ reduction from the baseline. For $N=8$, a 7B model requires:

$$
M_{\text{S3}} = \frac{112 \text{ GiB}}{8} = 14 \text{ GiB per GPU}
$$

Well within the 24 GiB of a consumer RTX 4090, and trivially within H100 80 GiB.

**Numerical comparison (7B model, fp16/fp32 mixed Adam, N=8):**

| Stage | Formula | Per-GPU Memory |
|-------|---------|----------------|
| 0 (Baseline) | $16\Phi$ | 112 GiB |
| 1 | $\Phi(4 + 12/N)$ | ~42 GiB |
| 2 | $\Phi(2 + 14/N)$ | ~28 GiB |
| 3 | $16\Phi/N$ | ~14 GiB |

**ZeRO-Offload** further pushes optimizer states and/or gradients to CPU DRAM (or NVMe via ZeRO-Infinity), allowing training of hundred-billion parameter models on a single GPU at the cost of CPU-GPU transfer bandwidth.

---

### All-Reduce Communication Volume

In standard Data Parallelism, after each backward pass, all $N$ GPUs must synchronize gradients. The ring all-reduce algorithm achieves this with:

$$
\text{Data sent per GPU} = \frac{2(N-1)}{N} \times M_g
$$

where $M_g = 2\Phi$ bytes (fp16 gradients). As $N \to \infty$:

$$
\lim_{N \to \infty} \frac{2(N-1)}{N} = 2
$$

So the total data transferred per step per GPU converges to $2 \times M_g = 4\Phi$ bytes, independent of $N$. For a 7B model:

$$
\text{All-reduce volume} \approx 4 \times 7 \times 10^9 = 28 \text{ GB per step}
$$

At 400 Gbps InfiniBand (NDR), this takes:

$$
t_{\text{comm}} = \frac{28 \times 10^9 \times 8}{400 \times 10^9} \approx 0.56 \text{ s per step}
$$

Compare this to compute time at 2000 TFLOPS/GPU (H100 SXM):

$$
t_{\text{compute}} \approx \frac{2 \times 7 \times 10^9 \times s \cdot b}{\text{TFLOPS}} = \frac{14b \cdot s \times 10^9}{2 \times 10^{15}} \approx 7 \mu\text{s} \cdot b \cdot s
$$

For $b=1, s=2048$: $t_{\text{compute}} \approx 14.3$ ms — well above the communication time, so computation dominates. But for very large models (70B+) or slow interconnects (100 Gbps Ethernet), communication becomes the bottleneck.

**Compute-to-communication ratio** (the key design metric):

$$
R = \frac{t_{\text{compute}}}{t_{\text{comm}}}
$$

$R > 1$: compute-bound (good, communication overlaps). $R < 1$: communication-bound (bad, GPUs stall waiting for gradients). Target $R \geq 5$ for efficient utilization.

---

### Pipeline Parallelism Bubble Fraction

With $p$ pipeline stages and $m$ micro-batches per batch, the **1F1B** (one-forward-one-backward) schedule has a pipeline bubble of:

$$
\text{bubble fraction} = \frac{p - 1}{m + p - 1}
$$

To achieve $< 5\%$ bubble:

$$
m > 19(p-1)
$$

For $p=4$ pipeline stages: $m > 57$ micro-batches. For $p=8$: $m > 133$.

**Illustration for $p=4$:**

| $m$ | Bubble fraction |
|-----|----------------|
| 4 | $(4-1)/(4+4-1) = 3/7 \approx 43\%$ (terrible) |
| 16 | $3/19 \approx 16\%$ |
| 57 | $3/60 = 5\%$ |
| 114 | $3/117 \approx 2.6\%$ |

Increasing $m$ reduces the bubble but increases the memory needed to buffer intermediate activations at stage boundaries. The **interleaved 1F1B** schedule (Narayanan et al. 2021, Megatron-LM v2) halves the bubble fraction by assigning each device $v$ non-contiguous model chunks:

$$
\text{bubble fraction (interleaved)} = \frac{1}{v} \cdot \frac{p-1}{m+p-1}
$$

---

### Tensor Parallelism Communication

In column-parallel / row-parallel tensor parallelism (Megatron-LM style):

**Forward pass communication per transformer block:**

- **Column-parallel linear + all-gather** at the end of attention/FFN: one all-gather of activation size $bs \times d_{\text{model}}$ across $t$ TP ranks.
- **Row-parallel linear + reduce-scatter**: one reduce-scatter of the same size.

**Total communication per block forward pass:**

$$
V_{\text{fwd}} = 2 \times b \times s \times d_{\text{model}} \times 2 \text{ bytes} \times \frac{t-1}{t}
$$

For GPT-3 (175B, $d=12288$, $b=1$, $s=2048$, $t=8$):

$$
V_{\text{fwd}} \approx 2 \times 1 \times 2048 \times 12288 \times 2 \times \frac{7}{8} \approx 88 \text{ MB per block}
$$

Across 96 transformer blocks: $\approx 8.5$ GB of activation data communicated per forward pass per TP group. This is why TP must run on high-bandwidth interconnects: NVLink (900 GB/s on H100 NVLink) handles this comfortably; InfiniBand (400 Gbps = 50 GB/s) does not.

**Practical rule:** Use TP only within a single node where NVLink is available. Use PP for cross-node parallelism.

---

## Code

### Memory Calculator: All ZeRO Stages

```python
"""
memory_calculator.py
Computes per-GPU memory requirements for all ZeRO stages given model and
hardware parameters. Useful for planning distributed training runs.

Usage:
    python memory_calculator.py --params 7e9 --gpus 8 --seq-len 2048 --batch 1
"""

import argparse
import math


def bytes_to_gib(b: float) -> float:
    return b / (1024 ** 3)


def format_gib(b: float) -> str:
    gib = bytes_to_gib(b)
    return f"{gib:.1f} GiB"


def compute_memory_breakdown(
    n_params: float,
    n_gpus: int,
    seq_len: int,
    micro_batch: int,
    n_layers: int,
    hidden_dim: int,
    dtype_bytes: int = 2,        # fp16/bf16 = 2
    optimizer_bytes: int = 12,   # Adam fp32 master weights + m + v
    gradient_checkpointing: bool = False,
) -> dict:
    """
    Returns per-GPU memory for each ZeRO stage, plus activation memory.

    Args:
        n_params: total model parameters
        n_gpus: number of data-parallel GPUs
        seq_len: sequence length
        micro_batch: micro-batch size per GPU
        n_layers: number of transformer layers
        hidden_dim: model hidden dimension
        dtype_bytes: bytes per parameter for model weights and gradients
        optimizer_bytes: bytes per parameter for optimizer state
        gradient_checkpointing: whether to use gradient checkpointing
    """
    Phi = n_params

    # ── Model states per GPU ─────────────────────────────────────────────────
    def stage_model_memory(stage: int) -> float:
        weights  = dtype_bytes * Phi            # always replicated
        if stage == 0:
            grads    = dtype_bytes * Phi
            opt      = optimizer_bytes * Phi
        elif stage == 1:
            grads    = dtype_bytes * Phi
            opt      = optimizer_bytes * Phi / n_gpus
        elif stage == 2:
            grads    = dtype_bytes * Phi / n_gpus
            opt      = optimizer_bytes * Phi / n_gpus
        elif stage == 3:
            weights  = dtype_bytes * Phi / n_gpus   # override: weights also sharded
            grads    = dtype_bytes * Phi / n_gpus
            opt      = optimizer_bytes * Phi / n_gpus
        else:
            raise ValueError(f"Unknown ZeRO stage: {stage}")
        return weights + grads + opt

    # ── Activation memory ────────────────────────────────────────────────────
    # Approximate: 34 bytes per element for full storage, sqrt(L) layers with checkpointing
    bytes_per_elem = dtype_bytes
    if gradient_checkpointing:
        # Only sqrt(L) checkpoints needed; recompute the rest
        ckpt_layers = int(math.ceil(math.sqrt(n_layers)))
        act_mem = micro_batch * seq_len * hidden_dim * ckpt_layers * 34 * bytes_per_elem
    else:
        # All layer activations retained
        act_mem = micro_batch * seq_len * hidden_dim * n_layers * 34 * bytes_per_elem

    results = {}
    for stage in range(4):
        model_mem = stage_model_memory(stage)
        total = model_mem + act_mem
        results[f"stage_{stage}"] = {
            "model_state_bytes": model_mem,
            "activation_bytes": act_mem,
            "total_bytes": total,
            "model_state_gib": bytes_to_gib(model_mem),
            "activation_gib": bytes_to_gib(act_mem),
            "total_gib": bytes_to_gib(total),
        }

    return results


def print_report(results: dict, n_params: float, n_gpus: int):
    print(f"\n{'='*70}")
    print(f"Memory Report: {n_params/1e9:.1f}B params, {n_gpus} GPUs")
    print(f"{'='*70}")
    print(f"{'Stage':<22} {'Model State':>14} {'Activations':>14} {'Total':>14}")
    print(f"{'-'*66}")
    for stage_key, v in results.items():
        label = {
            "stage_0": "ZeRO-0 (DDP)",
            "stage_1": "ZeRO-1 (OptShard)",
            "stage_2": "ZeRO-2 (+GradShard)",
            "stage_3": "ZeRO-3 (+ParamShard)",
        }[stage_key]
        print(
            f"{label:<22} {format_gib(v['model_state_bytes']):>14} "
            f"{format_gib(v['activation_bytes']):>14} "
            f"{format_gib(v['total_bytes']):>14}"
        )
    print(f"{'='*70}\n")

    # GPU recommendation
    gpus_available = {
        "A10G 24GB": 24,
        "RTX 3090/4090 24GB": 24,
        "A100 40GB": 40,
        "A100 80GB / H100 80GB": 80,
        "H200 141GB": 141,
    }
    print("GPU feasibility (Stage 3, activation-aware):")
    stage3_total = results["stage_3"]["total_gib"]
    for gpu_name, vram in gpus_available.items():
        feasible = "YES" if stage3_total <= vram * 0.90 else "NO (OOM likely)"
        print(f"  {gpu_name:<30}: {vram} GiB  ->  {feasible}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=float, default=7e9, help="Number of parameters")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=1, help="Micro-batch size per GPU")
    parser.add_argument("--layers", type=int, default=32, help="Number of transformer layers")
    parser.add_argument("--hidden", type=int, default=4096, help="Hidden dimension")
    parser.add_argument("--grad-checkpoint", action="store_true")
    args = parser.parse_args()

    results = compute_memory_breakdown(
        n_params=args.params,
        n_gpus=args.gpus,
        seq_len=args.seq_len,
        micro_batch=args.batch,
        n_layers=args.layers,
        hidden_dim=args.hidden,
        gradient_checkpointing=args.grad_checkpoint,
    )
    print_report(results, args.params, args.gpus)
```

---

### PyTorch DDP vs FSDP Comparison

```python
"""
ddp_vs_fsdp.py
Side-by-side: how to set up DDP vs FSDP for a simple transformer model.
Run with torchrun:
    torchrun --nproc_per_node=4 ddp_vs_fsdp.py --mode fsdp
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    ShardingStrategy,
    MixedPrecision,
    BackwardPrefetch,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import AutoModelForCausalLM, AutoConfig
from functools import partial


# ── 1. Distributed initialization ────────────────────────────────────────────

def setup():
    """Initialize the distributed process group."""
    dist.init_process_group(backend="nccl")  # use "gloo" on CPU-only
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    return rank, world_size


def cleanup():
    dist.destroy_process_group()


# ── 2. Model factory ──────────────────────────────────────────────────────────

def build_model(model_name: str = "gpt2") -> nn.Module:
    """Build a HuggingFace model. In production use your actual model."""
    config = AutoConfig.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_config(config)
    return model


# ── 3a. DDP setup ─────────────────────────────────────────────────────────────

def setup_ddp(model: nn.Module, rank: int) -> nn.Module:
    """
    Wrap model in DDP.
    - Model weights are replicated on every GPU.
    - Gradients are synchronized via all-reduce after backward.
    - Simple but requires full model to fit on one GPU.
    """
    model = model.to(rank)
    ddp_model = DDP(model, device_ids=[rank], find_unused_parameters=False)
    return ddp_model


# ── 3b. FSDP setup ───────────────────────────────────────────────────────────

def setup_fsdp(model: nn.Module, rank: int) -> nn.Module:
    """
    Wrap model in FSDP (ZeRO Stage 3 equivalent in PyTorch).
    - Parameters, gradients, and optimizer states are sharded across all ranks.
    - Parameters gathered on-demand during forward/backward.
    - Enables training models that do not fit on a single GPU.
    """
    mixed_precision_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )

    from transformers.models.gpt2.modeling_gpt2 import GPT2Block
    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={GPT2Block},
    )

    fsdp_model = FSDP(
        model,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,    # ZeRO-3
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=torch.cuda.current_device(),
        use_orig_params=True,
    )
    return fsdp_model


# ── 4. Training step ──────────────────────────────────────────────────────────

def training_step(model, batch, optimizer):
    """Single training step. Works for both DDP and FSDP wrapped models."""
    input_ids = batch["input_ids"].cuda()
    labels    = batch["labels"].cuda()

    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs.loss

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item()


# ── 5. Save FSDP checkpoints ──────────────────────────────────────────────────

def save_fsdp_checkpoint(model: FSDP, epoch: int, output_dir: str, rank: int):
    """
    Full state dict: gather all shards on rank 0.
    This produces a standard checkpoint loadable without FSDP.
    """
    from torch.distributed.fsdp import FullStateDictConfig, StateDictType
    import os

    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        state_dict = model.state_dict()

    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        torch.save({"model": state_dict, "epoch": epoch},
                   f"{output_dir}/checkpoint_epoch{epoch}.pt")
        print(f"Saved checkpoint at epoch {epoch}")


# ── 6. Main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ddp", "fsdp"], default="fsdp")
    args = parser.parse_args()

    rank, world_size = setup()
    model = build_model("gpt2")

    if args.mode == "ddp":
        model = setup_ddp(model, rank)
    else:
        model = setup_fsdp(model, rank)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Mode: {args.mode}, World size: {world_size}, Params: {n_params:,}")

    for step in range(5):
        batch = {
            "input_ids": torch.randint(0, 50257, (2, 512)),
            "labels":    torch.randint(0, 50257, (2, 512)),
        }
        loss = training_step(model, batch, optimizer)
        if rank == 0:
            print(f"Step {step}: loss={loss:.4f}")

    cleanup()


if __name__ == "__main__":
    main()
```

---

### Pipeline Bubble Fraction Calculator

```python
"""
pipeline_bubble.py
Calculates pipeline parallelism bubble fraction and provides optimization
suggestions. Pure Python — no PyTorch required.

Usage:
    python pipeline_bubble.py --stages 8 --microbatches 16
"""

import argparse
import math


def bubble_fraction(p: int, m: int) -> float:
    """
    Standard 1F1B pipeline bubble fraction.
    p = pipeline stages, m = micro-batches.
    """
    return (p - 1) / (m + p - 1)


def interleaved_bubble_fraction(p: int, m: int, v: int) -> float:
    """
    Interleaved 1F1B bubble fraction (Megatron-LM v2).
    v = number of virtual stages (model chunks per device).
    """
    return (1 / v) * (p - 1) / (m + p - 1)


def microbatches_for_target_bubble(p: int, target: float = 0.05) -> int:
    """
    Minimum micro-batches to stay below `target` bubble fraction.
    Solved from: (p-1)/(m+p-1) <= target  =>  m >= (p-1)/target - (p-1)
    """
    return math.ceil((p - 1) * (1 / target - 1))


def analyze_pipeline(p: int, m: int, v: int = 1):
    print(f"\n{'='*65}")
    print(f"Pipeline Analysis: stages={p}, micro-batches={m}, v-stages={v}")
    print(f"{'='*65}")

    b_std  = bubble_fraction(p, m)
    b_int  = interleaved_bubble_fraction(p, m, v)
    m_5pct = microbatches_for_target_bubble(p, target=0.05)
    m_2pct = microbatches_for_target_bubble(p, target=0.02)

    print(f"Standard 1F1B bubble:     {b_std*100:.1f}%")
    print(f"Interleaved (v={v}) bubble: {b_int*100:.1f}%")
    print(f"Micro-batches for <5% bubble:  {m_5pct}")
    print(f"Micro-batches for <2% bubble:  {m_2pct}")

    print(f"\nBubble fraction sweep (standard 1F1B, p={p}):")
    print(f"  {'m':>6}  {'bubble':>8}  {'efficiency':>12}")
    print(f"  {'-'*32}")
    for test_m in [p, 2*p, 4*p, m_5pct, m_2pct, 4*m_5pct]:
        b = bubble_fraction(p, test_m)
        eff = (1 - b) * 100
        marker = " <-- current" if test_m == m else ""
        print(f"  {test_m:>6}  {b*100:>7.1f}%  {eff:>10.1f}%{marker}")

    print(f"\nRecommendations:")
    if b_std > 0.10:
        print(f"  WARNING: {b_std*100:.0f}% bubble is high. Increase micro-batches to >= {m_5pct}.")
    if v == 1 and p >= 4:
        print(f"  SUGGESTION: Interleaved 1F1B with v=2 would cut bubble to {interleaved_bubble_fraction(p,m,2)*100:.1f}%.")
    if b_std <= 0.05:
        print(f"  GOOD: Bubble fraction is acceptable (<5%).")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--microbatches", type=int, default=16)
    parser.add_argument("--virtual-stages", type=int, default=1)
    args = parser.parse_args()
    analyze_pipeline(args.stages, args.microbatches, args.virtual_stages)

    # Quick reference table
    print("Pipeline stages vs. micro-batches needed for <5% bubble:")
    print(f"  {'stages':>8}  {'m needed':>10}  {'effective batch (b=2)':>22}")
    for p in [2, 4, 8, 16, 32]:
        m = microbatches_for_target_bubble(p, 0.05)
        print(f"  {p:>8}  {m:>10}  {m*2:>22}")
```

---

### DeepSpeed ZeRO Config Generator (Pure Python)

```python
"""
deepspeed_config_gen.py
Generates a DeepSpeed ZeRO Stage 1/2/3 config dict and writes JSON.
Pure Python — no DeepSpeed or PyTorch required.

Usage:
    python deepspeed_config_gen.py --stage 3 --params 7e9 --gpus 8 \
        --output ds_zero3.json
"""

import argparse
import json
import math


def recommend_bucket_size(n_params: float, n_gpus: int, stage: int) -> int:
    """
    Heuristic: bucket size = min(5e8, params/gpus/4).
    Smaller buckets overlap communication better; larger reduce kernel overhead.
    """
    return int(min(5e8, n_params / n_gpus / 4))


def generate_deepspeed_config(
    stage: int,
    n_params: float,
    n_gpus: int,
    train_batch_size: int,
    micro_batch_per_gpu: int,
    lr: float = 2e-4,
    warmup_steps: int = 100,
    total_steps: int = 10_000,
    offload_optimizer: bool = False,
    offload_param: bool = False,
    bf16: bool = True,
    grad_clip: float = 1.0,
) -> dict:
    """Returns a DeepSpeed config dict for the given ZeRO stage."""

    grad_accum = train_batch_size // (micro_batch_per_gpu * n_gpus)
    bucket = recommend_bucket_size(n_params, n_gpus, stage)

    config = {
        "train_batch_size": train_batch_size,
        "train_micro_batch_size_per_gpu": micro_batch_per_gpu,
        "gradient_accumulation_steps": grad_accum,
        "gradient_clipping": grad_clip,
        "steps_per_print": 50,
        "wall_clock_breakdown": False,
    }

    # Mixed precision
    if bf16:
        config["bf16"] = {"enabled": True}
    else:
        config["fp16"] = {
            "enabled": True,
            "loss_scale": 0,
            "loss_scale_window": 1000,
            "initial_scale_power": 16,
            "hysteresis": 2,
            "min_loss_scale": 1,
        }

    # ZeRO optimization
    zero_cfg: dict = {
        "stage": stage,
        "overlap_comm": True,
        "contiguous_gradients": True,
        "reduce_bucket_size": bucket,
    }

    if stage >= 1:
        zero_cfg["allgather_partitions"] = True
        zero_cfg["reduce_scatter"] = True
        zero_cfg["allgather_bucket_size"] = bucket

    if stage >= 2:
        zero_cfg["allgather_bucket_size"] = bucket

    if stage == 3:
        zero_cfg.update({
            "sub_group_size": int(1e9),
            "stage3_prefetch_bucket_size": bucket,
            "stage3_param_persistence_threshold": int(1e5),
            "stage3_gather_16bit_weights_on_model_save": True,
            "stage3_max_live_parameters": int(1e9),
            "stage3_max_reuse_distance": int(1e9),
        })

    if offload_optimizer:
        zero_cfg["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
    if offload_param and stage == 3:
        zero_cfg["offload_param"] = {"device": "cpu", "pin_memory": True}

    config["zero_optimization"] = zero_cfg

    # Optimizer
    config["optimizer"] = {
        "type": "AdamW",
        "params": {
            "lr": lr,
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
    }

    # Scheduler
    config["scheduler"] = {
        "type": "WarmupDecayLR",
        "params": {
            "warmup_min_lr": 0,
            "warmup_max_lr": lr,
            "warmup_num_steps": warmup_steps,
            "total_num_steps": total_steps,
        },
    }

    # Activation checkpointing
    if stage == 3:
        config["activation_checkpointing"] = {
            "partition_activations": True,
            "cpu_checkpointing": False,
            "contiguous_memory_optimization": True,
            "synchronize_checkpoint_boundary": False,
        }

    return config


def print_config_summary(cfg: dict, stage: int, n_params: float, n_gpus: int):
    print(f"\nDeepSpeed ZeRO-{stage} config summary")
    print(f"  Params:            {n_params/1e9:.1f}B")
    print(f"  GPUs:              {n_gpus}")
    print(f"  Batch size:        {cfg['train_batch_size']}")
    print(f"  Micro-batch/GPU:   {cfg['train_micro_batch_size_per_gpu']}")
    print(f"  Grad accum steps:  {cfg['gradient_accumulation_steps']}")
    has_offload = "offload_optimizer" in cfg.get("zero_optimization", {})
    print(f"  CPU offload:       {'yes' if has_offload else 'no'}")
    precision = "bf16" if "bf16" in cfg else "fp16"
    print(f"  Precision:         {precision}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--params", type=float, default=7e9)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--offload-optimizer", action="store_true")
    parser.add_argument("--output", type=str, default="ds_config.json")
    args = parser.parse_args()

    cfg = generate_deepspeed_config(
        stage=args.stage,
        n_params=args.params,
        n_gpus=args.gpus,
        train_batch_size=args.batch,
        micro_batch_per_gpu=args.micro_batch,
        lr=args.lr,
        offload_optimizer=args.offload_optimizer,
    )

    print_config_summary(cfg, args.stage, args.params, args.gpus)

    with open(args.output, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Config written to {args.output}")
```

---

### Distributed Training Cost Estimator

```python
"""
training_cost.py
Estimates wall-clock time and cost for a distributed training run.
Pure Python — no ML frameworks required.

Inputs: model size, cluster spec, tokens to train.
Output: time estimate, cost estimate, MFU (model FLOP utilization).

Usage:
    python training_cost.py --params 7e9 --tokens 1e12 \
        --gpus 32 --gpu-type h100 --spot
"""

import argparse
import math


# ── GPU hardware specs ────────────────────────────────────────────────────────
GPU_SPECS = {
    # name: (tflops_bf16, memory_gib, price_per_hr_on_demand, price_per_hr_spot)
    "a100_40":  (312,   40,  3.00,  1.00),
    "a100_80":  (312,   80,  4.00,  1.40),
    "h100_sxm": (989,   80,  8.00,  2.80),
    "h100_pcie":(756,   80,  6.00,  2.00),
    "h200":     (1979, 141, 12.00,  4.00),
    "a10g":     (125,   24,  1.00,  0.35),
    "rtx4090":  (165,   24,  0.50,  0.20),
}


def chinchilla_tokens(n_params: float) -> float:
    """
    Chinchilla-optimal token count: 20x parameters.
    (Hoffmann et al., 2022)
    """
    return 20 * n_params


def training_flops(n_params: float, n_tokens: float) -> float:
    """
    Approximate total FLOPs for training.
    Rule of thumb: 6 * params * tokens (forward + backward).
    """
    return 6 * n_params * n_tokens


def estimate_training(
    n_params: float,
    n_tokens: float,
    n_gpus: int,
    gpu_type: str,
    mfu: float = 0.40,
    spot: bool = False,
) -> dict:
    """
    Estimate wall-clock hours and cost.

    Args:
        n_params:  number of model parameters
        n_tokens:  number of training tokens
        n_gpus:    total number of GPUs in the cluster
        gpu_type:  key in GPU_SPECS
        mfu:       model FLOP utilization (0.0–1.0). 0.40 is typical for
                   well-tuned distributed training; 0.50+ is excellent.
        spot:      whether to use spot pricing
    """
    specs = GPU_SPECS.get(gpu_type)
    if specs is None:
        raise ValueError(f"Unknown GPU type: {gpu_type}. Choose from {list(GPU_SPECS)}")

    tflops_bf16, mem_gib, price_od, price_spot = specs
    price = price_spot if spot else price_od

    total_flops = training_flops(n_params, n_tokens)
    cluster_tflops = n_gpus * tflops_bf16 * mfu  # effective TFLOPS (accounting for MFU)
    cluster_flops_per_sec = cluster_tflops * 1e12

    wall_clock_sec   = total_flops / cluster_flops_per_sec
    wall_clock_hours = wall_clock_sec / 3600
    total_gpu_hours  = wall_clock_hours * n_gpus
    total_cost       = total_gpu_hours * price

    # Tokens per second
    tokens_per_sec_per_gpu = (cluster_flops_per_sec / n_gpus) / (6 * n_params)
    tokens_per_sec_total   = tokens_per_sec_per_gpu * n_gpus

    return {
        "total_flops":           total_flops,
        "wall_clock_hours":      wall_clock_hours,
        "wall_clock_days":       wall_clock_hours / 24,
        "total_gpu_hours":       total_gpu_hours,
        "total_cost_usd":        total_cost,
        "tokens_per_sec_total":  tokens_per_sec_total,
        "tokens_per_sec_per_gpu": tokens_per_sec_per_gpu,
        "gpu_type":              gpu_type,
        "n_gpus":                n_gpus,
        "mfu":                   mfu,
        "price_per_gpu_hr":      price,
        "spot":                  spot,
    }


def print_cost_report(r: dict, n_params: float, n_tokens: float):
    print(f"\n{'='*65}")
    print(f"Training Cost Estimate")
    print(f"  Model:         {n_params/1e9:.1f}B params")
    print(f"  Tokens:        {n_tokens/1e9:.0f}B ({n_tokens/chinchilla_tokens(n_params)*100:.0f}% of Chinchilla-optimal)")
    print(f"  Cluster:       {r['n_gpus']} x {r['gpu_type']} ({'spot' if r['spot'] else 'on-demand'} @ ${r['price_per_gpu_hr']:.2f}/hr)")
    print(f"  MFU:           {r['mfu']*100:.0f}%")
    print(f"{'='*65}")
    print(f"  Total FLOPs:        {r['total_flops']:.2e}")
    print(f"  Wall-clock time:    {r['wall_clock_hours']:.1f} hours ({r['wall_clock_days']:.1f} days)")
    print(f"  Total GPU-hours:    {r['total_gpu_hours']:,.0f}")
    print(f"  Estimated cost:     ${r['total_cost_usd']:,.0f}")
    print(f"  Tokens/sec (total): {r['tokens_per_sec_total']:,.0f}")
    print(f"  Tokens/sec/GPU:     {r['tokens_per_sec_per_gpu']:.1f}")
    print(f"{'='*65}\n")

    # Sensitivity analysis: MFU impact
    print("MFU sensitivity (same cluster and data):")
    print(f"  {'MFU':>6}  {'Hours':>10}  {'Cost':>12}")
    base = r['wall_clock_hours']
    base_cost = r['total_cost_usd']
    for mfu_test in [0.25, 0.35, 0.40, 0.45, 0.50, 0.55]:
        h = base * (r['mfu'] / mfu_test)
        c = base_cost * (r['mfu'] / mfu_test)
        marker = " <-- current" if abs(mfu_test - r['mfu']) < 0.01 else ""
        print(f"  {mfu_test*100:>5.0f}%  {h:>10.1f}  ${c:>10,.0f}{marker}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--params",   type=float, default=7e9)
    parser.add_argument("--tokens",   type=float, default=1e12)
    parser.add_argument("--gpus",     type=int,   default=32)
    parser.add_argument("--gpu-type", type=str,   default="h100_sxm")
    parser.add_argument("--mfu",      type=float, default=0.40)
    parser.add_argument("--spot",     action="store_true")
    args = parser.parse_args()

    result = estimate_training(
        n_params=args.params,
        n_tokens=args.tokens,
        n_gpus=args.gpus,
        gpu_type=args.gpu_type,
        mfu=args.mfu,
        spot=args.spot,
    )
    print_cost_report(result, args.params, args.tokens)

    # Compare GPU types at same cluster size
    print(f"Cross-GPU comparison ({args.gpus} GPUs, same MFU={args.mfu}):")
    print(f"  {'GPU':>14}  {'VRAM':>6}  {'Hours':>8}  {'Cost (OD)':>12}  {'Cost (Spot)':>12}")
    for gname, (tf, mem, pod, pspot) in GPU_SPECS.items():
        r_od   = estimate_training(args.params, args.tokens, args.gpus, gname, args.mfu, spot=False)
        r_spot = estimate_training(args.params, args.tokens, args.gpus, gname, args.mfu, spot=True)
        print(f"  {gname:>14}  {mem:>5}G  {r_od['wall_clock_hours']:>8.1f}  "
              f"${r_od['total_cost_usd']:>10,.0f}  ${r_spot['total_cost_usd']:>10,.0f}")
```

---

### DeepSpeed ZeRO Stage 3 Configuration

```json
{
  "train_batch_size": 32,
  "train_micro_batch_size_per_gpu": 2,
  "gradient_accumulation_steps": 4,
  "gradient_clipping": 1.0,

  "bf16": { "enabled": true },

  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1000000000,
    "reduce_bucket_size": "auto",
    "stage3_prefetch_bucket_size": "auto",
    "stage3_param_persistence_threshold": "auto",
    "stage3_gather_16bit_weights_on_model_save": true,

    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    },

    "offload_param": {
      "device": "none",
      "pin_memory": true
    }
  },

  "optimizer": {
    "type": "AdamW",
    "params": {
      "lr": 2e-4,
      "betas": [0.9, 0.95],
      "eps": 1e-8,
      "weight_decay": 0.01
    }
  },

  "scheduler": {
    "type": "WarmupDecayLR",
    "params": {
      "warmup_min_lr": 0,
      "warmup_max_lr": 2e-4,
      "warmup_num_steps": 100,
      "total_num_steps": 10000
    }
  },

  "activation_checkpointing": {
    "partition_activations": true,
    "cpu_checkpointing": false,
    "contiguous_memory_optimization": true,
    "number_checkpoints": 4,
    "synchronize_checkpoint_boundary": false,
    "profile": false
  },

  "wall_clock_breakdown": false
}
```

---

### Gradient Checkpointing: Activation Memory Tradeoff

```python
"""
gradient_checkpointing.py
Demonstrates gradient checkpointing in PyTorch and its memory/compute tradeoff.

Gradient checkpointing (activation recomputation) trades compute for memory:
instead of storing all intermediate activations, only checkpoint boundary
activations are kept; others are recomputed during backward from the nearest
checkpoint.

Memory saved: O(sqrt(L)) with optimal uniform checkpointing vs O(L)
Compute cost: ~33% extra FLOPs for one additional forward pass per segment.
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class TransformerBlock(nn.Module):
    """Minimal transformer block for demonstration."""

    def __init__(self, d_model: int = 1024, nhead: int = 8, dim_ff: int = 4096):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Linear(dim_ff, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.ln1(x + attn_out)
        x = self.ln2(x + self.ff(x))
        return x


class TransformerModel(nn.Module):
    def __init__(self, n_layers: int, d_model: int, use_gradient_checkpointing: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(d_model) for _ in range(n_layers)])
        self.use_gradient_checkpointing = use_gradient_checkpointing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            if self.use_gradient_checkpointing and self.training:
                # use_reentrant=False: recommended for PyTorch 2.0+
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


def measure_peak_memory(fn) -> float:
    """Measure peak GPU memory (GiB) used by fn()."""
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return peak / (1024 ** 3)


def compare_memory(n_layers: int = 24, d_model: int = 1024,
                   batch: int = 4, seq_len: int = 512):
    print(f"\nGradient Checkpointing Comparison")
    print(f"n_layers={n_layers}, d_model={d_model}, batch={batch}, seq_len={seq_len}")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def run(use_ckpt: bool):
        model = TransformerModel(n_layers, d_model, use_gradient_checkpointing=use_ckpt)
        model = model.to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.randn(batch, seq_len, d_model, device=device)
        y = model(x)
        loss = y.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        del model, optimizer, x, y, loss
        torch.cuda.empty_cache()

    mem_no_ckpt   = measure_peak_memory(lambda: run(False))
    mem_with_ckpt = measure_peak_memory(lambda: run(True))
    saving = (mem_no_ckpt - mem_with_ckpt) / mem_no_ckpt * 100

    print(f"Without checkpointing: {mem_no_ckpt:.2f} GiB")
    print(f"With checkpointing:    {mem_with_ckpt:.2f} GiB")
    print(f"Memory saving:         {saving:.1f}%")
    print(f"Compute overhead:      ~33% extra FLOPs")


if __name__ == "__main__":
    compare_memory()
```

---

### torchrun Launch Commands

```bash
# ── Single node, 8 GPUs ────────────────────────────────────────────────────────
torchrun \
  --nproc_per_node=8 \
  --master_addr=localhost \
  --master_port=29500 \
  train.py --mode fsdp

# ── Multi-node: 2 nodes x 8 GPUs = 16 GPUs total ─────────────────────────────
# On node 0 (master):
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 \
  --master_addr=10.0.0.1 --master_port=29500 train.py

# On node 1:
torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 \
  --master_addr=10.0.0.1 --master_port=29500 train.py

# ── With DeepSpeed ─────────────────────────────────────────────────────────────
deepspeed --num_gpus=8 train.py --deepspeed configs/ds_zero3.json

# ── HuggingFace Accelerate (recommended for most fine-tuning) ─────────────────
# First: accelerate config  (interactive setup)
accelerate launch --config_file accelerate_config.yaml --num_processes=8 train.py

# ── Elastic training for spot instances ───────────────────────────────────────
# Accept 1-4 nodes; restart up to 3 times on preemption
torchrun \
  --nnodes=1:4 \
  --nproc_per_node=8 \
  --max_restarts=3 \
  --rdzv_backend=c10d \
  --rdzv_endpoint=10.0.0.1:29400 \
  train_fault_tolerant.py

# ── Debugging environment variables ───────────────────────────────────────────
NCCL_DEBUG=WARN TORCH_DISTRIBUTED_DEBUG=INFO \
torchrun --nproc_per_node=8 train.py
# NCCL_P2P_DISABLE=1  -> disable P2P, diagnose NVLink issues
# NCCL_IB_DISABLE=1   -> disable InfiniBand, test on local Ethernet
```

---

### Practical FSDP via HuggingFace Accelerate

```python
"""
train_with_accelerate.py
Fine-tuning with Accelerate + FSDP. Accelerate handles distributed setup,
FSDP wrapping, mixed precision, and gradient accumulation.

accelerate_config.yaml (from `accelerate config`):
  distributed_type: FSDP
  fsdp_config:
    fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
    fsdp_backward_prefetch_policy: BACKWARD_PRE
    fsdp_forward_prefetch: true
    fsdp_offload_params: false
    fsdp_sharding_strategy: FULL_SHARD
    fsdp_state_dict_type: FULL_STATE_DICT
    fsdp_transformer_layer_cls_to_wrap: LlamaDecoderLayer
  mixed_precision: bf16
  num_machines: 1
  num_processes: 4

Run: accelerate launch train_with_accelerate.py
"""

import torch
from accelerate import Accelerator
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from torch.utils.data import DataLoader, TensorDataset


def main():
    accelerator = Accelerator(
        gradient_accumulation_steps=4,
        log_with="mlflow",
        project_dir="./logs",
    )

    model_name = "meta-llama/Llama-3.1-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        use_cache=False,       # required for gradient checkpointing
    )

    # Enable before prepare() wraps with FSDP
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=2e-4, weight_decay=0.01, betas=(0.9, 0.95)
    )

    n_samples, seq_len = 1000, 2048
    input_ids = torch.randint(0, tokenizer.vocab_size, (n_samples, seq_len))
    dataset   = TensorDataset(input_ids)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=100,
        num_training_steps=len(dataloader) * 3,
    )

    # prepare() wraps everything for distributed training
    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model, optimizer, dataloader, scheduler
    )

    model.train()
    for epoch in range(3):
        for step, (batch_input_ids,) in enumerate(dataloader):
            with accelerator.accumulate(model):
                outputs = model(input_ids=batch_input_ids, labels=batch_input_ids)
                loss = outputs.loss
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 50 == 0 and accelerator.is_main_process:
                print(f"Epoch {epoch} Step {step}: loss={loss.item():.4f}")

        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.save_pretrained(
                f"./checkpoints/epoch_{epoch}",
                save_function=accelerator.save,
            )


if __name__ == "__main__":
    main()
```

---

### QLoRA: 4-bit Base Model + LoRA for Memory-Efficient Fine-Tuning

```python
"""
qlora_finetuning.py
QLoRA: quantize base model to 4-bit NF4, add LoRA adapters, fine-tune on a
single GPU. A 7B model fits in under 10 GiB VRAM with this configuration.

Requirements:
    pip install transformers peft bitsandbytes accelerate datasets
"""

import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    BitsAndBytesConfig, TrainingArguments,
)
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset


# ── 1. Quantization config ────────────────────────────────────────────────────
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,       # nested quantization: saves ~0.4 bits/param extra
    bnb_4bit_quant_type="nf4",            # NormalFloat4: optimal for normally-distributed weights
    bnb_4bit_compute_dtype=torch.bfloat16, # dequantize to bf16 for actual matmuls
)

model_name = "meta-llama/Llama-3.1-8B"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto",                    # auto-places layers across available GPUs
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# ── 2. Prepare model for k-bit training ───────────────────────────────────────
# This enables gradient checkpointing and casts layer norms to fp32 (numerically stable)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

# ── 3. LoRA configuration ─────────────────────────────────────────────────────
lora_config = LoraConfig(
    r=16,                      # rank: larger = more capacity, more params
    lora_alpha=32,             # scaling = lora_alpha / r; alpha=32,r=16 -> scale=2
    target_modules=[           # which linear layers to adapt
        "q_proj", "k_proj", "v_proj", "o_proj",   # attention
        "gate_proj", "up_proj", "down_proj",       # FFN (SwiGLU)
    ],
    lora_dropout=0.05,
    bias="none",               # "none" = fastest; "all" = also adapt biases
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Typical output: trainable params: 83,886,080 || all params: 8,114,655,232 || trainable%: 1.03

# ── 4. Training arguments ─────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir="./checkpoints/qlora-llama-8b",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,         # effective batch = 2 * 8 = 16
    num_train_epochs=3,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    fp16=False,
    bf16=True,                             # use bf16 for compute (not fp16)
    logging_steps=10,
    save_steps=500,
    save_total_limit=3,
    dataloader_num_workers=4,
    remove_unused_columns=False,
    report_to="mlflow",
)

# ── 5. Dataset ────────────────────────────────────────────────────────────────
dataset = load_dataset("tatsu-lab/alpaca", split="train")

def format_prompt(example):
    if example.get("input"):
        return f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:\n{example['output']}"
    return f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"

# ── 6. SFT Trainer ────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=dataset,
    formatting_func=format_prompt,
    max_seq_length=2048,
    packing=True,       # pack multiple short examples into one sequence for efficiency
)

trainer.train()

# Save the LoRA adapter (not the full model — only ~250 MB for r=16)
trainer.model.save_pretrained("./checkpoints/qlora-adapter")
tokenizer.save_pretrained("./checkpoints/qlora-adapter")

# ── 7. Merge adapter back into base model for deployment ──────────────────────
# from peft import PeftModel
# base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
# merged = PeftModel.from_pretrained(base, "./checkpoints/qlora-adapter")
# merged = merged.merge_and_unload()
# merged.save_pretrained("./checkpoints/merged-model")
```

---

## Diagrams

![Parallelism Strategies: DP, TP, PP](../../assets/part7-parallelism-strategies.svg)

**Figure 7.5.1** — The three fundamental parallelism strategies shown side by side. Data Parallelism (left) replicates the full model and splits data across GPUs with gradient all-reduce. Tensor Parallelism (center) splits weight matrices within each layer across GPUs, requiring all-gather/reduce-scatter per layer and fast NVLink interconnect. Pipeline Parallelism (right) assigns consecutive layer groups to consecutive GPUs with a micro-batch wavefront; the shaded region shows the pipeline bubble (idle stages during warmup/drain).

---

![ZeRO Optimization Stages](../../assets/part7-zero-stages.svg)

**Figure 7.5.2** — ZeRO stages 0 through 3 as a progression of increasing sharding. Each column shows what is stored per GPU at that stage. Red/orange boxes indicate components stored fully (replicated across all GPUs); blue/green boxes indicate sharded components (only $\Phi/N$ per GPU). The bottom row shows concrete per-GPU memory for a 7B-parameter model on 8 GPUs.

---

## Best Practices & How to Improve

### 1. Choose the Right Parallelism for Your Workload

| Scenario | Recommended Strategy |
|----------|---------------------|
| Model fits on 1 GPU, large batch | DDP only |
| Model too large for 1 GPU, single node | FSDP (ZeRO-3) |
| Fine-tuning with LoRA/QLoRA | QLoRA + FSDP on a single or few GPUs |
| Pre-training 70B+ on many nodes | 3D: TP=8 within-node, PP=8 across nodes, DP for the rest |
| Ultra-long sequences (>32K tokens) | Add Sequence Parallelism (SP) to TP |
| Budget training on spot instances | FSDP + elastic torchrun, checkpoint every 200–500 steps |

**Decision rule:** Start with FSDP (`ShardingStrategy.FULL_SHARD`) on a single node with `gradient_checkpointing_enable()`. Only add Tensor Parallelism and Pipeline Parallelism when FSDP + single node is not enough throughput, or when you have multiple nodes and need Megatron-Core.

### 2. Mixed Precision: bf16 over fp16

On Ampere (A100) and Hopper (H100, H200) GPUs, always use bf16 instead of fp16:
- bf16 has the same dynamic range as fp32 (8 exponent bits) — no gradient overflow or underflow.
- bf16 does not require a GradScaler or loss scaling.
- bf16 TensorCore throughput is identical to fp16 on these GPUs.
- Exception: pre-Ampere GPUs (V100, T4) do not have bf16 hardware support; use fp16 with loss scaling.

### 3. Gradient Checkpointing: Always Enable for Fine-Tuning

For fine-tuning (vs. inference), the extra 33% compute is almost always worth the memory savings:
- It lets you double or triple batch size, leading to better gradient estimates.
- For long sequences (8K+), activation memory savings exceed model state savings.
- Enable at the block level (not at individual op level) for the best tradeoff.
- In PyTorch 2.0+, use `use_reentrant=False` to avoid reentrant autograd issues.

### 4. FSDP2 vs DeepSpeed ZeRO

| Aspect | FSDP2 (PyTorch 2.x) | DeepSpeed ZeRO-3 |
|--------|--------------------|--------------------|
| Maintenance | First-party PyTorch | Microsoft (active) |
| HuggingFace Accelerate | Native | Native |
| CPU Offload | Yes | Yes (ZeRO-Offload) |
| NVMe Offload | Limited | Yes (ZeRO-Infinity) |
| torch.compile | Good (2.2+) | Limited |
| Config complexity | Low (Python API) | High (JSON) |

**Recommendation:** FSDP2 via Accelerate for most fine-tuning; DeepSpeed ZeRO-3 for extreme memory pressure or when NVMe offload is needed.

### 5. Cost-Efficient Training on Cloud Spot Instances

Spot/preemptible instances (AWS P4/P5 spot, GCP A3 preemptible, Azure spot) are 60–90% cheaper than on-demand. Requirements:

- **Checkpoint frequently:** every 200–500 steps using async checkpointing.
- **Use elastic training:** `torchrun --nnodes=1:N` with `c10d` rendezvous allows nodes to leave/rejoin.
- **Spot reclamation handling:** AWS gives 2 minutes warning. Set a SIGTERM handler that saves a checkpoint and cleanly exits.
- **Cost estimate:** 7B fine-tune on 4xA100 80GB spot (~$6/hr) for 8–12 hours = $48–72, vs. $160–240 on-demand.

### 6. Reducing Training Cost with QLoRA

QLoRA (4-bit base + LoRA) is the dominant cost-reduction approach for fine-tuning under 70B parameters:
- 4-bit NF4 quantization cuts base weight memory from 2 bytes to 0.5 bytes per param.
- LoRA rank 16 adds only ~1% trainable parameters for a 7B model.
- A 7B model fits in 24 GiB VRAM with batch size 4 and seq_len 2048 — a single RTX 4090 at ~$0.30/hr spot.
- Quality tradeoff: QLoRA is within 1–3% of full fine-tune quality on most instruction-tuning tasks.

### 7. Profiling and Finding Bottlenecks

Profile before scaling:

```python
with torch.profiler.profile(
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=2),
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./profiler_logs"),
    record_shapes=True,
    with_stack=True,
    profile_memory=True,
) as prof:
    for step, batch in enumerate(dataloader):
        train_step(batch)
        prof.step()
        if step >= 10:
            break
```

Bottleneck signals:
- **GPU utilization < 80%:** data loading bottleneck. Increase `num_workers`, `pin_memory=True`, `prefetch_factor=4`.
- **Large NCCL time:** bandwidth-bound. Consider gradient compression or increasing batch size.
- **Memory spikes at specific layers:** large intermediate activations. Add selective checkpointing at those layers.

### 8. 3D Parallelism for Pre-Training Scale

Use 3D parallelism when pre-training or full fine-tuning beyond 70B parameters:

Typical configuration for Llama-3 70B on 512 GPUs (64 nodes, 8 GPUs each):
- **TP = 8** (within each 8-GPU node, NVLink)
- **PP = 8** (across 8 node groups, InfiniBand)
- **DP = 8** (8 copies of the TP+PP model)

Use Megatron-Core or TorchTitan for this configuration — plain FSDP does not natively compose TP+PP+DP.

### 9. Gradient Clipping: Essential for Stability

Always clip gradient norm, especially during the first 1000 steps and during any loss spike recovery:

```python
# After loss.backward(), before optimizer.step():
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# With FSDP: clip_grad_norm_ is patched to operate on sharded grads correctly.
# With Accelerate:
accelerator.clip_grad_norm_(model.parameters(), 1.0)
```

**Tuning guidance:**
- `max_norm=1.0` is a safe default for LLM pre-training and supervised fine-tuning.
- For LoRA: tighten to `0.3–0.5` — adapters can produce large gradient norms.
- If loss spikes, log `grad_norm` at every step. A norm spike (>10x average) precedes most divergence events by 1–3 steps.
- For bf16 training without a GradScaler, under/overflow is rare but monitor it.

### 10. Checkpoint Frequency and Async Checkpointing

**Checkpoint frequency trade-off:** saving every 200 steps costs ~5 minutes of training time per checkpoint for a 70B model. Skipping too many steps means re-training 4–8 hours on preemption.

Recommendations:
- **Fine-tuning (cheap):** checkpoint every 100–200 steps.
- **Pre-training on spot:** checkpoint every 200–500 steps with async I/O.
- **Pre-training on reserved:** checkpoint every 1000–2000 steps to a fast NFS/S3.

Use **async checkpointing** to avoid training stalls:

```python
# PyTorch 2.1+ async checkpoint with FSDP:
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint import async_save

state_dict, optimizer_state = get_state_dict(model, optimizer)
# async_save returns immediately; training continues
future = async_save(
    {"model": state_dict, "optimizer": optimizer_state},
    checkpoint_id=f"checkpoints/step_{step}",
)
# Wait before overwriting a previous checkpoint:
if prev_future is not None:
    prev_future.result()
```

### 11. NVLink vs InfiniBand: When Each Matters

| Interconnect | Bandwidth | Latency | Use case |
|---|---|---|---|
| NVLink 4.0 (H100) | 900 GB/s bidirectional | ~1 µs | Tensor Parallelism, FSDP within node |
| NVSwitch fabric (NVL72) | 1.8 TB/s all-to-all | ~2 µs | TP across full 72-GPU rack |
| InfiniBand NDR (400 Gbps) | 50 GB/s per port | ~2 µs | PP and DP across nodes |
| InfiniBand HDR (200 Gbps) | 25 GB/s per port | ~2 µs | DP across nodes, slower PP |
| 100 GbE Ethernet | 12.5 GB/s | ~10 µs | DP only; avoid for TP/PP |

**Rules of thumb:**
- Tensor Parallelism requires NVLink: TP degree must equal GPUs per node (8 for H100 SXM).
- Pipeline Parallelism across nodes works on InfiniBand NDR with small activation sizes (stage boundary tensors).
- Data Parallelism over 100 GbE is feasible with large micro-batches where compute time >> communication time.
- ZeRO-3 all-gather is latency-sensitive: prefer InfiniBand over Ethernet for clusters >16 GPUs.

### 12. Learning Rate Scheduling for Distributed Training

Effective batch size scales with the number of GPUs. A standard recipe for adapting LR:

**Linear scaling rule** (Goyal et al., 2017): when you multiply batch size by $k$, multiply LR by $\sqrt{k}$ (square root scaling is more stable for LLMs than linear scaling):

$$\text{LR}_{\text{distributed}} = \text{LR}_{\text{single}} \times \sqrt{\frac{B_{\text{effective}}}{B_{\text{single}}}}$$

For a 7B fine-tune: if single-GPU LR is $2\times10^{-4}$ at batch 4, and you scale to 32 GPUs with batch 4 each (effective batch 128), the scaled LR is $2\times10^{-4} \times \sqrt{32} \approx 1.1\times10^{-3}$.

**Warmup:** scale warmup steps proportionally — if 100 warmup steps at batch 4, use ~800 warmup steps at batch 128 (keeps warmup tokens constant).

**Cooldown:** cosine decay with a final LR of 10% of peak (`min_lr = 0.1 * max_lr`) outperforms linear decay in most LLM training runs.

---

## Common Pitfalls & Debugging

### Pitfall 1: OOM Despite ZeRO-3

**Symptom:** CUDA OOM on the first or second batch even after enabling ZeRO Stage 3.

**Diagnosis:** Model state memory (sharded) is not the culprit — activation memory is. With ZeRO-3 on 8 GPUs a 7B model's state shrinks to ~14 GiB, but a micro-batch of 4 at seq_len=4096 produces ~20 GiB of activations per GPU.

**Fix:**
1. Enable gradient checkpointing immediately: `model.gradient_checkpointing_enable()`.
2. Reduce `max_seq_len` to 2048 and micro-batch to 1.
3. Add sequence length bucketing to avoid padding waste.
4. If still OOM: add `offload_param: {device: cpu}` in DeepSpeed or use CPU offload in FSDP.
5. Last resort: ZeRO-Infinity (NVMe offload) via DeepSpeed for models too large even for CPU DRAM.

---

### Pitfall 2: NCCL Hang on Multi-Node Training

**Symptom:** Training appears to start but hangs indefinitely, typically right after `dist.init_process_group()` or during the first all-reduce.

**Diagnosis:** Network connectivity or NCCL configuration.

```bash
# Diagnostic steps:
# 1. Test basic connectivity
ping <other_node_ip>
# 2. Test NCCL directly
NCCL_DEBUG=INFO python -c "
import torch.distributed as dist
dist.init_process_group('nccl')
import torch; t = torch.ones(1).cuda()
dist.all_reduce(t)
print('all_reduce OK, value:', t.item())
"
# 3. Check which interface NCCL chose
NCCL_DEBUG=WARN NCCL_DEBUG_SUBSYS=INIT python -c "..."
```

**Fix:**
- `NCCL_SOCKET_IFNAME=eth0` — force NCCL to use a specific interface (avoid Docker's docker0 bridge).
- `NCCL_IB_DISABLE=1` — disable InfiniBand if IB is misconfigured; fall back to Ethernet.
- Open firewall for NCCL port range (default 29400–29500 + ephemeral ports).
- On AWS: ensure instances are in the same placement group and security group allows all inbound/outbound on the cluster's VPC.

---

### Pitfall 3: Gradient Explosion (Loss NaN or Inf)

**Symptom:** Loss jumps to NaN or a very large number after several thousand steps, or `grad_norm` spikes to 100+.

**Diagnosis:** Log `grad_norm` every step to catch the spike before the NaN:
```python
grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float('inf'))
# Log grad_norm. If it consistently exceeds 10x its median, divergence is imminent.
```

**Fix:**
- Lower `max_norm` from 1.0 to 0.5 and observe whether grad_norm spikes disappear.
- With bf16: ensure gradient accumulation reduces in fp32 (`reduce_dtype=torch.float32`).
- With fp16: verify `GradScaler` is active and `loss_scale` is not growing unbounded.
- For LoRA: `lora_alpha` controls effective scaling. Halving `lora_alpha` or doubling `r` to keep the ratio can stabilize training.
- Increase warmup steps — many divergence events happen in the first 500 steps when weights are far from their trained initialization.

---

### Pitfall 4: Slow All-Reduce (Network Bottleneck)

**Symptom:** GPU utilization is 30–50%, profiler shows large NCCL all-reduce kernels dominating iteration time.

**Diagnosis:**
```bash
# Check GPU utilization vs. communication time
nvidia-smi dmon -s u  # utilization stream
NCCL_DEBUG=WARN python train.py  # logs comm bytes and latency
```

**Fix:**
- **Increase effective batch size** so compute time >> communication time (target R = compute/comm > 5).
- **Gradient compression:** enable ZeRO++ quantized gradients (int8 before all-reduce), saving ~4x bandwidth.
- **Overlap communication and computation:** `torch.distributed.launch` with `--no-python` is deprecated; ensure `find_unused_parameters=False` in DDP.
- **Hierarchical all-reduce:** intra-node NVLink first, then inter-node IB. DeepSpeed ZeRO++ does this automatically.
- **Bucket size tuning:** in DDP, increase `bucket_cap_mb` (default 25 MB) to 200–500 MB to batch more gradients before triggering all-reduce.

---

### Pitfall 5: Numerical Instability with FP16

**Symptom:** Training is fine with fp32 or bf16 but diverges with fp16. Loss oscillates or NaNs appear.

**Diagnosis:** FP16 has a much smaller dynamic range (max ~65,504 vs. fp32's ~3.4e38). Gradient underflow (flush-to-zero for values below ~6e-8) or overflow (above 65504) causes NaN.

**Fix:**
1. **Switch to bf16** — it has fp32's exponent range with less mantissa precision. On A100/H100 this is always preferable.
2. If fp16 is required (V100, T4): use `torch.cuda.amp.GradScaler` with `init_scale=2**16` and `growth_interval=2000`.
3. Monitor `scaler.get_scale()` — if it continuously halves and never recovers, the loss scale is too aggressive. Set `min_loss_scale=1` and monitor.
4. Cast layer norms to fp32 explicitly: some models are sensitive to fp16 layer-norm intermediate values.

---

### Pitfall 6: Pipeline Stall (Bubble Too Large)

**Symptom:** GPU utilization during pipeline-parallel training is 40–60% rather than 80%+.

**Diagnosis:** Compute the bubble fraction with the pipeline calculator:
```python
from pipeline_bubble import bubble_fraction
b = bubble_fraction(p=8, m=4)  # 43% — terrible
```

**Fix:**
- Increase micro-batch count. For 8 pipeline stages: need $m \geq 133$ micro-batches for <5% bubble.
- If large $m$ causes memory pressure: use gradient checkpointing at stage boundaries to reduce activation buffering.
- Switch to interleaved 1F1B schedule: halves the bubble without changing total micro-batch count.
- For Megatron-Core: set `--num-micro-batches` and `--pipeline-model-parallel-size` together.

---

### Pitfall 7: FSDP + torch.compile Graph Break

**Symptom:** `torch.compile` runs but generates many graph breaks (seen in `TORCH_LOGS=graph_breaks`), degrading performance vs. eager mode.

**Diagnosis:**
```bash
TORCH_LOGS=graph_breaks python train.py 2>&1 | head -50
```

**Fix:**
- Upgrade to PyTorch 2.3+ with FSDP2 — it has first-class `torch.compile` support.
- Use `torch.compile(model, fullgraph=False)` initially to confirm functional correctness.
- Wrap the forward pass rather than the full model: `compiled_forward = torch.compile(model.forward)`.
- Avoid Python control flow inside the model that depends on tensor values (breaks tracing).
- For FSDP2: use `model = FSDP2(compiled_model)` — compile before wrapping.

---

### Pitfall 8: Stale / Corrupt Checkpoint Recovery

**Symptom:** Training resumes from checkpoint but immediately diverges, or checkpoint load fails with shape mismatch.

**Diagnosis:** Checkpoint was saved mid-step (not at optimizer step boundary), or FSDP sharding configuration changed between save and load.

**Fix:**
- Always save checkpoints after `optimizer.step()` and `scheduler.step()`, never inside `with accelerator.accumulate(model)`.
- For FSDP: use `SHARDED_STATE_DICT` for fault tolerance (each rank saves its own shard), and `FULL_STATE_DICT` only for final model export.
- Verify checkpoint integrity: load and run one forward pass before full resumption.
- Store both model and optimizer state in every checkpoint — resuming without optimizer state causes warmup-like LR spikes.
- Keep the two most recent checkpoints and never overwrite until a third is written (rolling N=2 backups).

---

### Pitfall 9: Data Loading Bottleneck Masking as Compute Bottleneck

**Symptom:** Profiler shows low GPU utilization; NCCL and matmul kernels are fast, but there are long gaps between iterations.

**Diagnosis:**
```python
# Profile just the data loader:
import time
for i, batch in enumerate(dataloader):
    if i == 0: t0 = time.time()
    if i == 10:
        print(f"10 batches in {time.time()-t0:.2f}s = {(time.time()-t0)/10*1000:.0f}ms/batch")
        break
```

**Fix:**
- Set `num_workers=4–8` per GPU (not per process — per GPU).
- Set `pin_memory=True` for faster CPU→GPU transfer.
- Set `prefetch_factor=4` so batches are prepared ahead of the GPU.
- For tokenized data: pre-tokenize and save as `arrow`/`parquet` with memory-map access (HuggingFace datasets).
- For streaming: use `DataLoader` with `persistent_workers=True` to avoid respawning worker processes.

---

## 2026 State of the Art

> Numbers and tool versions below are snapshots as of mid-2026.

**FSDP2 and PyTorch 2.4+:**
PyTorch 2.4 ships FSDP2 with a redesigned `DTensor`-based sharding model and a cleaner `DeviceMesh` API. `torch.compile` with FSDP2 is fully stable, enabling complete graph capture and Inductor kernel fusion across FSDP sharding boundaries — delivering 5–15% additional throughput vs. eager mode. The new `fully_shard()` functional API replaces the class-based FSDP wrapper, making composition with TP and PP much cleaner.

**Megatron-LM 3D Parallelism (Megatron-Core 0.7+):**
Megatron-Core is the reference implementation for 3D (TP + PP + DP) and 4D (+ SP) parallelism. Used in training Llama 3 (Meta), Mistral, NVIDIA Nemotron, and most frontier models above 70B. Key features in the 2025–2026 releases:
- **Context parallelism** (CP) as a 4th dimension: distributes the sequence dimension across ranks within a TP group.
- **Overlap all-reduce with compute** via async tensor parallelism, achieving near-zero TP communication overhead on NVLink-connected nodes.
- **FP8 training** integration with Transformer Engine, delivering up to 2x throughput vs. bf16 on H100 with the same convergence.

**Ulysses Sequence Parallelism (DeepSpeed Ulysses):**
DeepSpeed Ulysses (Microsoft, 2024) is an alternative to Ring Attention for sequence parallelism. Instead of a ring-based KV exchange, Ulysses transposes the (batch, heads) and (batch, seq_len) dimensions across SP ranks using all-to-all collectives. Key properties:
- All-to-all communication complexity: $O(bsh/N_{sp})$ — less communication per layer than Ring Attention for small $N_{sp}$.
- Works with any attention implementation (including Flash Attention) without modifying the attention kernel.
- Best for $N_{sp} \leq 8$ (within a NVLink node); Ring Attention scales better beyond.
- **Ulysses + Ring hybrid:** partition heads with Ulysses intra-node, sequence blocks with Ring inter-node — the dominant recipe for training on 128K+ sequences at scale.

**Ring-Allreduce vs. Tree-Allreduce:**

| Algorithm | Latency | Bandwidth efficiency | Best for |
|---|---|---|---|
| **Ring-Allreduce** (Baidu 2017) | $O(N)$ steps | $\frac{2(N-1)}{N} \to 2$ (optimal) | Large payloads, flat topologies |
| **Tree-Allreduce** (binary tree) | $O(\log N)$ steps | Sub-optimal (root is bottleneck) | Low-latency, small payloads |
| **Recursive halving-doubling** | $O(\log N)$ steps | Near-optimal | Both latency and bandwidth |
| **Hierarchical** (Intra+Inter) | $O(\log N_{\text{inter}})$ | Near-optimal per level | Multi-rack topologies |

In practice, NCCL uses **ring-allreduce** for large tensors (bandwidth-optimal) and **recursive halving-doubling** for small tensors (latency-optimal), switching automatically based on message size. For LLM gradient sync (tens of GB), ring is almost always used. ZeRO++ adds a **hierarchical** variant: NVLink ring within a node, IB ring across nodes.

**H100 NVLink 4.0 — 900 GB/s:**
H100 SXM features NVLink 4.0 with **18 NVLink lanes per GPU**, providing **900 GB/s bidirectional bandwidth** to other GPUs in the same NVSwitch fabric. For comparison:
- H100 NVLink 4.0: 900 GB/s
- A100 NVLink 3.0: 600 GB/s
- InfiniBand NDR (2-port): 100 GB/s

This means TP=8 all-gathers of 1 GB tensors complete in ~1.1 ms on NVLink vs. ~80 ms on InfiniBand — making intra-node TP essentially free on H100 NVLink.

**FP8 Training (NVIDIA Transformer Engine):**
Transformer Engine (TE) enables end-to-end FP8 training on H100 and H200. FP8 has two formats:
- **E4M3** (4 exponent, 3 mantissa bits): for forward pass weights and activations — higher precision.
- **E5M2** (5 exponent, 2 mantissa bits): for backward pass gradients — larger range.

TE uses per-tensor dynamic scaling (similar to fp16 loss scaling) and delayed scaling (scale factors updated every N steps). Achieved throughput on H100:
- bf16 matmul: ~989 TFLOPS (TensorCore)
- fp8 matmul: ~1979 TFLOPS (2x bf16)

In practice, FP8 training achieves 1.3–1.6x end-to-end throughput over bf16 due to non-matmul ops remaining in bf16/fp32. Convergence quality is within 0.1–0.5% of bf16 for models above 7B parameters.

Example Accelerate config for FP8:
```yaml
# accelerate_config.yaml
fp8_config:
  backend: msamp  # or te (Transformer Engine)
  opt_level: O2
  use_autocast_during_eval: true
```

**ZeRO++ (DeepSpeed):**
ZeRO++ reduces communication overhead by quantizing gradients (to int8/int4) before all-reduce and using hierarchical all-reduce (intra-node NVLink first, then inter-node IB). Reported communication savings: 4x for the gradient all-reduce step. Valuable for cross-region or cross-datacenter distributed training.

**Context Parallelism for 1M+ Token Sequences:**
Ring Attention variants (Ring Flash Attention, StripedAttention) shard the sequence dimension so each GPU handles a contiguous chunk and exchanges KV blocks in a ring. As of 2026, 1M-token training runs are feasible on 64-GPU clusters with Ring Flash Attention and gradient checkpointing.

**Flash Attention 3 (H100-optimized):**
Flash Attention 3 achieves over 75% of H100 theoretical FLOPs (560+ TFLOPS for fp8 attention) via asynchronous warp specialization for the Hopper architecture. It is now the default attention kernel in Megatron-Core, vLLM, and most serious training frameworks.

**H100 / H200 / GB200 NVLink Fabric:**
NVIDIA's NVLink Switch System (NVL72 rack in the GB200 architecture) provides 1.8 TB/s all-to-all bandwidth across 72 Grace Blackwell GPUs. This makes the entire rack behave like a single logical device, effectively removing the InfiniBand bottleneck for TP and PP communication within the rack.

**Training-as-a-Service:**
Managed distributed training services (AWS SageMaker HyperPod, Google Vertex AI Training, Together AI, Fireworks.ai) abstract away cluster management, spot instance handling, and checkpointing. For enterprise fine-tuning under 70B parameters, these services are often more cost-effective than self-managed GPU clusters.

**PEFT Evolution:**
GaLore (Gradient Low-Rank Projection) offers LoRA-like memory reduction for optimizer states without changing the inference graph — useful when full-weight fine-tune quality is required. DoRA (Weight-Decomposed Low-Rank Adaptation) improves LoRA expressiveness by decomposing weights into magnitude and direction.

---

## Hands-On Exercise

### Exercise 1: ZeRO Memory Planning (Pure Python, no GPU needed)

**Goal:** Use the `memory_calculator.py` script to plan a training run before you request GPU resources.

**Steps:**

1. Run the calculator for a Llama-3 8B model (params=8e9, layers=32, hidden=4096):
```bash
python memory_calculator.py \
  --params 8e9 --layers 32 --hidden 4096 \
  --gpus 8 --seq-len 2048 --batch 2
```

2. Fill in the table (expected output from the script):

| Stage | Model state | Activations | Total (8 GPUs) |
|---|---|---|---|
| ZeRO-0 | ? GiB | ? GiB | ? GiB |
| ZeRO-1 | ? GiB | ? GiB | ? GiB |
| ZeRO-2 | ? GiB | ? GiB | ? GiB |
| ZeRO-3 | ? GiB | ? GiB | ? GiB |

3. Re-run with `--grad-checkpoint`. How much does activation memory shrink?

4. Find the minimum GPU count per stage for seq_len=4096, batch=2 to fit in 80 GiB. At what stage does a single H100 80GB suffice?

5. Use the `training_cost.py` script to estimate cost:
```bash
python training_cost.py \
  --params 8e9 --tokens 8e10 \   # ~1 epoch on 80B tokens
  --gpus 8 --gpu-type h100_sxm --spot
```

**Expected insight:** ZeRO-3 on 8× H100 80GB brings the 8B model's state to ~14 GiB, with activations dominating at seq_len=4096 with large batches. Gradient checkpointing is almost always necessary at long sequences.

---

### Exercise 2: Train a Small Model with FSDP on Multiple GPUs

**Goal:** Observe FSDP memory savings vs. DDP with a real model and actual GPU measurements.

**Prerequisites:** 2+ GPUs with CUDA, PyTorch 2.1+, transformers, accelerate installed.

**Setup:**
```bash
pip install torch transformers accelerate datasets
# Configure accelerate for FSDP:
accelerate config  # choose "FSDP", "FULL_SHARD", "LlamaDecoderLayer" or "GPT2Block"
```

**Step 1 — Baseline with DDP:**
```python
# train_ddp.py
import torch, time
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoConfig

dist.init_process_group("nccl")
rank = dist.get_rank()
torch.cuda.set_device(rank)

config = AutoConfig.from_pretrained("gpt2-medium")   # 355M params
model = AutoModelForCausalLM.from_config(config).to(rank)
model = DDP(model, device_ids=[rank])

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
x = torch.randint(0, 50257, (4, 1024), device=rank)

torch.cuda.reset_peak_memory_stats()
for step in range(5):
    t0 = time.time()
    out = model(x, labels=x)
    out.loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if rank == 0:
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"DDP  step {step}: loss={out.loss.item():.3f}  peak_mem={peak:.2f}GB  {time.time()-t0:.2f}s")

dist.destroy_process_group()
```

**Step 2 — FSDP with same model:**
Change the wrapping:
```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
model = FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=rank)
# Rest of training loop identical
```

**Step 3 — Measure and compare:**
Record `torch.cuda.max_memory_allocated()` after 5 steps for both modes. Expected outcome:
- DDP: full model + gradients + optimizer state on each GPU.
- FSDP: $\approx 1/N$ of model state per GPU; observe the reduction.

**Step 4 — Scale batch size:**
Increase batch from 4 to 8, 16, 32 in FSDP mode until OOM. This shows the memory headroom FSDP provides over DDP.

**Step 5 — Enable gradient checkpointing:**
Before `FSDP()` wrapping:
```python
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
```
Observe additional memory savings and note the throughput (steps/sec) reduction.

**What to record:**
- Peak GPU memory: DDP vs. FSDP vs. FSDP+ckpt
- Throughput (tokens/sec)
- Maximum feasible batch size per configuration

---

### Exercise 3: Pipeline Bubble Analysis

**Goal:** Understand how micro-batch count affects pipeline efficiency.

```bash
# Run the pipeline_bubble.py calculator
python pipeline_bubble.py --stages 4 --microbatches 4
python pipeline_bubble.py --stages 4 --microbatches 57
python pipeline_bubble.py --stages 8 --microbatches 16
python pipeline_bubble.py --stages 8 --microbatches 133
```

Answer these questions:
1. For 8 pipeline stages, how many micro-batches are needed to get below 5% bubble?
2. If each micro-batch uses 4 GB of memory at stage boundaries, what total memory is needed for the optimal $m$?
3. What does interleaved 1F1B (`--virtual-stages 2`) do to the bubble fraction vs. standard?

---

### Exercise 4: Gradient Checkpointing Memory/Compute Tradeoff

Run `gradient_checkpointing.py` with the following configurations and record results:

```bash
# Requires CUDA GPU
python gradient_checkpointing.py  # default: 24 layers, hidden=1024, batch=4, seq=512
```

Manually vary the parameters by editing the `compare_memory()` call:
- n_layers: 12, 24, 48
- batch: 1, 2, 4, 8
- seq_len: 256, 512, 1024

Build a table:

| n_layers | batch | seq_len | No-ckpt (GiB) | With-ckpt (GiB) | Saving % |
|---|---|---|---|---|---|
| 12 | 4 | 512 | | | |
| 24 | 4 | 512 | | | |
| 48 | 4 | 512 | | | |
| 24 | 8 | 512 | | | |
| 24 | 4 | 1024 | | | |

**Expected insight:** Memory savings from checkpointing scale with depth (more layers = more savings) but are less dramatic for batch size increases. Activation memory scales linearly with batch and sequence length — checkpointing helps most at large seq_len.

---

### Exercise 5: DeepSpeed Config Tuning

Use `deepspeed_config_gen.py` to generate configs for different scenarios and compare expected memory:

```bash
# Fine-tune 7B on 4 GPUs, Stage 2
python deepspeed_config_gen.py --stage 2 --params 7e9 --gpus 4 \
  --batch 16 --micro-batch 2 --output ds_stage2.json

# Fine-tune 7B on 4 GPUs, Stage 3 + CPU offload
python deepspeed_config_gen.py --stage 3 --params 7e9 --gpus 4 \
  --batch 16 --micro-batch 1 --offload-optimizer --output ds_stage3_offload.json

# Pre-train 70B on 64 GPUs, Stage 3
python deepspeed_config_gen.py --stage 3 --params 70e9 --gpus 64 \
  --batch 512 --micro-batch 2 --output ds_70b.json
```

Cross-reference the generated configs with the memory calculator to verify the math holds.

---

## Further Reading

**Foundational Papers**

- Rajbhandari et al., "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models," SC 2020. [https://arxiv.org/abs/1910.02054](https://arxiv.org/abs/1910.02054) — The original ZeRO paper introducing stages 1/2/3 and the memory formulas used in this section.
- Narayanan et al., "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM," SC 2021. [https://arxiv.org/abs/2104.04473](https://arxiv.org/abs/2104.04473) — 3D parallelism (TP+PP+DP) and the interleaved 1F1B pipeline schedule.
- Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism," arXiv 2019. [https://arxiv.org/abs/1909.08053](https://arxiv.org/abs/1909.08053) — Column/row-parallel tensor parallelism for transformer layers.
- Huang et al., "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism," NeurIPS 2019. [https://arxiv.org/abs/1811.06965](https://arxiv.org/abs/1811.06965) — Pipeline parallelism with micro-batches; source of the bubble fraction formula.

**Memory Efficiency**

- Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs," NeurIPS 2023. [https://arxiv.org/abs/2305.14314](https://arxiv.org/abs/2305.14314) — 4-bit NF4 quantization + LoRA.
- Rajbhandari et al., "ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning," SC 2021. [https://arxiv.org/abs/2104.07857](https://arxiv.org/abs/2104.07857) — CPU/NVMe offload for optimizer states and parameters.
- Zhao et al., "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel," VLDB 2023. [https://arxiv.org/abs/2304.11277](https://arxiv.org/abs/2304.11277) — PyTorch's ZeRO-3 implementation; design choices and benchmarks.

**Attention and Communication**

- Dao et al., "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning," ICLR 2024. [https://arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691) — IO-aware tiled attention, the backbone of efficient training.
- Liu et al., "Ring Attention with Blockwise Transformers for Near-Infinite Context," ICML 2023. [https://arxiv.org/abs/2310.01889](https://arxiv.org/abs/2310.01889) — Ring-based sequence parallelism for million-token contexts.
- Fang et al., "DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models," arXiv 2023. [https://arxiv.org/abs/2309.14509](https://arxiv.org/abs/2309.14509) — All-to-all based sequence parallelism.
- Korthikanti et al., "Reducing Activation Recomputation in Large Transformer Models," MLSys 2023. [https://arxiv.org/abs/2205.05198](https://arxiv.org/abs/2205.05198) — Selective activation recomputation and sequence parallelism in Megatron.

**FP8 and Low-Precision**

- NVIDIA Transformer Engine documentation: [https://docs.nvidia.com/deeplearning/transformer-engine/](https://docs.nvidia.com/deeplearning/transformer-engine/) — FP8 mixed precision training on Hopper GPUs.
- Micikevicius et al., "FP8 Formats for Deep Learning," arXiv 2022. [https://arxiv.org/abs/2209.05433](https://arxiv.org/abs/2209.05433) — E4M3/E5M2 formats, scaling strategies.

**Systems and Frameworks**

- Li et al., "TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training," arXiv 2024. [https://arxiv.org/abs/2410.06511](https://arxiv.org/abs/2410.06511) — PyTorch-native 4D parallelism for LLM pretraining.
- Dean et al., "Large Scale Distributed Deep Networks," NeurIPS 2012. [https://papers.nips.cc/paper/2012/hash/6aca97005c68f1206823815f66102863-Abstract.html](https://papers.nips.cc/paper/2012/hash/6aca97005c68f1206823815f66102863-Abstract.html) — The original DistBelief; historical context for parameter-server model.

---

## Related Topics

**Within Part 7 — Production LLMOps:**
- [§7.1 Inference Optimization](01-inference-optimization.md) — the serving stack that trained models deploy to; tensor parallelism and continuous batching for inference
- [§7.2 Deployment Patterns](02-deployment-patterns.md) — canary deployments and rollout strategies for newly trained model versions
- [§7.3 Observability & Monitoring](03-observability-monitoring.md) — monitoring training runs: loss curves, grad norm, MFU dashboards
- [§7.4 MLOps Fundamentals](04-mlops-fundamentals.md) — CI/CD pipelines that trigger and orchestrate distributed training jobs
- [§7.6 LLM Gateways & Rate Limiting](06-llm-gateways-proxies-rate-limiting.md) — serving the trained model behind a gateway
- [§7.8 Cost Optimization](08-cost-optimization.md) — spot instance strategies and cost modeling that feed into the training cost estimator

**Training and Model Foundations:**
- [§5.1 Pre-Training](../part-5-training-alignment/01-pretraining-scaling-laws.md) — the full pre-training pipeline that uses 3D/4D parallelism
- [§5.2 Fine-Tuning](../part-5-training-alignment/03-supervised-fine-tuning.md) — LoRA, QLoRA, and instruction tuning that uses FSDP
- [§4.1 Transformer Architecture](../part-4-transformers-llms/04-transformer-block-minigpt.md) — the model being sharded across devices; attention head structure relevant to TP
- [§4.3 Efficient Transformers](../part-4-transformers-llms/06-modern-architectural-improvements.md) — FlashAttention, MQA/GQA, and other efficiency techniques used in training

**Deep Learning Foundations:**
- [§3.1 Training Neural Networks](../part-3-deep-learning/03-training-dynamics.md) — backpropagation and gradient flow that distributed training parallelizes
- [§3.4 Optimization Algorithms](../part-3-deep-learning/03-training-dynamics.md) — Adam optimizer whose states ZeRO shards; momentum and second-moment vectors
- [§3.2 Regularization](../part-3-deep-learning/03-training-dynamics.md) — dropout and weight decay used during training

**Infrastructure and Safety:**
- [§9.2 GPU Architecture Visual Deep Dive](../part-7-production-llmops/01-inference-optimization.md) — CUDA cores, NVLink topology, memory hierarchy of the hardware
- [§8.1 Alignment and Safety](../part-8-safety-frontier/01-safety-alignment-interpretability.md) — safety considerations for large-scale training; reward hacking at scale
- [§1.3 Probability and Information Theory](../part-1-foundations/03-information-theory.md) — cross-entropy loss that training minimizes; the math underlying gradient computation
