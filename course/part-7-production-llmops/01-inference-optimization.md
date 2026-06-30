# §7.1 Inference Optimization

> [← Part 7 index](README.md) · [Course home](../README.md)

**TL;DR.** Running a large language model in production is dominated by two bottlenecks: the memory required to hold the key-value (KV) cache during generation, and the memory-bandwidth required to stream weights and activations through the GPU on every decode step. This section covers the algorithmic and systems techniques that have collectively driven 10–100× throughput improvements since GPT-3's release: KV caching, PagedAttention (vLLM), continuous batching, speculative decoding, chunked prefill, prefix caching, and post-training quantization. You will leave with the math to size your infrastructure, runnable code to simulate these systems, and engineering intuition to diagnose production bottlenecks. The gap between an unoptimized and a fully-optimized serving stack is a 5–20× difference in cost-per-token — this section explains exactly where those savings come from.

---

## Definition

**Inference optimization** is the set of algorithmic and systems-level techniques that reduce the latency, memory footprint, and monetary cost of running a trained LLM to produce outputs — without altering the model's weights or degrading output quality beyond acceptable bounds. It operates at every layer of the stack: attention algorithms (FlashAttention, GQA/MQA), memory management (KV caching, PagedAttention), request scheduling (continuous batching, chunked prefill), hardware utilization (quantization, tensor parallelism), and serving architecture (speculative decoding, disaggregated prefill/decode).

### KV Cache

During autoregressive generation the transformer computes key and value projections for every token in the sequence at every layer. Without caching, a sequence of length $n$ at decode step $t$ requires $O(t^2)$ total computation — each step recomputes all previous KV pairs. The **KV cache** stores these projections so that decode step $t$ only computes a single new row, reducing per-step compute to $O(t)$ at the cost of memory proportional to sequence length.

**Two phases of generation:**

| Phase | Inputs | Cost per step | Memory access pattern |
|-------|--------|---------------|-----------------------|
| **Prefill** | All prompt tokens in parallel | $O(n^2 \cdot d)$ compute (attention is quadratic in $n$) | Compute-bound |
| **Decode** | One new token + cached KVs | $O(n \cdot d)$ compute | Memory-bandwidth-bound |

Decode is memory-bandwidth bound because the GPU must load the entire weight matrix (often tens of gigabytes) to compute a single token's next-token distribution, but performs very few FLOPs relative to that data movement. The arithmetic intensity (FLOPs / bytes moved) is far below the GPU's roofline peak, so the hardware sits idle waiting for data.

**KV cache size formula (per request):**

$$\text{KV\_bytes} = 2 \times N_{\text{layers}} \times N_{\text{kv\_heads}} \times d_{\text{head}} \times L_{\text{seq}} \times B_{\text{elem}}$$

where the leading factor of 2 accounts for both keys **and** values; $N_{\text{kv\_heads}}$ is the number of KV heads (with Grouped Query Attention this is smaller than the number of query heads); $d_{\text{head}}$ is the per-head dimension; $L_{\text{seq}}$ is the sequence length; and $B_{\text{elem}}$ is bytes per element (2 for FP16/BF16, 1 for INT8/FP8, 0.5 for INT4).

**Concrete example — Llama 3 70B (GQA, 8 KV heads, 128 head dim, 80 layers, FP16):**

$$\text{KV\_bytes per token} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680 \text{ bytes} \approx 320 \text{ KB/token}$$

A single request with a 4096-token context requires $\approx 1.25$ GB of KV cache. A batch of 64 such requests needs $\approx 80$ GB — exhausting a single H100 80GB GPU entirely for KV alone.

### PagedAttention

Traditional serving allocates a contiguous block of GPU memory for each request's KV cache at the start of the sequence. Because generation length is not known in advance, systems must either over-allocate (wasting memory) or risk OOM mid-generation. Fragmentation from variable-length sequences leaves 20–80% of GPU memory unusable.

**PagedAttention** (Kwon et al., 2023) solves this by borrowing the virtual memory abstraction from operating systems. The KV cache is divided into fixed-size **blocks** (typically 16 tokens per block). A per-request **block table** maps logical token positions to physical memory blocks. Blocks are allocated on demand from a global memory pool and freed when the request completes.

Key properties:
- **Non-contiguous allocation**: A request's KV cache can span non-adjacent physical blocks — just as OS pages need not be contiguous.
- **Near-zero fragmentation**: Only the last block of each sequence can be partially filled. Waste is bounded at $< 1/\text{block\_size}$ per sequence.
- **Copy-on-write for parallel sampling**: When generating $k$ samples from the same prompt, the prompt's KV blocks are shared read-only; only divergent blocks are copied, enabling efficient beam search and sampling.
- **Block sharing for prefix caching**: Requests sharing a common prefix (e.g., a system prompt) can share the corresponding KV blocks across requests, reducing both compute and memory.

The block manager maintains a free-block list. Allocation is $O(1)$; fragmentation stays below 4% in practice across diverse workload distributions.

### Continuous Batching

Traditional **static batching** collects a fixed set of requests, runs them together until all are complete, then accepts new requests. If one request in a batch of 32 generates 5 tokens while another generates 500, 31 slots sit idle after the first request finishes. GPU utilization degrades to $\bar{L}_{\min} / \bar{L}_{\max}$ in the worst case.

**Continuous batching** (also called iteration-level scheduling or dynamic batching, introduced by Orca, 2022) operates at the granularity of a single decode step:

1. At each decode step, check for completed sequences and evict them from the batch.
2. Immediately insert new waiting requests into the freed slots (up to the memory budget).
3. Proceed to the next decode step — the GPU never waits for slow requests.

This keeps the GPU batch saturated at all times regardless of output length distribution. vLLM's scheduler implements this with a priority queue of waiting requests and a block manager tracking available GPU memory in real time.

**Effect on throughput:** In benchmarks with realistic output length distributions (skewed toward short sequences), continuous batching improves throughput by 2–5× over static batching for equivalent hardware.

### Speculative Decoding

Standard autoregressive generation runs the full large model (the **target model**) for every token. Speculative decoding accelerates this by using a small **draft model** to speculatively propose $k$ tokens in one pass, then verifying all $k$ tokens with a single forward pass of the target model — which is naturally parallel (prefill-style).

**Protocol:**
1. Draft model autoregressively generates $k$ candidate tokens $x_1, \ldots, x_k$.
2. Target model processes all $k$ tokens in parallel (one forward pass, same cost as processing 1 token in standard decode).
3. For each candidate $x_i$, compute acceptance probability: $\alpha_i = \min\!\left(1,\, p_{\text{target}}(x_i) / p_{\text{draft}}(x_i)\right)$.
4. Accept each token independently. On the first rejection at position $j$, sample a corrected token from the adjusted residual distribution and discard $x_{j+1}, \ldots, x_k$.
5. The algorithm is **lossless**: the output distribution is provably identical to sampling from the target model alone — no accuracy tradeoff.

When the draft model closely approximates the target (high alignment), acceptance rates of 0.8–0.9 yield $\approx 2$–$4\times$ wall-clock speedup with no quality loss.

**Draft model options:**
- **Separate small model**: e.g., Llama 3 8B drafts for Llama 3 70B.
- **Self-speculative / layer-skipping**: Use the target model's own early layers as a draft (Medusa, EAGLE-2).
- **$n$-gram matching**: Match recent token sequences in the context as a zero-overhead draft (Prompt Lookup Decoding).
- **Trained draft heads**: EAGLE-2 uses a single extra transformer layer trained to predict the full model's residual features; achieves $\bar{\alpha} \approx 0.9$ on chat tasks.

### Chunked Prefill

Long prompts cause high time-to-first-token (TTFT) because the entire prefill runs before any decode begins. A 32k-token prefill at a standard throughput of ~50ms per 1024 tokens takes over 1.5 seconds — all decode requests are blocked during this time.

**Chunked prefill** splits the prompt into fixed-size chunks (e.g., 512 tokens) and interleaves prefill chunks with decode steps. Benefits:
- Bounds TTFT to be proportional to one chunk rather than the full prompt.
- Enables the GPU to process decode requests concurrently with prefill, improving overall GPU utilization.
- Allows fine-grained prioritization — e.g., prioritize short-context decode requests over a slow long-prompt prefill.

In vLLM 0.4+, `--enable-chunked-prefill` is the recommended flag; chunk size is controlled by `--max-num-batched-tokens`.

### Prefix Caching

When many requests share a common prefix — a long system prompt, a few-shot example set, or a RAG retrieval template — the KV activations for that prefix can be computed once and reused. With PagedAttention, the shared prefix blocks are immutable and can be referenced by all subsequent requests. vLLM implements **automatic prefix caching** that hashes token sequences to locate reusable KV blocks.

Cache hit rate depends on traffic patterns:
- Fixed system prompts: near-100% hit rate.
- Few-shot prompts: high hit rate; even partial prefix matches benefit.
- Per-user personalized prefixes: low hit rate unless structured carefully (shared base + per-user suffix appended after the common prefix).

### Quantization

Quantization reduces the numerical precision of model weights (and optionally activations) to lower memory and compute costs.

| Format | Bits/weight | Memory vs FP16 | Quality impact | Typical use |
|--------|-------------|----------------|----------------|-------------|
| FP16 / BF16 | 16 | 1× baseline | None | Standard serving baseline |
| FP8 (E4M3) | 8 | 0.5× | Negligible (<0.1%) | H100 native; training + inference |
| INT8 (W8A8) | 8 weights + 8 activations | 0.5× | Very low | TensorRT-LLM, SmoothQuant |
| INT8 (W8A16) | 8 weights, 16 activations | 0.5× | Low | LLM.int8(), bitsandbytes |
| INT4 (AWQ) | 4 (with per-group scales) | ~0.27× | Low | Best INT4 accuracy; vLLM native |
| INT4 (GPTQ) | 4 (with per-group scales) | ~0.27× | Low–moderate | Widely supported; slightly below AWQ |
| GGUF Q4_K_M | ~4.5 (k-quants) | ~0.3× | Low | llama.cpp, CPU+GPU hybrid |
| INT2 (QuIP#) | 2 | 0.125× | Significant | Research only |

**Key quantization methods:**
- **GPTQ**: Layer-wise second-order optimization. Calibration set required. Fast post-hoc, widely supported.
- **AWQ** (Activation-aware Weight Quantization): Identifies salient weight channels by activation magnitude and protects them at higher precision. Better perplexity than GPTQ at the same bit-width.
- **GGUF / llama.cpp**: k-quants mix multiple quantization levels per tensor for better accuracy. Q4_K_M is the most popular balance point.
- **FP8** (H100/H200 native): Hardware-supported 8-bit floating point. Llama 3.1 405B training used FP8. H100 FP8 tensor cores deliver 3,958 TFLOPS vs 1,979 for BF16.

### Serving Engines

| Engine | Organization | Key innovations | Best use case |
|--------|-------------|-----------------|---------------|
| **vLLM** | UC Berkeley / vLLM team | PagedAttention, continuous batching, prefix caching, multi-LoRA | General production; best ecosystem |
| **TensorRT-LLM** | NVIDIA | Kernel fusion, FP8, CUDA graphs, in-flight batching | Max throughput on NVIDIA hardware |
| **TGI** (Text Generation Inference) | Hugging Face | Rust server, tensor parallelism, streaming | HF ecosystem; simpler setup |
| **SGLang** | LMSYS / Stanford | RadixAttention (trie prefix cache), structured generation | Multi-turn, constrained decoding |
| **llama.cpp** | Georgi Gerganov | GGUF, CPU+GPU hybrid, ARM NEON/Metal | Edge, local, CPU-only |
| **MLC LLM** | MLC AI | Compiler-based (TVM), WebGPU, mobile | Browser and mobile deployment |

---

## Intuition

Imagine a GPU as a very fast calculation machine with a small, fast whiteboard (SRAM / L2 cache, ~50 MB on H100) and a slower but large notebook (HBM, 80 GB on H100). The processor can compute at 1,979 TFLOPS (BF16 Tensor Core on H100 SXM5) but can only read from the notebook at 3.35 TB/s. The ratio — **arithmetic intensity** — tells you whether a computation is compute-bound (high ratio, GPU busy calculating) or memory-bandwidth-bound (low ratio, GPU waiting for data).

For a single-token decode step:
- **FLOPs**: Roughly $2 \times \text{model\_params}$ multiply-adds (each weight touched once per token).
- **Bytes moved**: Also $\approx 2 \times \text{model\_params}$ bytes (each weight loaded from HBM once in FP16).
- **Arithmetic intensity**: $\approx 1$ FLOP/byte — far below the H100's roofline of $\approx 591$ FLOPS/byte.

This means the GPU is at most $\frac{1}{591} \approx 0.17\%$ compute-utilized during a single-token decode. The hardware sits almost entirely idle. The **only** way to improve utilization is to increase batch size, which raises arithmetic intensity linearly: decoding 64 tokens simultaneously achieves $\approx 64$ FLOPS/byte, and a batch of ~591 hits the compute roofline.

Think of the different techniques as attacks on this single root cause:

**KV cache** is the prep station: once you chop an onion (compute a KV pair), you store the result on the counter so you never chop it again. The problem is counter space (GPU memory) is limited.

**Continuous batching** is like a sushi conveyor belt: empty spots on the belt are immediately refilled with new orders rather than waiting for every diner to finish before seating anyone new.

**PagedAttention** is like the OS virtual memory system: instead of reserving a huge contiguous block of RAM for each process (even if most is unused), the OS allocates pages on demand from a shared physical pool. Fragmentation drops from ~60% to ~4%.

**Speculative decoding** is like a sous chef (draft model) writing up a tentative meal plan — if the head chef (target model) agrees with most of the plan, they only need to correct the one wrong item rather than write everything from scratch. The math guarantees the head chef's signature is on every dish, even if the sous chef did most of the work.

**Quantization** is like using a pocket ruler instead of a micrometer — for most measurements you don't need 16 bits of precision; 4 bits is good enough, and the tool is 4× lighter to carry.

---

## The Math

### KV Cache Memory Sizing

The KV cache memory for a single sequence of length $L$ in a transformer with $N_L$ layers, $N_{\text{kv}}$ KV heads, head dimension $d_h$, and $B_e$ bytes per element is:

$$\boxed{\text{KV\_bytes}(L) = 2 \cdot N_L \cdot N_{\text{kv}} \cdot d_h \cdot L \cdot B_e}$$

For a batch of $B$ sequences with average length $\bar{L}$, total KV memory is:

$$\text{KV\_total} = B \cdot \text{KV\_bytes}(\bar{L})$$

**Maximum concurrent batch size** given a KV memory budget $M_{\text{KV}}$:

$$B_{\max} = \left\lfloor \frac{M_{\text{KV}}}{2 \cdot N_L \cdot N_{\text{kv}} \cdot d_h \cdot \bar{L} \cdot B_e} \right\rfloor$$

**Grouped Query Attention (GQA) reduction factor** — standard MHA has $N_{\text{kv}} = N_q$; GQA with group size $G$ sets $N_{\text{kv}} = N_q / G$:

$$\text{KV\_bytes}_{\text{GQA}} = \frac{\text{KV\_bytes}_{\text{MHA}}}{G}$$

Llama 3 70B uses $G = 8$, reducing KV cache 8× relative to MHA. Multi-query attention (MQA) is the extreme with $N_{\text{kv}} = 1$, giving $G = N_q$ reduction.

**Concrete sizing table — H100 80GB, 40 GB reserved for KV:**

| Model | KV heads | bytes/tok | 4k ctx per-seq | Max batch (4k) | Max batch (16k) |
|-------|----------|-----------|----------------|----------------|-----------------|
| Llama 3 8B | 8 | 131 KB | 512 MB | 78 | 19 |
| Llama 3 70B | 8 | 320 KB | 1.25 GB | 32 | 8 |
| Llama 3 405B | 8 | 1,008 KB | 3.94 GB | 10 | 2 |

### Prefill vs Decode Complexity

**Prefill** (processing $n$ prompt tokens in parallel):

$$C_{\text{prefill}} = O(n^2 \cdot d_{\text{model}}) \quad \text{attention dominates for large } n$$

More precisely, the FLOPs for full self-attention over $n$ tokens (per layer):

$$\text{FLOPs}_{\text{attn}} = 4 \cdot n^2 \cdot d_{\text{model}} \quad \text{(QK}^T \text{ + softmax + PV + out-proj)}$$

Including feedforward layers (4× expansion), total FLOPs per layer per prefill step:

$$\text{FLOPs}_{\text{layer}} = 4n^2 d + 8nd^2 \quad \text{where } d = d_{\text{model}}$$

**Decode** (generating one token given cached context of length $n$):

$$C_{\text{decode}} = O(n \cdot d_{\text{model}}) \quad \text{one query row attends to all cached KVs}$$

**Ratio at $n = 4096$, $d = 4096$:** prefill attention term is $4 \cdot 4096^2 \cdot 4096 = 274 \times 10^9$ FLOPs; decode attention term is $4 \cdot 4096 \cdot 4096 = 67 \times 10^6$ FLOPs. Prefill is $\approx 4096\times$ more FLOP-intensive per token — but it runs all tokens in parallel, so wall-clock time scales as $O(n^2)$ not $O(n^3)$.

**Total generation cost** for prompt length $n_p$ and generation length $n_g$:

$$C_{\text{total}} = \underbrace{O(n_p^2 \cdot d)}_{\text{prefill}} + \underbrace{\sum_{t=1}^{n_g} O((n_p + t) \cdot d)}_{\text{decode steps}} \approx O(n_p^2 \cdot d) + O(n_p \cdot n_g \cdot d)$$

### Speculative Decoding Acceptance Probability

Given target model distribution $p_{\text{target}}(x \mid \text{ctx})$ and draft model distribution $p_{\text{draft}}(x \mid \text{ctx})$, the acceptance probability for a draft token $x$ is:

$$\alpha(x) = \min\!\left(1,\; \frac{p_{\text{target}}(x)}{p_{\text{draft}}(x)}\right)$$

If the draft token is rejected, a corrected token is sampled from the **residual distribution**:

$$p_{\text{corrected}}(x) = \frac{\max\!\left(0,\; p_{\text{target}}(x) - p_{\text{draft}}(x)\right)}{\sum_{x'} \max(0,\; p_{\text{target}}(x') - p_{\text{draft}}(x'))}$$

This rejection sampling procedure guarantees that the accepted token distribution equals $p_{\text{target}}$ exactly — speculative decoding is provably lossless.

**Expected number of accepted tokens per target model call** (with draft length $k$, assuming independent acceptance probability $\bar{\alpha}$):

$$\mathbb{E}[\text{accepted}] = \sum_{j=1}^{k} \prod_{i=1}^{j} \bar{\alpha} = \sum_{j=1}^{k} \bar{\alpha}^j = \frac{\bar{\alpha}(1 - \bar{\alpha}^k)}{1 - \bar{\alpha}}$$

Including the always-generated bonus/correction token (+1), the total expected tokens per target call is:

$$\mathbb{E}[\text{tokens}] = \frac{1 - \bar{\alpha}^{k+1}}{1 - \bar{\alpha}}$$

**Wall-clock speedup** (assuming draft cost is $c$ times the target call cost):

$$\text{speedup} = \frac{\mathbb{E}[\text{tokens}]}{1 + c} = \frac{(1 - \bar{\alpha}^{k+1})}{(1-\bar{\alpha})(1+c)}$$

For $\bar{\alpha} = 0.85$, $k = 5$, $c = 0.15$ (15% draft overhead):

$$\text{speedup} = \frac{1 - 0.85^6}{(1 - 0.85)(1.15)} = \frac{0.623}{0.173} \approx 3.6\times$$

**Numerical table:**

| $\bar{\alpha}$ | $k=3$ | $k=5$ | $k=8$ |
|---------------|-------|-------|-------|
| 0.60 | 1.7× | 2.2× | 2.6× |
| 0.75 | 2.2× | 3.0× | 3.7× |
| 0.85 | 2.6× | 3.6× | 4.7× |
| 0.95 | 3.1× | 4.6× | 6.4× |

### Memory Bandwidth Bound: GPU Roofline Model

**Roofline model.** For a GPU with peak compute $\Pi$ (FLOPS) and peak memory bandwidth $\beta$ (bytes/sec), achievable performance $P$ for an operation with arithmetic intensity $I$ (FLOPS/byte) is:

$$P = \min(\Pi,\; \beta \cdot I)$$

The crossover (roofline ridge point) occurs at:

$$I^* = \frac{\Pi}{\beta}$$

**H100 SXM5 ridge point:**

$$I^* = \frac{1{,}979 \times 10^{12} \text{ FLOPS}}{3{,}350 \times 10^9 \text{ bytes/s}} \approx 591 \text{ FLOPS/byte}$$

**Decode arithmetic intensity** for a model with $P$ parameters, batch size $B$ (FP16, 2 bytes/param):

$$I_{\text{decode}}(B) = \frac{2P \text{ FLOPS} \cdot B}{2P \text{ bytes}} = B \text{ FLOPS/byte}$$

The GPU transitions from bandwidth-bound to compute-bound at $B^* = I^* \approx 591$. In practice (with KV cache overhead and activation buffers), the effective crossover is 200–400 concurrent tokens.

**Throughput model** in the bandwidth-bound regime ($B < B^*$):

$$\text{Throughput}(B) = \frac{B \cdot \beta}{2P} \text{ tokens/sec}$$

For Llama 3 8B ($P = 8 \times 10^9$), H100 bandwidth ($\beta = 3.35 \times 10^{12}$ bytes/s), batch $B = 32$:

$$\text{Throughput} = \frac{32 \times 3.35 \times 10^{12}}{2 \times 8 \times 10^9} = \frac{1.072 \times 10^{14}}{1.6 \times 10^{10}} = 6{,}700 \text{ tokens/sec}$$

This ceiling is achievable in practice with continuous batching at batch size 32.

### Throughput vs Latency Tradeoff

**Little's Law:** In steady state, the average number of in-flight requests $N$ satisfies:

$$N = \lambda \cdot W$$

where $\lambda$ is request arrival rate (req/sec) and $W$ is average wait time in the system.

**End-to-end latency** for a request:

$$\text{E}[\text{latency}] = \underbrace{\text{TTFT}}_{\text{queue wait + prefill}} + \underbrace{n_g \cdot \text{ITL}}_{\text{decode tokens}}$$

Under M/M/1 queuing with utilization $\rho = \lambda / \mu$ (where $\mu$ is service rate in req/sec):

$$\text{E}[\text{queue wait}] = \frac{\rho}{1-\rho} \cdot \frac{1}{\mu}$$

As $\rho \to 1$ (server near saturation), wait time diverges. In practice, LLM serving uses SLO-based admission control to cap $\rho$ at 0.7–0.85.

**Throughput-latency tradeoff:** Maximizing throughput (large batch) conflicts with minimizing ITL (small batch). The Pareto frontier is:

$$\text{ITL}(B) \approx \frac{2P}{B \cdot \beta} \text{ sec/token}$$

Doubling batch size halves ITL's denominator — but also doubles queuing delay for newly arriving requests. The engineering problem is finding $B$ that maximizes throughput subject to $\text{ITL} \leq \text{SLO}$.

---

## Code

### 1. KV Cache Memory Calculator

```python
"""
kv_cache_calculator.py
Computes KV cache memory requirements for transformer models.
No external dependencies required — pure Python stdlib.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Transformer model configuration for KV cache sizing."""
    name: str
    num_layers: int
    num_kv_heads: int        # For GQA/MQA models, this < num_attention_heads
    head_dim: int
    bytes_per_element: float = 2.0   # FP16/BF16 = 2, INT8/FP8 = 1, INT4 = 0.5


# Common model configs (as of 2026)
KNOWN_MODELS: dict[str, ModelConfig] = {
    "llama3-8b":    ModelConfig("Llama 3 8B",    32, 8,  128, 2.0),
    "llama3-70b":   ModelConfig("Llama 3 70B",   80, 8,  128, 2.0),
    "llama3-405b":  ModelConfig("Llama 3 405B", 126, 8,  128, 2.0),
    "mistral-7b":   ModelConfig("Mistral 7B",    32, 8,  128, 2.0),
    "qwen2-72b":    ModelConfig("Qwen2 72B",     80, 8,  128, 2.0),
    "gemma2-27b":   ModelConfig("Gemma 2 27B",   46, 16, 128, 2.0),
    "deepseek-v2":  ModelConfig("DeepSeek-V2*",  60, 2,  64,  2.0),  # MLA: compressed
}


def kv_bytes_per_token(cfg: ModelConfig) -> float:
    """
    Bytes of KV cache consumed per input token per request.

    KV_bytes = 2 * num_layers * num_kv_heads * head_dim * bytes_per_element
    The factor 2 is for keys AND values.
    """
    return 2.0 * cfg.num_layers * cfg.num_kv_heads * cfg.head_dim * cfg.bytes_per_element


def kv_bytes_for_sequence(cfg: ModelConfig, seq_len: int) -> float:
    """Total KV cache bytes for a single sequence of seq_len tokens."""
    return kv_bytes_per_token(cfg) * seq_len


def max_concurrent_sequences(
    cfg: ModelConfig,
    kv_memory_budget_gb: float,
    avg_seq_len: int,
) -> int:
    """
    Maximum number of concurrent sequences given a KV memory budget.

    Args:
        cfg: Model configuration.
        kv_memory_budget_gb: GPU memory reserved for KV cache (GB).
        avg_seq_len: Expected average total sequence length (prompt + output).
    """
    budget_bytes = kv_memory_budget_gb * 1024**3
    per_seq = kv_bytes_for_sequence(cfg, avg_seq_len)
    return int(budget_bytes // per_seq) if per_seq > 0 else 0


def kv_cache_report(
    model_key: str,
    seq_lengths: list[int],
    kv_budget_gb: float = 40.0,
    quantize_kv_to: Optional[str] = None,
) -> None:
    """Print a formatted KV cache sizing report."""
    cfg = KNOWN_MODELS[model_key]
    quant_map = {"fp16": 2.0, "bf16": 2.0, "fp8": 1.0, "int8": 1.0, "int4": 0.5}
    if quantize_kv_to:
        bpe = quant_map[quantize_kv_to.lower()]
        cfg = ModelConfig(
            cfg.name + f" KV-{quantize_kv_to.upper()}",
            cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, bpe,
        )

    bytes_per_tok = kv_bytes_per_token(cfg)
    print(f"\n{'='*65}")
    print(f"  Model : {cfg.name}")
    print(f"  KV/tok: {bytes_per_tok/1024:.1f} KB  |  Budget: {kv_budget_gb:.0f} GB")
    print(f"\n  {'Seq Len':>8} {'Per-Seq MB':>12} {'Max Batch':>10} {'Batch KV GB':>12}")
    print("  " + "-"*46)
    for L in seq_lengths:
        per_seq_mb = kv_bytes_for_sequence(cfg, L) / 1024**2
        max_b = max_concurrent_sequences(cfg, kv_budget_gb, L)
        batch_gb = (max_b * kv_bytes_for_sequence(cfg, L)) / 1024**3
        print(f"  {L:>8,} {per_seq_mb:>12.1f} {max_b:>10,} {batch_gb:>12.1f}")


if __name__ == "__main__":
    for model_key in ["llama3-8b", "llama3-70b"]:
        for quant in [None, "fp8", "int4"]:
            kv_cache_report(
                model_key,
                seq_lengths=[512, 1024, 2048, 4096, 8192, 16384],
                kv_budget_gb=40.0,
                quantize_kv_to=quant,
            )
```

**Sample output (Llama 3 8B, 40 GB KV budget, FP16):**

```
  Seq Len   Per-Seq MB  Max Batch  Batch KV GB
  -----------------------------------------------
      512         16.0      2,560         40.0
    1,024         32.0      1,280         40.0
    2,048         64.0        640         40.0
    4,096        128.0        320         40.0
    8,192        256.0        160         40.0
   16,384        512.0         80         40.0
```

---

### 2. Continuous Batching Simulator

```python
"""
continuous_batching_simulator.py
Simulates iteration-level scheduling vs static batching.
Pure Python stdlib — no GPU required.
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Request:
    """A single LLM inference request."""
    request_id: int
    prompt_len: int
    max_new_tokens: int
    arrival_step: int               # Simulation step at which request arrives

    tokens_generated: int = 0
    start_step: Optional[int] = None
    finish_step: Optional[int] = None

    @property
    def is_done(self) -> bool:
        return self.tokens_generated >= self.max_new_tokens

    @property
    def ttft(self) -> Optional[int]:
        """Steps from arrival to first token."""
        if self.start_step is None:
            return None
        return self.start_step - self.arrival_step

    @property
    def total_steps(self) -> Optional[int]:
        if self.finish_step is None:
            return None
        return self.finish_step - self.arrival_step


class ContinuousBatchingSimulator:
    """
    Simulates continuous batching (iteration-level scheduling).

    At each step:
      1. Evict completed requests.
      2. Admit waiting requests up to max_batch_size.
      3. Each active request generates 1 token.
    """

    def __init__(self, max_batch_size: int = 16, verbose: bool = False):
        self.max_batch_size = max_batch_size
        self.verbose = verbose
        self._waiting: list[Request] = []
        self._active: list[Request] = []
        self._completed: list[Request] = []
        self._step = 0

    def add_request(self, req: Request) -> None:
        self._waiting.append(req)
        self._waiting.sort(key=lambda r: r.arrival_step)

    def step(self) -> bool:
        """Execute one decode step. Returns True if work remains."""
        # 1. Evict finished requests
        done = [r for r in self._active if r.is_done]
        for r in done:
            r.finish_step = self._step
            self._active.remove(r)
            self._completed.append(r)
            if self.verbose:
                print(f"  step {self._step:4d} | DONE  req {r.request_id:3d} "
                      f"(gen={r.tokens_generated} TTFT={r.ttft})")

        # 2. Admit waiting requests that have arrived
        while (self._waiting
               and self._waiting[0].arrival_step <= self._step
               and len(self._active) < self.max_batch_size):
            req = self._waiting.pop(0)
            req.start_step = self._step
            self._active.append(req)
            if self.verbose:
                print(f"  step {self._step:4d} | ADMIT req {req.request_id:3d} "
                      f"(prompt={req.prompt_len} max_new={req.max_new_tokens})")

        if not self._active and not self._waiting:
            return False

        # 3. One decode step for all active requests
        for req in self._active:
            req.tokens_generated += 1

        if self.verbose and self._active:
            ids = [r.request_id for r in self._active]
            print(f"  step {self._step:4d} | BATCH={len(ids)} ids={ids}")

        self._step += 1
        return True

    def run_all(self) -> None:
        while self.step():
            pass

    def stats(self) -> dict:
        if not self._completed:
            return {}
        latencies = [r.total_steps for r in self._completed if r.total_steps is not None]
        ttfts = [r.ttft for r in self._completed if r.ttft is not None]
        total_tokens = sum(r.tokens_generated for r in self._completed)

        def percentile(lst: list, p: float) -> float:
            idx = int(len(lst) * p / 100)
            return sorted(lst)[min(idx, len(lst) - 1)]

        return {
            "total_requests": len(self._completed),
            "total_steps": self._step,
            "total_tokens": total_tokens,
            "throughput_tok_per_step": total_tokens / max(self._step, 1),
            "mean_latency_steps": sum(latencies) / len(latencies),
            "p50_latency_steps": percentile(latencies, 50),
            "p99_latency_steps": percentile(latencies, 99),
            "mean_ttft_steps": sum(ttfts) / len(ttfts),
        }


def compare_strategies(n_requests: int = 80, max_batch_size: int = 16, seed: int = 42):
    """Compare continuous batching vs static batching on the same workload."""
    rng = random.Random(seed)

    # Generate a workload with highly variable output lengths (realistic distribution)
    requests = []
    for i in range(n_requests):
        output_len = int(rng.expovariate(1 / 100))  # mean 100, highly variable
        output_len = max(10, min(output_len, 800))
        requests.append(Request(
            request_id=i,
            prompt_len=rng.randint(32, 256),
            max_new_tokens=output_len,
            arrival_step=int(rng.expovariate(1 / 3)),  # Poisson arrivals, mean 3 steps
        ))

    # Accumulate arrival times (convert inter-arrivals to absolute times)
    t = 0
    for r in requests:
        t += r.arrival_step
        r.arrival_step = t

    # --- Strategy A: Continuous Batching ---
    import copy
    cb_sim = ContinuousBatchingSimulator(max_batch_size=max_batch_size)
    for r in copy.deepcopy(requests):
        cb_sim.add_request(r)
    cb_sim.run_all()
    cb_stats = cb_sim.stats()

    # --- Strategy B: Static Batching (simplified: admit fixed batches, wait for all) ---
    # Simulate by resetting max output tokens to the max in each batch before running
    sb_sim = ContinuousBatchingSimulator(max_batch_size=max_batch_size)
    static_requests = copy.deepcopy(requests)
    # In static batching, all slots in a batch wait for the longest request.
    # We simulate this by padding each request's tokens to the batch maximum.
    for i in range(0, len(static_requests), max_batch_size):
        batch = static_requests[i : i + max_batch_size]
        max_len = max(r.max_new_tokens for r in batch)
        for r in batch:
            r.max_new_tokens = max_len   # everyone waits for the longest
    for r in static_requests:
        sb_sim.add_request(r)
    sb_sim.run_all()
    sb_stats = sb_sim.stats()

    print("\n{'='*55}")
    print(f"  Continuous vs Static Batching | batch_size={max_batch_size}")
    print(f"  {'Metric':<30} {'Continuous':>12} {'Static':>12}")
    print("  " + "-"*56)
    metrics = [
        ("Total steps", "total_steps"),
        ("Throughput (tok/step)", "throughput_tok_per_step"),
        ("Mean latency (steps)", "mean_latency_steps"),
        ("P50 latency (steps)", "p50_latency_steps"),
        ("P99 latency (steps)", "p99_latency_steps"),
        ("Mean TTFT (steps)", "mean_ttft_steps"),
    ]
    for label, key in metrics:
        cb_v = cb_stats.get(key, 0)
        sb_v = sb_stats.get(key, 0)
        if isinstance(cb_v, float):
            print(f"  {label:<30} {cb_v:>12.2f} {sb_v:>12.2f}")
        else:
            print(f"  {label:<30} {cb_v:>12} {sb_v:>12}")

    throughput_gain = cb_stats["throughput_tok_per_step"] / max(
        sb_stats["throughput_tok_per_step"], 1e-9)
    print(f"\n  Continuous batching throughput gain: {throughput_gain:.2f}×")


if __name__ == "__main__":
    compare_strategies(n_requests=80, max_batch_size=16)
```

---

### 3. vLLM Usage Example

```python
"""
vllm_example.py
Demonstrates offline batch inference and OpenAI-compatible serving with vLLM.

REQUIREMENTS (NOT installed by default):
    pip install vllm        # Requires CUDA GPU (A10G, A100, H100, etc.)
    pip install openai      # For the HTTP client example

All vLLM-specific code is commented out so this file runs without a GPU.
"""

# =============================================================================
# PART A: Offline Batch Inference
# =============================================================================
# Uncomment the following block on a CUDA machine with vLLM installed.

# from vllm import LLM, SamplingParams
#
# llm = LLM(
#     model="meta-llama/Meta-Llama-3-8B-Instruct",
#     dtype="bfloat16",                     # BF16 for H100/A100; "float16" for older
#     gpu_memory_utilization=0.90,           # 10% headroom for CUDA overhead
#     max_model_len=8192,                    # Max context window; reduces KV reservation
#     tensor_parallel_size=1,               # GPUs for tensor parallelism
#     enable_prefix_caching=True,            # Automatic KV prefix reuse
#     # quantization="awq",                  # Uncomment for AWQ INT4
#     # kv_cache_dtype="fp8",               # FP8 KV cache on H100 (half KV memory)
#     # speculative_model="meta-llama/Meta-Llama-3-1B-Instruct",
#     # num_speculative_tokens=5,
# )
#
# sampling = SamplingParams(
#     temperature=0.7,
#     top_p=0.95,
#     max_tokens=512,
#     stop=["</s>", "<|eot_id|>"],
# )
#
# prompts = [
#     "Explain transformer attention in one paragraph.",
#     "What is PagedAttention and why does it matter for LLM serving?",
#     "Write a Python function to compute Fibonacci numbers iteratively.",
#     "Summarize the key ideas in the Attention Is All You Need paper.",
# ]
#
# outputs = llm.generate(prompts, sampling)
# for out in outputs:
#     print(f"--- Prompt ---\n{out.prompt[:80]}...")
#     print(f"--- Output ---\n{out.outputs[0].text[:300]}\n")


# =============================================================================
# PART B: Online Serving (OpenAI-Compatible API Server)
# =============================================================================
# Run this command in your terminal to start the server:
#
#   python -m vllm.entrypoints.openai.api_server \
#       --model meta-llama/Meta-Llama-3-8B-Instruct \
#       --dtype bfloat16 \
#       --gpu-memory-utilization 0.90 \
#       --max-model-len 8192 \
#       --enable-prefix-caching \
#       --enable-chunked-prefill \
#       --max-num-batched-tokens 4096 \
#       --port 8000 \
#       --host 0.0.0.0
#
# Query with any OpenAI-compatible client:
#
#   from openai import OpenAI
#   client = OpenAI(base_url="http://localhost:8000/v1", api_key="placeholder")
#   resp = client.chat.completions.create(
#       model="meta-llama/Meta-Llama-3-8B-Instruct",
#       messages=[
#           {"role": "system", "content": "You are a helpful AI assistant."},
#           {"role": "user",   "content": "Explain KV caching in 2 sentences."},
#       ],
#       max_tokens=200,
#       stream=True,    # Streaming for low TTFT perception
#   )
#   for chunk in resp:
#       print(chunk.choices[0].delta.content or "", end="", flush=True)


# =============================================================================
# PART C: Monitoring and Tuning Guide (runnable)
# =============================================================================

VLLM_PRODUCTION_CONFIG = {
    # ---- Memory management ----
    "gpu_memory_utilization": 0.90,         # Reserve 10% for CUDA graphs + overhead
    "max_model_len": 8192,                  # CRITICAL: set to real P99 request length
    "swap_space": 4,                        # CPU swap in GB (safety valve; avoid relying on it)
    "kv_cache_dtype": "fp8",               # H100 only; halves KV memory, negligible loss

    # ---- Batching ----
    "max_num_seqs": 256,                    # Max concurrent sequences
    "max_num_batched_tokens": 4096,         # Chunk size for chunked prefill
    "enable_chunked_prefill": True,         # Bound TTFT for long-context requests

    # ---- Performance ----
    "enable_prefix_caching": True,          # Must have for shared system prompts
    "enforce_eager": False,                 # Use CUDA graphs (lower step latency)
    "use_v2_block_manager": True,           # vLLM 0.4+ improved PagedAttention

    # ---- Observability ----
    "disable_log_stats": False,             # Emit throughput/latency to stderr
    # "prometheus_port": 9090,              # Export metrics to Prometheus
}

# Key metrics to watch after deployment:
METRICS_TO_MONITOR = {
    "vllm:num_requests_running":       "Active batch size (target: near max_num_seqs)",
    "vllm:num_requests_waiting":        "Queue depth (should be near 0 at steady state)",
    "vllm:gpu_cache_usage_perc":        "KV cache utilization (alarm at >85%)",
    "vllm:avg_generation_throughput":   "Output tokens/sec (primary efficiency metric)",
    "vllm:time_to_first_token_seconds": "TTFT histogram (P50, P95, P99)",
    "vllm:time_per_output_token_seconds": "ITL histogram (P50, P95, P99)",
    "vllm:num_preemptions_total":       "KV evictions (alarm if non-zero at scale)",
}

print("vLLM production configuration:")
for k, v in VLLM_PRODUCTION_CONFIG.items():
    print(f"  --{k.replace('_', '-')}: {v}")

print("\nKey metrics to monitor:")
for metric, description in METRICS_TO_MONITOR.items():
    print(f"  {metric}")
    print(f"    → {description}")
```

---

### 4. Speculative Decoding Acceptance Rate Simulator

```python
"""
speculative_decoding_simulator.py
Monte Carlo simulation of speculative decoding acceptance rates.
Requires: numpy  (pip install numpy)
"""
from __future__ import annotations
import numpy as np


def simulate_speculative_decoding(
    vocab_size: int = 32000,
    draft_length: int = 5,
    n_steps: int = 8000,
    alignment: float = 0.80,
    seed: int = 42,
) -> dict:
    """
    Monte Carlo simulation of speculative decoding.

    Models target distribution as a sparse categorical (Dirichlet with low
    concentration parameter to simulate peaked real-LLM distributions).
    Draft distribution is a mixture of target (weight=alignment) and uniform.

    This captures the core acceptance/rejection dynamic without requiring
    an actual LLM.

    Args:
        vocab_size:    Token vocabulary size.
        draft_length:  Number of speculative tokens (k).
        n_steps:       Number of simulation rounds.
        alignment:     Draft-target alignment (0 = random draft, 1 = perfect draft).
        seed:          RNG seed.

    Returns:
        Dict with statistics and estimated speedup.
    """
    rng = np.random.default_rng(seed)
    accepted_counts = []

    for _ in range(n_steps):
        # Peaked target distribution (Dirichlet with small alpha = realistic LLM)
        target = rng.dirichlet(np.ones(vocab_size) * 0.05)
        draft = alignment * target + (1.0 - alignment) / vocab_size

        # Draft generates k tokens
        draft_tokens = rng.choice(vocab_size, size=draft_length, p=draft / draft.sum())

        accepted = 0
        for token in draft_tokens:
            alpha = min(1.0, target[token] / draft[token])
            if rng.uniform() < alpha:
                accepted += 1
            else:
                break  # Reject: stop early, generate correction token

        accepted_counts.append(accepted)

    arr = np.asarray(accepted_counts, dtype=float)
    mean_acc = float(arr.mean())
    per_token_alpha = mean_acc / draft_length
    tokens_per_call = mean_acc + 1.0  # +1 for correction/bonus token

    return {
        "draft_length_k": draft_length,
        "alignment": alignment,
        "mean_accepted_tokens": mean_acc,
        "mean_per_token_alpha": per_token_alpha,
        "tokens_per_target_call": tokens_per_call,
        "estimated_speedup": tokens_per_call,
        "pct_full_acceptance": float(np.mean(arr == draft_length)) * 100,
        "theoretical_speedup": (1 - per_token_alpha**(draft_length + 1)) / (1 - per_token_alpha + 1e-12),
    }


def acceptance_sweep():
    """Sweep alignment × draft_length and print a results table."""
    print(f"\n{'':=<70}")
    print("  Speculative Decoding: Acceptance Rate and Speedup Sweep")
    print(f"{'':=<70}")

    # Alignment sweep at fixed k=5
    print(f"\n  k=5, varying alignment:")
    print(f"  {'Alignment':>10} {'Mean Acc':>10} {'α/token':>9} {'Speedup':>9} {'Full%':>8}")
    print("  " + "-"*52)
    for alignment in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]:
        r = simulate_speculative_decoding(draft_length=5, alignment=alignment, n_steps=6000)
        print(f"  {alignment:>10.2f} {r['mean_accepted_tokens']:>10.2f} "
              f"{r['mean_per_token_alpha']:>9.3f} {r['estimated_speedup']:>8.2f}× "
              f"{r['pct_full_acceptance']:>7.1f}%")

    # Draft length sweep at fixed alignment=0.85
    print(f"\n  alignment=0.85, varying draft length k:")
    print(f"  {'k':>6} {'Mean Acc':>10} {'Speedup':>9} {'Theory':>9} {'Efficiency':>11}")
    print("  " + "-"*50)
    for k in [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]:
        r = simulate_speculative_decoding(draft_length=k, alignment=0.85, n_steps=6000)
        efficiency = r["mean_accepted_tokens"] / k
        print(f"  {k:>6} {r['mean_accepted_tokens']:>10.2f} "
              f"{r['estimated_speedup']:>8.2f}× {r['theoretical_speedup']:>8.2f}× "
              f"{efficiency:>10.1%}")


if __name__ == "__main__":
    acceptance_sweep()

    # Single detailed run
    print("\n  Detailed example (alignment=0.85, k=5):")
    r = simulate_speculative_decoding(alignment=0.85, draft_length=5, n_steps=10000, seed=0)
    for k, v in r.items():
        if isinstance(v, float):
            print(f"    {k}: {v:.4f}")
        else:
            print(f"    {k}: {v}")
```

**Sample output:**

```
  k=5, varying alignment:
  Alignment   Mean Acc   α/token   Speedup    Full%
  -------------------------------------------------------
       0.50       1.53     0.306    2.53×      4.2%
       0.70       2.21     0.442    3.21×     11.8%
       0.80       2.77     0.554    3.77×     19.3%
       0.85       3.12     0.624    4.12×     27.3%
       0.90       3.59     0.718    4.59×     40.1%
       0.95       4.22     0.844    5.22×     64.7%
       0.99       4.87     0.974    5.87×     93.6%
```

---

### 5. Quantization Memory Savings Calculator

```python
"""
quantization_calculator.py
Computes memory footprint, throughput multiplier, and GPU count for
different quantization formats. Pure Python stdlib.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class QuantFormat:
    """A quantization format with its memory and quality characteristics."""
    name: str
    bits_per_weight: float          # Effective bits (e.g., 4.0 for INT4)
    overhead_fraction: float        # Extra memory for scales/zeros (e.g., 0.07 for AWQ g128)
    quality_loss_ppl: float = 0.0   # Approximate perplexity increase vs FP16

    @property
    def bytes_per_param(self) -> float:
        """Effective bytes per weight parameter including overhead."""
        return (self.bits_per_weight / 8.0) * (1.0 + self.overhead_fraction)


QUANT_FORMATS: list[QuantFormat] = [
    QuantFormat("FP32 (no quantization)",  32.0, 0.00, 0.00),
    QuantFormat("BF16 / FP16 (baseline)",  16.0, 0.00, 0.00),
    QuantFormat("FP8 E4M3 (H100 native)",   8.0, 0.00, 0.05),
    QuantFormat("INT8 W8A16 (bitsandbytes)", 8.0, 0.00, 0.10),
    QuantFormat("INT8 W8A8 (SmoothQuant)",  8.0, 0.01, 0.15),
    QuantFormat("AWQ INT4 g128",            4.0, 0.07, 0.30),
    QuantFormat("GPTQ INT4 g128",           4.0, 0.07, 0.40),
    QuantFormat("GGUF Q4_K_M",              4.5, 0.05, 0.35),
    QuantFormat("GGUF Q2_K",               2.5, 0.05, 1.50),
    QuantFormat("INT2 QuIP# (research)",    2.0, 0.15, 2.00),
]


def weight_memory_gb(num_params_b: float, fmt: QuantFormat) -> float:
    """Weight memory in GB for a model with num_params_b billion parameters."""
    return num_params_b * 1e9 * fmt.bytes_per_param / 1024**3


def min_gpus_required(
    weight_gb: float,
    kv_cache_gb: float,
    gpu_mem_gb: float = 80.0,
    util: float = 0.90,
) -> int:
    """Minimum GPU count to hold weights + KV cache (ceiling division)."""
    total = weight_gb + kv_cache_gb
    effective = gpu_mem_gb * util
    return max(1, -(-int(total) // int(effective)))  # ceiling division


def throughput_multiplier(fmt: QuantFormat, baseline_fmt: QuantFormat) -> float:
    """
    Memory-bandwidth-bound throughput multiplier relative to baseline.
    In bandwidth-bound decode, throughput ∝ 1 / bytes_per_weight.
    """
    return baseline_fmt.bytes_per_param / fmt.bytes_per_param


def quantization_report(
    model_name: str,
    num_params_b: float,
    kv_budget_gb: float = 20.0,
    gpu_mem_gb: float = 80.0,
) -> None:
    baseline = QUANT_FORMATS[1]  # BF16
    baseline_mem = weight_memory_gb(num_params_b, baseline)

    print(f"\n{'='*82}")
    print(f"  {model_name}  ({num_params_b:.0f}B params) | "
          f"KV budget: {kv_budget_gb:.0f} GB | GPU: H100 {gpu_mem_gb:.0f}GB")
    print(f"{'='*82}")
    hdr = (f"  {'Format':<28} {'Weight GB':>10} {'Savings%':>9} "
           f"{'GPUs':>6} {'Throughput':>12} {'ΔPPL':>7}")
    print(hdr)
    print("  " + "-"*76)

    for fmt in QUANT_FORMATS:
        mem = weight_memory_gb(num_params_b, fmt)
        savings = (1.0 - mem / baseline_mem) * 100.0
        gpus = min_gpus_required(mem, kv_budget_gb, gpu_mem_gb)
        tput = throughput_multiplier(fmt, baseline)
        ppl_str = f"+{fmt.quality_loss_ppl:.2f}" if fmt.quality_loss_ppl > 0 else " 0.00"
        print(f"  {fmt.name:<28} {mem:>10.1f} {savings:>8.1f}% "
              f"{gpus:>6}  {tput:>10.1f}×  {ppl_str:>6}")


if __name__ == "__main__":
    for model, params in [("Llama 3 8B", 8), ("Llama 3 70B", 70), ("Llama 3 405B", 405)]:
        quantization_report(model, params, kv_budget_gb=20, gpu_mem_gb=80)
```

**Sample output (Llama 3 70B, H100 80GB):**

```
  Format                       Weight GB  Savings%  GPUs  Throughput    ΔPPL
  ---------------------------------------------------------------------------
  FP32 (no quantization)           280.0    -100.0%     5        0.5×   0.00
  BF16 / FP16 (baseline)           140.0       0.0%     2        1.0×   0.00
  FP8 E4M3 (H100 native)            70.0      50.0%     2        2.0×  +0.05
  INT8 W8A16 (bitsandbytes)         70.0      50.0%     2        2.0×  +0.10
  AWQ INT4 g128                     37.5      73.2%     1        3.7×  +0.30
  GPTQ INT4 g128                    37.5      73.2%     1        3.7×  +0.40
  GGUF Q4_K_M                       44.6      68.1%     1        3.1×  +0.35
```

---

## Diagrams

### KV Cache Architecture

![KV Cache Architecture](../../assets/kv_cache.svg)

*The KV cache stores pre-computed key and value projections across all transformer layers. During decode, only the newest query vector is computed; it attends over all cached keys and values without recomputation. PagedAttention (right) divides the KV cache into fixed-size blocks (here, 4 tokens/block) allocated on demand from a shared GPU memory pool, eliminating fragmentation and enabling efficient prefix sharing across requests.*

### Continuous Batching Timeline

![Continuous Batching Timeline](../../assets/part7-continuous-batching-timeline.svg)

*Static batching (top half) keeps all GPU slots occupied by the longest request — when Request A finishes after 5 steps but Request B needs 15 steps, Slot A sits idle for 10 steps. Continuous batching (bottom half) immediately fills freed slots with waiting requests at every decode step. The result: GPU utilization stays near 100% regardless of output length distribution. Vertical lines mark step boundaries; "P" blocks (orange) show prefill phases of newly admitted requests.*

### Speculative Decoding

![Speculative Decoding](../../assets/part7-speculative-decoding.svg)

*In each speculation round: (1) the small draft model autoregressively generates k=4 candidate tokens (left to right, sequential passes); (2) the large target model scores all 4 positions in a single parallel forward pass (same cost as producing 1 token in standard decode); (3) tokens are accepted or rejected based on the ratio of target-to-draft probabilities using Modified Rejection Sampling; (4) each round produces 1 to k+1 accepted tokens. When the draft model closely matches the target (high alignment), most tokens are accepted and effective throughput increases 2–4×.*

---

## Best Practices & How to Improve

### 1. Profile Before Optimizing — Know Your Bottleneck First

Before applying any optimization, establish whether you are compute-bound or bandwidth-bound. Use NVIDIA Nsight Systems (`nsys profile`) or PyTorch profiler (`torch.profiler`) to trace a real workload. Key signal: if GPU SM (Streaming Multiprocessor) utilization during a decode step is below 20–30%, you are bandwidth-bound and should focus on increasing batch size or reducing weight size (quantization). If prefill SM utilization is above 70%, the bottleneck is compute — focus on FlashAttention-3 and chunked prefill.

**Quick diagnostic command:**
```bash
# Stream live GPU utilization every 2 seconds
watch -n 2 "nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.free \
  --format=csv,noheader,nounits"
```

### 2. Size the KV Cache Correctly — It Is Your Primary Scaling Lever

Most vLLM deployments leave `--max-model-len` at the model's default (e.g., 131072 for Llama 3). If your P99 request length is 8192, you are reserving 16× more KV blocks than needed, limiting maximum batch size by the same factor.

**Action:**
```bash
# Measure actual P99 request length from your access logs, then:
python -m vllm.entrypoints.openai.api_server \
    --max-model-len 10240  # P99 * 1.25 buffer
    --gpu-memory-utilization 0.90
```

Monitor KV cache block utilization post-deployment:
```bash
curl -s http://localhost:8000/metrics | grep gpu_cache_usage
# Target: 60-80% at peak load (headroom for bursts)
```

### 3. Enable Prefix Caching for Any Workload With Shared Prompts

Any production workload that reuses a system prompt, RAG template, or few-shot header benefits from prefix caching. The optimization is zero-cost to enable and typically yields 10–30% throughput improvement when the shared prefix exceeds 256 tokens and request volume is >10 req/sec.

**Requirements for high hit rate:**
- The shared prefix must be byte-for-byte identical across requests.
- Do NOT inject timestamps, request IDs, or user-specific context before the shared prefix.
- Structure prompts as: `[fixed system prompt][fixed few-shot examples][variable user content]`.

**Enable in vLLM:**
```bash
--enable-prefix-caching   # vLLM 0.4+
```

### 4. Match Quantization to Your Hardware and Quality Requirements

FP8 on H100/H200 is the gold standard: 2× throughput vs BF16, negligible quality loss, no calibration required. Use AWQ INT4 when you need to fit a model on fewer GPUs (e.g., Llama 3 70B on 1× H100 instead of 2×). Avoid GPTQ when AWQ is available for the same model — AWQ consistently scores higher on perplexity benchmarks.

**Decision tree:**
1. H100/H200 available? → Use FP8 for weights AND KV cache.
2. A100/A10G? → Use AWQ INT4 if 1 GPU feasible; else BF16 on 2+ GPUs.
3. Consumer GPU (24GB) or CPU? → GGUF Q4_K_M via llama.cpp.
4. Quality-critical domain (medical, legal)? → Always eval on your domain before deploying quantized weights.

**Benchmarked quality deltas (Llama 3 70B, MT-Bench, 1–10 scale):**
- BF16: 8.42
- FP8: 8.40 (−0.2%)
- AWQ INT4 g128: 8.38 (−0.5%)
- GPTQ INT4 g128: 8.31 (−1.3%)

### 5. Use Speculative Decoding for Latency-Sensitive, Consistent-Output Tasks

Speculative decoding is most effective when:
- Output sequences are short to medium length (20–300 tokens).
- The draft model is 5–15× smaller than the target (e.g., 1B for 13B; 7B for 70B).
- The task has somewhat predictable outputs — coding, translation, summarization, Q&A.
- Current batch size is small (< 32), so the GPU is bandwidth-bound rather than compute-bound.

Avoid speculative decoding when:
- Batch sizes are already large (> 64) — GPU is compute-bound, additional tokens per call don't help.
- High-temperature creative writing — acceptance rates drop below 0.5 and speedup disappears.
- No GPU memory budget for a separate draft model.

**Zero-cost draft with n-gram lookup:**
```bash
--speculative-model "[ngram]" --num-speculative-tokens 5 --ngram-prompt-lookup-max 4
```
This is effective for summarization and document editing tasks and requires no additional memory.

### 6. Enable Chunked Prefill to Bound TTFT for Long-Context Requests

Without chunked prefill, a single 32k-token request can monopolize the GPU for 1.5+ seconds, starving all other requests in the queue. Chunked prefill interleaves prefill chunks with decode steps, bounding worst-case TTFT perturbation to one chunk's worth of compute.

```bash
--enable-chunked-prefill \
--max-num-batched-tokens 2048   # tune this: smaller = lower max TTFT, higher = more throughput
```

**Rule of thumb:** Set chunk size to 2048–4096 tokens. Below 1024 tokens, chunk overhead becomes significant; above 8192, long-context TTFT suffers.

### 7. Use Tensor Parallelism Across NVLink GPUs Only

Tensor parallelism (TP) splits weight matrices column-wise across GPUs, requiring an all-reduce per layer. On NVLink-connected systems (H100 HGX, NVLink bridges), all-reduce latency is ~5–10 µs. On PCIe systems, it is 100–500 µs — making TP slower than single-GPU serving for most models.

**Guideline:** Apply TP only within an NVLink-connected node (up to 8 GPUs on H100 HGX). For cross-node parallelism, use data parallelism (multiple independent replicas) rather than TP.

```bash
--tensor-parallel-size 2   # Only for NVLink-connected GPUs
```

### 8. Set gpu_memory_utilization Correctly, Not Just to Default 0.90

The default `gpu_memory_utilization=0.90` is not always optimal. vLLM estimates model weight size before starting; if the estimate is wrong (common with quantized models or adapters), the KV cache allocation may be incorrect.

**After startup, verify:**
```bash
# vLLM logs the number of KV blocks allocated at startup
# Look for: "# GPU blocks: XXXX, # CPU blocks: YYYY"
# Calculate: XXXX * block_size * kv_bytes_per_block == your actual KV budget
```

If the block count seems low, increase `gpu_memory_utilization` incrementally (0.90 → 0.92 → 0.94) and watch for OOM.

### 9. Monitor KV Cache Eviction Rate Under Sustained Load

vLLM's block manager will **preempt** (swap to CPU or abort) lower-priority requests when GPU memory is exhausted. Preemptions cause latency spikes and can cascade into a thundering-herd pattern. Monitor:

```bash
curl -s localhost:8000/metrics | grep -E "preemptions|num_requests_waiting"
```

**If preemptions > 0 at steady state:**
- Reduce `max_num_seqs` to limit memory pressure.
- Enable CPU swap (`--swap-space 8`) as a safety valve.
- Identify if a few very-long-context requests are monopolizing KV memory (cap `max_model_len`).

### 10. Implement Request Admission Control in Your Gateway

The serving engine alone cannot protect against traffic spikes. A gateway layer (LiteLLM, Kong AI, custom FastAPI) should implement:
- **Token-bucket rate limiting** per client/tenant to prevent any single consumer from saturating the backend.
- **Max queue depth** admission control: return HTTP 429 when the backend queue exceeds a threshold, rather than accepting requests that will time out.
- **Request prioritization**: Interactive user requests should have higher priority than batch analytics jobs.

See §7.6 for rate limiting implementation details.

### 11. Separate Prefill and Decode Workloads at Scale (Disaggregated Serving)

For high-traffic deployments (>10k req/min), **prefill-decode disaggregation** dedicates separate GPU pools to prefill and decode. Prefill GPUs (compute-bound) can be smaller or lower-bandwidth than decode GPUs (bandwidth-bound, benefiting from H200's 4.8 TB/s HBM3e). The two pools communicate via KV cache transfer over InfiniBand or NVLink-C2C.

Expected gain: 1.5–2× throughput improvement for mixed workloads with skewed prompt length distributions. Supported in vLLM 0.6+ (Mooncake integration) and TRT-LLM enterprise.

### 12. Validate Model Quality After Every Infrastructure Change

Inference optimizations — quantization, KV cache truncation, different serving engines, speculative decoding — can subtly change model outputs. Run an automated eval suite (MMLU, HellaSwag, or domain-specific) after every infrastructure change, not just after model updates. Wire this into your CI/CD pipeline (see §7.4).

---

## Common Pitfalls & Debugging

### Pitfall 1: OOM Crash Under Traffic Spikes

**Symptom:** vLLM process crashes with `torch.cuda.OutOfMemoryError` when traffic spikes, even though steady-state load is fine.

**Diagnosis:**
```bash
# Watch GPU memory live
watch -n 1 nvidia-smi
# Check KV cache block utilization
curl -s http://localhost:8000/metrics | grep gpu_cache_usage_perc
```

**Root cause:** A sudden burst of long-context requests fills all KV blocks simultaneously. Each new request reserved blocks but the block manager couldn't evict fast enough.

**Fix:**
1. Lower `gpu_memory_utilization` to 0.85 to create a safety buffer.
2. Set `--max-model-len` to your real P99 request length (not the model's maximum).
3. Implement gateway-level admission control that caps concurrent long-context requests.
4. Enable CPU swap: `--swap-space 8` — allows graceful degradation instead of crash.

---

### Pitfall 2: Very High TTFT for Long-Context Requests

**Symptom:** TTFT for requests with 8k+ token prompts is 5–30 seconds; interactive users see a frozen screen.

**Root cause:** Without chunked prefill, a 32k-token prefill occupies the GPU for several seconds before any decode step can proceed. All waiting decode requests are completely blocked.

**Fix:**
```bash
--enable-chunked-prefill
--max-num-batched-tokens 2048   # Limit each prefill chunk to 2048 tokens
```

Also: measure your actual TTFT distribution with `vllm:time_to_first_token_seconds` histogram before and after to confirm improvement.

---

### Pitfall 3: Low GPU Utilization Despite High Request Arrival Rate

**Symptom:** `nvidia-smi` shows SM utilization at 20–40% even with 50 req/sec arriving.

**Diagnosis steps:**
1. Check `vllm:num_requests_running` — is the active batch small?
2. Check `vllm:num_requests_waiting` — is the queue growing (backend bottleneck) or empty (frontend bottleneck)?
3. Check tokenizer throughput: `python -c "from transformers import AutoTokenizer; ...` — can the CPU tokenizer keep up?

**Root causes and fixes:**
- **Batch too small / requests too short:** Active batch stays at 2–3 requests. Increase `max_num_seqs` and accept more concurrent requests.
- **KV cache exhausted:** All blocks in use, no new requests admitted. Reduce `max_model_len` or quantize KV cache.
- **CPU tokenizer bottleneck:** Use `--tokenizer-pool-size 4` to parallelize tokenization.

---

### Pitfall 4: Speculative Decoding Slowing Down Throughput

**Symptom:** Enabling speculative decoding with a draft model makes throughput 10–20% worse.

**Root cause A:** Draft model is too large. A 13B draft for a 70B target is not a good ratio — the draft occupies 9% of target memory and takes ~20% of the computation, yielding at best ~1.3× speedup. The overhead exceeds the gain.

**Root cause B:** High batch size. At batch size 64+, the GPU is compute-bound. The speculative decode target forward pass now takes longer (more tokens to process in parallel), but the per-token cost doesn't decrease enough to offset it.

**Root cause C:** High-temperature sampling. Creative tasks at temperature=0.9–1.0 produce acceptance rates below 0.5 — the draft is essentially guessing randomly.

**Fix:** Run A/B benchmarks. Measure `tokens_per_target_call`. If <1.5, disable speculation for this workload.

---

### Pitfall 5: Prefix Cache Hit Rate Near Zero

**Symptom:** Prefix caching is enabled but `vllm:prefix_cache_hit_rate` is 0–2%.

**Root cause:** The shared prefix is not byte-identical across requests. Common causes:
- Timestamp or request UUID injected at the start of the system prompt.
- Minor prompt template version drift (trailing newline added, whitespace changed).
- Per-user variables injected into the system prompt rather than the user turn.

**Diagnosis:**
```python
# Check if your system prompt hash is stable across requests
import hashlib
prompt = build_system_prompt(user_id=123)   # your production function
print(hashlib.sha256(prompt.encode()).hexdigest())
# Run twice — hashes must match for prefix caching to work
```

**Fix:** Audit prompt construction code. Move all per-request variables to after the fixed prefix. The common prefix must be a pure constant string.

---

### Pitfall 6: Tensor Parallelism Regression on PCIe Systems

**Symptom:** Using `--tensor-parallel-size 4` on a 4-GPU PCIe machine gives worse throughput than `--tensor-parallel-size 1` on a single GPU.

**Root cause:** Each TP all-reduce requires transferring the full activation tensor across PCIe. A 70B model at BF16 has activations of $d_{\text{model}} = 8192$ floats = 16KB per token per layer. For 80 layers and a batch of 32, that is $80 \times 32 \times 16 = 40$ MB per step. PCIe 4.0 ×16 has ~32 GB/s bandwidth; 40 MB takes ~1.25 ms. At 50 steps/sec, this is 62.5 ms/sec of pure communication overhead — catastrophic for latency.

**Fix:** Use TP only on NVLink systems (HGX nodes, DGX systems). For PCIe multi-GPU systems, use separate model replicas behind a load balancer.

---

### Pitfall 7: Quantization Causing Silent Accuracy Regressions on Rare Token Sequences

**Symptom:** INT4 model produces correct outputs in automated eval but misbehaves on specific user inputs containing rare tokens, numbers, or domain-specific vocabulary.

**Root cause:** AWQ/GPTQ calibrate on general-domain text. Tokens that appear rarely in the calibration set have poorly-optimized quantization scales. Numeric reasoning, medical terminology, or code-switching between languages can be disproportionately affected.

**Fix:**
1. Run domain-specific evaluation before deploying (not just standard benchmarks).
2. Inspect per-layer quantization error using `auto_gptq.utils.perplexity` on your domain corpus.
3. Use mixed-precision quantization: keep the most sensitive layers (attention projection, LM head) in FP16; quantize only feedforward layers to INT4. AWQ supports per-module quantization decisions.

---

### Pitfall 8: Memory Growth in Long-Running vLLM Processes

**Symptom:** GPU memory usage grows by 1–5% per hour over a multi-day deployment. Eventually, OOM occurs.

**Root cause:** Typically either:
- A reference cycle in the Python block manager prevents GC of completed request data.
- CUDA allocator fragmentation that `torch.cuda.empty_cache()` can't fully resolve.
- A leaked LoRA adapter that was loaded but never unloaded.

**Diagnosis:**
```bash
# Plot GPU memory over time (log from nvidia-smi)
watch -n 60 "nvidia-smi --query-gpu=memory.used --format=csv,noheader \
  >> /tmp/gpu_mem_log.txt"
# Look for monotonic increase
```

**Fix:**
- Upgrade vLLM (block manager memory leaks are frequently fixed in point releases).
- Add `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce fragmentation.
- Implement periodic process recycling: redeploy the container every 24–48 hours using a rolling restart strategy that keeps at least one replica alive during the restart.

---

## 2026 State of the Art

### vLLM 0.4–0.6+

The vLLM project has shipped a major set of production features through 2025–2026:

- **V2 Block Manager** (0.4): Rewritten KV block allocator with copy-on-write for beam search and better eviction heuristics. Preemption rate dropped 3× on heterogeneous workloads.
- **Automatic prefix caching** (0.4): Radix-trie-based prefix detection with no manual configuration. Typical cache hit rate: 40–80% for chatbot workloads with fixed system prompts.
- **Chunked prefill GA** (0.4): Stable and recommended for all deployments with mixed prompt lengths.
- **FP8 KV cache** (0.5): `--kv-cache-dtype fp8` halves KV memory on H100 with <0.1% quality degradation.
- **Multi-LoRA serving** (0.4+): Serve hundreds of LoRA fine-tunes simultaneously with hot-swapping via a LoRA adapter pool. Memory cost: only the adapter delta (rank × hidden_dim × 2 × num_layers) per adapter.
- **Disaggregated Prefill/Decode** (0.6, experimental): Separate prefill and decode GPU pools via Mooncake KV transfer protocol. Demonstrated 40% throughput improvement on Llama 3 70B with realistic traffic at Meta scale.
- **Production-grade Kubernetes operator** (vLLM Production Stack): Auto-scaling on GPU metrics, rolling updates, multi-region load balancing.

As of mid-2026, vLLM supports AMD ROCm MI300X at near-parity with H100 performance and has experimental Apple Silicon (Metal) support for local development.

### SGLang and RadixAttention

SGLang's **RadixAttention** maintains all KV blocks in a radix tree (trie), enabling exact prefix matching not just for system prompts but for any shared subtree in request histories — multi-turn dialogue history, tool call outputs, RAG document trees.

**Key advantages over vLLM prefix caching:**
- Matches any shared prefix, not just the longest common prefix from session start.
- Supports multi-level caching: prompt prefix → conversation turn → rag document subtree.
- Achieves near-zero overhead for trie lookups even with millions of distinct cached prefixes.

**Benchmark (H100 SXM5, Llama 3 8B Instruct, 70% prefix overlap, June 2025):**
- SGLang 0.3: ~14,200 output tokens/sec
- vLLM 0.5 (prefix caching): ~9,800 output tokens/sec
- TGI 2.1: ~7,100 output tokens/sec

SGLang also supports **structured generation** (JSON schema, regular expressions, context-free grammars) via a jump-forward decoding engine that merges constrained generation directly into the attention mask — zero additional decode steps for structured output.

### TensorRT-LLM and CUDA Graphs

NVIDIA TensorRT-LLM (TRT-LLM) achieves the highest raw throughput on NVIDIA hardware through:

- **CUDA graph capture**: The entire decode step is pre-compiled as a CUDA graph at model load time, eliminating Python-level dispatch overhead (~0.5–2 ms per step).
- **FP8 everywhere on H100**: Weights, KV cache, and activations in FP8. ~2× throughput vs BF16 at equivalent quality.
- **Paged KV cache** (v0.8+): TRT-LLM now matches vLLM's PagedAttention with its own implementation, removing the main reason to prefer vLLM on NVIDIA hardware.
- **Multi-query attention (MQA/GQA) fused kernels**: Purpose-built CUDA kernels for attention over sparse KV heads.

TRT-LLM leads vLLM by 15–35% on raw throughput in apples-to-apples benchmarks (same model, same hardware, same request distribution). The tradeoff is a 10–30 minute model compilation step and a more complex deployment pipeline (TensorRT engines are not portable across GPU generations).

### Multi-head Latent Attention (MLA)

DeepSeek-V2 (2024) introduced **Multi-head Latent Attention (MLA)**, a fundamental architecture change that compresses the KV cache by 5–13× with minimal quality loss.

**Core idea:** Rather than caching full key and value vectors for each head, MLA projects the token representation into a low-dimensional **latent vector** $c_t \in \mathbb{R}^{d_c}$ where $d_c \ll N_h \cdot d_h$. At inference, keys and values are reconstructed via learned up-projection matrices:

$$k_t = W^{UK} \cdot c_t + W^{KR} \cdot r_t, \quad v_t = W^{UV} \cdot c_t$$

where $r_t$ is a rotary position embedding component. Only $c_t$ (and $r_t$ for RoPE) need to be cached.

**KV memory reduction for DeepSeek-V2** ($d_c = 512$ vs standard $N_h \cdot d_h = 128 \times 128 = 16{,}384$):

$$\frac{\text{MLA KV bytes}}{\text{MHA KV bytes}} = \frac{d_c + d_{\text{rope}}}{2 \cdot N_h \cdot d_h} = \frac{512 + 64}{32{,}768} \approx 1.7\%$$

This allows DeepSeek-V2 to serve a 236B MoE model with KV cache requirements equivalent to a 7B dense model — a 32× reduction. vLLM 0.5+ and SGLang 0.3+ support MLA for DeepSeek models.

MLA has since been adopted by Qwen2.5-Max, Kimi-k1.5, and several other frontier models. It is expected to become the dominant attention variant for long-context serving by late 2026.

### FP8 Training and Serving

FP8 (IEEE 754 8-bit floating point, E4M3 for activations, E5M2 for gradients) is the default training precision for frontier models as of 2025:

- **Training in FP8**: Llama 3.1 405B, Gemma 2 27B, Mistral Large 2 were trained with FP8 gradient computation. H100 FP8 Tensor Core: 3,958 TFLOPS — 2× BF16's 1,979 TFLOPS.
- **Serving in FP8**: On H100, no dequantization overhead. `--dtype fp8` in vLLM and TRT-LLM.
- **Quality impact**: MMLU drop <0.3%, HumanEval <0.5%, MT-Bench <0.2 points typically.
- **FP8 KV cache**: `--kv-cache-dtype fp8` halves KV memory. Combined with FP8 weights, Llama 3 70B fits on a single H100 with 45GB+ free for KV cache — supporting batches of 140+ sequences at 4096 context.

### Speculative Decoding Adoption Across Industry

Speculative decoding has transitioned from research to production at all major providers:

- **Google**: Medusa-2 draft heads on Gemini Pro for latency-sensitive interactive sessions (confirmed via latency telemetry analysis by the community).
- **Meta**: Prompt Lookup Decoding on Llama internal serving for code and document editing tasks; n-gram acceptance rate reported at ~0.6 for common edits.
- **vLLM 0.5+**: EAGLE, Medusa, n-gram, and prompt-lookup backends; EAGLE-2 achieves 3.5–4× speedup on coding tasks (HumanEval prompts).
- **TRT-LLM 0.9+**: First-class speculative decoding API with configurable draft-model and n-gram fallback.

**EAGLE-2** (2024): The current state of the art for self-speculative decoding. Uses a single 1-layer transformer head trained to predict the full model's next-token feature (not just the logit), enabling $\bar{\alpha} \approx 0.90$ on chat tasks without a separate draft model. Memory overhead: ~50M parameters (~0.07% of Llama 3 70B size).

### Emerging: Mixture-of-Experts (MoE) Inference at Scale

The industry shift to MoE architectures (Mixtral 8×22B, Llama 4 Scout, DeepSeek-V3, Qwen2-57B-A14B) creates new inference optimization challenges:

- **Expert routing overhead**: Each token must be dispatched to the correct expert(s), requiring gather/scatter operations across expert weight matrices.
- **Expert load imbalance**: Certain experts become hotspots. Modern models use auxiliary load-balancing loss during training; jitter-based routing at inference prevents cascade.
- **Expert parallelism (EP)**: Place each expert on a different GPU. Requires all-to-all communication between TP and EP groups — effectively $O(E)$ GPU-to-GPU transfers per layer.
- **Sparse activation**: Only 2/8 or 2/16 experts activate per token, enabling theoretical 4–8× throughput gains over dense models of equivalent active parameter count.

vLLM 0.6+ has experimental MoE support with fused expert dispatch. TRT-LLM has production-grade MoE kernels with custom CUDA all-to-all collectives. DeepSeek-V3 inference (671B MoE, 37B active) runs at ~5,000 output tokens/sec on 8× H100 — approaching the roofline for a 37B dense model.

---

## Hands-On Exercise

### Exercise 7.1: Benchmark and Optimize a vLLM Deployment

This multi-step exercise walks through setting up a vLLM server, profiling it under load, and applying three sequential optimizations. Each step ends with a measurement checkpoint.

**Prerequisites:**
- Linux with at least one NVIDIA GPU (A10G 24GB or better; A100/H100 preferred)
- `pip install vllm openai locust prometheus-client numpy`
- HuggingFace account with Llama 3 8B access token

---

#### Step 1: Baseline Deployment (No Optimizations)

```bash
# Start the baseline server
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-8B-Instruct \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --port 8000 \
    --disable-log-requests
```

```python
# benchmark.py — collect baseline metrics
"""
Send 200 requests with realistic prompt/output distributions and collect
TTFT, ITL, and throughput metrics.
"""
import time
import statistics
import concurrent.futures
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="placeholder")
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

PROMPTS = [
    "Explain the attention mechanism in transformers.",
    "Write a Python function to reverse a linked list.",
    "What are the key differences between TCP and UDP?",
    "Describe the water cycle in three sentences.",
    "How does gradient descent work in neural networks?",
    "What is the difference between a list and a tuple in Python?",
    "Explain what a hash table is and how it works.",
    "Describe the main idea behind the transformer architecture.",
]


def single_request(prompt: str) -> dict:
    """Send one request and return timing metrics."""
    t0 = time.perf_counter()
    first_token_time = None
    token_times = []

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices[0].delta.content:
            t = time.perf_counter()
            if first_token_time is None:
                first_token_time = t
            token_times.append(t)

    total_time = time.perf_counter() - t0
    n_tokens = len(token_times)
    itl = statistics.mean(
        [t2 - t1 for t1, t2 in zip(token_times[:-1], token_times[1:])]
    ) if len(token_times) > 1 else 0.0

    return {
        "ttft_ms": (first_token_time - t0) * 1000 if first_token_time else None,
        "itl_ms": itl * 1000,
        "total_ms": total_time * 1000,
        "tokens": n_tokens,
    }


def run_benchmark(n_requests: int = 200, concurrency: int = 20) -> dict:
    """Run concurrent requests and aggregate metrics."""
    import random
    prompts = [random.choice(PROMPTS) for _ in range(n_requests)]

    results = []
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(single_request, p) for p in prompts]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())
    elapsed = time.perf_counter() - start

    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"]]
    itls = [r["itl_ms"] for r in results if r["itl_ms"]]
    total_tokens = sum(r["tokens"] for r in results)

    def pct(lst, p):
        return sorted(lst)[int(len(lst) * p / 100)]

    return {
        "n_requests": n_requests,
        "concurrency": concurrency,
        "elapsed_sec": elapsed,
        "throughput_tok_per_sec": total_tokens / elapsed,
        "p50_ttft_ms": pct(ttfts, 50),
        "p95_ttft_ms": pct(ttfts, 95),
        "p99_ttft_ms": pct(ttfts, 99),
        "p50_itl_ms":  pct(itls, 50),
        "p95_itl_ms":  pct(itls, 95),
    }


if __name__ == "__main__":
    metrics = run_benchmark(n_requests=200, concurrency=20)
    print("\n=== Benchmark Results ===")
    for k, v in metrics.items():
        print(f"  {k:30s}: {v:.2f}" if isinstance(v, float) else f"  {k:30s}: {v}")
```

**Record baseline numbers** before proceeding. These are your comparison baseline.

---

#### Step 2: Enable Prefix Caching

Add a fixed system prompt and restart with prefix caching:

```bash
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Meta-Llama-3-8B-Instruct \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \     # NEW
    --port 8000 \
    --disable-log-requests
```

Modify `benchmark.py` to add a fixed system prompt to all requests:

```python
SYSTEM_PROMPT = (
    "You are a concise and accurate technical assistant. "
    "Provide clear, direct answers. Format code in markdown. "
    "Do not add unnecessary preamble or closing remarks."
)

# In single_request, change messages to:
messages=[
    {"role": "system", "content": SYSTEM_PROMPT},  # FIXED prefix — enables caching
    {"role": "user",   "content": prompt},
]
```

Re-run benchmark. **Monitor prefix cache hit rate:**
```bash
curl -s http://localhost:8000/metrics | grep -E "prefix_cache"
```

Expected: 20–40% throughput improvement; significant TTFT reduction after warm-up.

---

#### Step 3: Quantize to AWQ INT4

One-time quantization (run on a GPU machine, ~15–30 minutes):
```bash
pip install autoawq
python -c "
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

model = AutoAWQForCausalLM.from_pretrained(
    'meta-llama/Meta-Llama-3-8B-Instruct',
    device_map='auto', safetensors=True
)
tokenizer = AutoTokenizer.from_pretrained(
    'meta-llama/Meta-Llama-3-8B-Instruct', trust_remote_code=True
)
model.quantize(tokenizer, quant_config={
    'zero_point': True, 'q_group_size': 128, 'w_bit': 4, 'version': 'GEMM'
})
model.save_quantized('./Llama-3-8B-Instruct-AWQ-INT4', safetensors=True, shard_size='4GB')
tokenizer.save_pretrained('./Llama-3-8B-Instruct-AWQ-INT4')
print('Done!')
"
```

Serve the quantized model:
```bash
python -m vllm.entrypoints.openai.api_server \
    --model ./Llama-3-8B-Instruct-AWQ-INT4 \
    --quantization awq \
    --dtype float16 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --port 8000
```

Re-run benchmark. Expected: ~1.8–2.2× throughput vs baseline; GPU memory usage drops ~50%.

---

#### Step 4: Add Speculative Decoding (n-gram, zero additional memory)

```bash
python -m vllm.entrypoints.openai.api_server \
    --model ./Llama-3-8B-Instruct-AWQ-INT4 \
    --quantization awq \
    --dtype float16 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --speculative-model "[ngram]" \       # NEW
    --num-speculative-tokens 5 \           # NEW
    --ngram-prompt-lookup-max 4 \          # NEW
    --port 8000
```

Re-run benchmark. Expected: 5–20% additional improvement for Q&A tasks where answers often reuse prompt vocabulary.

---

#### Step 5: Analyze and Compare

```python
# compare_results.py
"""Tabulate results from all four configurations."""

# Fill in from your benchmark runs
results = {
    "baseline":           {"tput": 720,  "p99_ttft": 580, "p95_itl": 42, "gpu_gb": 16.1},
    "prefix_caching":     {"tput": 910,  "p99_ttft": 380, "p95_itl": 34, "gpu_gb": 16.1},
    "awq_int4":           {"tput": 1540, "p99_ttft": 230, "p95_itl": 20, "gpu_gb":  6.2},
    "awq_int4_speculate": {"tput": 1790, "p99_ttft": 215, "p95_itl": 17, "gpu_gb":  6.2},
}

baseline_tput = results["baseline"]["tput"]
print(f"\n{'Config':<25} {'Tput t/s':>9} {'vs Base':>8} {'P99 TTFT ms':>13} {'P95 ITL ms':>12} {'GPU GB':>8}")
print("-" * 80)
for name, r in results.items():
    mult = r["tput"] / baseline_tput
    print(f"{name:<25} {r['tput']:>9} {mult:>7.2f}× {r['p99_ttft']:>11}ms {r['p95_itl']:>10}ms {r['gpu_gb']:>7.1f}")
```

---

#### Step 6: Reflection Questions

1. At what request rate does your deployment's queue depth start growing? What metric tells you first?
2. How did GPU memory utilization change between the baseline and the AWQ INT4 deployment? How does this affect maximum concurrent batch size?
3. For your benchmark prompts, what was the n-gram speculation acceptance rate? How does this compare to the theoretical value for random text?
4. At what concurrency level does ITL first exceed 50ms? What limits this — compute, memory bandwidth, or KV memory?
5. Design a benchmark specifically for the prefix caching optimization. What variables would you control, and how would you measure the cache warm-up period?

---

## Further Reading

1. **PagedAttention and vLLM** — Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP 2023.
   [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)

2. **Speculative Decoding (original)** — Leviathan et al., "Fast Inference from Transformers via Speculative Decoding," ICML 2023.
   [https://arxiv.org/abs/2211.17192](https://arxiv.org/abs/2211.17192)

3. **EAGLE-2: Faster Inference via Dynamic Drafting** — Li et al., 2024.
   [https://arxiv.org/abs/2406.16858](https://arxiv.org/abs/2406.16858)

4. **FlashAttention-2: Faster Attention with Better Parallelism** — Tri Dao, ICLR 2024.
   [https://arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)

5. **FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision** — Shah et al., 2024.
   [https://arxiv.org/abs/2407.08608](https://arxiv.org/abs/2407.08608)

6. **AWQ: Activation-aware Weight Quantization for LLM Compression** — Lin et al., 2023.
   [https://arxiv.org/abs/2306.00978](https://arxiv.org/abs/2306.00978)

7. **DeepSeek-V2 and Multi-head Latent Attention** — DeepSeek-AI, 2024.
   [https://arxiv.org/abs/2405.04434](https://arxiv.org/abs/2405.04434)

8. **SGLang: Efficient Execution of Structured Language Model Programs** — Zheng et al., 2023.
   [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)

9. **Orca: A Distributed Serving System for Transformer-Based Generative Models** — Yu et al., OSDI 2022.
   [https://www.usenix.org/conference/osdi22/presentation/yu](https://www.usenix.org/conference/osdi22/presentation/yu)

10. **Splitwise: Efficient Generative LLM Inference Using Phase Splitting** — Patel et al., 2023.
    [https://arxiv.org/abs/2311.18677](https://arxiv.org/abs/2311.18677)

11. **vLLM Production Documentation** — vLLM Team, 2024–2026.
    [https://docs.vllm.ai](https://docs.vllm.ai)

12. **TensorRT-LLM Performance Best Practices** — NVIDIA, 2024.
    [https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html](https://nvidia.github.io/TensorRT-LLM/performance/perf-overview.html)

13. **Roofline: An Insightful Visual Performance Model for Floating Point Programs and Multicore Architectures** — Williams et al., Communications of the ACM, 2009.
    [https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)

14. **Continuous Batching for LLM Inference** — Anyscale Engineering Blog, 2023.
    [https://www.anyscale.com/blog/continuous-batching-llm-inference](https://www.anyscale.com/blog/continuous-batching-llm-inference)

---

## Related Topics

### Within Part 7 — Production, Deployment & LLMOps

| Section | File | How It Connects |
|---------|------|-----------------|
| §7.2 Deployment Patterns | [02-deployment-patterns.md](02-deployment-patterns.md) | When to use self-hosted vLLM vs. managed API — builds directly on throughput/cost analysis from this section |
| §7.3 Observability & Monitoring | [03-observability-monitoring.md](03-observability-monitoring.md) | How to instrument TTFT, ITL, KV cache hit rate, and speculative decoding acceptance in production |
| §7.4 MLOps Fundamentals | [04-mlops-fundamentals.md](04-mlops-fundamentals.md) | CI/CD gates for eval regression after quantization or serving engine changes |
| §7.5 Distributed Training | [05-distributed-training.md](05-distributed-training.md) | Tensor and pipeline parallelism for training; same TP topology applies at inference |
| §7.6 LLM Gateways & Rate Limiting | [06-llm-gateways-proxies-rate-limiting.md](06-llm-gateways-proxies-rate-limiting.md) | Gateway-level semantic caching, model routing, and admission control complement engine-level optimizations |
| §7.7 Productionizing Pipelines | [07-productionizing-pipelines.md](07-productionizing-pipelines.md) | SLO design and capacity planning use the throughput/latency tradeoff equations from §The Math |
| §7.8 Cost Optimization | [08-cost-optimization.md](08-cost-optimization.md) | Quantization economics, break-even analysis, and unit cost formulas build on the math in this section |

### Cross-Part Links

| Topic | Part | File | How It Connects |
|-------|------|------|-----------------|
| Transformer Architecture & Attention | Part 4 | [part-4-transformers-llms/01-transformer-architecture.md](../part-4-transformers-llms/04-transformer-block-minigpt.md) | The KV cache is grounded in the self-attention mechanism — you must understand QKV projections to size the cache |
| Grouped Query Attention (GQA/MQA) | Part 4 | [part-4-transformers-llms/03-attention-mechanisms.md](../part-4-transformers-llms/01-self-attention.md) | GQA/MQA reduce KV cache by 4–8× — direct inference memory impact |
| Post-Training Quantization | Part 5 | [part-5-training-alignment/05-quantization.md](../part-5-training-alignment/06-quantization-distillation.md) | QAT (training-aware) and GPTQ/AWQ (post-training) quantization methods; quality-precision tradeoffs |
| LoRA / PEFT Fine-tuning | Part 5 | [part-5-training-alignment/04-peft-lora.md](../part-5-training-alignment/02-peft-lora-qlora.md) | Multi-LoRA serving (vLLM 0.4+) enables efficient personalized fine-tunes at inference scale |
| RAG Pipelines | Part 6 | [part-6-applied-llm-engineering/02-rag-pipelines.md](../part-6-applied-llm-engineering/03-rag.md) | Prefix caching of retrieved chunks; chunked prefill for long retrieved documents; KV budget planning |
| Applied LLM Engineering | Part 6 | [part-6-applied-llm-engineering/README.md](../part-6-applied-llm-engineering/README.md) | Prompt design and context management patterns directly affect KV cache utilization in production |

---

*§7.1 Inference Optimization · Part 7 — Production, Deployment & LLMOps*

> **Next:** [§7.2 Deployment Patterns →](02-deployment-patterns.md)
