# 5.6 Quantization, Distillation & Compression

> [← Part 5 index](README.md) · [Course home](../README.md)

**TL;DR.** Quantization maps floating-point model weights (and optionally activations) to lower-bit integer or reduced-precision floating-point representations, cutting memory footprint by 2–8x and enabling faster integer arithmetic on modern hardware. Knowledge distillation trains a compact "student" model to mimic the full output distribution of a large "teacher" model, transferring knowledge at the level of soft probability vectors rather than hard labels. Together these techniques form the primary compression toolkit for large language models: a 70B parameter model that requires ~140 GB VRAM at FP16 can be served in ~35 GB at INT4, fitting on a single A100 80 GB or two consumer RTX 4090s. Modern practice routinely combines both — distill first to reduce parameter count, then quantize the resulting student for deployment — and further extends to speculative decoding, GGUF k-quants for CPU inference, FP8 for frontier training, and data-driven distillation pipelines such as DeepSeek-R1 to Qwen.

---

## Definition

**Quantization** is the process of mapping a continuous or high-precision discrete set of values to a smaller, lower-precision set. In the context of neural networks, it most commonly refers to reducing the numeric precision of weight tensors and/or activation tensors from 32-bit floating-point (FP32) or 16-bit floating-point (FP16/BF16) to 8-bit integers (INT8), 4-bit integers (INT4), or reduced-precision floating-point formats (FP8). Quantization is applied either after training (post-training quantization, PTQ) or during training (quantization-aware training, QAT). The primary goals are (1) reduced memory bandwidth and storage, (2) accelerated inference via integer arithmetic units, and (3) enabling deployment on memory-constrained hardware.

**Knowledge distillation** is a model compression technique introduced by Hinton, Vinyals, and Dean (2015) in which a smaller "student" network is trained to reproduce the output distribution of a larger, pre-trained "teacher" network. Rather than training the student on hard one-hot labels, the student is trained to match the teacher's soft probability vectors (softmax outputs at elevated temperature), which carry richer inter-class similarity information. Distillation can also operate on intermediate representations — hidden states, attention maps, or feature maps — enabling the student to internalize the teacher's internal computation, not just its final predictions. In the context of large language models, modern distillation pipelines often operate at the data level: the teacher generates synthetic reasoning traces or fine-tuning data, and the student is trained on that data via standard supervised fine-tuning.

**Model compression** is the broader umbrella encompassing quantization, distillation, weight pruning (removing near-zero weights), low-rank factorization (decomposing weight matrices into lower-rank products), and efficient architecture design (MoE, grouped-query attention). This chapter focuses on quantization and distillation, which together dominate practical LLM deployment workflows as of mid-2026.

---

## Intuition

### Quantization: measuring to the nearest centimeter

Imagine measuring people's heights. A research instrument might record to the nearest 0.1 mm — that precision is useful in a biomechanics lab but overkill for ordering standard-size clothing. Rounding every measurement to the nearest centimeter loses at most 5 mm of precision per reading, yet the data now occupies roughly one-third the storage and can be processed with much simpler arithmetic.

Neural network weights are analogous. A trained transformer has hundreds of millions of weight values distributed roughly normally around zero, with most weights falling in the range $[-1, 1]$. Storing each as a 32-bit float provides about 7 decimal digits of precision — far more than the effective precision needed to preserve model behavior. Rounding to 8-bit integers (256 distinct values) or even 4-bit integers (16 distinct values) per weight loses information, but the loss is bounded and, if the quantization grid is calibrated to the actual weight distribution, the impact on downstream task accuracy is surprisingly small.

The key insight is that neural networks are trained with stochastic gradient descent and are therefore inherently noise-tolerant. Small perturbations to individual weights are smoothed out by the averaging behavior of large matrix multiplications. Quantization introduces a systematic, bounded perturbation — and for weights, that perturbation is typically much smaller than the noise the model already ignores.

### Distillation: the master craftsman and the apprentice

A master glassblower (the teacher) has spent decades developing intuition: she knows that a given lump of molten glass, at this temperature, with this viscosity, should be blown with just enough pressure for the walls to reach 2 mm thickness before the glass cools. A new apprentice (the student) could learn purely by trial and error — producing vessels and observing which crack (hard labels: "cracked" or "intact"). But that wastes enormous time and discards almost everything the master knows.

Instead, the master narrates her process: "This piece is 70% likely to need a second gather of glass; I'm only 40% sure the stem is long enough; I'm very confident the base is correct." The apprentice learns from the master's uncertainty and reasoning, not just the final outcome. This is the essence of soft-label distillation: the teacher's probability distribution over all classes encodes relationships between classes that a one-hot label cannot.

In language model distillation, the teacher's logit distribution over the vocabulary reveals which tokens are plausible alternatives to the correct token — information that helps the student learn the structure of language rather than just memorizing surface-level patterns.

### Why compression matters at scale

Serving a single 70B-parameter model at FP16 requires approximately 140 GB of GPU VRAM just to hold the weights, plus additional memory for KV cache and activations. In mid-2026 pricing, a node with 8x H100 80 GB GPUs (640 GB total) costs roughly $20–30/hour on major cloud providers. INT4 quantization reduces the weight footprint to ~35 GB, fitting the entire model on a single H100 80 GB with room for a generous KV cache, reducing per-request serving costs by 4–8x depending on batch size and KV cache efficiency. For edge deployment on mobile devices with 8–16 GB unified memory, INT4 is often the only viable option for models above 3B parameters.

---

## The Math

### 1. Uniform Affine Quantization

The foundational quantization scheme maps a floating-point value $x$ to a $b$-bit integer using a linear (affine) transformation parameterized by a **scale** $s > 0$ and a **zero-point** $z \in \mathbb{Z}$.

**Quantization:**
$$x_q = \mathrm{clamp}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\; 0,\; 2^b - 1\right)$$

**Dequantization:**
$$\hat{x} = s \cdot (x_q - z)$$

The scale maps the full floating-point range $[x_{\min}, x_{\max}]$ to the integer range $[0, 2^b - 1]$:

$$s = \frac{x_{\max} - x_{\min}}{2^b - 1}$$

The zero-point maps the floating-point zero to its nearest integer representation:

$$z = \mathrm{round}\!\left(-\frac{x_{\min}}{s}\right)$$

This ensures that true zero in floating-point maps exactly to the integer $z$, which matters for sparse activations (e.g., after ReLU).

**Symmetric quantization** simplifies computation by forcing $z = 0$ and centering the range symmetrically around zero:

$$s = \frac{\max(|x_{\max}|,\, |x_{\min}|)}{2^{b-1} - 1}$$

With $z = 0$, dequantization is a single multiply: $\hat{x} = s \cdot x_q$. Symmetric quantization is standard for weights (which are typically centered near zero); asymmetric quantization is preferred for activations with asymmetric distributions (e.g., post-ReLU activations in the range $[0, r]$).

**Quantization error:**

For any value $x$ in the representable range, the quantization error is bounded by half the scale:

$$\epsilon = |x - \hat{x}| = |x - s \cdot (x_q - z)| \leq \frac{s}{2}$$

This is because $\mathrm{round}(\cdot)$ introduces at most $\pm 0.5$ of rounding error, and dequantization multiplies by $s$.

**Clipping and calibration:** if $x$ falls outside the range $[x_{\min}, x_{\max}]$ used to compute $s$, it is clipped to the boundary of the representable range. This introduces **clipping error** that can exceed $s/2$. Choosing $x_{\min}$ and $x_{\max}$ from actual data (a **calibration set**) rather than the theoretical minimum/maximum of the weight tensor avoids over-expanding the range to cover rare outliers, which would coarsen the quantization grid for the bulk of the values. Common calibration strategies include using the empirical min/max, percentile clipping (e.g., $[1\text{st}, 99\text{th}]$ percentile), or minimizing the mean squared quantization error (MSEQ) over the calibration set.

### 2. Post-Training Quantization vs. Quantization-Aware Training

**Post-Training Quantization (PTQ)** applies quantization to an already-trained model. No gradients are required. A small calibration dataset (typically 128–512 samples) is passed through the model to collect activation statistics and compute per-layer or per-channel scale factors. PTQ is fast (minutes to hours) but may degrade accuracy, especially at INT4 and below.

**Quantization-Aware Training (QAT)** simulates quantization during the forward pass while keeping full-precision weights for the optimizer update. In the forward pass:

$$x_q = \mathrm{round}\!\left(\frac{x}{s}\right) + z, \qquad \hat{x} = s \cdot (x_q - z)$$

The problem is that $\mathrm{round}(\cdot)$ has zero gradient almost everywhere and undefined gradient at discontinuities. The standard solution is the **Straight-Through Estimator (STE)** (Bengio et al. 2013):

$$\frac{\partial \mathcal{L}}{\partial x} \approx \frac{\partial \mathcal{L}}{\partial \hat{x}} \cdot \mathbf{1}[x_{\min} \leq x \leq x_{\max}]$$

That is, the gradient is passed through the rounding operation unchanged (hence "straight-through"), but zeroed out for clipped values. This provides a useful gradient signal despite the non-differentiability of rounding.

**Weight-only vs. W+A quantization:**

- **Weight-only quantization** stores weights in low precision (INT4 or INT8) but dequantizes them to FP16 before performing the matrix multiplication. Memory bandwidth is reduced (weights are loaded in low precision), but the actual arithmetic remains in FP16/BF16. This is the dominant approach for LLM serving on GPUs (GPTQ, AWQ, bitsandbytes).

- **W+A quantization** quantizes both weights and activations, enabling integer matrix multiplications (INT8 x INT8 to INT32 accumulation). This provides additional throughput gains from integer arithmetic units but requires careful handling of activation outliers that are common in transformer hidden states.

**Activation outliers in large language models:** hidden states in transformers (especially at large scale) contain systematic outliers — a small fraction of feature dimensions (< 1%) have magnitudes 10–100x larger than typical. These outliers prevent aggressive activation quantization because they force a large scale factor that wastes most of the integer grid on representing the bulk of normal-range values. LLM.int8() (Dettmers et al. 2022) handles outliers by decomposing the matrix multiplication: outlier columns are kept in FP16, and remaining columns use INT8. SmoothQuant (Xiao et al. 2022) migrates the quantization difficulty from activations to weights by applying a per-channel scaling transformation.

### 3. GPTQ

GPTQ (Frantar et al. 2022) is a PTQ method that quantizes each weight layer by minimizing the layer-wise reconstruction error:

$$\min_{\hat{W}} \| W X - \hat{W} X \|_F^2$$

where $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ is the original weight matrix, $\hat{W}$ is the quantized version, and $X \in \mathbb{R}^{d_{\text{in}} \times n}$ is the matrix of $n$ layer inputs from the calibration data.

This objective can be rewritten per-row as:

$$\min_{\hat{w}} \| w^\top X - \hat{w}^\top X \|_2^2$$

The Hessian of this quadratic objective with respect to $w$ is:

$$H = 2 X X^\top \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$$

GPTQ is built on the **Optimal Brain Quantization (OBQ)** framework. When a single weight $w_q$ is quantized (introducing error $\delta w_q = \hat{w}_q - w_q$), the remaining unquantized weights are updated to compensate:

$$\delta W_{:, -q} = -\frac{\delta w_q}{[H^{-1}]_{qq}} \cdot H^{-1}_{:, q}$$

where $[H^{-1}]_{qq}$ is the $(q,q)$ entry of the inverse Hessian and $H^{-1}_{:,q}$ is the $q$-th column.

In practice, GPTQ processes weights in blocks (e.g., 128 columns at a time) and uses a Cholesky decomposition of $H^{-1}$ for numerical stability. The key algorithmic innovations are:

1. **Arbitrary quantization order within a block**: process columns left-to-right within each block; compensate remaining columns in the same block.
2. **Lazy batch updates**: accumulate weight updates and apply them at block boundaries rather than after every weight, improving GPU utilization.
3. **Chunked Cholesky**: decompose $H^{-1}$ incrementally to handle the case where $H$ is nearly singular (common when calibration data is limited).

With **group quantization** (group size 128), each group of 128 consecutive input channels shares a scale and zero-point. This provides a fine-grained quantization grid at the cost of a small overhead for storing per-group scale/zero-point constants. At 4-bit group quantization with group size 128, effective bit-width is approximately 4.25 bits/parameter (4 bits for values + 16 bits scale + 8 bits zero-point amortized over 128 values).

### 4. AWQ

AWQ (Activation-aware Weight Quantization, Lin et al. 2023) starts from the observation that not all weights in a layer are equally important: weights that multiply high-magnitude activation channels contribute more to the layer output and therefore cause more error when quantized.

**Salient channel detection:** define the salience of input channel $j$ as the expected absolute magnitude of the corresponding activation:

$$s_j = \mathbb{E}_{x \sim \mathcal{D}}\!\left[|x_j|\right]$$

where $\mathcal{D}$ is the calibration distribution. High-$s_j$ channels are salient.

**Per-channel scaling:** AWQ applies a per-channel scale $\alpha_j > 0$ to the weights and absorbs the inverse into the adjacent operator (LayerNorm scale, embedding output, or activation):

$$\tilde{W}_{:,j} = W_{:,j} / \alpha_j, \qquad \tilde{X}_{:,j} = X_{:,j} \cdot \alpha_j$$

The matrix product is preserved exactly: $\tilde{W} \tilde{X} = W X$. But quantizing $\tilde{W}$ instead of $W$ reduces the quantization error on salient channels: by dividing salient weights by $\alpha_j > 1$, their magnitudes are reduced, and the shared quantization grid (determined by the full range of $\tilde{W}$) allocates more levels to the remaining weights without being stretched by large-magnitude salient weights.

**Optimal $\alpha_j$:** AWQ selects $\alpha_j = s_j^\gamma$ for a scalar $\gamma \in [0, 1]$ tuned by grid search over the calibration set to minimize quantization error. Typically $\gamma \approx 0.5$ works well. No gradient computation is required.

**Comparison to GPTQ:** AWQ tends to produce slightly higher quality on instruction-following tasks while being simpler to implement. GPTQ with ExLlamaV2 kernels can achieve higher raw throughput due to specialized GPU kernels optimized for the GPTQ format. In practice, both are widely deployed and the quality difference at 4-bit on 7B–70B models is small.

### 5. GGUF / llama.cpp k-quants

The GGUF format (used by llama.cpp and Ollama) implements a family of **k-quant** schemes designed for efficient CPU inference with optional GPU offloading.

**Block quantization:** weights are divided into blocks of 32 or 256 consecutive values. Each block has its own scale (and optionally minimum) stored at higher precision (FP16 or FP32). This limits the impact of outlier values to a single block.

Key formats (mid-2026 standard):

| Format | Weight bits | Scale precision | Notes |
|--------|------------|-----------------|-------|
| Q8_0 | 8 | FP16 per 32 | Near-FP16 quality; 2x compression |
| Q5_K_M | 5 | FP16 per 256 + 6-bit for key layers | Good quality/size tradeoff |
| Q4_K_M | 4 | FP16 per 256 + 6-bit for key layers | Standard local deployment |
| Q3_K_M | 3 | FP16 per 256 + 4-bit for key layers | Aggressive; noticeable quality loss |
| Q2_K | 2 | FP16 per 16 | Maximum compression; significant degradation |

The `_K` suffix denotes the k-quant family (using super-block quantization). The `_M` suffix denotes the "medium" quality preset, which uses higher-precision quantization for attention and feed-forward matrices that are most sensitive to quantization error.

**CPU+GPU hybrid inference:** llama.cpp supports partial model offloading via the `n_gpu_layers` parameter. Layers assigned to the GPU run in GPU memory; remaining layers execute on CPU. This enables running models that exceed GPU memory by using system RAM for the overflow, at the cost of PCIe bandwidth overhead on the CPU-GPU boundary layers.

**Ollama** uses GGUF as its standard model format, making Q4_K_M the de facto standard for local LLM deployment on consumer hardware as of mid-2026.

### 6. NF4 and QLoRA (bitsandbytes)

**NormalFloat4 (NF4)** is a 4-bit data type introduced in QLoRA (Dettmers et al. 2023) that is optimized for weight tensors following a standard normal distribution. Unlike uniform INT4 quantization (which places grid points at equal intervals), NF4 places grid points at the **quantiles** of the standard normal distribution, minimizing expected quantization error for normally distributed values.

**NF4 grid construction:** given 16 quantization levels, the $i$-th grid point (for $i = 0, 1, \ldots, 15$) is:

$$q_i = \Phi^{-1}\!\left(\frac{i + 0.5}{16}\right)$$

where $\Phi^{-1}$ is the quantile function (inverse CDF) of the standard normal. The resulting 16 values are then linearly normalized to $[-1, 1]$ so that the maximum absolute value equals 1.

This construction ensures that each of the 16 bins contains an equal probability mass under $\mathcal{N}(0, 1)$. Because pre-trained LLM weights are approximately normal (after accounting for per-block scale), NF4 minimizes the expected squared quantization error $\mathbb{E}[(x - \hat{x})^2]$ among all 4-bit quantization schemes for normal inputs.

**Double quantization:** the per-block scale constants themselves (one FP32 scale per 64-weight block, for example) consume additional memory. QLoRA quantizes the scale constants from FP32 to FP8 (or INT8), saving approximately:

$$\Delta \text{bits/param} = \frac{32 - 8}{64} = 0.375 \text{ bits/parameter}$$

This reduces the effective bit-width from 4.5 bits/parameter (4-bit weights + FP32 scales amortized over 64 values) to approximately 4.125 bits/parameter.

**Paged optimizers:** during QLoRA fine-tuning, optimizer states (e.g., Adam's first and second moments) consume 2 bytes x 2 x number of adapter parameters. For large batches or long sequences, these states plus activations can cause GPU out-of-memory errors. bitsandbytes implements paged optimizers that automatically evict optimizer state pages to CPU RAM when GPU memory is under pressure and page them back when needed. This enables fine-tuning of 65B-parameter models on a single 48 GB A6000 or A100 GPU.

### 7. FP8 Training and Inference

NVIDIA's Hopper (H100/H200) and Blackwell (B200/GB200) architectures include hardware support for 8-bit floating-point arithmetic in Tensor Core matrix multiply units. Two FP8 formats are defined:

- **E4M3** (4 exponent bits, 3 mantissa bits): representable range $[-448, 448]$; higher precision; preferred for weights and forward-pass activations.
- **E5M2** (5 exponent bits, 2 mantissa bits): representable range $[-57344, 57344]$; higher dynamic range; preferred for gradients, which can span a wider range.

**FP8 training workflow:**
1. Maintain **master weights** in BF16 or FP32 (for numerical stability of the optimizer).
2. Before each forward pass, cast weights and activations to E4M3 for matrix multiplications.
3. Accumulate matrix multiply outputs in FP32.
4. Cast gradients to E5M2 for backward-pass matrix multiplications.
5. Apply loss scaling to prevent gradient underflow in low-precision formats.

**Loss scaling:** FP8 has limited dynamic range compared to FP16. Gradients are typically small (e.g., $10^{-4}$ to $10^{-2}$) and may underflow to zero in E5M2. Loss scaling multiplies the loss by a large constant $S$ before computing gradients, then divides gradients by $S$ before the optimizer step. Dynamic loss scaling adjusts $S$ automatically based on whether overflow/underflow is detected.

NVIDIA's **Transformer Engine** library provides automatic FP8 casting with per-tensor and per-channel scaling factors, integrating seamlessly with PyTorch and enabling FP8 training with minimal code changes. FP8 training has become the standard for frontier model training as of mid-2026, with reported throughput improvements of 1.3–2x over BF16 on H100 hardware.

### 8. Memory and Throughput Summary

The following table gives approximate VRAM requirements and relative inference throughput for a 7B and 70B parameter dense model across common precision formats (mid-2026 estimates on NVIDIA A100/H100 hardware).

| Format | Bits | 7B VRAM (GB) | 70B VRAM (GB) | Relative throughput (tokens/s, normalized to FP16) |
|--------|------|-------------|--------------|-----------------------------------------------------|
| FP32 | 32 | ~28 | ~280 | 0.5x |
| FP16 | 16 | ~14 | ~140 | 1.0x (baseline) |
| BF16 | 16 | ~14 | ~140 | 1.0x |
| FP8 (E4M3) | 8 | ~7 | ~70 | 1.5–1.8x |
| INT8 | 8 | ~7 | ~70 | 1.3–1.6x |
| INT4 (GPTQ/AWQ) | 4 | ~3.5–4 | ~35–40 | 1.8–2.5x |
| NF4 (QLoRA) | ~4.1 | ~4 | ~38 | 1.6–2.2x |

*All figures are mid-2026 snapshots. Actual throughput depends on batch size, sequence length, hardware generation, and kernel implementation. Throughput gains from low-bit formats are more pronounced at large batch sizes where memory bandwidth is the bottleneck.*

### 9. Knowledge Distillation (Hinton et al. 2015)

**Hard-label loss (cross-entropy):**

$$\mathcal{L}_{CE} = -\sum_{c=1}^{C} y_c \log p_s(c \mid x)$$

where $y_c \in \{0, 1\}$ is the one-hot ground-truth label for class $c$, $C$ is the number of classes (or vocabulary size for language models), and $p_s(c \mid x) = \sigma(z_S)_c$ is the student's softmax probability for class $c$.

**Soft-label (distillation) loss:**

$$\mathcal{L}_{KD} = T^2 \cdot \mathrm{KL}\!\left(\sigma\!\left(\frac{z_T}{T}\right) \;\middle\|\; \sigma\!\left(\frac{z_S}{T}\right)\right)$$

where:
- $z_T \in \mathbb{R}^C$ are the teacher's logits (pre-softmax outputs)
- $z_S \in \mathbb{R}^C$ are the student's logits
- $T > 1$ is the **temperature** parameter
- $\sigma(z/T)_c = \exp(z_c/T) / \sum_{c'} \exp(z_{c'}/T)$ is the temperature-scaled softmax
- $\mathrm{KL}(p \| q) = \sum_c p_c \log(p_c / q_c)$ is the Kullback-Leibler divergence

**Combined loss:**

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{CE} + (1 - \alpha) \cdot \mathcal{L}_{KD}$$

where $\alpha \in [0, 1]$ is a mixing weight. Typical values are $\alpha = 0.1$ (mostly distillation) to $\alpha = 0.5$ (equal weight).

**The $T^2$ factor — gradient scale preservation:**

When computing the gradient of $\mathcal{L}_{KD}$ with respect to the student's logit $z_{S,c}$, the softmax temperature divides logits by $T$, which reduces the gradient magnitude by a factor of $T^2$:

$$\frac{\partial}{\partial z_{S,c}} \mathrm{KL}\!\left(\sigma\!\left(\frac{z_T}{T}\right) \;\middle\|\; \sigma\!\left(\frac{z_S}{T}\right)\right) = \frac{1}{T}\left(p_s^{(T)}_c - p_t^{(T)}_c\right)$$

where the factor $1/T$ comes from the chain rule through the temperature-scaled softmax. The full gradient of $T^2 \cdot \mathcal{L}_{KD}$ with respect to $z_{S,c}$ is therefore:

$$T^2 \cdot \frac{1}{T}\left(p_s^{(T)}_c - p_t^{(T)}_c\right) = T \cdot \left(p_s^{(T)}_c - p_t^{(T)}_c\right)$$

At large temperature $T \gg 1$, the softmax probabilities $p^{(T)}$ approach $1/C$ (uniform), and the gradient approximates the gradient of mean-squared error between logits, scaled by $1/C$. Without the $T^2$ factor, the gradient would shrink as $T$ increases, making large temperatures ineffective despite producing informative soft labels.

**Dark knowledge:** at low temperature ($T \approx 1$), the teacher's softmax output is close to a one-hot vector (for a confident teacher), providing little more information than the hard label. At higher temperature ($T = 5$ to $T = 20$), the soft distribution spreads probability mass across similar classes. For example, an image classifier trained on digits might assign "3" a 0.01 probability of being "8" and a 0.001 probability of being "1" at $T=1$, but at $T=10$ these probabilities might be 0.15 and 0.05 — revealing that "3" and "8" are more similar to the teacher than "3" and "1". This "dark knowledge" is absent from one-hot labels and helps the student learn the similarity structure of the output space.

**Intermediate layer distillation:** DistilBERT (Sanh et al. 2019) adds three additional distillation objectives:
- **Hidden state matching:** $\mathcal{L}_{HS} = \mathrm{MSE}(h_s W_h, h_t)$ where $W_h$ is a learned projection from student to teacher hidden dimension.
- **Attention map matching:** $\mathcal{L}_{ATT} = \frac{1}{H}\sum_{h=1}^{H} \mathrm{MSE}(A_s^h, A_t^h)$ where $A^h$ is the attention weight matrix for head $h$.
- **Embedding matching:** $\mathcal{L}_{EMB} = \mathrm{MSE}(e_s W_e, e_t)$.

These objectives constrain the student's internal representations to mirror the teacher's, enabling effective knowledge transfer even when the student has fewer layers.

### 10. Modern Data Distillation for LLMs

For large language models, the most effective modern distillation paradigm is **data distillation**: the teacher model generates synthetic training data — completions, reasoning traces, or instruction-following examples — and the student is trained on this data via standard supervised fine-tuning.

**Teacher-generated reasoning traces:** the teacher (e.g., DeepSeek-R1, a 671B MoE) generates long chain-of-thought (CoT) reasoning traces for a large set of math, coding, and reasoning problems. These traces, which include the teacher's internal deliberation and self-correction steps, are far more informative than just the final answer. The student (e.g., Qwen 7B) is fine-tuned on these (problem, trace, answer) triples. At 7B parameters, the distilled model substantially outperforms non-reasoning 70B models on AIME 2024 — demonstrating that the reasoning capability is transferable via data, without the student ever seeing the teacher's weights.

**DeepSeek-R1 distillation pipeline (mid-2026 results):**

| Student model | Base | AIME 2024 (%) | MATH-500 (%) | CodeForces percentile |
|---------------|------|----------------|--------------|----------------------|
| DeepSeek-R1-Distill-Qwen-1.5B | Qwen2.5-1.5B | 28.9 | 83.9 | 16.9 |
| DeepSeek-R1-Distill-Qwen-7B | Qwen2.5-7B | 55.5 | 92.8 | 37.6 |
| DeepSeek-R1-Distill-Qwen-14B | Qwen2.5-14B | 69.7 | 93.9 | 45.0 |
| DeepSeek-R1-Distill-Qwen-32B | Qwen2.5-32B | 72.6 | 94.3 | 57.2 |

*Mid-2026 snapshot. The 7B distilled model matches or exceeds many non-reasoning 70B models on mathematical reasoning.*

**Llama 4 teacher-student hierarchy:** Meta's Llama 4 family uses Llama 4 Behemoth (a ~2T parameter MoE) as teacher to improve Llama 4 Scout (109B parameters, 17B active in MoE routing) and Llama 4 Maverick (400B parameters, 17B active) through online distillation during training. This is a form of **on-policy distillation** where the teacher's token-level probability distributions are used as soft targets during the student's pretraining.

**Speculative decoding** (Leviathan et al. 2023; Chen et al. 2023) is a complementary technique that combines a small draft model with a large target model to improve inference throughput without changing model quality:

1. The draft model generates $K$ candidate tokens autoregressively in a single forward pass.
2. The target model evaluates all $K$ tokens in parallel (one forward pass) and computes acceptance probabilities.
3. Tokens are accepted according to a rejection sampling procedure that preserves the target model's distribution exactly.
4. The expected number of tokens accepted per draft per target forward pass is $K \cdot \beta$ where $\beta$ is the acceptance rate.

The speedup factor is approximately:

$$\text{Speedup} \approx \frac{K \beta + 1}{1 + K / r}$$

where $r$ is the ratio of target to draft model inference time. With Llama 3.2 1B as the draft model and Llama 3.1 70B as the target, typical acceptance rates of 70–80% and $K = 5$ give a 3–4x throughput improvement (mid-2026 estimate on H100 hardware).

### 11. Decision Framework

**When to quantize vs. distill vs. combine:**

| Scenario | Recommendation |
|----------|---------------|
| Serving cost too high; model quality acceptable | Quantize to INT4 (AWQ or GPTQ) |
| Deploying on CPU / edge device | GGUF Q4_K_M via llama.cpp / Ollama |
| Need smaller model for latency/cost at inference | Distill to smaller architecture |
| Need to fine-tune a large model cheaply | QLoRA (NF4 base + LoRA adapters) |
| Training a frontier model | FP8 (E4M3 forward, E5M2 backward) |
| High-throughput serving with quality guarantee | Speculative decoding (draft + target) |
| Student model too large for target hardware even after distillation | Distill then quantize |
| Quality must match FP16 baseline exactly | Use BF16 or FP8 with careful scaling; avoid INT4 |

**Format selection for GPU serving:**

```
Is the model > 70B parameters?
  Yes -> Use INT4 AWQ or GPTQ; consider MoE architectures
  No  -> Is latency the primary concern?
           Yes -> INT4 with AWQ (better quality) or GPTQ + ExLlamaV2 (faster kernels)
           No  -> INT8 (bitsandbytes LLM.int8() or GPTQ INT8) for better quality
```

**CPU / local deployment:**

```
Available RAM / unified memory?
  < 8 GB   -> Q3_K_M or Q4_K_S (aggressive compression)
  8-16 GB  -> Q4_K_M (standard; best quality/size tradeoff)
  16-32 GB -> Q5_K_M (better quality)
  > 32 GB  -> Q8_0 (near-FP16 quality) or FP16 if sufficient
```

---

## Code

### Block 1: Manual INT8 Affine Quantization in NumPy/PyTorch

```python
"""
Manual implementation of uniform affine quantization and dequantization.
Demonstrates symmetric and asymmetric variants, quantization error measurement,
and the effect of calibration range selection.

No external quantization libraries required -- only NumPy and PyTorch.
"""

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Core quantization primitives
# ---------------------------------------------------------------------------

def compute_scale_zeropoint_asymmetric(x: np.ndarray, bits: int = 8):
    """
    Compute asymmetric (affine) scale and zero-point for the array x.

    Parameters
    ----------
    x    : floating-point array of values to quantize
    bits : target bit-width (e.g., 8 for INT8, 4 for INT4)

    Returns
    -------
    s : scale  (float)
    z : zero-point (int)
    """
    x_min = float(x.min())
    x_max = float(x.max())
    q_min = 0
    q_max = 2 ** bits - 1          # e.g., 255 for 8-bit

    # Scale: map [x_min, x_max] -> [0, 2^b - 1]
    s = (x_max - x_min) / (q_max - q_min)

    # Zero-point: which integer corresponds to floating-point zero?
    z = int(round(-x_min / s))
    z = max(q_min, min(q_max, z))  # clamp to valid integer range

    return s, z


def compute_scale_symmetric(x: np.ndarray, bits: int = 8):
    """
    Compute symmetric scale (zero-point = 0) for the array x.

    Symmetric quantization uses the range [-2^(b-1)+1, 2^(b-1)-1],
    which is convenient for signed integers. Zero-point is always 0.
    """
    # Use the larger of |x_min| and |x_max| to center the range
    x_abs_max = max(abs(float(x.min())), abs(float(x.max())))
    q_max = 2 ** (bits - 1) - 1   # e.g., 127 for INT8
    s = x_abs_max / q_max
    z = 0
    return s, z


def quantize(x: np.ndarray, s: float, z: int, bits: int = 8) -> np.ndarray:
    """
    Quantize floating-point array x to b-bit integers.

    Formula: x_q = clamp(round(x / s) + z, 0, 2^b - 1)
    """
    q_min = 0
    q_max = 2 ** bits - 1
    x_q = np.round(x / s) + z
    x_q = np.clip(x_q, q_min, q_max).astype(np.int32)
    return x_q


def dequantize(x_q: np.ndarray, s: float, z: int) -> np.ndarray:
    """
    Dequantize integer array x_q back to floating-point.

    Formula: x_hat = s * (x_q - z)
    """
    return s * (x_q.astype(np.float64) - z)


def quantize_dequantize(x: np.ndarray, bits: int = 8, symmetric: bool = False):
    """
    Full round-trip: quantize then dequantize.
    Returns the dequantized array and the per-element quantization error.
    """
    if symmetric:
        s, z = compute_scale_symmetric(x, bits)
    else:
        s, z = compute_scale_zeropoint_asymmetric(x, bits)

    x_q = quantize(x, s, z, bits)
    x_hat = dequantize(x_q, s, z)

    error = x - x_hat            # signed error
    return x_hat, error, s, z


# ---------------------------------------------------------------------------
# Demonstration: quantize a simulated weight tensor
# ---------------------------------------------------------------------------

def demonstrate_quantization():
    rng = np.random.default_rng(42)

    # Simulate a weight tensor drawn from a standard normal distribution,
    # as commonly found in pre-trained transformer models.
    weights = rng.standard_normal(10_000).astype(np.float32)

    print("=" * 60)
    print("Weight tensor statistics")
    print(f"  min:  {weights.min():.4f}")
    print(f"  max:  {weights.max():.4f}")
    print(f"  mean: {weights.mean():.4f}")
    print(f"  std:  {weights.std():.4f}")

    for bits in [8, 4]:
        for symmetric in [False, True]:
            label = f"INT{bits} {'symmetric' if symmetric else 'asymmetric'}"
            x_hat, error, s, z = quantize_dequantize(weights, bits=bits, symmetric=symmetric)

            max_err = np.abs(error).max()
            rmse    = np.sqrt(np.mean(error ** 2))
            snr_db  = 10 * np.log10(np.var(weights) / np.var(error))

            # Theoretical maximum error: s/2
            theoretical_max = s / 2

            print(f"\n{label}:")
            print(f"  scale (s):          {s:.6f}")
            print(f"  zero-point (z):     {z}")
            print(f"  max |error|:        {max_err:.6f}  "
                  f"(theoretical s/2 = {theoretical_max:.6f})")
            print(f"  RMSE:               {rmse:.6f}")
            print(f"  SNR:                {snr_db:.2f} dB")


# ---------------------------------------------------------------------------
# Quantization-Aware Training with Straight-Through Estimator (STE)
# ---------------------------------------------------------------------------

class FakeQuantize(torch.autograd.Function):
    """
    Simulated quantization for QAT.

    Forward pass: quantize then dequantize (introduces rounding noise).
    Backward pass: straight-through estimator -- gradient passes through
                   the rounding operation unchanged, but is zeroed out
                   for values outside the representable range (clipped values).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, s: float, z: int, bits: int):
        q_min = 0
        q_max = 2 ** bits - 1

        # Save a mask indicating which values were NOT clipped,
        # so we can zero-out gradients for clipped values in backward.
        x_scaled = x / s
        clamp_mask = (x_scaled + z >= q_min) & (x_scaled + z <= q_max)
        ctx.save_for_backward(clamp_mask)

        # Quantize
        x_q = torch.clamp(torch.round(x_scaled) + z, q_min, q_max)
        # Dequantize
        x_hat = s * (x_q - z)
        return x_hat

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (clamp_mask,) = ctx.saved_tensors
        # STE: pass gradient through where values were not clipped
        grad_input = grad_output * clamp_mask.float()
        # Return gradients for each input to forward(): x, s, z, bits
        # s, z, bits are not tensors so their gradients are None
        return grad_input, None, None, None


class QATLinear(nn.Module):
    """
    A linear layer that simulates INT8 weight quantization during the forward pass.
    Suitable for integration into a QAT training loop.
    """

    def __init__(self, in_features: int, out_features: int, bits: int = 8):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.bits         = bits
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.bias   = nn.Parameter(torch.zeros(out_features))

    def _compute_scale(self) -> tuple:
        """Compute symmetric scale from current weight values."""
        w = self.weight.detach().cpu().numpy()
        s, z = compute_scale_symmetric(w, self.bits)
        return float(s), int(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s, z = self._compute_scale()
        # Fake-quantize the weights: forward uses quantized weights;
        # backward uses STE through the rounding operation.
        w_hat = FakeQuantize.apply(self.weight, s, z, self.bits)
        return nn.functional.linear(x, w_hat, self.bias)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demonstrate_quantization()

    # Quick QAT layer sanity check
    layer = QATLinear(64, 32, bits=8)
    x_in  = torch.randn(16, 64)
    out   = layer(x_in)
    loss  = out.sum()
    loss.backward()  # Should not raise; STE gradient flows through fake-quantize
    print("\nQAT forward+backward: OK")
    print(f"  weight grad norm: {layer.weight.grad.norm().item():.4f}")
```

### Block 2: Loading a HuggingFace Model in 4-bit NF4 with bitsandbytes

```python
"""
Load a HuggingFace causal language model in 4-bit NF4 quantization using
bitsandbytes and the Transformers library.

Requirements:
    pip install transformers bitsandbytes accelerate torch

Notes:
- NF4 quantization is applied to all linear layers.
- Double quantization reduces effective bit-width by ~0.375 bits/parameter.
- The model remains in inference mode; for QLoRA fine-tuning, attach LoRA
  adapters with the `peft` library after loading.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


def load_model_nf4(
    model_id: str = "meta-llama/Llama-3.2-1B-Instruct",
    double_quant: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
):
    """
    Load a HuggingFace causal LM in 4-bit NF4 precision.

    Parameters
    ----------
    model_id       : HuggingFace model hub ID
    double_quant   : if True, also quantize the scale constants (~0.375 bits/param savings)
    compute_dtype  : dtype for matrix multiplications (bfloat16 recommended on Ampere+)

    Returns
    -------
    model     : quantized model
    tokenizer : corresponding tokenizer
    """

    # BitsAndBytesConfig controls all quantization settings
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,                       # Enable 4-bit loading
        bnb_4bit_quant_type="nf4",               # Use NormalFloat4 grid (vs "fp4")
        bnb_4bit_use_double_quant=double_quant,  # Quantize scale constants too
        bnb_4bit_compute_dtype=compute_dtype,    # dtype for dequantized computation
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",       # Distribute across available GPUs/CPU
        torch_dtype=compute_dtype,
    )

    return model, tokenizer


def inspect_quantization(model) -> None:
    """Print memory breakdown and identify which layers are quantized."""
    total_params = sum(p.numel() for p in model.parameters())
    quant_params = 0
    fp_params    = 0

    for name, module in model.named_modules():
        if hasattr(module, "weight"):
            param_count = module.weight.numel()
            if hasattr(module.weight, "quant_type"):
                # bitsandbytes wraps quantized linear layers as Linear4bit
                quant_params += param_count
            else:
                fp_params += param_count

    print(f"Total parameters:      {total_params / 1e9:.2f}B")
    print(f"Quantized parameters:  {quant_params / 1e6:.0f}M")
    print(f"Full-precision params: {fp_params / 1e6:.0f}M")

    if torch.cuda.is_available():
        allocated_gb = torch.cuda.memory_allocated() / 1024**3
        print(f"GPU memory allocated:  {allocated_gb:.2f} GB")


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 100) -> str:
    """Run a simple generation to verify the quantized model works correctly."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,     # Greedy decoding for reproducibility
        )
    generated = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


if __name__ == "__main__":
    MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"

    print(f"Loading {MODEL_ID} in 4-bit NF4...")
    model, tokenizer = load_model_nf4(MODEL_ID)

    print("\nModel loaded. Quantization summary:")
    inspect_quantization(model)

    prompt = ("Explain the difference between quantization and distillation "
              "in one paragraph.")
    print(f"\nPrompt: {prompt}")
    response = generate_text(model, tokenizer, prompt)
    print(f"Response: {response}")
```

### Block 3: GPTQ Quantization with AutoGPTQ

```python
"""
Quantize a HuggingFace model to INT4 using GPTQ (Frantar et al. 2022)
with the AutoGPTQ library.

Requirements:
    pip install auto-gptq transformers torch datasets

GPTQ minimizes the layer-wise reconstruction error:
    min_{W_hat} || W * X - W_hat * X ||_F^2
using a Hessian-based weight update that compensates remaining weights
for the error introduced by quantizing each column.
"""

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig


def build_calibration_dataset(
    tokenizer,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    n_samples: int = 128,
    max_length: int = 2048,
):
    """
    Build a calibration dataset for GPTQ.

    Quality guideline: use 128-512 samples from a diverse text corpus
    representative of the model's deployment domain. Avoid using the exact
    task-specific evaluation set -- this can cause overfitting of scale factors.

    Parameters
    ----------
    tokenizer    : HuggingFace tokenizer
    dataset_name : HuggingFace dataset name
    n_samples    : number of calibration sequences to use
    max_length   : maximum token length per sequence

    Returns
    -------
    calibration_data : list of tokenized input dicts
    """
    dataset = load_dataset(dataset_name, dataset_config, split="train")

    # Concatenate all text and split into chunks of max_length tokens.
    # This avoids padding artifacts from short sequences.
    full_text = "\n\n".join(dataset["text"])
    tokenized_full = tokenizer(full_text, return_tensors="pt", truncation=False)
    input_ids_full = tokenized_full["input_ids"][0]   # shape: (total_tokens,)

    calibration_data = []
    for i in range(n_samples):
        start = i * max_length
        end   = start + max_length
        if end > input_ids_full.shape[0]:
            break
        chunk = input_ids_full[start:end]
        calibration_data.append({"input_ids": chunk.unsqueeze(0)})

    print(f"Calibration dataset: {len(calibration_data)} sequences of {max_length} tokens")
    return calibration_data


def quantize_with_gptq(
    model_id: str = "facebook/opt-125m",
    output_dir: str = "./opt-125m-gptq-int4",
    bits: int = 4,
    group_size: int = 128,
    desc_act: bool = False,
):
    """
    Quantize a model to INT4 using GPTQ and save the result.

    Parameters
    ----------
    model_id   : HuggingFace model hub ID
    output_dir : directory to save the quantized model
    bits       : quantization bit-width (4 or 8)
    group_size : number of weights sharing a single scale/zero-point.
                 128 is standard for 4-bit. -1 means per-column (no grouping).
    desc_act   : quantize in descending order of Hessian diagonal
                 (higher quality but ~2x slower). Recommended for INT4.
    """

    quantize_config = BaseQuantizeConfig(
        bits=bits,
        group_size=group_size,
        desc_act=desc_act,
        # damp_percent: add dampening to the diagonal of H to avoid numerical
        # issues when H is nearly singular (insufficient calibration data).
        damp_percent=0.01,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    # Load the model in FP16 for quantization
    model = AutoGPTQForCausalLM.from_pretrained(
        model_id,
        quantize_config=quantize_config,
    )

    # Build calibration data
    calibration_data = build_calibration_dataset(
        tokenizer,
        n_samples=128,
        max_length=512,   # Use shorter sequences for demonstration
    )

    print("\nStarting GPTQ quantization...")
    print(f"  bits:       {bits}")
    print(f"  group_size: {group_size}")
    print(f"  desc_act:   {desc_act}")
    print("  This may take several minutes for large models.")

    # Run GPTQ. For each linear layer:
    #   1. Collect layer inputs from calibration data
    #   2. Compute Hessian H = X X^T
    #   3. Process columns in blocks; for each column:
    #      a. Quantize the column
    #      b. Compute compensation update for remaining columns via H^{-1}
    model.quantize(
        calibration_data,
        cache_examples_on_gpu=True,  # Keep calibration activations on GPU for speed
    )

    model.save_quantized(output_dir, use_safetensors=True)
    tokenizer.save_pretrained(output_dir)
    print(f"\nQuantized model saved to: {output_dir}")

    return model, tokenizer


def load_and_evaluate_gptq(model_dir: str, device: str = "cuda"):
    """
    Load a previously quantized GPTQ model and compute perplexity
    on a small validation set to verify quality.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoGPTQForCausalLM.from_quantized(
        model_dir,
        device=device,
        use_safetensors=True,
        inject_fused_attention=False,  # Set True for ExLlamaV2 kernels if available
    )
    model.eval()

    val_text = (
        "The history of artificial intelligence began in antiquity, "
        "with myths, stories and rumors of artificial beings endowed with "
        "intelligence or consciousness by master craftsmen."
    )
    inputs = tokenizer(val_text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
        perplexity = torch.exp(loss)

    print(f"\nValidation perplexity: {perplexity.item():.2f}")
    return perplexity.item()


if __name__ == "__main__":
    MODEL_ID   = "facebook/opt-125m"
    OUTPUT_DIR = "/tmp/opt-125m-gptq-int4"

    model, tokenizer = quantize_with_gptq(
        model_id=MODEL_ID,
        output_dir=OUTPUT_DIR,
        bits=4,
        group_size=128,
    )

    if torch.cuda.is_available():
        load_and_evaluate_gptq(OUTPUT_DIR)
```

### Block 4: Knowledge Distillation Training Loop

```python
"""
Knowledge distillation training loop: train a student language model
to mimic a teacher's output distribution.

Implements:
  - Hard-label cross-entropy loss:
      L_CE = -sum_c y_c * log p_s(c | x)
  - Soft-label KL divergence loss with T^2 scaling:
      L_KD = T^2 * KL(softmax(z_T / T) || softmax(z_S / T))
  - Combined loss:
      L = alpha * L_CE + (1 - alpha) * L_KD

The T^2 factor compensates for the T^{-2} reduction in gradient magnitude
that arises from backpropagating through the temperature-scaled softmax.
Without it, increasing temperature reduces the effective learning rate from
the KD term, making large temperatures behave almost identically to T=1.

Requirements:
    pip install transformers torch datasets
"""

import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset


# ---------------------------------------------------------------------------
# Distillation loss functions
# ---------------------------------------------------------------------------

def cross_entropy_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    Standard language modeling cross-entropy (hard-label) loss.

    Parameters
    ----------
    student_logits : (batch, seq_len, vocab_size) -- student's raw logits
    labels         : (batch, seq_len)             -- ground-truth token ids

    Returns
    -------
    loss : scalar tensor
    """
    # Shift so that we predict token t+1 from token t
    shift_logits = student_logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    vocab_size = shift_logits.size(-1)
    loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,   # Ignore padding tokens
    )
    return loss


def distillation_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    """
    Soft-label distillation loss.

    L_KD = T^2 * KL( softmax(z_T / T) || softmax(z_S / T) )

    The T^2 factor compensates for the T^{-2} reduction in gradient magnitude
    caused by backpropagating through the temperature-scaled softmax.
    Without it, the gradient from the KD term shrinks as T^{-1}, and using
    higher temperatures becomes ineffective despite producing richer soft labels.

    Parameters
    ----------
    teacher_logits : (batch, seq_len, vocab_size) -- teacher logits (no grad)
    student_logits : (batch, seq_len, vocab_size) -- student logits (with grad)
    temperature    : T > 1 softens the probability distributions

    Returns
    -------
    loss : scalar tensor (mean over batch and sequence positions)
    """
    T = temperature

    # Temperature-scaled log-probabilities for the student
    # F.log_softmax is numerically more stable than log(softmax(...))
    log_p_student = F.log_softmax(student_logits / T, dim=-1)   # (B, L, V)

    # Temperature-scaled probabilities for the teacher (target distribution)
    p_teacher = F.softmax(teacher_logits / T, dim=-1)            # (B, L, V)

    # KL divergence: KL(p_T || p_S) = sum_c p_T_c * (log p_T_c - log p_S_c)
    # F.kl_div(log_q, p) computes p * (log p - log_q), which is KL(p || q)
    kl = F.kl_div(
        log_p_student,     # log q  (student)
        p_teacher,         # p      (teacher)
        reduction="batchmean",
        log_target=False,
    )

    # Multiply by T^2 to restore gradient scale (Hinton et al. 2015, §2)
    return T ** 2 * kl


def combined_distillation_loss(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.3,
) -> dict:
    """
    Combined distillation loss: L = alpha * L_CE + (1 - alpha) * L_KD

    Parameters
    ----------
    teacher_logits : (B, L, V) -- teacher logits (detached from graph)
    student_logits : (B, L, V) -- student logits (requires gradient)
    labels         : (B, L)   -- ground-truth token ids
    temperature    : distillation temperature T; try 2-10; higher = softer
    alpha          : weight for hard-label CE loss

    Returns
    -------
    dict with keys: "loss", "ce_loss", "kd_loss"
    """
    l_ce = cross_entropy_loss(student_logits, labels)
    l_kd = distillation_loss(teacher_logits, student_logits, temperature)
    loss = alpha * l_ce + (1.0 - alpha) * l_kd

    return {
        "loss":    loss,
        "ce_loss": l_ce.detach(),
        "kd_loss": l_kd.detach(),
    }


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare_dataloader(
    tokenizer,
    batch_size: int = 4,
    max_length: int = 256,
    n_samples: int = 1000,
):
    """Load a small slice of WikiText-2 and return a DataLoader."""
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors=None,
        )

    # Filter out empty strings
    dataset = dataset.filter(lambda x: len(x["text"].strip()) > 10)
    dataset = dataset.select(range(min(n_samples, len(dataset))))
    dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask"])

    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_distillation(
    teacher_id: str = "gpt2-large",
    student_id: str = "gpt2",
    n_steps: int = 500,
    temperature: float = 4.0,
    alpha: float = 0.3,
    learning_rate: float = 5e-5,
    batch_size: int = 4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """
    Full distillation training loop.

    Teacher: GPT-2 Large (774M parameters)
    Student: GPT-2 Small (117M parameters)
    Both share the same tokenizer vocabulary, which is required for
    logit-level distillation (vocab_size must match).

    Parameters
    ----------
    teacher_id  : HuggingFace model hub ID for the teacher
    student_id  : HuggingFace model hub ID for the student
    n_steps     : number of gradient update steps
    temperature : distillation temperature T; try 2-10; higher = softer
    alpha       : CE loss weight; 0.3 means 30% CE + 70% KD
    """
    print(f"Device: {device}")
    print(f"Teacher: {teacher_id}")
    print(f"Student: {student_id}")
    print(f"Temperature T={temperature}, alpha={alpha}")

    # Shared tokenizer (GPT-2 family uses the same tokenizer)
    tokenizer = AutoTokenizer.from_pretrained(teacher_id)
    tokenizer.pad_token = tokenizer.eos_token   # GPT-2 has no pad token

    # Load teacher in eval mode, frozen
    print("\nLoading teacher model (frozen)...")
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_id, torch_dtype=torch.float16
    )
    teacher = teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False    # Teacher is never updated

    # Load student in train mode
    print("Loading student model (trainable)...")
    student = AutoModelForCausalLM.from_pretrained(
        student_id, torch_dtype=torch.float32
    )
    student = student.to(device)
    student.train()

    # Optimizer and LR schedule
    optimizer = torch.optim.AdamW(
        student.parameters(), lr=learning_rate, weight_decay=0.01
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=50,
        num_training_steps=n_steps,
    )

    # DataLoader
    dataloader = prepare_dataloader(tokenizer, batch_size=batch_size)
    data_iter  = iter(dataloader)

    print(f"\nStarting training for {n_steps} steps...")
    header = f"{'Step':>6}  {'Loss':>8}  {'CE Loss':>8}  {'KD Loss':>8}  {'PPL':>8}"
    print(header)
    print("-" * len(header))

    running_loss = 0.0
    log_interval = 50

    for step in range(1, n_steps + 1):
        # Cycle through the dataset
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        # Teacher forward pass (no grad, FP16)
        with torch.no_grad():
            teacher_out    = teacher(input_ids=input_ids, attention_mask=attention_mask)
            teacher_logits = teacher_out.logits.float()   # Cast to FP32 for KL

        # Student forward pass (with grad, FP32)
        student_out    = student(input_ids=input_ids, attention_mask=attention_mask)
        student_logits = student_out.logits

        # Combined distillation loss
        loss_dict = combined_distillation_loss(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            labels=input_ids,
            temperature=temperature,
            alpha=alpha,
        )

        loss = loss_dict["loss"]

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        # Gradient clipping prevents divergence early in training
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()

        if step % log_interval == 0 or step == 1:
            avg_loss   = running_loss / (log_interval if step > 1 else 1)
            # Cap perplexity to avoid overflow in exp()
            ppl        = math.exp(min(loss_dict["ce_loss"].item(), 20))
            print(
                f"{step:>6}  {avg_loss:>8.4f}  "
                f"{loss_dict['ce_loss'].item():>8.4f}  "
                f"{loss_dict['kd_loss'].item():>8.4f}  "
                f"{ppl:>8.2f}"
            )
            running_loss = 0.0

    print("\nTraining complete.")

    # Final validation
    student.eval()
    val_text = ("The transformer architecture has revolutionized natural "
                "language processing.")
    val_inputs = tokenizer(val_text, return_tensors="pt").to(device)
    with torch.no_grad():
        val_out = student(**val_inputs, labels=val_inputs["input_ids"])
        val_ppl = math.exp(val_out.loss.item())
    print(f"Final validation perplexity (student): {val_ppl:.2f}")

    return student, tokenizer


if __name__ == "__main__":
    student_model, tok = train_distillation(
        teacher_id="gpt2-large",
        student_id="gpt2",
        n_steps=100,       # Increase to 500+ for a real training run
        temperature=4.0,
        alpha=0.3,
    )
```

---

## Diagrams

![Quantization Formats](../../assets/part5-quantization.svg)

![Knowledge Distillation](../../assets/part5-distillation.svg)

---

## Best Practices & How to Improve

### Calibration Dataset Design for PTQ

The calibration dataset is used only to estimate activation statistics (scale factors and zero-points for activation quantization, or layer inputs for GPTQ's Hessian computation). Its quality directly determines PTQ quality.

- **Size:** 128 samples is sufficient for GPTQ and AWQ on most models; using more than 512 provides diminishing returns. For activation quantization (LLM.int8(), SmoothQuant), 256–1024 samples are recommended.
- **Diversity:** the calibration set should cover the distribution of inputs the model will see in production. Using WikiText-2 for a code-generation model leads to suboptimal scale factors because code activations have different statistical properties from prose text.
- **Avoid overlap with evaluation benchmarks:** using benchmark data as calibration can artificially inflate benchmark scores by tuning scale factors to the evaluation distribution.
- **Sequence length:** use full-length sequences (2048 tokens or the model's context window) rather than short snippets. Short sequences fail to activate all attention patterns and produce biased activation statistics.

### Group Size Selection

For GPTQ and AWQ, **group size** controls the granularity of quantization constants (each group shares a scale and zero-point). Smaller groups provide finer-grained calibration but increase memory overhead.

| Group size | Effective bits/param | Quality | Recommended for |
|------------|---------------------|---------|-----------------|
| -1 (per-column) | 4.03 | Lowest quality | Rarely used |
| 1024 | 4.016 | Low | Maximum memory efficiency |
| 128 | 4.125 | Good | Standard for 7B–70B |
| 32 | 4.5 | Best | When memory permits; < 7B |

For models below 7B parameters, group size 32 is worth the overhead. For 70B models, group size 128 is the practical standard.

### Per-Channel vs. Per-Tensor Quantization

- **Per-tensor quantization:** a single scale/zero-point for the entire weight matrix. Simple but coarse; significant quality degradation at 4-bit for large models.
- **Per-channel (per-output-channel) quantization:** one scale/zero-point per output neuron. Standard for INT8 weight quantization.
- **Per-group quantization:** one scale/zero-point per group of $g$ consecutive input channels. More granular than per-channel; enables INT4 with quality near INT8 per-tensor.

**Recommendation:** always use per-channel or per-group quantization for weights. Per-tensor weight quantization is only acceptable at INT8. For activations, per-tensor is often necessary for hardware efficiency, but per-channel can improve quality significantly.

### SmoothQuant: Migrating Quantization Difficulty to Weights

Large language models exhibit **systematic activation outliers**: a small fraction (< 1%) of feature dimensions have activation magnitudes 10–100x larger than typical. These outliers force a large activation scale factor that wastes most of the INT8 grid on the bulk of normal-range activations.

SmoothQuant migrates this difficulty from activations to weights by applying a per-channel transformation:

$$\hat{Y} = (X \cdot \mathrm{diag}(s)^{-1}) \cdot (\mathrm{diag}(s) \cdot W^\top) = X \hat{W}^\top$$

where $s_j = \max(|X_{:,j}|)^\alpha / \max(|W_{j,:}|)^{1-\alpha}$ is chosen to balance the quantization difficulty between activations and weights. With $\alpha = 0.5$, quantization difficulty is split equally. This enables INT8 W+A quantization with near-FP16 quality on models up to 176B parameters.

### Combining Quantization with PEFT (QLoRA)

QLoRA's key insight is that the frozen quantized base model needs to be high quality (use NF4 or GPTQ INT4), but the LoRA adapters (which are small and updated during training) should remain in full precision (BF16 or FP32). This combination enables:

1. Loading a 70B model in 4-bit (~35 GB VRAM)
2. Adding 16-bit LoRA adapters (adds 0.1–0.5 GB depending on rank)
3. Training only the adapter parameters

**Recommended QLoRA settings:**
- Base model: NF4, double quantization, BF16 compute dtype
- LoRA rank: 8–64 (higher rank = more expressive but more parameters)
- LoRA alpha: 2x the rank (common heuristic)
- Target modules: all linear layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
- Paged AdamW optimizer (bitsandbytes) to handle memory spikes

### Distillation Temperature Tuning

The distillation temperature $T$ is one of the most important hyperparameters.

- **$T = 1$:** soft labels are close to one-hot (confident teacher); very little information beyond hard labels. Effectively equivalent to standard cross-entropy.
- **$T = 2$–$4$:** mild smoothing; recommended for tasks where the teacher is highly confident (e.g., classification with clear boundaries).
- **$T = 4$–$10$:** strong smoothing; soft labels reveal inter-class similarities; recommended for most NLP and language modeling tasks.
- **$T > 20$:** soft labels approach a uniform distribution; most of the signal disappears; rarely beneficial.

**Tuning protocol:** hold out a small validation set, train student for a fixed number of steps at $T \in \{1, 2, 4, 8, 16\}$, and select the $T$ that achieves the lowest validation loss.

### Progressive Distillation

Rather than distilling directly from a 70B teacher to a 1B student in one step, **progressive distillation** uses intermediate-size models as stepping stones:

$$\text{70B} \to \text{7B} \to \text{1B}$$

Each step involves a smaller teacher-student gap, making the student's learning task easier. Progressive distillation often outperforms direct distillation, especially when the student's capacity is very limited relative to the teacher.

### Task-Specific vs. General Distillation

| Setting | Recommendation |
|---------|---------------|
| Deploying for a specific domain (medical, legal, code) | Task-specific distillation on domain data; use teacher outputs on unlabeled in-domain text |
| Building a general-purpose small LM | General distillation on diverse web text + instruction data |
| Student needs to handle diverse tasks | Include a broad calibration/distillation dataset; avoid overfitting to a single task |
| Speed-critical real-time applications | Combine distillation with quantization; consider speculative decoding |

### Evaluation Methodology

Evaluating a compressed model requires more than a single perplexity number.

1. **Perplexity on held-out text** (e.g., WikiText-2, C4): measures language modeling quality; correlated with general capability but not always with downstream task performance.
2. **Downstream benchmarks** (MMLU, HellaSwag, ARC, GSM8K): measure task-specific accuracy; most directly relevant to end users.
3. **Latency benchmarks**: measure tokens/second at relevant batch sizes and sequence lengths on target hardware. Include both time-to-first-token (TTFT) and tokens-per-second (TPS).
4. **Memory profiling**: measure peak VRAM usage during generation at different batch sizes and KV cache sizes.
5. **Instruction-following evaluation** (MT-Bench, AlpacaEval): for chat/instruction models, use judge-based evaluation since perplexity does not capture instruction adherence.

---

## Common Pitfalls & Debugging

### Activation Outliers Causing INT8 Degradation

**Symptom:** model accuracy degrades significantly after INT8 quantization (e.g., >5% accuracy drop on MMLU), even with per-channel weight quantization.

**Root cause:** LLM hidden states contain systematic outliers in a small number of feature dimensions. These outliers force a large activation scale that coarsens the quantization grid for normal-range activations.

**Diagnosis:** compute the max absolute value per feature dimension across a calibration set. If a small number of dimensions have values much larger than the median (ratio >10), outliers are the problem.

**Fix:**
- Use LLM.int8() (bitsandbytes) which handles outliers by decomposing the matmul into outlier (FP16) and non-outlier (INT8) components.
- Apply SmoothQuant before quantization.
- Use per-token (dynamic) activation quantization instead of per-tensor static quantization.

### Asymmetric Quantization Sign Bug

**Symptom:** model produces nonsense or NaN outputs after quantization.

**Root cause:** the zero-point $z$ is incorrectly computed or applied. A common bug is negating the zero-point at the wrong step: applying $x_q = \mathrm{round}(x/s) - z$ (wrong sign) instead of $x_q = \mathrm{round}(x/s) + z$.

**Diagnosis:** quantize a single layer manually and check that `dequantize(quantize(x, s, z), s, z)` is close to `x`. Also verify that `quantize(x_min, s, z) == 0` and `quantize(x_max, s, z) == 2^b - 1`.

**Fix:** carefully track the sign convention. The zero-point $z$ is positive when $x_{\min} < 0$. Double-check against a reference implementation.

### Calibration Data Domain Mismatch

**Symptom:** the quantized model performs well on the calibration domain but poorly on the deployment domain.

**Root cause:** scale factors and Hessian estimates are calibrated to the activation statistics of the calibration dataset. If deployment inputs have very different activation patterns, the scale factors are poorly calibrated.

**Fix:** use calibration data that matches the deployment distribution. For code generation, use a code corpus. For multilingual models, include a multilingual calibration set.

### GPTQ Running Out of VRAM During Hessian Computation

**Symptom:** CUDA out of memory error during GPTQ quantization, typically when computing $H = X X^\top$ for large layers.

**Root cause:** for a layer with $d_{\text{in}} = 8192$ input channels, the Hessian matrix $H \in \mathbb{R}^{8192 \times 8192}$ requires 256 MB in FP32. Multiple such Hessians in GPU memory simultaneously can exhaust VRAM.

**Fix:**
- Reduce calibration samples from 128 to 64 or even 32.
- Enable `cache_examples_on_gpu=False` to store activations on CPU.
- Process one layer at a time with explicit `torch.cuda.empty_cache()` between layers.
- For very large models (70B+), ensure you have at least 80 GB of GPU VRAM.

### Student Model Capacity Too Small for Distillation

**Symptom:** the student's validation loss stops improving early in training and remains significantly worse than the teacher.

**Root cause:** the student model lacks the representational capacity to model the teacher's output distribution. If the teacher is a 70B model and the student is a 100M model, the information bottleneck is too severe.

**Diagnosis:** check whether the student can overfit to a small subset of teacher outputs (e.g., 100 examples). If it cannot, the student is too small.

**Fix:** increase student capacity; use progressive distillation through intermediate-size models; reduce the task scope; consider architecture choices that improve capacity-efficiency (e.g., MoE).

### Temperature Pitfalls

**Too low ($T \approx 1$):**
- Soft labels degenerate to near-one-hot distributions.
- Distillation provides almost no benefit over standard cross-entropy training.
- Symptom: student performs similarly to a model trained on hard labels only.

**Too high ($T > 20$):**
- Soft labels become nearly uniform across the vocabulary.
- Distillation loss contributes almost zero useful gradient signal.
- Symptom: KD loss is extremely small but CE loss does not decrease faster than without distillation.

**Forgetting to multiply by $T^2$:**
- Without the $T^2$ factor, the gradient contribution of the KD loss is $T^2$ times smaller than intended.
- At $T = 10$, the gradient contribution is 100x smaller than it should be.
- Symptom: increasing temperature appears to have no effect; the CE loss always dominates.
- Fix: ensure the implementation explicitly multiplies the KL divergence by $T^2$ (see Block 4, `distillation_loss`).

---

## 2026 State of the Art

*All figures and claims in this section are mid-2026 snapshots. The field moves rapidly; verify against current benchmarks before making deployment decisions.*

### FP8 for Frontier Training

FP8 training has become the standard for frontier model training as of mid-2026. NVIDIA's Transformer Engine library, integrated into NeMo and Megatron-LM, enables automatic FP8 casting with per-tensor dynamic scaling. Reported throughput improvements over BF16 training are 1.3–2x on H100 hardware. The E4M3 format (for weights and activations) and E5M2 format (for gradients) have become the standard split for forward/backward passes.

### INT4 for GPU Serving

For 7B–70B scale models on GPU, 4-bit weight-only quantization (AWQ or GPTQ) is the production standard as of mid-2026.

- AWQ with vLLM achieves ~1.9x throughput improvement over FP16 on A100 hardware for typical batch sizes (1–32 requests).
- GPTQ with ExLlamaV2 kernels achieves higher raw throughput for single-user (batch=1) scenarios due to optimized GPU kernels.
- Quality at INT4 (group size 128) is within 1–3% of FP16 on most benchmarks.
- vLLM natively supports AWQ and GPTQ, making INT4 deployment straightforward.

### GGUF Q4_K_M for Local CPU Deployment

The GGUF format with Q4_K_M quantization has become the de facto standard for local LLM deployment via llama.cpp and Ollama. As of mid-2026:

- The Ollama model library hosts Q4_K_M variants of virtually all major open-weight models.
- A 7B Q4_K_M model (~4 GB) runs at 15–30 tokens/sec on a modern Apple Silicon MacBook (M3/M4) with unified memory.
- Q5_K_M is recommended when memory permits; perplexity delta from FP16 is typically 0.1–0.3 on WikiText-2.

### DeepSeek-R1 Distilled Models

As of mid-2026, the DeepSeek-R1 distilled Qwen-based models represent the best open-weight small models on reasoning benchmarks:

- **DeepSeek-R1-Distill-Qwen-7B** achieves 55.5% on AIME 2024, surpassing many non-reasoning 70B models.
- **DeepSeek-R1-Distill-Qwen-32B** achieves 72.6% on AIME 2024 and 94.3% on MATH-500.
- These results demonstrate that long chain-of-thought reasoning capability can be transferred to small models via data distillation from a large reasoning teacher.
- The distilled models are further quantized to Q4_K_M for community deployment, combining both techniques.

### Llama 4 and MoE Efficiency

Llama 4 Scout (109B total parameters, 17B active in MoE routing) fits efficiently on 2x H100 80 GB GPUs at BF16, demonstrating that Mixture-of-Experts architectures substantially improve the parameter count to VRAM footprint ratio. Llama 4 Scout at BF16 achieves performance comparable to dense 70B models at the inference cost of a 17B active-parameter model.

### Speculative Decoding in Production

Speculative decoding has been integrated into production inference frameworks (vLLM, TensorRT-LLM) as of mid-2026. Common configurations:

- **Llama 3.2 1B** (draft) + **Llama 3.1 70B** (target): 3–4x throughput improvement on typical chat sequences (acceptance rate ~70–80%, $K=5$ draft tokens).
- Same-family draft models achieve higher acceptance rates due to distribution alignment.
- **EAGLE-2** (speculative decoding with a learned draft head): outperforms dedicated draft models with smaller overhead; integrated into several production serving frameworks.
- Speculative decoding provides quality guarantees (the output distribution is identical to the target model) unlike quantization, which introduces approximation errors.

---

## Hands-On Exercise

### Exercise 1: Measure INT8 Quantization Perplexity Degradation

Quantize a small HuggingFace model to INT8 and measure the perplexity before and after quantization on a held-out text corpus.

**Steps:**
1. Load `facebook/opt-1.3b` in FP16 using `AutoModelForCausalLM`.
2. Compute perplexity on 100 sequences from WikiText-2 validation set.
3. Load the same model in INT8 using `load_in_8bit=True` with bitsandbytes.
4. Compute perplexity on the same sequences.
5. Report the perplexity difference and the VRAM reduction.

**Expected result (mid-2026 estimates for 1.3B model):**
- FP16 perplexity: approximately 14–16 on WikiText-2.
- INT8 perplexity: approximately 14–17 (< 5% relative degradation in most cases).
- VRAM reduction: ~50% (FP16: ~2.6 GB to INT8: ~1.3 GB).

**Extension:** repeat with INT4 NF4 via bitsandbytes and GPTQ INT4 via AutoGPTQ and compare the perplexity vs. VRAM tradeoff across all three formats.

### Exercise 2: Distillation from GPT-2 Large to GPT-2 Small

Implement and run a knowledge distillation training loop using the code provided in Block 4, extended with the following:

1. **Baseline:** train GPT-2 small on hard labels (standard cross-entropy) for 1000 steps on WikiText-2.
2. **Distillation:** train GPT-2 small with distillation from GPT-2 large for 1000 steps, using $T=4$, $\alpha=0.3$.
3. **Temperature sweep:** run distillation at $T \in \{1, 2, 4, 8\}$ for 200 steps each and plot validation perplexity vs. temperature.
4. **$T^2$ ablation:** remove the $T^2$ scaling factor from the KD loss and re-run at $T=4$. Add logging for the ratio of CE gradient norm to KD gradient norm before and after removing $T^2$.

**Expected result:** distillation should outperform hard-label training by 1–3 perplexity points at the same number of steps. The temperature sweep should show an optimal $T$ in the range 2–8. Without $T^2$, the KD gradient norm should be ~16x smaller at $T=4$, and distillation should provide little benefit over hard labels.

### Exercise 3: Benchmark FP16 vs. 4-bit GPTQ Inference Speed

Measure end-to-end inference throughput for a HuggingFace model in FP16 vs. 4-bit GPTQ.

**Setup:**
1. Load `facebook/opt-2.7b` in FP16 (requires ~5.4 GB VRAM).
2. Quantize or download a pre-quantized GPTQ INT4 version of the same model.
3. For each configuration, measure:
   - Tokens per second at batch size 1 (latency-critical)
   - Tokens per second at batch size 8 (throughput-critical)
   - Peak VRAM usage during generation
   - Time to first token (TTFT)

**Measurement scaffold:**

```python
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def benchmark_throughput(
    model,
    tokenizer,
    prompt: str,
    n_new_tokens: int = 200,
    n_runs: int = 5,
    device: str = "cuda",
) -> float:
    """Returns tokens per second (excluding warmup)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # Warmup run to initialize CUDA kernels
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=10)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(n_runs):
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=n_new_tokens, do_sample=False)
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    tps = (n_new_tokens * n_runs) / elapsed
    return tps


if __name__ == "__main__":
    prompt = "Explain the significance of the transformer architecture: "
    device = "cuda"

    # FP16 baseline
    model_fp16 = AutoModelForCausalLM.from_pretrained(
        "facebook/opt-2.7b", torch_dtype=torch.float16
    ).to(device)
    tok = AutoTokenizer.from_pretrained("facebook/opt-2.7b")
    tps_fp16 = benchmark_throughput(model_fp16, tok, prompt, device=device)
    print(f"FP16  tokens/sec: {tps_fp16:.1f}")
    del model_fp16
    torch.cuda.empty_cache()

    # INT4 GPTQ (load pre-quantized model from hub or quantize locally)
    # from auto_gptq import AutoGPTQForCausalLM
    # model_int4 = AutoGPTQForCausalLM.from_quantized(...)
    # tps_int4 = benchmark_throughput(model_int4, tok, prompt, device=device)
    # print(f"INT4  tokens/sec: {tps_int4:.1f}")
    # print(f"Speedup: {tps_int4 / tps_fp16:.2f}x")
```

**Expected result (mid-2026 estimates on A100 80 GB, batch=1):**
- FP16: ~40–50 tokens/sec for the 2.7B model.
- GPTQ INT4: ~70–90 tokens/sec (1.6–2x speedup).
- VRAM: FP16 ~5.4 GB to INT4 ~1.5 GB (3.6x reduction).

---

## Further Reading

- Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2022). GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. arXiv:2210.17323. The foundational paper for layer-wise second-order PTQ of LLMs; introduces the OBQ-based weight update and lazy batch updates.

- Lin, J., Tang, J., Tang, H., Yang, S., Dang, X., & Han, S. (2023). AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration. arXiv:2306.00978. Introduces per-channel scaling based on activation salience; achieves high quality at INT4 without requiring Hessian computation.

- Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531. The seminal paper introducing soft-label distillation, temperature scaling, and the concept of dark knowledge.

- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. arXiv:2305.14314. Introduces NF4 quantization, double quantization, and paged optimizers; enables fine-tuning of 65B models on a single 48 GB GPU.

- Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., & Han, S. (2022). SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models. arXiv:2211.10438. Addresses activation outliers in LLMs through per-channel scaling transformations; enables W8A8 quantization with near-FP16 quality.

- Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. arXiv:2208.07339. Analyzes and handles activation outliers in INT8 quantization through mixed-precision decomposition.

- Leviathan, Y., Kalman, M., & Matias, Y. (2023). Fast Inference from Transformers via Speculative Decoding. arXiv:2211.17192. Introduces speculative decoding with theoretical analysis of the acceptance rate and speedup factor.

---

## Related Topics

- [§5.2 PEFT, LoRA & QLoRA](02-peft-lora-qlora.md)
- [Part 7: Production LLMOps](../part-7-production-llmops/README.md)
- [Part 3: Deep Learning](../part-3-deep-learning/README.md)
