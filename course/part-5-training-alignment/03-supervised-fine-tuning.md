# 5.3 Supervised Fine-Tuning (Instruction Tuning)

> [← Part 5 index](README.md) · [Course home](../README.md)

**TL;DR.** Supervised Fine-Tuning (SFT) transforms a pretrained base model — which predicts the next token in arbitrary text — into an instruction-following assistant by training it on (instruction, ideal response) pairs using the same next-token cross-entropy objective, but masking prompt tokens from the loss (setting labels=-100 at prompt positions) so the model is only rewarded for generating good completions. The key insight from LIMA (Zhou et al. 2023) is that 1,000 carefully selected, high-quality examples can match InstructGPT-level instruction following, proving that data quality and diversity dominate volume. Chat templates (model-specific token sequences that delimit system, user, and assistant turns) and careful loss masking via `DataCollatorForCompletionOnlyLM` are critical implementation details with outsized effect on output quality. SFT is almost always performed with LoRA or QLoRA adapters rather than full fine-tuning, and is the first phase of a typical alignment pipeline (followed by RLHF or DPO).

---

## Definition

**Supervised Fine-Tuning (SFT)**, also called **instruction tuning**, is the process of training a pretrained language model on a curated dataset of (prompt, completion) pairs:

$$\mathcal{D}_{\text{SFT}} = \{(\mathbf{p}^{(i)}, \mathbf{c}^{(i)})\}_{i=1}^{N}$$

where $\mathbf{p}^{(i)}$ is a prompt (instruction, optionally with context, formatted with a chat template) and $\mathbf{c}^{(i)}$ is the ideal completion (the ground-truth response). The training objective is next-token cross-entropy, applied **only to the completion tokens** — the prompt tokens are excluded from the loss via label masking.

Formally, for a sequence $\mathbf{x} = (p_1, \ldots, p_S, c_1, \ldots, c_T)$ where $S$ is the prompt length and $T$ is the completion length:

$$\boxed{\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{T} \sum_{t=S+1}^{S+T} \log p_\theta(x_t \mid x_1, \ldots, x_{t-1})}$$

SFT is mechanically identical to pretraining — same objective function, same optimizer, same architecture — but uses a curated dataset of (instruction, response) pairs rather than raw web text, and applies prompt masking.

---

## Intuition

A pretrained base model is a remarkable but unsatisfying object. Ask it "What is the capital of France?" and it might complete "What is the capital of France? What is the capital of Germany? What is the capital of Spain?" — pattern-matching on the structure of geography quiz text rather than answering. It has learned the distribution of internet text, but that distribution includes quiz questions, forum threads, and Wikipedia — not specifically "a helpful assistant answering questions."

SFT is the "mode-switching" operation: it shows the model thousands of examples of what a helpful assistant looks like and teaches it to behave that way. The pretrained model already *knows* that Paris is the capital of France (encoded in its weights from Wikipedia). SFT teaches it to *say* "Paris is the capital of France" in response to a direct question, rather than generating more questions.

The LIMA result is the most important empirical insight: the model already knows almost everything it needs to know from pretraining. SFT is not adding knowledge — it is aligning the model's output *format* and *behavior* to the desired interaction pattern. This is why 1,000 high-quality examples suffice: the task is behavioral calibration, not knowledge injection.

A useful analogy: a brilliant researcher (base model) who has read every paper in their field but has never taught a class. They need a semester of pedagogical training (SFT) to learn to explain concepts clearly to students — but the knowledge was always there.

---

## The Math

### 5.3.1 SFT Loss with Prompt Masking

For a single training example with prompt $\mathbf{p} = (p_1, \ldots, p_S)$ and completion $\mathbf{c} = (c_1, \ldots, c_T)$, the input sequence to the model is:

$$\mathbf{x} = (p_1, \ldots, p_S, c_1, \ldots, c_T) \in \mathcal{V}^{S+T}$$

The standard next-token loss over the full sequence would be:

$$\mathcal{L}_{\text{full}}(\theta) = -\sum_{t=1}^{S+T} \log p_\theta(x_t \mid x_{<t})$$

The SFT-masked loss applies label $\ell_t = -100$ (PyTorch's CrossEntropyLoss `ignore_index`) to prompt positions:

$$\ell_t = \begin{cases} x_t & \text{if } t > S \quad \text{(completion token)} \\ -100 & \text{if } t \leq S \quad \text{(prompt token, excluded)} \end{cases}$$

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{T} \sum_{t=S+1}^{S+T} \log p_\theta(x_t \mid x_{<t})$$

**Why masking matters — two negative effects of training without masking:**

1. **Wasted gradient signal**: the model receives gradients for predicting prompt tokens (e.g., "### Instruction:\n") which are always deterministic at inference time. These gradients pull parameters toward memorising the prompt format rather than generating good responses.

2. **Miscalibration from context mismatch**: the model learns that "good completions follow good prompts," but at inference time it cannot guarantee the prompt quality. Training the loss on the prompt conflates the quality of the prompt with the quality of the response.

**Empirical evidence**: models trained without prompt masking have been shown to perform ~1–2 MT-Bench points lower on instruction-following benchmarks and to be more prone to hallucination on out-of-distribution prompts (Liu et al. 2024).

### 5.3.2 Multi-Turn Masking

For a multi-turn conversation $(s, u_1, a_1, u_2, a_2, \ldots, u_n, a_n)$ where $s$ is the system prompt, $u_i$ are user turns, and $a_i$ are assistant turns:

$$\ell_t = \begin{cases} x_t & \text{if } x_t \in \bigcup_{i=1}^{n} \text{tokens}(a_i) \quad \text{(assistant turn)} \\ -100 & \text{otherwise} \end{cases}$$

All user and system tokens are masked; the model only receives gradient for the assistant turns. The causal attention mask ensures each $a_i$ token can attend to all preceding tokens (system, $u_1$, $a_1$, ..., $u_i$), providing full context conditioning.

**Loss normalisation note**: per-sequence normalisation divides by the number of unmasked tokens in each example, so short and long assistant turns contribute equally per example. Per-batch normalisation divides by total unmasked tokens in the batch — long examples dominate gradient magnitude, which can be problematic when mixing very short and very long responses.

### 5.3.3 Chat Templates

Chat templates are model-specific formatting schemes that convert a list of message dictionaries into a single token sequence. They encode the boundary between roles using special tokens. The template is part of the tokenizer's configuration and is applied via `tokenizer.apply_chat_template()`.

**Llama 3 format** (explicit header tokens, no system prompt default):
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_message}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{assistant_response}<|eot_id|>
```

**ChatML format** (Mistral, Qwen, OpenHermes):
```
<|im_start|>system
{system_prompt}<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
{assistant_response}<|im_end|>
```

**Gemma 2 format:**
```
<bos><start_of_turn>user
{user_message}<end_of_turn>
<start_of_turn>model
{assistant_response}<end_of_turn>
```

Using the wrong template at inference is one of the most common causes of underperforming open-source models. An experiment by Dettmers et al. (2023) showed that applying the wrong template format degraded MMLU accuracy by 3–8 percentage points for instruction-tuned Llama 2 models.

The `tokenizer.apply_chat_template()` API is the correct way to handle templates:

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "4"},
]
# Training (add_generation_prompt=False — includes the assistant response)
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

# Inference (add_generation_prompt=True — appends the assistant header prompt)
prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
```

### 5.3.4 Hyperparameter Effects

The following table summarises empirically established hyperparameter guidance for SFT with LoRA (r=16, alpha=32, rsLoRA):

| Hyperparameter | Recommended range | Too low | Too high |
|---------------|-------------------|---------|----------|
| Learning rate | 1e-4 to 3e-4 | Underfitting, slow convergence | Loss spikes, forgetting pretrained behaviour |
| Warmup ratio | 0.02–0.05 | Early loss spike at step 0 | Delayed effective training |
| Epochs | 1–3 | Underfitting, especially on small datasets | Overfitting, mode collapse |
| Effective batch size | 16–128 | High gradient variance | Memory pressure; diminishing returns > 128 |
| Max sequence length | 512–8192 | Response truncation | Memory scales as $O(T^2)$ with naive attention |
| LoRA dropout | 0.0–0.1 | Risk of overfitting on small datasets | Slow convergence |
| Weight decay | 0.0–0.01 | Minor overfitting risk | Underfitting on small datasets |

**Learning rate schedule.** Cosine decay with linear warmup is the standard. Starting from $\eta = 0$ and ramping linearly to $\eta_{\text{max}}$ over the first `warmup_ratio` fraction of total steps, then cosine-decaying to $\eta_{\text{min}} = 0.1 \times \eta_{\text{max}}$:

$$\eta(t) = \begin{cases} \eta_{\text{max}} \cdot \frac{t}{t_{\text{warmup}}} & t \leq t_{\text{warmup}} \\ \eta_{\text{min}} + \frac{1}{2}(\eta_{\text{max}} - \eta_{\text{min}})\left(1 + \cos\!\left(\frac{t - t_{\text{warmup}}}{T_{\text{total}} - t_{\text{warmup}}} \pi\right)\right) & t > t_{\text{warmup}} \end{cases}$$

### 5.3.5 Data Quantity vs Quality: The LIMA Tradeoff

LIMA's central result: fine-tuning a 65B LLaMA model on 1,000 carefully curated examples matched the instruction-following quality of InstructGPT-3 fine-tuned on >50,000 examples. The explanation is the **superficial alignment hypothesis**: a model's knowledge and capabilities are acquired in pretraining; SFT only needs to teach the *surface-level behaviour* of what responses look like.

The practical implication is a quality-quantity tradeoff:

| Data size | Minimum quality requirement | Expected outcome |
|-----------|----------------------------|-----------------|
| 500–2K | Gold-standard (human expert or GPT-4 curated) | Strong instruction following if highly diverse |
| 5K–50K | High quality (GPT-4 generated, filtered) | Solid production-quality assistant |
| 50K–500K | Medium quality (GPT-3.5 + heuristic filter) | Broad coverage; risk of noisy behaviour patterns |
| 1M+ | Heterogeneous (web-scraped, lightly filtered) | Use only with DPO/RLHF post-processing |

---

## Code

```python
"""
Supervised Fine-Tuning (SFT) with TRL's SFTTrainer and LoRA/QLoRA.

Requirements:
    pip install transformers trl peft bitsandbytes accelerate datasets

All memory/cost figures are mid-2026 snapshots.
"""

import torch
from typing import Optional


# ════════════════════════════════════════════════════════════════════════════
# PART 1: Loss masking — understand what prompt masking does at the tensor level
# ════════════════════════════════════════════════════════════════════════════

def demonstrate_loss_masking(model_name: str = "gpt2"):
    """
    Visualise how prompt masking works on a real tokenizer.
    Shows exactly which tokens contribute to the SFT loss.
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch.nn.functional as F

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Simulate an Alpaca-format instruction + response
    instruction = "### Instruction:\nWhat is gradient descent?\n\n### Response:\n"
    response = "Gradient descent is an optimisation algorithm that iteratively moves parameters in the direction of steepest loss reduction."

    full_text = instruction + response
    full_ids = tokenizer(full_text, return_tensors="pt")["input_ids"][0]
    prompt_len = len(tokenizer(instruction, return_tensors="pt")["input_ids"][0])

    # Build labels with prompt masking
    labels = full_ids.clone()
    labels[:prompt_len] = -100  # ignore_index for CrossEntropyLoss

    print("Loss masking demonstration:")
    print(f"{'Pos':>4}  {'Token text':>20}  {'Label':>8}  {'In SFT loss?':>14}")
    print("-" * 56)
    for i in range(len(full_ids)):
        tok = tokenizer.decode([full_ids[i].item()]).replace("\n", "\\n")
        lab = labels[i].item()
        in_loss = "YES (response)" if lab != -100 else "no  (prompt)"
        print(f"{i:>4}  {tok:>20}  {lab:>8}  {in_loss}")

    # Compute actual loss with and without masking (using a model)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    input_ids = full_ids.unsqueeze(0)

    with torch.no_grad():
        # Loss WITH masking (SFT loss — correct)
        out_masked = model(input_ids=input_ids, labels=labels)
        loss_masked = out_masked.loss.item()

        # Loss WITHOUT masking (trains on prompt too — incorrect)
        labels_unmasked = full_ids.unsqueeze(0).clone()
        out_unmasked = model(input_ids=input_ids, labels=labels_unmasked)
        loss_unmasked = out_unmasked.loss.item()

    print(f"\nSFT loss (prompt masked):   {loss_masked:.4f}")
    print(f"Full sequence loss (wrong): {loss_unmasked:.4f}")
    print(f"Prompt tokens dilute loss by: {(loss_unmasked - loss_masked) / loss_masked * 100:.1f}%")


# ════════════════════════════════════════════════════════════════════════════
# PART 2: Dataset formatting — chat templates and Alpaca format
# ════════════════════════════════════════════════════════════════════════════

def format_alpaca(example: dict) -> str:
    """
    Format an Alpaca-style example (instruction, optional input, output).
    Use this when the tokenizer does not have a built-in chat template,
    or for base models (not instruction-tuned).
    """
    if example.get("input") and example["input"].strip():
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return (
        f"### Instruction:\n{example['instruction']}\n\n"
        f"### Response:\n{example['output']}"
    )


def format_with_chat_template(example: dict, tokenizer) -> str:
    """
    Format an instruction/output pair using the tokenizer's built-in chat template.
    Preferred for Llama 3, Mistral, Gemma, Qwen, and other chat-templated models.

    The tokenizer.apply_chat_template() call handles:
    - Model-specific special tokens (<|begin_of_text|>, <|im_start|>, etc.)
    - Role delimiters with proper formatting
    - EOS/turn-end tokens (<|eot_id|>, <|im_end|>, etc.)

    CRITICAL: the same template MUST be used at both training and inference.
    Using the wrong template at inference is a common cause of model underperformance.
    """
    system_prompt = example.get("system", "You are a helpful, accurate, and thoughtful assistant.")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": example["instruction"]},
        {"role": "assistant", "content": example["output"]},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,  # False for training (includes assistant response)
        # add_generation_prompt=True at inference (adds the assistant header prompt)
    )


def format_multi_turn(conversation: list, tokenizer) -> str:
    """
    Format a multi-turn conversation for training.
    The model will be trained to predict all ASSISTANT turns.
    System and USER turns will be masked in loss by DataCollatorForCompletionOnlyLM.

    Args:
        conversation: list of {"role": ..., "content": ...} dicts
                      alternating user/assistant (optionally with system at start)
        tokenizer: model tokenizer

    Returns:
        formatted string with all turns
    """
    # apply_chat_template handles multi-turn natively
    return tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=False,
    )


# ════════════════════════════════════════════════════════════════════════════
# PART 3: DataCollatorForCompletionOnlyLM — automatic loss masking in TRL
# ════════════════════════════════════════════════════════════════════════════

def build_completion_collator(tokenizer, model_family: str = "llama3"):
    """
    Build a DataCollatorForCompletionOnlyLM that automatically sets
    labels=-100 for all prompt tokens, keeping only completion tokens in the loss.

    This is the recommended production approach: avoids manual label masking
    and correctly handles edge cases (truncated prompts, multi-turn examples).

    The response_template is the EXACT token sequence that marks the
    beginning of the assistant's response in the formatted text.
    Everything before this sequence gets labels=-100.

    Args:
        tokenizer: model tokenizer
        model_family: one of "llama3", "chatml", "alpaca", "gemma2"

    Returns:
        DataCollatorForCompletionOnlyLM instance
    """
    from trl import DataCollatorForCompletionOnlyLM

    # Response templates — the exact string that appears just before the
    # assistant starts generating (after the model's header/role delimiter)
    templates = {
        # Llama 3: "<|start_header_id|>assistant<|end_header_id|>\n\n"
        "llama3":  "<|start_header_id|>assistant<|end_header_id|>\n\n",
        # ChatML: "<|im_start|>assistant\n"
        "chatml":  "<|im_start|>assistant\n",
        # Alpaca plain text format
        "alpaca":  "### Response:\n",
        # Gemma 2: "<start_of_turn>model\n"
        "gemma2":  "<start_of_turn>model\n",
    }

    if model_family not in templates:
        raise ValueError(f"Unknown model_family '{model_family}'. Options: {list(templates)}")

    response_template_str = templates[model_family]

    # Tokenize the response template string to get its token IDs
    # add_special_tokens=False: don't prepend BOS to the template
    response_template_ids = tokenizer.encode(
        response_template_str,
        add_special_tokens=False,
    )

    print(f"Response template: {repr(response_template_str)}")
    print(f"Response template token IDs: {response_template_ids}")
    print(f"Decoded back: {repr(tokenizer.decode(response_template_ids))}")

    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template_ids,
        tokenizer=tokenizer,
        mlm=False,  # causal LM, not masked language model
    )
    return collator


def verify_masking(formatted_text: str, collator, tokenizer) -> None:
    """
    Verify that the collator is masking the right tokens.
    Print a comparison of all tokens and which ones are in the loss.
    """
    # Simulate what the collator does on a single example
    encoding = tokenizer(
        formatted_text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    # The collator expects a batch; simulate batch of 1
    batch = [{"input_ids": encoding["input_ids"][0], "attention_mask": encoding["attention_mask"][0]}]
    collated = collator(batch)

    labels = collated["labels"][0]
    input_ids = collated["input_ids"][0]

    # Find the boundary: first non-masked token
    unmasked_positions = (labels != -100).nonzero(as_tuple=True)[0]
    if len(unmasked_positions) == 0:
        print("WARNING: All tokens are masked! Check the response template.")
        return

    first_response_pos = unmasked_positions[0].item()
    print(f"\nFirst response token at position {first_response_pos} / {len(input_ids)}")
    print(f"Prompt tokens (masked):    {first_response_pos}")
    print(f"Response tokens (in loss): {len(unmasked_positions)}")

    print("\nDecoded response (what the model learns to generate):")
    response_ids = input_ids[first_response_pos:]
    print(repr(tokenizer.decode(response_ids)[:200]))


# ════════════════════════════════════════════════════════════════════════════
# PART 4: Data quality filtering
# ════════════════════════════════════════════════════════════════════════════

def quality_filter(example: dict) -> bool:
    """
    Heuristic quality filter for SFT datasets.
    Returns True if the example passes all checks.

    Filters out:
    - Too-short instructions or responses (likely low quality)
    - "As an AI language model..." boilerplate (synthetic data contamination)
    - HTML-contaminated responses (web-scraping artifacts)
    - Responses with high n-gram repetition (memorized boilerplate)

    Adjust thresholds based on your domain requirements.
    """
    import re

    instruction = example.get("instruction", "") or example.get("prompt", "")
    response = example.get("output", "") or example.get("response", "")

    # 1. Minimum length
    if len(instruction.split()) < 3:
        return False   # instruction too short to be meaningful
    if len(response.split()) < 10:
        return False   # response too short (likely "Yes." or "I don't know.")

    # 2. Maximum response length (avoid runaway examples that dominate the batch)
    if len(response.split()) > 2500:
        return False

    # 3. AI assistant boilerplate — common in low-quality synthetic datasets
    # These phrases appear when a model describes itself rather than answering
    boilerplate = [
        "as an ai language model",
        "as a large language model",
        "as an artificial intelligence",
        "i don't have personal opinions",
        "i cannot provide medical advice",
        "i'm just an ai assistant",
    ]
    response_lower = response.lower()
    if any(phrase in response_lower for phrase in boilerplate):
        return False

    # 4. HTML/CSS remnants (web scraping artifacts)
    html_count = len(re.findall(r"<[a-zA-Z][^>]*>", response))
    if html_count > 3 and "html" not in instruction.lower() and "web" not in instruction.lower():
        return False

    # 5. High n-gram repetition (boilerplate/template responses)
    words = response.lower().split()
    if len(words) >= 9:
        trigrams = [tuple(words[i:i+3]) for i in range(len(words) - 2)]
        unique_ratio = len(set(trigrams)) / len(trigrams)
        if unique_ratio < 0.5:
            return False   # more than half of trigrams are repeated

    # 6. Minimum instruction diversity check (not a pure yes/no question)
    # Simple heuristic: instructions with <5 words are likely trivially answerable
    # and add little value
    if len(instruction.split()) < 5 and not any(
        kw in instruction.lower() for kw in ["why", "how", "what", "when", "where", "explain"]
    ):
        return False

    return True


def analyze_dataset_quality(dataset, n_samples: int = 1000) -> dict:
    """
    Run quality analysis on an SFT dataset.
    Reports key statistics to help identify quality issues before training.
    """
    import statistics

    samples = list(dataset.take(n_samples)) if hasattr(dataset, 'take') else dataset[:n_samples]
    if isinstance(samples, dict):
        # Handle dict-of-lists format from datasets library
        n = min(n_samples, len(next(iter(samples.values()))))
        keys = list(samples.keys())
        samples = [{k: samples[k][i] for k in keys} for i in range(n)]

    response_lengths = []
    passes_filter = []

    for ex in samples:
        resp = ex.get("output", ex.get("response", ""))
        response_lengths.append(len(resp.split()))
        passes_filter.append(quality_filter(ex))

    total = len(samples)
    passed = sum(passes_filter)

    print("\nDataset quality analysis:")
    print(f"  Total samples analyzed:     {total:,}")
    print(f"  Pass quality filter:        {passed:,}  ({100*passed/total:.1f}%)")
    print(f"  Fail quality filter:        {total-passed:,}  ({100*(total-passed)/total:.1f}%)")
    print(f"  Response len (median):      {statistics.median(response_lengths):.0f} words")
    print(f"  Response len P5–P95:        {sorted(response_lengths)[int(0.05*total)]:.0f} – {sorted(response_lengths)[int(0.95*total)]:.0f} words")
    print(f"  Very short responses (<10): {sum(1 for l in response_lengths if l < 10):,}  ({sum(1 for l in response_lengths if l < 10)/total*100:.1f}%)")

    return {
        "total": total,
        "pass_rate": passed / total,
        "median_response_words": statistics.median(response_lengths),
    }


# ════════════════════════════════════════════════════════════════════════════
# PART 5: Full SFT training loop with TRL SFTTrainer
# ════════════════════════════════════════════════════════════════════════════

def run_sft_training(
    model_name: str = "meta-llama/Meta-Llama-3-8B",
    dataset_name: str = "tatsu-lab/alpaca",
    output_dir: str = "./sft-output",
    use_qlora: bool = True,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 2e-4,
    num_train_epochs: int = 3,
    per_device_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    max_seq_length: int = 2048,
    use_neftune: bool = True,
    neftune_noise_alpha: float = 5.0,
):
    """
    Complete SFT training pipeline.

    Pipeline steps:
    1. Load tokenizer + apply chat template
    2. Load base model (BF16 or 4-bit QLoRA)
    3. Apply LoRA adapters
    4. Format dataset with chat template
    5. Build DataCollatorForCompletionOnlyLM (automatic prompt masking)
    6. Configure SFTConfig with cosine LR schedule + warmup
    7. Train and save LoRA adapter

    Memory requirements (mid-2026 snapshots):
      Llama 3 8B  + LoRA r=16: ~18 GB VRAM (1× A100-40G)
      Llama 3 8B  + QLoRA r=16: ~8 GB VRAM (1× RTX 3090)
      Llama 3 70B + QLoRA r=16: ~38 GB VRAM (1× H100)
    """
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from peft import (
        LoraConfig,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from trl import SFTTrainer, SFTConfig
    from datasets import load_dataset

    # ── 1. Tokenizer ──────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    # padding_side="right": pad on the right for causal LM training
    # (left-padding would shift the position indices of real tokens)
    tokenizer.padding_side = "right"

    # ── 2. Base model ─────────────────────────────────────────────────────
    if use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",              # NormalFloat4: optimal for LLM weights
            bnb_4bit_compute_dtype=torch.bfloat16,  # BF16 compute after dequantization
            bnb_4bit_use_double_quant=True,          # double-quantize scaling constants
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            # Flash Attention 2 reduces attention memory from O(T^2) to O(T)
            # and speeds up training ~2x for sequences > 512 tokens
            attn_implementation="flash_attention_2",
        )
        # CRITICAL for QLoRA: cast layer norms to FP32 (prevents NaN),
        # enable gradient checkpointing (saves ~40% VRAM)
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="flash_attention_2",
        )
        model.gradient_checkpointing_enable()

    # Disable KV cache during training (incompatible with gradient checkpointing)
    model.config.use_cache = False

    # ── 3. LoRA configuration ─────────────────────────────────────────────
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        # Target all 7 linear projections: attention (q,k,v,o) + SwiGLU FFN
        # Including FFN layers typically adds 1-3% quality vs attention-only,
        # at the cost of ~3x more LoRA parameters
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",    # attention
            "gate_proj", "up_proj", "down_proj",          # feed-forward
        ],
        lora_dropout=0.05,    # dropout on LoRA layers; set 0.0 for inference
        bias="none",          # do not train bias terms
        use_rslora=True,      # rank-stabilized: alpha/sqrt(r) scaling
        # loftq init: decomposes quantization error via SVD for better starting point
        # Strongly recommended for QLoRA; use "gaussian" for full-precision LoRA
        init_lora_weights="loftq" if use_qlora else "gaussian",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── 4. Dataset formatting ─────────────────────────────────────────────
    dataset = load_dataset(dataset_name, split="train")

    def format_example(example: dict) -> str:
        """Format a single example using chat template or Alpaca fallback."""
        # Use chat template if available (Llama 3, Mistral, Gemma, Qwen, etc.)
        if tokenizer.chat_template:
            return format_with_chat_template(example, tokenizer)
        # Fallback to Alpaca format for base models without a chat template
        return format_alpaca(example)

    # Filter low-quality examples before training
    original_size = len(dataset)
    dataset = dataset.filter(quality_filter)
    print(f"Dataset: {original_size:,} -> {len(dataset):,} after quality filter")

    # ── 5. Loss masking collator ──────────────────────────────────────────
    # Determine model family for response template selection
    if "llama-3" in model_name.lower() or "llama3" in model_name.lower():
        model_family = "llama3"
    elif "mistral" in model_name.lower() or "qwen" in model_name.lower():
        model_family = "chatml"
    elif "gemma" in model_name.lower():
        model_family = "gemma2"
    else:
        model_family = "alpaca"

    collator = build_completion_collator(tokenizer, model_family)

    # ── 6. Training configuration ─────────────────────────────────────────
    # SFTConfig extends TrainingArguments with SFT-specific settings
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_batch_size,
        # Effective batch size = per_device * grad_accum * n_GPUs
        gradient_accumulation_steps=gradient_accumulation_steps,

        # ── Optimizer and LR schedule ─────────────────────────────────────
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",   # cosine decay after warmup
        warmup_ratio=0.03,            # linear warmup for first 3% of steps
        weight_decay=0.01,
        max_grad_norm=1.0,            # gradient clipping: prevents loss spikes

        # paged_adamw_32bit: pages optimizer states to CPU RAM on memory spikes
        # Required for QLoRA; use "adamw_torch" for BF16 LoRA without quantization
        optim="paged_adamw_32bit" if use_qlora else "adamw_torch",

        # ── Precision ─────────────────────────────────────────────────────
        bf16=True,    # BF16 for Ampere/Hopper GPUs (A100, H100, RTX 30xx/40xx)
        fp16=False,   # NOT fp16 with QLoRA — causes NaN on Ampere GPUs

        # ── Sequence handling ─────────────────────────────────────────────
        max_seq_length=max_seq_length,
        # packing=True: packs multiple short examples into one max_seq_length sequence
        # Eliminates padding FLOPs, improving GPU utilization 20-40%
        # Use False if examples have very similar lengths (packing has less benefit)
        packing=True,

        # ── NEFTune noise regularization ──────────────────────────────────
        # Adds uniform noise to embedding inputs during forward pass
        # Consistently improves AlpacaEval win rate by 3-8 pp; free quality boost
        neftune_noise_alpha=neftune_noise_alpha if use_neftune else None,

        # ── Logging and checkpointing ─────────────────────────────────────
        logging_steps=10,
        save_strategy="steps",
        save_steps=500,
        evaluation_strategy="steps",
        eval_steps=500,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",

        report_to="none",             # set "wandb" or "tensorboard" for tracking
        dataloader_num_workers=4,     # CPU workers for data loading
        # IMPORTANT: dataloader_num_workers > 0 is critical for GPU utilization
        # Profile GPU utilization: should be >85% during training steps
    )

    # ── 7. Trainer and training ───────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        # eval_dataset=eval_dataset,  # pass a held-out split for eval_loss tracking
        formatting_func=format_example,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    print(f"\nStarting SFT training:")
    print(f"  Model:           {model_name}")
    print(f"  Dataset:         {dataset_name} ({len(dataset):,} examples after filter)")
    print(f"  Epochs:          {num_train_epochs}")
    print(f"  Eff. batch:      {per_device_batch_size * gradient_accumulation_steps}")
    print(f"  Learning rate:   {learning_rate}")
    print(f"  Max seq length:  {max_seq_length}")
    print(f"  LoRA r={lora_rank}, alpha={lora_alpha}, rsLoRA=True")
    print(f"  QLoRA:           {use_qlora}")
    print(f"  NEFTune:         {use_neftune} (alpha={neftune_noise_alpha})")
    print()

    train_result = trainer.train()
    print(f"\nFinal training loss: {train_result.training_loss:.4f}")

    # Save ONLY the LoRA adapter weights (~10–200 MB, not the full model)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"LoRA adapter saved to {output_dir}")
    return trainer


# ════════════════════════════════════════════════════════════════════════════
# PART 6: Evaluation — perplexity and LLM-as-judge template
# ════════════════════════════════════════════════════════════════════════════

def compute_perplexity(model, tokenizer, texts: list, max_length: int = 512) -> float:
    """
    Compute average perplexity on a list of text strings.
    PP = exp(average cross-entropy loss per token)

    NOTE: Perplexity is a weak proxy for instruction-following quality.
    A model can have low PP on eval text but poor helpfulness.
    Always supplement with LLM-as-judge or task-specific evaluation.
    """
    import math

    model.eval()
    total_nll = 0.0
    total_tokens = 0

    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        input_ids = enc["input_ids"]
        labels = input_ids.clone()

        with torch.no_grad():
            out = model(input_ids=input_ids, labels=labels)
            n_tokens = (labels != -100).sum().item()
            total_nll += out.loss.item() * n_tokens
            total_tokens += n_tokens

    avg_nll = total_nll / max(total_tokens, 1)
    return math.exp(avg_nll)


# LLM-as-judge prompt template (MT-Bench style)
MT_BENCH_JUDGE_PROMPT = """You are an expert AI quality evaluator.

[Instruction given to the AI assistant]
{instruction}

[AI assistant's response]
{response}

Evaluate the response on these criteria:
1. Follows the instruction correctly
2. Is factually accurate
3. Is helpful and clear
4. Avoids hallucination

Rate the response from 1 (very poor) to 10 (excellent).
Output ONLY JSON: {{"score": <1-10>, "reason": "<one concise sentence>"}}"""


def evaluate_with_llm_judge(
    model_outputs: list,
    instructions: list,
    judge_model: str = "gpt-4o",
    n_eval: int = 100,
) -> dict:
    """
    Evaluate model outputs using an LLM as judge (MT-Bench style).
    This is the gold-standard evaluation for instruction-following quality.

    Requires the openai package and OPENAI_API_KEY environment variable.
    Cost: ~$0.001–$0.02 per example depending on judge model and response length.

    Args:
        model_outputs: list of generated responses from the SFT model
        instructions: corresponding instructions
        judge_model: judge model identifier
        n_eval: number of examples to evaluate

    Returns:
        dict with mean_score and individual scores
    """
    print(f"LLM-as-Judge: evaluating {n_eval} examples with {judge_model}")
    print("\nExample judge prompt:")
    print(MT_BENCH_JUDGE_PROMPT.format(
        instruction=instructions[0] if instructions else "Explain backpropagation.",
        response=model_outputs[0] if model_outputs else "Backpropagation is...",
    )[:400] + "...")

    # Production implementation pseudocode:
    # import openai, json
    # client = openai.OpenAI()
    # scores = []
    # for inst, resp in zip(instructions[:n_eval], model_outputs[:n_eval]):
    #     result = client.chat.completions.create(
    #         model=judge_model,
    #         messages=[{"role": "user", "content":
    #             MT_BENCH_JUDGE_PROMPT.format(instruction=inst, response=resp)}],
    #         response_format={"type": "json_object"},
    #     )
    #     data = json.loads(result.choices[0].message.content)
    #     scores.append(data["score"])
    # return {"mean_score": sum(scores)/len(scores), "scores": scores}

    return {"note": "See pseudocode above for implementation. Requires OpenAI API key."}


if __name__ == "__main__":
    # Demonstrate loss masking with GPT-2 (runs on CPU)
    demonstrate_loss_masking("gpt2")

    print("\n")
    print("Example Alpaca formatting:")
    example = {
        "instruction": "Explain the difference between supervised and unsupervised learning.",
        "input": "",
        "output": "Supervised learning uses labelled examples to train a model to predict outputs for new inputs. Unsupervised learning finds patterns in unlabelled data without predefined target outputs.",
    }
    print(format_alpaca(example))

    print("\n")
    print("Quality filter demo:")
    examples = [
        {"instruction": "Explain backprop.", "output": "As an AI language model, I cannot provide..."},
        {"instruction": "What is gradient descent?", "output": "Gradient descent is an optimisation algorithm."},
        {"instruction": "Hi", "output": "ok"},
    ]
    for ex in examples:
        print(f"  Pass={quality_filter(ex)}: {ex['instruction'][:40]}")
```

---

## Diagrams

![SFT Pipeline](../../assets/part5-sft-pipeline.svg)

*The SFT pipeline: a curated (instruction, response) dataset is formatted with a model-specific chat template (producing a single token sequence), tokenized, and fed to the model with prompt tokens masked (labels=-100, shown in grey). Only response tokens (shown in green) contribute to the cross-entropy loss. After training, the LoRA adapter is saved as a small file and loaded at inference time (or merged into the base weights).*

---

## Best Practices & How to Improve

### Data Quality: The Primary Lever

The LIMA finding (1,000 carefully curated examples matching InstructGPT) established a clear principle: **data quality dominates over data volume**. The following properties characterise high-quality SFT data:

**Diversity over volume.** High-quality datasets cover a wide range of tasks (summarisation, Q&A, coding, math, creative writing, structured output generation, refusals), domains (medicine, law, science, culture), difficulty levels, and response formats. Low diversity leads to narrow competence: a model fine-tuned only on simple Q&A will regress on multi-step reasoning.

**Clear and specific gold responses.** Each gold response should be: correct, complete (not truncated mid-answer), specific (not vague hedging), appropriately formatted, and calibrated in confidence. Avoid responses that begin with "Certainly! I'd be happy to help..." — this is padding that the model will memorise and reproduce.

**Realistic instruction phrasing.** Instructions should mirror how real users phrase requests — sometimes elliptical, sometimes misspelled, sometimes ambiguous. Training only on perfectly phrased instructions produces a brittle model.

**Data quality audit checklist:**

| Check | Method | Red flag |
|-------|--------|----------|
| Duplicates | Exact hash dedup | >5% duplicate rate |
| Short responses | Count words < 10 | >5% of examples |
| AI boilerplate phrases | Regex search | Any occurrence |
| Instruction diversity | Bigram unique ratio | < 0.3 |
| Truncated responses | Check for EOS | >10% truncated |
| Human spot-check | Manual review of 100 | >5% errors |
| Toxicity scan | Perspective API | Any flagged |

### Data Sources

| Dataset | Type | Size | Notes |
|---------|------|------|-------|
| LIMA | Human-curated | 1K | Gold standard; highest quality |
| OpenHermes 2.5 | GPT-4 synthetic | 1M | Strong general instruction following |
| UltraChat 200k | Multi-turn (GPT-4) | 200K | Multi-turn conversations |
| MetaMathQA | GPT-4, math reasoning | 395K | Chain-of-thought math solutions |
| CodeAlpaca | GPT-4, code | 20K | Code generation and debugging |
| WizardLM Evol-Instruct | GPT-4 evolved | 70K | Complex multi-step instructions |
| Alpaca 52k | GPT-3.5 | 52K | Standard baseline; moderate quality |

For domain-specific applications, generating synthetic data with a teacher LLM (GPT-4o or Claude Opus 4) on your domain is typically the highest-ROI approach. Target 5,000–50,000 high-quality domain examples before considering continued pretraining.

### Hyperparameter Quick-Reference

**DECREASING TRAINING COST**:
- `packing=True`: packs multiple short examples into one context window, eliminating padding waste; improves GPU utilisation by 20–40% on instruction datasets with variable response lengths
- `gradient_checkpointing=True`: recomputes activations during backward pass, saving ~40% VRAM at ~15% throughput cost — almost always worth it
- `dataloader_num_workers=4`: ensures the CPU data pipeline is not the bottleneck; profile with `nvidia-smi dmon` — GPU utilisation should be >85%
- Flash Attention 2 (`attn_implementation="flash_attention_2"`): essential for sequences >512 tokens; reduces attention memory from $O(T^2)$ to $O(T)$ and speeds up training ~2×

**IMPROVING LLM OUTPUT QUALITY**:
- NEFTune (`neftune_noise_alpha=5`): adds uniform noise to embedding inputs during the forward pass; consistently improves AlpacaEval win rate by 3–8 percentage points with no additional compute cost — enabled by default in modern TRL
- `DataCollatorForCompletionOnlyLM` over manual label masking: handles edge cases (truncated prompts, multi-turn examples with multiple assistant turns)
- Multi-turn data inclusion: always include at least 20% multi-turn conversations; models trained only on single-turn Q&A lose context in real conversations
- Constitutional AI-style data refinement: generate a response with a teacher LLM, critique it against a rubric (accuracy, clarity, safety), then revise; the revised response goes into the SFT set with higher quality than the first pass

**SCALING LLMs**:
- More SFT data beyond ~100K high-quality examples yields diminishing returns in isolation; the ROI shifts to RLHF/DPO post-processing (see §5.4) for further quality improvements
- Model scale strongly affects SFT efficiency: a 70B model may need only 500 high-quality examples to match the instruction following of a 7B model trained on 50K — larger models are more sample-efficient for SFT
- For multilingual SFT, include examples proportional to expected usage; do not oversample non-English languages beyond 3× their expected test distribution without verifying no English regression

### Evaluation Hierarchy

Perplexity and ROUGE are poor proxies for instruction-following quality. Use:

| Method | Cost per example | Signal quality | Recommended for |
|--------|-----------------|----------------|-----------------|
| LLM-as-judge (GPT-4o) | $0.01–$0.10 | High | Primary quality metric |
| MT-Bench (80 questions) | Low (API cost) | High | Standardised cross-model comparison |
| Human evaluation | $1–$5 | Very high | Final production validation |
| MMLU / benchmark | Negligible | Task-specific | Verify no capability regression |
| Perplexity | Negligible | Low | Quick sanity check only |

---

## Common Pitfalls & Debugging

**1. Model generates prompt format at inference (e.g., "### Instruction:" in its output)**
- Cause: chat template not applied at inference; or wrong template format
- Fix: always call `tokenizer.apply_chat_template(messages, add_generation_prompt=True)` at inference; the `add_generation_prompt=True` flag appends the assistant header so the model knows to start generating the response

**2. Loss is very low but outputs are repetitive or template-like**
- Cause: overfitting; the model has memorised the training format rather than generalising
- Fix: reduce epochs (1 is often sufficient for large models on large datasets); add LoRA dropout (0.05); use NEFTune; increase data diversity

**3. `DataCollatorForCompletionOnlyLM` masks ALL tokens (all labels are -100)**
- Cause: the response template string does not appear in the formatted text; tokenization of the template may differ from what appears in the sequence
- Fix: decode a formatted example and manually search for the response template; check for whitespace or newline discrepancies; use `verify_masking()` from the code section to diagnose

**4. Loss spikes mid-training**
- Cause: bad batch (a very long sequence, or a sequence with unusual tokens); or LR too high
- Fix: verify `max_grad_norm=1.0` is set; reduce LR; add more warmup; inspect loss curves for the spike batch

**5. Model refuses all requests after SFT**
- Cause: disproportionate refusal examples in training data; or the model is imitating a safety-focused teacher LLM that was overly cautious
- Fix: audit refusal rate in training data (should be <10% for general-purpose models); explicitly include helpful responses to borderline requests

**6. Evaluation loss decreasing but model generates poor outputs**
- Cause: perplexity is not a good proxy for generation quality; the model may have low perplexity on the exact eval examples but poor generalisation
- Fix: never rely solely on eval_loss; run LLM-as-judge on a separate set of diverse prompts not in the training distribution

**7. Model regresses on general capabilities after SFT (alignment tax)**
- Cause: LoRA training too aggressively shifts parameters; narrow training distribution
- Fix: reduce LR; add 5–10% general instruction data as a retention mix (e.g., UltraChat samples interleaved with domain data); evaluate on MMLU before and after

**8. Sequence packing corrupts multi-turn examples**
- Cause: when packing, two different conversations may be packed into one sequence, and without proper position IDs and attention masking, the second conversation attends to the first
- Fix: SFTTrainer with `packing=True` and chat templates uses per-example position IDs and block-diagonal attention masking automatically in modern TRL versions (>=0.8); verify the TRL version

---

## 2026 State of the Art

*All figures are mid-2026 snapshots.*

| Model | SFT data (approx.) | MT-Bench | Notes |
|-------|-------------------|----------|-------|
| InstructGPT (davinci-003) | 13K human demos | ~7.2 | Original instruction tuning; SFT only |
| Alpaca 7B (2023) | 52K GPT-3.5 | ~4.8 | First demonstration of GPT-generated SFT data |
| WizardLM 13B | 70K GPT-4 evolved | ~7.2 | Evol-Instruct complexity scaling |
| OpenHermes 2.5 7B | 1M GPT-4 | ~8.0 | Open-source quality benchmark |
| Llama 3.1 Instruct 8B | Proprietary (human + synthetic) | ~8.1 | Competitive with models 10× larger in 2023 |
| Llama 3.1 Instruct 70B | Proprietary | ~8.9 | Near GPT-4-0613 territory |
| Qwen 2.5 72B Instruct | Proprietary | ~9.1 | Strong multilingual + math + code |
| Gemma 2 27B Instruct | Proprietary | ~8.7 | Efficient architecture; strong SFT quality |

**Key 2026 trends:**
- **Synthetic SFT data is mainstream**: >80% of SFT examples in leading open-source models are generated and filtered by frontier LLMs; human-written data provides quality anchors but does not dominate volume
- **SFT alone is not sufficient** for SOTA instruction following: all leading models combine SFT + RLHF/DPO/GRPO; SFT provides the format and base behaviour, alignment post-training provides calibration and preference alignment
- **1K–5K curated examples** still achieve competitive instruction following for domain-specific applications — the LIMA finding has been independently replicated by multiple labs
- **Chat template standardisation**: Llama 3's explicit header-based format and ChatML are the two dominant standards; model authors now ship chat templates in the tokenizer configuration, making template errors less common
- **Multi-turn quality** is the primary differentiator in production; models trained on single-turn data fail on real users who ask follow-up questions — multi-turn data is now mandatory
- A full production QLoRA SFT run on 50K–100K examples for Llama 3 8B costs approximately $20–$80 in GPU compute at mid-2026 cloud prices (~4–8 hours on 2× H100 spot), making custom SFT accessible to individual practitioners

---

## Hands-On Exercise

**Exercise 1 — Loss masking ablation**
Fine-tune GPT-2 (1.5B, runs on CPU or single GPU) on 500 Alpaca examples under three conditions: (a) standard SFT with prompt masking (labels=-100 on prompt), (b) SFT without prompt masking (train on full sequence), (c) fine-tuning only on the response with no context (response tokens only, no prompt). Measure: eval perplexity on 50 held-out examples, and qualitative output quality on 10 test prompts using GPT-4o as judge. Which condition produces the most helpful outputs? Does prompt masking make a measurable difference at the GPT-2 scale?

**Exercise 2 — Data quality vs. quantity**
Using Llama 3 8B with QLoRA (r=16), run three SFT experiments: (a) 1K examples from LIMA (highest curation), (b) 10K randomly sampled Alpaca (medium quality), (c) 100K randomly sampled from OpenHermes (large volume). Evaluate all three on MT-Bench. Does the "1K high-quality > 10K medium-quality" pattern replicate? At what data quantity does quality stop mattering and volume starts helping? Discuss implications for your own data collection strategy.

**Exercise 3 — Chat template verification and impact**
Download Llama 3 8B Instruct and run inference with three different prompt formats: (a) correct Llama 3 template via `apply_chat_template()`, (b) ChatML format, (c) raw Alpaca "### Instruction:" format. Score outputs on 20 diverse prompts using GPT-4o as judge (1–10 scale). Quantify the quality degradation from using the wrong template. Then fine-tune a small model (GPT-2) on Alpaca-style data, deploy it with the correct template, and verify that `add_generation_prompt=True` is required at inference to get coherent outputs.

---

## Further Reading

- **Ouyang et al. (2022)** "Training Language Models to Follow Instructions with Human Feedback (InstructGPT)." arXiv:2203.02155. The foundational SFT + RLHF pipeline; introduces prompt masking and the instruction-following training paradigm.
- **Wei et al. (2022)** "Finetuned Language Models Are Zero-Shot Learners (FLAN)." arXiv:2109.01652. Multi-task instruction tuning for zero-shot generalisation; first large-scale demonstration that instruction diversity drives capability.
- **Zhou et al. (2023)** "LIMA: Less Is More for Alignment." arXiv:2305.11206. The 1,000-example result; establishes the superficial alignment hypothesis and quality-over-quantity principle.
- **Taori et al. (2023)** "Alpaca: A Strong, Replicable Instruction-Following Model." Stanford AI Lab Blog. Demonstrates GPT-3.5-generated instruction data via Self-Instruct; widely used baseline.
- **Mukherjee et al. (2023)** "Orca: Progressive Learning from Complex Explanation Traces of GPT-4." arXiv:2306.02707. Chain-of-thought reasoning traces as SFT data dramatically improve reasoning quality.
- **Liu et al. (2024)** "NEFTune: Noisy Embeddings Improve Instruction Finetuning." arXiv:2310.05914. Simple uniform noise on embedding inputs consistently improves instruction following.
- **Zheng et al. (2023)** "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." arXiv:2306.05685. MT-Bench methodology and validation of LLM-as-judge as a reliable quality metric.

---

## Related Topics

- [5.2 Parameter-Efficient Fine-Tuning (LoRA & QLoRA)](02-peft-lora-qlora.md) — the adapter method used for almost all SFT in practice; must be read before implementing SFT
- [5.4 Alignment: RLHF, DPO & GRPO](04-alignment-rlhf-dpo-grpo.md) — SFT is the first phase of the alignment pipeline; RLHF/DPO is the second phase that calibrates preferences
- [Part 6: Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — deploying and prompting SFT'd models; prompt engineering, RAG, and LLM-as-judge evaluation in production
