# Part 5 Project — Fine-Tune & Align Your Own Model

> [← Part 5 index](README.md) · [Course home](../README.md)

**TL;DR.** This project guides you through the complete LLM customization pipeline: starting from an open base model, you will (1) fine-tune it on a domain-specific instruction dataset using QLoRA, (2) align it to your preferences with DPO, (3) quantize it to GGUF for local deployment, and (4) evaluate it with an LLM-as-judge. By the end, you will have built and shipped a custom aligned model entirely on consumer hardware or a free-tier cloud GPU, reinforcing every concept from Part 5.

---

## Project Overview

| Stage | Tool | What you learn |
|---|---|---|
| 1. Dataset prep | Python, datasets | Chat templates, loss masking, data quality |
| 2. SFT with QLoRA | TRL SFTTrainer + PEFT | 4-bit training, adapter saving |
| 3. DPO alignment | TRL DPOTrainer | Preference data, DPO loss in practice |
| 4. Quantize & ship | llama.cpp / Ollama | GGUF, local inference, speed benchmarks |
| 5. Evaluate | LLM-as-judge | Systematic quality measurement |

**Hardware requirement:** A single GPU with 16–24 GB VRAM (e.g., NVIDIA A10, RTX 3090/4090) is sufficient for a 7B–8B model with QLoRA. For limited hardware, use a free Colab T4 (15 GB) with a 3B–4B model. All steps below include model-size alternatives.

**Time estimate:** ~4–6 hours total (1 hr data prep, 2 hr training, 1 hr alignment, 1 hr quant/eval).

---

## Step 1 — Choose Your Base Model and Task

**Recommended base models (mid-2026 snapshot):**

| Model | Parameters | Min VRAM (QLoRA) | Notes |
|---|---|---|---|
| Llama 3.2 3B | 3B | ~4 GB | Best for Colab T4 |
| Llama 3.1 8B | 8B | ~6 GB | Recommended default |
| Qwen2.5 7B | 7B | ~6 GB | Strong multilingual |
| Mistral 7B v0.3 | 7B | ~6 GB | Good instruction base |
| Gemma 2 9B | 9B | ~8 GB | Strong reasoning base |

**Choose a task/domain.** The more specific and well-defined, the better your results:

- Domain Q&A assistant (medical, legal, coding, finance — use public domain data only)
- Specific writing style / persona (formal report writer, concise summarizer)
- Structured extraction (JSON output, specific schema)
- Domain-specific code generation (e.g., SQL, shell scripts)
- Multi-turn customer service agent for a fictional product

---

## Step 2 — Dataset Preparation

### 2a. Instruction dataset for SFT

Create or download an instruction dataset. Aim for **500–3,000 high-quality examples** (LIMA principle: quality beats volume).

```python
# pip install datasets transformers

from datasets import Dataset
import json

# Option A: build your own minimal dataset
raw_data = [
    {
        "instruction": "Explain transformer attention in one sentence.",
        "response": "Attention computes a weighted average of value vectors, "
                    "where weights come from query-key dot products scaled and softmaxed.",
    },
    {
        "instruction": "What is gradient clipping and when should you use it?",
        "response": "Gradient clipping caps gradient norms above a threshold (e.g. 1.0) "
                    "to prevent exploding gradients; use it whenever training RNNs, "
                    "very deep networks, or any model with unstable training.",
    },
    # ... add more examples
]

dataset = Dataset.from_list(raw_data)
dataset = dataset.train_test_split(test_size=0.1)
print(f"Train: {len(dataset['train'])}, Eval: {len(dataset['test'])}")


# Option B: use a public HuggingFace dataset
# from datasets import load_dataset
# ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:5000]")


# Format into chat template for Llama 3.1
def format_chat_template(example):
    """
    Llama 3.1 chat template format.
    The |im_start|/|im_end| tokens are model-specific — use tokenizer.apply_chat_template
    in practice. This shows the structure manually.
    """
    formatted = (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        "You are a helpful AI assistant.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{example['instruction']}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{example['response']}<|eot_id|>"
    )
    return {"text": formatted}

# Using the tokenizer's apply_chat_template is preferred — this is illustrative
dataset = dataset.map(format_chat_template)
print("Sample formatted:", dataset["train"][0]["text"][:200])
```

### 2b. Preference dataset for DPO

Collect **chosen vs. rejected** response pairs. You need roughly **200–1,000 pairs** for effective DPO.

```python
# Preference dataset format for TRL DPOTrainer
dpo_data = [
    {
        "prompt": "Explain backpropagation.",
        "chosen": "Backpropagation computes gradients via the chain rule, propagating "
                  "error signals from output to input layer by layer, allowing each "
                  "weight to be updated in proportion to its contribution to the loss.",
        "rejected": "It's an algorithm that trains neural networks by adjusting weights.",
    },
    # Strategy: use your SFT model to generate responses,
    # then label them as chosen/rejected using GPT-4 or manual review.
]

dpo_dataset = Dataset.from_list(dpo_data)

# Alternatively: use an existing preference dataset
# from datasets import load_dataset
# dpo_ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs[:2000]")
# Columns needed: prompt, chosen, rejected (as lists of messages or strings)

print(f"DPO pairs: {len(dpo_dataset)}")
print("Sample chosen:", dpo_dataset[0]["chosen"][:100])
print("Sample rejected:", dpo_dataset[0]["rejected"][:100])
```

**Generating preference data cheaply:**

```python
# Pseudo-code: use your SFT model to generate two variants, then score with GPT-4
def generate_preference_pairs(sft_model, tokenizer, prompts, judge_model):
    """
    1. For each prompt, generate response_a (temperature=0.7) and response_b (temperature=1.0)
    2. Ask judge_model to pick the better response
    3. Assign chosen/rejected accordingly
    """
    pairs = []
    for prompt in prompts:
        # Generate two responses with different temperatures
        r_a = generate(sft_model, tokenizer, prompt, temperature=0.7)
        r_b = generate(sft_model, tokenizer, prompt, temperature=1.0)

        # Judge prompt (Constitutional AI style)
        judge_prompt = f"""Which response better answers the question: "{prompt}"?
Response A: {r_a}
Response B: {r_b}
Reply with just "A" or "B" and a one-sentence reason."""

        verdict = judge_model(judge_prompt)  # call GPT-4o or similar
        chosen, rejected = (r_a, r_b) if "A" in verdict else (r_b, r_a)
        pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return pairs
```

---

## Step 3 — SFT with QLoRA

```python
# pip install transformers peft trl bitsandbytes accelerate

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# ---- Configuration ----
MODEL_ID = "meta-llama/Llama-3.1-8B"          # swap for your chosen base
OUTPUT_DIR = "./sft_model"
MAX_SEQ_LENGTH = 2048
BATCH_SIZE = 2
GRAD_ACCUM = 8                                  # effective batch = 16
EPOCHS = 2
LEARNING_RATE = 2e-4

# ---- 4-bit quantization config (QLoRA) ----
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",                  # NormalFloat4
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,             # double quantization saves ~0.4 bits
)

# ---- Load base model + tokenizer ----
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    attn_implementation="flash_attention_2",    # requires flash-attn; remove if unavailable
)
model.config.use_cache = False                  # disable KV cache during training
model.config.pretraining_tp = 1

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token      # Llama has no pad token by default
tokenizer.padding_side = "right"               # pad on right for SFT

# ---- LoRA config ----
# Target the attention and MLP projection layers
lora_config = LoraConfig(
    r=16,                                       # rank; 8-16 is a good starting point
    lora_alpha=32,                              # scaling = alpha/r = 2; common ratio
    lora_dropout=0.05,
    target_modules=[                            # Llama 3.1 attention + MLP layers
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    task_type="CAUSAL_LM",
)

# ---- Training config ----
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    gradient_checkpointing=True,               # saves ~40% VRAM at slight speed cost
    optim="paged_adamw_32bit",                 # paged optimizer for QLoRA
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_text_field="text",                 # the column with formatted text
    packing=False,                             # set True for uniform-length sequences
    fp16=False,                                # use bf16 on Ampere+
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    report_to="none",                          # swap "wandb" for Weights & Biases
)

# ---- Load dataset ----
# Using a small public dataset for illustration; swap for your own
dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:3000]")
eval_dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft[:300]")

# ---- Initialize trainer ----
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    eval_dataset=eval_dataset,
    peft_config=lora_config,
    tokenizer=tokenizer,
)

# ---- Train ----
print("Starting SFT training...")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
trainer.train()

# ---- Save adapter weights (not the full model) ----
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Adapter saved to {OUTPUT_DIR}")

# ---- Merge adapter into base for inference (optional) ----
# from peft import PeftModel
# base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
# model_merged = PeftModel.from_pretrained(base, OUTPUT_DIR)
# model_merged = model_merged.merge_and_unload()
# model_merged.save_pretrained("./sft_model_merged")
```

**Expected training stats (mid-2026 snapshot, H100 SXM5):**

| Model | QLoRA rank | VRAM used | Tokens/sec | Time for 3K examples / 2 epochs |
|---|---|---|---|---|
| Llama 3.2 3B | r=16 | ~6 GB | ~4,000 | ~8 min |
| Llama 3.1 8B | r=16 | ~10 GB | ~2,000 | ~20 min |
| Llama 3.1 8B | r=16 | ~14 GB | ~800 | ~50 min (A10G) |

---

## Step 4 — Alignment with DPO

```python
# pip install trl transformers peft

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel
from trl import DPOTrainer, DPOConfig
from datasets import Dataset
import torch

# ---- Load the SFT model as both policy AND reference ----
# DPO needs the reference model to anchor the KL divergence.
# The SFT adapter is the reference; we train a second copy as the policy.

MODEL_ID = "meta-llama/Llama-3.1-8B"
SFT_ADAPTER_DIR = "./sft_model"
DPO_OUTPUT_DIR = "./dpo_model"
BETA = 0.1          # KL penalty; 0.01–0.5 range; higher = stay closer to SFT

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# Policy model (will be trained)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto")
model = PeftModel.from_pretrained(model, SFT_ADAPTER_DIR, is_trainable=True)

# Reference model (frozen copy of SFT; TRL handles this automatically when ref_model=None)
# If memory is tight, use DPOConfig(ref_model_init_kwargs={"load_in_4bit": True})
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

# ---- DPO dataset: must have "prompt", "chosen", "rejected" columns ----
# The dataset can contain plain strings or lists of chat messages.
# TRL's DPOTrainer handles applying the chat template automatically.
dpo_data = [
    {
        "prompt": "Explain transformer attention briefly.",
        "chosen": "Attention weighs tokens by relevance using query-key dot products, "
                  "allowing each position to draw information from the most relevant context.",
        "rejected": "It's a mechanism in neural networks.",
    },
    # Add your 200-1000 preference pairs here
]
dpo_dataset = Dataset.from_list(dpo_data)

# ---- LoRA for DPO (apply fresh adapters on top of SFT-merged model) ----
dpo_lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],        # smaller set fine for DPO
    bias="none",
    task_type="CAUSAL_LM",
)

dpo_config = DPOConfig(
    output_dir=DPO_OUTPUT_DIR,
    beta=BETA,
    num_train_epochs=1,                         # DPO typically needs only 1 epoch
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=5e-5,                         # lower than SFT LR
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    bf16=True,
    logging_steps=5,
    max_length=1024,
    max_prompt_length=512,
    remove_unused_columns=False,
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,                             # TRL uses SFT model as reference automatically
    args=dpo_config,
    train_dataset=dpo_dataset,
    tokenizer=tokenizer,
    peft_config=dpo_lora_config,
)

print("Starting DPO alignment...")
trainer.train()
trainer.save_model(DPO_OUTPUT_DIR)
print(f"DPO model saved to {DPO_OUTPUT_DIR}")

# ---- Quick manual DPO loss check ----
def dpo_loss_manual(policy_logp_w, policy_logp_l, ref_logp_w, ref_logp_l, beta=0.1):
    """
    Manual DPO loss: push the policy to prefer chosen (w) over rejected (l)
    relative to the reference model.
    """
    import torch.nn.functional as F
    pi_logratios  = policy_logp_w - policy_logp_l
    ref_logratios = ref_logp_w   - ref_logp_l
    logits = beta * (pi_logratios - ref_logratios)
    return -F.logsigmoid(logits).mean()

# Example: policy has learned to prefer the chosen response
loss = dpo_loss_manual(
    torch.tensor([-4.5]),   # policy: chosen is more likely
    torch.tensor([-7.0]),   # policy: rejected is less likely
    torch.tensor([-6.0]),   # reference: neutral on chosen
    torch.tensor([-6.0]),   # reference: neutral on rejected
)
print(f"DPO loss (policy correctly prefers chosen): {loss.item():.4f}")
```

---

## Step 5 — Quantize to GGUF and Deploy Locally

```bash
# Convert merged model to GGUF with llama.cpp
# First, merge the DPO adapter into the base model weights

# In Python:
# from peft import PeftModel
# from transformers import AutoModelForCausalLM
# import torch
#
# base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", torch_dtype=torch.bfloat16)
# peft_model = PeftModel.from_pretrained(base, "./dpo_model")
# merged = peft_model.merge_and_unload()
# merged.save_pretrained("./merged_model", safe_serialization=True)
# tokenizer.save_pretrained("./merged_model")

# Then convert to GGUF using llama.cpp:
# git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp
# pip install -r requirements/requirements-convert-hf-to-gguf.txt
# python convert_hf_to_gguf.py ../merged_model --outfile ../model-f16.gguf

# Quantize to Q4_K_M (4-bit, mixed precision — best quality/size tradeoff for consumer use):
# ./llama-quantize ../model-f16.gguf ../model-q4km.gguf Q4_K_M
# du -sh ../model-q4km.gguf   # should be ~4.5 GB for an 8B model

# Run inference with Ollama (after creating a Modelfile):
# cat > Modelfile << 'EOF'
# FROM ./model-q4km.gguf
# SYSTEM "You are a helpful AI assistant specialized in [your domain]."
# EOF
# ollama create my-custom-model -f Modelfile
# ollama run my-custom-model "Explain transformer attention."
```

```python
# Benchmark size and speed
import subprocess, time

# Rough size comparison (you'll measure these):
model_sizes = {
    "FP16 merged (8B)":    "~14.9 GB",
    "GGUF Q8_0 (8B)":      "~8.0 GB",
    "GGUF Q4_K_M (8B)":    "~4.5 GB",
    "GGUF Q3_K_M (8B)":    "~3.3 GB",
}
for fmt, size in model_sizes.items():
    print(f"  {fmt:30s} {size}")

# To measure tokens/sec with llama.cpp:
# ./llama-cli -m model-q4km.gguf -n 200 -p "Explain transformers" 2>&1 | grep "eval time"
# Q4_K_M on M2 Max (CPU): ~25-45 tok/s
# Q4_K_M on RTX 4090 (GPU offload): ~80-120 tok/s
```

**Expected file sizes and throughput (mid-2026 snapshot):**

| Format | 8B size | CPU tok/s (M2 Max) | GPU tok/s (4090) |
|---|---|---|---|
| FP16 | 14.9 GB | — (too large for most CPUs) | ~60 tok/s |
| Q8_0 | 8.0 GB | ~12 tok/s | ~90 tok/s |
| Q4_K_M | 4.5 GB | ~35 tok/s | ~110 tok/s |
| Q3_K_M | 3.3 GB | ~45 tok/s | ~130 tok/s |

---

## Step 6 — Evaluate with LLM-as-Judge

```python
# pip install openai  (or use any LLM API you have access to)
from openai import OpenAI
from datasets import load_dataset
import json

client = OpenAI()  # set OPENAI_API_KEY env var

# Evaluation questions (use your held-out SFT eval set)
eval_questions = [
    "Explain the difference between overfitting and underfitting.",
    "What is the vanishing gradient problem and how is it addressed?",
    "Describe how attention mechanisms work in transformers.",
    # ... add 20-50 questions from your domain
]

def generate_answer(model_name_or_fn, question):
    """Call your deployed model. Swap for ollama/openai/local inference."""
    # For Ollama:
    # import ollama
    # return ollama.chat(model="my-custom-model", messages=[{"role":"user","content":question}])["message"]["content"]
    # For illustration, use a placeholder:
    return f"[Model response to: {question[:40]}...]"

def judge_response(question, response, judge_model="gpt-4o"):
    """LLM-as-judge: score the response 1-5 on helpfulness and accuracy."""
    judge_prompt = f"""You are an expert evaluator. Rate the following response to the question on a scale of 1-5:

Question: {question}
Response: {response}

Rate on:
- Accuracy (1-5): Is the information correct?
- Helpfulness (1-5): Does it fully answer the question?
- Clarity (1-5): Is it well-explained and readable?

Return JSON: {{"accuracy": X, "helpfulness": X, "clarity": X, "reasoning": "..."}}"""

    result = client.chat.completions.create(
        model=judge_model,
        messages=[{"role": "user", "content": judge_prompt}],
        response_format={"type": "json_object"},
    )
    return json.loads(result.choices[0].message.content)

# Run evaluation comparing base vs SFT vs DPO-aligned model
models = {
    "base": lambda q: generate_answer("base_model", q),
    "sft":  lambda q: generate_answer("sft_model", q),
    "dpo":  lambda q: generate_answer("dpo_model", q),
}

results = {name: [] for name in models}
for question in eval_questions[:10]:  # start with 10 for cost
    for model_name, gen_fn in models.items():
        response = gen_fn(question)
        scores = judge_response(question, response)
        results[model_name].append(scores)
        print(f"[{model_name}] Q: {question[:40]}... -> acc:{scores['accuracy']}, help:{scores['helpfulness']}")

# Aggregate scores
for model_name, scores_list in results.items():
    avg_acc = sum(s["accuracy"] for s in scores_list) / len(scores_list)
    avg_help = sum(s["helpfulness"] for s in scores_list) / len(scores_list)
    print(f"\n{model_name}: avg accuracy={avg_acc:.2f}, avg helpfulness={avg_help:.2f}")
```

---

## Expected Learning Outcomes

After completing this project, you will have:

1. **Hands-on QLoRA experience** — you've trained a real 4-bit model on a single GPU, understanding memory constraints and adapter mechanics.

2. **DPO alignment in practice** — you've seen how preference data changes model outputs and understand the beta/KL tradeoff.

3. **Quantization workflow** — you know how to convert a Hugging Face model to GGUF and benchmark it locally.

4. **LLM-as-judge evaluation** — a systematic method for comparing model quality that scales beyond human review.

5. **Full pipeline ownership** — you can customize any open model for a new domain or persona with ~$5–20 of cloud compute (mid-2026 H100 on-demand rates).

---

## Extension Challenges

**Extension 1 — GRPO Reasoning Fine-Tune:**
Pick a math or coding dataset (GSM8K, HumanEval). Instead of DPO, use TRL's `GRPOTrainer` with verifiable rewards (code execution, answer match). Measure accuracy on a benchmark before and after.

```python
# Skeleton (requires trl >= 0.9.0)
from trl import GRPOConfig, GRPOTrainer

def reward_fn(completions, prompts, ground_truths):
    """Return 1.0 if answer correct, 0.0 otherwise."""
    rewards = []
    for comp, gt in zip(completions, ground_truths):
        # Extract final answer from chain-of-thought completion
        answer = comp.split("####")[-1].strip() if "####" in comp else comp.strip()
        rewards.append(1.0 if answer == gt.strip() else 0.0)
    return rewards

grpo_config = GRPOConfig(
    output_dir="./grpo_model",
    num_train_epochs=2,
    num_generations=8,      # K responses per prompt for group relative advantage
    beta=0.01,
    learning_rate=1e-5,
)
# trainer = GRPOTrainer(model=sft_model, args=grpo_config, reward_funcs=[reward_fn], ...)
```

**Extension 2 — Multi-Adapter Serving:**
Keep the base model in memory and hot-swap LoRA adapters for different tasks (domain Q&A, creative writing, code). Use `peft.set_adapter()` to switch without reloading. Benchmark latency.

**Extension 3 — Dataset Quality Ablation:**
Train four SFT checkpoints with 100, 500, 1,000, and 5,000 examples (same data, subsampled). Compare LLM-as-judge scores. Reproduce the LIMA "quality curve" on your own data.

---

## Troubleshooting Reference

| Symptom | Likely cause | Fix |
|---|---|---|
| CUDA OOM during SFT | Batch size too large | Halve batch, double gradient_accumulation |
| Loss spikes after warmup | LR too high | Use 1e-4 or lower; add more warmup |
| DPO loss goes negative | Beta too low or data contaminated | Raise beta (0.1–0.5); inspect data quality |
| GGUF model gives worse output | Quantization too aggressive | Use Q5_K_M instead of Q3; check perplexity |
| LLM judge scores everything the same | Prompt needs calibration | Add few-shot examples to judge prompt |
| Model ignores instructions | SFT epochs too few or LR too low | Train 2–3 epochs, verify chat template applied correctly |

---

## Further Reading

- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (arXiv:2305.14314, 2023)
- Rafailov et al., *Direct Preference Optimization* (arXiv:2305.18290, 2023)
- Zhou et al., *LIMA: Less Is More for Alignment* (arXiv:2305.11206, 2023)
- TRL library documentation: <https://huggingface.co/docs/trl>
- llama.cpp GGUF format guide: <https://github.com/ggerganov/llama.cpp>
- Unsloth library (2–5× faster QLoRA): <https://github.com/unslothai/unsloth>

---

## Related Topics

- [§5.2 PEFT, LoRA & QLoRA](02-peft-lora-qlora.md) — the adapter theory behind Step 3
- [§5.3 Supervised Fine-Tuning](03-supervised-fine-tuning.md) — loss masking, chat templates
- [§5.4 Alignment: RLHF, DPO & GRPO](04-alignment-rlhf-dpo-grpo.md) — DPO derivation behind Step 4
- [§5.6 Quantization & Distillation](06-quantization-distillation.md) — GGUF and deployment details
- [Part 6 — Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — LLM-as-judge evaluation (§6.7)
- [Part 7 — Production LLMOps](../part-7-production-llmops/README.md) — serving your quantized model at scale
