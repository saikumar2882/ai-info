# Part 5 — Training & Aligning LLMs

> [Course home](../README.md)

This part covers how a pile of internet text becomes a capable, helpful assistant. Three stages dominate: **pretraining** (learn language and knowledge from trillions of tokens via self-supervised next-token prediction), **fine-tuning** (specialize to instructions and domains), and **alignment** (shape the model to be helpful, harmless, and honest using human preferences). A fourth axis, new in 2024–2026, is **reasoning via test-time compute** — spending more inference tokens to dramatically improve accuracy on hard tasks. This Part also covers how to make large models affordable: **parameter-efficient fine-tuning (LoRA/QLoRA)**, **quantization (GPTQ/AWQ/GGUF)**, and **distillation**.

The Part 5 Project ties everything together: starting from an open base model, you will SFT with QLoRA, align with DPO, quantize to GGUF, and evaluate — the complete customization pipeline that applied AI engineers use to adapt models for products.

---

## Topics

| # | File | Description |
|---|---|---|
| 5.1 | [01-pretraining-scaling-laws.md](01-pretraining-scaling-laws.md) | Pretraining objective, data curation pipelines, Kaplan & Chinchilla scaling laws, compute-optimal training, cost estimates |
| 5.2 | [02-peft-lora-qlora.md](02-peft-lora-qlora.md) | LoRA math (low-rank decomposition), QLoRA (4-bit base + adapters), adapter variants, memory savings, rank selection guide |
| 5.3 | [03-supervised-fine-tuning.md](03-supervised-fine-tuning.md) | Instruction tuning, chat templates, loss masking, data quality principles, SFT with TRL |
| 5.4 | [04-alignment-rlhf-dpo-grpo.md](04-alignment-rlhf-dpo-grpo.md) | Reward models, PPO/RLHF pipeline, DPO derivation, GRPO for reasoning, KTO/ORPO/RLAIF |
| 5.5 | [05-reasoning-test-time-compute.md](05-reasoning-test-time-compute.md) | Reasoning models, CoT RL training, self-consistency, best-of-N, budget/effort control, DeepSeek-R1 |
| 5.6 | [06-quantization-distillation.md](06-quantization-distillation.md) | PTQ/QAT, GPTQ/AWQ, GGUF, FP8, knowledge distillation math, data distillation, decision rules |
| Project | [99-project.md](99-project.md) | Fine-tune and align your own model: QLoRA SFT, DPO alignment, GGUF quantization, LLM-as-judge evaluation |

---

## Improvement Themes Covered

**Scaling LLMs** — Chinchilla laws, compute-optimal token counts, FLOP budgets, dollar cost estimates for 7B–405B training runs (§5.1).

**Decreasing Training/Inference Cost** — LoRA/QLoRA reduces trainable params by 1,000–10,000× (§5.2); quantization cuts VRAM by 4–8× (§5.6); distillation produces small models with large-model quality (§5.6).

**Improving LLM Output Quality** — SFT data quality principles (§5.3); preference alignment with DPO/GRPO (§5.4); reasoning via test-time compute (§5.5).

---

[← Back to Course home](../README.md)
