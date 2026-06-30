# ai-info — The Complete AI Engineer Course (Mid-2026 Edition)

A deep, textbook-style course on becoming an AI engineer — from math foundations to the frontier — broken into **9 Parts + an Appendix**, with one standalone Markdown file per topic and **70+ original SVG diagrams**.

## ➡️ Start here: [`course/README.md`](course/README.md)

That master index links every Part and topic. Quick map:

| Part | Focus |
|---|---|
| [1 — Foundations](course/part-1-foundations/README.md) | Linear algebra, probability, information theory, optimization, the Python stack |
| [2 — Classical ML](course/part-2-classical-ml/README.md) | Supervised/unsupervised, trees & boosting, bias–variance, evaluation |
| [3 — Deep Learning](course/part-3-deep-learning/README.md) | Neurons/MLPs, backprop, training, CNNs, RNNs/LSTMs, generative models |
| [4 — Transformers & LLMs](course/part-4-transformers-llms/README.md) | Attention, RoPE, MiniGPT, tokenization, GQA/FlashAttention/MoE, Mamba |
| [5 — Training & Alignment](course/part-5-training-alignment/README.md) | Scaling laws, LoRA/QLoRA, SFT, RLHF/DPO/GRPO, reasoning, quantization |
| [6 — Applied LLM Engineering](course/part-6-applied-llm-engineering/README.md) | Prompting, embeddings, RAG, agents, MCP, structured outputs, eval, chatbots |
| [7 — Production & LLMOps](course/part-7-production-llmops/README.md) | Inference, deployment, observability, MLOps, distributed training, **gateways/rate-limiting**, **pipelines**, **cost** |
| [8 — Safety & Frontier](course/part-8-safety-frontier/README.md) | Interpretability, security (OWASP LLM Top 10), multimodal, frontier |
| [9 — Visual Deep Dives](course/part-9-visual-deep-dives/README.md) | Diagram-driven recaps of how LLMs, attention, the KV cache, and retrieval work |
| [Appendix](course/appendix/README.md) | Glossary · canonical papers · 8–12-month study plan |

## Repo layout
- `course/` — the course; `part-N-*/` folders each contain a `README.md` index + per-topic `NN-*.md` files (`99-project.md` = the Part's hands-on project).
- `assets/` — all diagrams as standalone `.svg` (referenced by relative path so they render on GitHub); `assets/reference/` holds supplementary images.
- `CLAUDE.md` — conventions and verification commands for maintaining the course.

## Notes
- **Run the code:** most blocks are self-contained. Install once:
  `pip install numpy scipy scikit-learn matplotlib pandas torch transformers datasets sentence-transformers faiss-cpu langgraph langchain openai tiktoken peft`
- **Mid-2026 snapshot:** specific model versions and benchmark numbers date quickly — verify against primary sources. The math, architectures, and engineering patterns are the durable content.
