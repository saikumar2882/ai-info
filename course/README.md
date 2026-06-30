# The Complete AI Engineer Course — From Scratch to Frontier (Mid-2026 Edition)

> A deep, textbook-style, end-to-end study guide for becoming an AI engineer who can both **build** with modern LLMs (applied track) and **reason about why they work** (research track).
> Every topic follows the same rhythm: **Definition → Intuition → Math → Code → Diagrams → Best Practices/How to Improve → Pitfalls → 2026 State of the Art → Exercise → Further Reading.**

This is the structured, per-topic edition: **9 Parts + an Appendix, ~75 standalone topic files, and 70+ original SVG diagrams** in [`../assets`](../assets). Every diagram is a standalone SVG referenced by relative path, so it renders on **GitHub, VS Code, Obsidian, Typora, and JupyterLab**.

## How to use this book
- **Read top-to-bottom** to build foundations, or **jump by Part** using the table of contents below.
- **Run the code.** Almost every code block is self-contained. Install the stack once:
  ```bash
  pip install numpy scipy scikit-learn matplotlib pandas torch transformers datasets \
              sentence-transformers faiss-cpu langgraph langchain openai tiktoken peft
  ```
- **Do the projects.** Each Part ends with a 🧪 project (`99-project.md`). By the end you'll have a portfolio of 8 real artifacts.
- **Math notation** uses `$inline$` and `$$display$$`, which render in Jupyter, VS Code, Obsidian, and GitHub.

> **Mid-2026 snapshot.** Specific model versions and benchmark numbers throughout are a snapshot and date quickly — the durable content is the math, architectures, and engineering patterns. Verify any figure against primary sources.

---

## Table of Contents

### [Part 1 — Mathematical & Programming Foundations](part-1-foundations/README.md)
- [1.1 Linear Algebra for ML](part-1-foundations/01-linear-algebra.md)
- [1.2 Probability & Statistics](part-1-foundations/02-probability-statistics.md)
- [1.3 Information Theory](part-1-foundations/03-information-theory.md)
- [1.4 Calculus & Optimization](part-1-foundations/04-calculus-optimization.md)
- [1.5 The Python ML Stack](part-1-foundations/05-python-ml-stack.md)
- [🧪 Project — Linear & Logistic Regression from Scratch](part-1-foundations/99-project.md)

### [Part 2 — Classical Machine Learning](part-2-classical-ml/README.md)
- [2.1 The Learning Problem](part-2-classical-ml/01-the-learning-problem.md)
- [2.2 Supervised Learning](part-2-classical-ml/02-supervised-learning.md)
- [2.3 Trees & Ensembles](part-2-classical-ml/03-trees-ensembles.md)
- [2.4 Unsupervised Learning](part-2-classical-ml/04-unsupervised-learning.md)
- [2.5 Bias–Variance, Regularization & Evaluation](part-2-classical-ml/05-bias-variance-regularization-evaluation.md)
- [🧪 Project — End-to-End Tabular ML Pipeline](part-2-classical-ml/99-project.md)

### [Part 3 — Deep Learning Foundations](part-3-deep-learning/README.md)
- [3.1 Neurons & MLPs](part-3-deep-learning/01-neurons-mlps.md)
- [3.2 Backpropagation](part-3-deep-learning/02-backpropagation.md)
- [3.3 Training Dynamics](part-3-deep-learning/03-training-dynamics.md)
- [3.4 Convolutional Neural Networks](part-3-deep-learning/04-cnns.md)
- [3.5 RNNs, LSTMs & GRUs](part-3-deep-learning/05-rnns-lstms-grus.md)
- [3.6 Generative Models (VAE/GAN/Diffusion)](part-3-deep-learning/06-generative-models.md)
- [🧪 Project — Train a CNN, then a GPT-precursor](part-3-deep-learning/99-project.md)

### [Part 4 — The Transformer & LLM Architecture](part-4-transformers-llms/README.md)
- [4.1 Self-Attention](part-4-transformers-llms/01-self-attention.md)
- [4.2 Multi-Head Attention](part-4-transformers-llms/02-multi-head-attention.md)
- [4.3 Positional Encodings (RoPE/ALiBi)](part-4-transformers-llms/03-positional-encodings.md)
- [4.4 The Full Block & a Minimal GPT](part-4-transformers-llms/04-transformer-block-minigpt.md)
- [4.5 Tokenization](part-4-transformers-llms/05-tokenization.md)
- [4.6 Modern Architectural Improvements (GQA, FlashAttention, RMSNorm, SwiGLU, MoE)](part-4-transformers-llms/06-modern-architectural-improvements.md)
- [4.7 The Major Model Families (mid-2026)](part-4-transformers-llms/07-model-families.md)
- [4.8 State-Space Models (Mamba)](part-4-transformers-llms/08-state-space-models-mamba.md)
- [🧪 Project — Build & Train a GPT from Scratch](part-4-transformers-llms/99-project.md)

### [Part 5 — Training & Aligning LLMs](part-5-training-alignment/README.md)
- [5.1 Pretraining & Scaling Laws](part-5-training-alignment/01-pretraining-scaling-laws.md)
- [5.2 Parameter-Efficient Fine-Tuning (LoRA & QLoRA)](part-5-training-alignment/02-peft-lora-qlora.md)
- [5.3 Supervised Fine-Tuning](part-5-training-alignment/03-supervised-fine-tuning.md)
- [5.4 Alignment: RLHF, DPO & GRPO](part-5-training-alignment/04-alignment-rlhf-dpo-grpo.md)
- [5.5 Reasoning Models & Test-Time Compute](part-5-training-alignment/05-reasoning-test-time-compute.md)
- [5.6 Quantization, Distillation & Compression](part-5-training-alignment/06-quantization-distillation.md)
- [🧪 Project — Fine-tune & Align Your Own Model](part-5-training-alignment/99-project.md)

### [Part 6 — Applied LLM Engineering](part-6-applied-llm-engineering/README.md)
- [6.1 Prompt Engineering](part-6-applied-llm-engineering/01-prompt-engineering.md)
- [6.2 Embeddings & Vector Search](part-6-applied-llm-engineering/02-embeddings-vector-search.md)
- [6.3 Retrieval-Augmented Generation (RAG)](part-6-applied-llm-engineering/03-rag.md)
- [6.4 AI Agents & Tool Use](part-6-applied-llm-engineering/04-agents-tool-use.md)
- [6.5 The Model Context Protocol (MCP)](part-6-applied-llm-engineering/05-model-context-protocol.md)
- [6.6 Structured Outputs & Function Calling](part-6-applied-llm-engineering/06-structured-outputs-function-calling.md)
- [6.7 Evaluating LLM Applications](part-6-applied-llm-engineering/07-evaluating-llm-apps.md)
- [6.8 Chatbots & Conversational Memory](part-6-applied-llm-engineering/08-chatbots-conversational-memory.md)
- [🧪 Project — Production-Grade RAG Agent with Evaluation](part-6-applied-llm-engineering/99-project.md)

### [Part 7 — Production, Deployment & LLMOps](part-7-production-llmops/README.md)
- [7.1 Inference Optimization](part-7-production-llmops/01-inference-optimization.md)
- [7.2 Deployment Patterns & Cost](part-7-production-llmops/02-deployment-patterns.md)
- [7.3 Observability & Monitoring](part-7-production-llmops/03-observability-monitoring.md)
- [7.4 MLOps Fundamentals](part-7-production-llmops/04-mlops-fundamentals.md)
- [7.5 Distributed Training](part-7-production-llmops/05-distributed-training.md)
- [7.6 LLM Gateways, Proxies & Rate-Limiting](part-7-production-llmops/06-llm-gateways-proxies-rate-limiting.md)
- [7.7 Productionizing AI/RAG/Chatbot Pipelines](part-7-production-llmops/07-productionizing-pipelines.md)
- [7.8 Cost Optimization & Scaling](part-7-production-llmops/08-cost-optimization.md)

### [Part 8 — Safety, Ethics & Frontier](part-8-safety-frontier/README.md)
- [8.1 AI Safety, Alignment & Interpretability](part-8-safety-frontier/01-safety-alignment-interpretability.md)
- [8.2 Responsible AI & Security](part-8-safety-frontier/02-responsible-ai-security.md)
- [8.3 Multimodal Models](part-8-safety-frontier/03-multimodal-models.md)
- [8.4 Frontier Directions (2026 and beyond)](part-8-safety-frontier/04-frontier-directions.md)

### [Part 9 — Visual Deep Dives & Expanded Topics](part-9-visual-deep-dives/README.md)
- [9.1 How an LLM Works End-to-End](part-9-visual-deep-dives/01-llm-end-to-end.md)
- [9.2 How the Next Token Is Predicted](part-9-visual-deep-dives/02-next-token-prediction.md)
- [9.3 Inside the Transformer — What Each "Node" Does](part-9-visual-deep-dives/03-inside-the-transformer.md)
- [9.4 The KV Cache — Step by Step](part-9-visual-deep-dives/04-kv-cache.md)
- [9.5 Neurons, Nodes & Activation Functions](part-9-visual-deep-dives/05-neurons-activations.md)
- [9.6 CNNs at a Glance](part-9-visual-deep-dives/06-cnns-at-a-glance.md)
- [9.7 RNNs & LSTMs at a Glance](part-9-visual-deep-dives/07-rnns-lstms-at-a-glance.md)
- [9.8 Embeddings & Vector Databases](part-9-visual-deep-dives/08-embeddings-vector-databases.md)
- [9.9 Retrieval Strategies (incl. Hierarchical)](part-9-visual-deep-dives/09-retrieval-strategies.md)
- [9.10 LangChain vs LangGraph](part-9-visual-deep-dives/10-langchain-vs-langgraph.md)

### [Appendix](appendix/README.md)
- [A. Glossary](appendix/A-glossary.md)
- [B. Canonical Papers & Resources](appendix/B-papers-resources.md)
- [C. Study Plan & Sequencing](appendix/C-study-plan.md)

---

## Prerequisites
You're comfortable with Python and basic math (linear algebra, probability). This book *defines* every key concept so it stands alone as a reference, but moves quickly through the basics. New to it all? Start at [Part 1](part-1-foundations/README.md). Want the fastest applied on-ramp? See the [Study Plan](appendix/C-study-plan.md).
