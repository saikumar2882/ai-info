# Appendix A — Glossary (quick reference)

> [← Appendix index](README.md) · [Course home](../README.md)

**Activation function** — non-linearity (ReLU/GELU/SiLU) applied in a neuron; without it, stacked layers collapse to one linear map.
**Adapter / PEFT** — parameter-efficient fine-tuning that trains a small add-on instead of all weights (e.g., LoRA).
**Agent** — an LLM that plans, calls tools, observes results, and iterates toward a goal, with memory.
**ALiBi** — positional method adding a distance-based penalty to attention scores; extrapolates to long context.
**Attention** — mechanism where each token aggregates a weighted sum of others' values based on query–key similarity.
**Autoregressive** — generating a sequence one token at a time, each conditioned on all previous tokens.
**Backpropagation** — reverse-mode autodiff computing loss gradients w.r.t. every parameter via the chain rule.
**BPE** — Byte-Pair Encoding; subword tokenization by iteratively merging frequent pairs.
**Chain-of-Thought (CoT)** — prompting/training the model to reason step by step before answering.
**Chinchilla** — scaling result: scale params and tokens together (~20 tokens/param) for compute-optimal training.
**Constitutional AI / RLAIF** — alignment using AI-generated feedback against a set of principles.
**Context window** — max tokens (prompt + output) a model can attend to at once.
**Contrastive learning** — training to pull related pairs together and push unrelated apart (CLIP, embeddings).
**Cross-entropy** — the standard LM loss; cost of encoding the true next token under the model's distribution.
**Diffusion model** — generative model that learns to reverse a gradual noising process (images/video/audio).
**Distillation** — training a small student to mimic a large teacher's outputs (soft labels).
**DPO** — Direct Preference Optimization; aligns a model on preference pairs without a reward model or RL loop.
**Embedding** — dense vector capturing meaning so similar items are close (cosine similarity).
**FlashAttention** — IO-aware exact attention that avoids materializing the full attention matrix; fast, memory-light.
**FSDP / ZeRO** — shard parameters/gradients/optimizer states across GPUs to train very large models.
**Function calling** — model emits a structured call (name + JSON args) for your code to execute.
**GQA / MQA** — grouped/multi-query attention; share key/value heads to shrink the KV cache and speed inference.
**GRPO** — Group Relative Policy Optimization; critic-free RL using group-relative rewards (DeepSeek-R1 reasoning).
**Hallucination** — fluent but false/unsupported model output.
**KV cache** — stored keys/values of past tokens reused during generation; grows with sequence length × batch.
**KL divergence** — asymmetric "distance" between distributions; used in VAEs, PPO penalties, distillation.
**LoRA / QLoRA** — low-rank fine-tuning; QLoRA adds 4-bit quantization to train big models on one GPU.
**MCP** — Model Context Protocol; open standard connecting LLM apps to tools/data/prompts ("USB-C for AI").
**Mixture-of-Experts (MoE)** — many expert FFNs + a router activating top-k; huge params, low active compute.
**MLE / MAP** — maximum likelihood / maximum a posteriori (MAP = MLE + prior = regularization).
**Multimodal** — handling more than one modality (text, image, audio, video).
**PagedAttention** — vLLM's block-based KV-cache management (like OS paging); near-eliminates cache waste.
**Perplexity** — exp(cross-entropy); standard LM quality metric (lower is better).
**Prompt injection** — malicious instructions hidden in untrusted input that hijack model behavior (top LLM risk).
**RAG** — Retrieval-Augmented Generation; ground answers in retrieved documents ("open-book").
**ReAct** — interleaving reasoning (Thought) with tool/search (Action) and Observation; foundation of agents.
**Reasoning model** — trained (often via RL) to produce long chains of thought; benefits from test-time compute.
**Reranking** — a cross-encoder reorders retrieved candidates for higher top-k precision.
**Residual connection** — `y = x + F(x)`; lets gradients flow through deep nets (ResNet; used in Transformers).
**RLHF** — Reinforcement Learning from Human Feedback (reward model + PPO + KL penalty).
**RMSNorm** — normalization without mean subtraction; cheaper than LayerNorm; standard in modern LLMs.
**RoPE** — Rotary Position Embedding; encodes position by rotating Q/K so attention depends on relative distance.
**SAE (sparse autoencoder)** — interpretability tool decomposing activations into sparse, monosemantic features.
**Scaling laws** — power-law relations between loss and model/data/compute.
**Self-consistency** — sample multiple reasoning paths and majority-vote the answer.
**SentencePiece** — language-agnostic subword tokenizer operating on raw bytes.
**SFT** — Supervised Fine-Tuning on (instruction, response) pairs; turns a base model into an instruction follower.
**Speculative decoding** — a small draft model proposes tokens the big model verifies in parallel (~2–3× faster).
**SSM / Mamba** — state-space model; O(n) sequence modeling; selective SSMs rival attention on long sequences.
**Superposition** — networks encode more features than neurons as linear combinations (→ polysemantic neurons).
**SwiGLU** — gated FFN activation that outperforms plain ReLU/GELU at equal compute.
**Temperature / top-p** — sampling controls that flatten/sharpen or truncate the next-token distribution.
**Test-time compute** — spending more inference compute (longer reasoning, sampling) to improve accuracy.
**Tokenization** — converting text to integer subword tokens the model consumes.
**Transformer** — the dominant architecture: self-attention + feed-forward blocks with residuals and normalization.
**VAE** — Variational Autoencoder; probabilistic latent-variable generative model (ELBO = reconstruction + KL).
**Vector database** — store + ANN-search embeddings (Pinecone/Weaviate/Qdrant/Milvus/Chroma/pgvector/FAISS).
**vLLM** — high-throughput open-source serving engine (PagedAttention + continuous batching).
