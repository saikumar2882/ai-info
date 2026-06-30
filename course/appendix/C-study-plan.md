# Appendix C — Study Plan & Sequencing

> [← Appendix index](README.md) · [Course home](../README.md)

> Two routes share one spine. **Applied** gets you job-ready fastest; **research** adds depth. **Best practice: do both in parallel** — build applications from week one while laying theory underneath. Realistic full-time pace: **~8–12 months** to applied job-ready; longer for research depth.

### The fastest applied on-ramp (start here, in parallel with everything)
From day one, use an LLM API and build: a **prompted app → a RAG app → a simple agent**. Ship them publicly (GitHub). This keeps you motivated and makes the theory concrete.

### Recommended sequence
| Phase | Time | Focus | Part(s) | Ship this |
|---|---|---|---|---|
| 1 | 1–2 mo | Math + Python foundations | [**1**](../part-1-foundations/README.md) | Linear & logistic regression from scratch |
| 2 | 1–2 mo | Classical ML + evaluation discipline | [**2**](../part-2-classical-ml/README.md) | Tabular pipeline w/ XGBoost + proper CV |
| 3 | ~2 mo | Deep learning + training craft | [**3**](../part-3-deep-learning/README.md) | CNN classifier; Karpathy "Zero to Hero" |
| 4 | ~2 mo | Transformers & LLM internals | [**4**](../part-4-transformers-llms/README.md) | **Build & train a GPT from scratch (nanoGPT)** |
| 5 | 2–3 mo | Applied LLM engineering *(can start at week 1)* | [**6**](../part-6-applied-llm-engineering/README.md) | RAG agent w/ hybrid search + eval |
| 6 | deeper | Training & alignment | [**5**](../part-5-training-alignment/README.md) | Fine-tune (QLoRA) → align (DPO) → quantize |
| 7 | 1–2 mo | Production & LLMOps | [**7**](../part-7-production-llmops/README.md) | Serve w/ vLLM + tracing + cost analysis |
| 8 | ongoing | Safety, multimodal, frontier; specialize | [**8**](../part-8-safety-frontier/README.md) | Red-team your app / build a multimodal tool |

- **Applied track shortcut:** 1 → (start 6 early) → 4 (lightweight) → 6 → 7. De-prioritize from-scratch Transformer internals and distributed training if you only build products.
- **Research track emphasis:** go deep on **1, 3, 4, 5** (math, DL, Transformers, training/alignment + RL); reproduce papers; add distributed training (7.5) and interpretability (8.1).

### How to actually learn it (meta-advice)
1. **Build in public.** A portfolio of **3–5 real projects** beats certificates. Each Part's 🧪 project is designed for this.
2. **Implement once, use forever.** Building a GPT, a RAG pipeline, and a fine-tune from scratch demystifies everything you'll use via libraries later.
3. **Be eval-driven.** Measure every change ([Part 6.7](../part-6-applied-llm-engineering/07-evaluating-llm-apps.md)). This habit separates professionals from tinkerers.
4. **Read primary sources.** Lab blogs, model cards, and arXiv — not SEO listicles. The field changes monthly.
5. **Treat model choice as routing**, not loyalty: pick by task × cost × latency × deployment, and re-evaluate quarterly.
6. **Pair theory with practice.** After each concept here, run the code, then tweak it until it breaks — that's where understanding forms.

### Milestones that signal real progress
- You can **explain attention, RoPE, GQA, and MoE** from memory and implement a Transformer block.
- You can **build a hybrid-search RAG app and measure it with RAGAS**.
- You've **fine-tuned an open model with QLoRA and aligned it with DPO**, then quantized and served it.
- You've **deployed a monitored LLM service** and written a credible cost/latency analysis.
- You can **think adversarially** (prompt injection / OWASP LLM Top 10) and design defenses.

---

> **Final note.** This book is a mid-2026 snapshot of a field that moves fast. The **fundamentals** (linear algebra, probability, optimization, the Transformer, training/alignment, RAG/agents, evaluation, serving, safety) are durable; **specific model versions and benchmark numbers will change**. Keep the foundations sharp, track primary sources, and keep building. Good luck. 🚀

*— The Complete AI Engineer Course, Mid-2026 Edition*
