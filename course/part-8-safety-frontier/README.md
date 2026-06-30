# Part 8 — Safety, Ethics & Frontier

Capable models bring real risks and responsibilities. This part covers the four areas every AI engineer must understand at the frontier: how alignment and interpretability work (and where they fail), how to secure LLM applications against real attacks, how multimodal systems combine vision, audio, and text, and where the field is heading in 2026 and beyond.

The organizing theme: building AI systems that are powerful, safe, interpretable, and production-hardened requires going beyond model quality — it requires adversarial thinking, layered defenses, and disciplined evaluation.

## Topics

| File | Section | Description |
|---|---|---|
| [01-safety-alignment-interpretability.md](01-safety-alignment-interpretability.md) | §8.1 | The alignment problem, RLHF limits, DPO, scalable oversight, mechanistic interpretability, superposition, sparse autoencoders (SAEs), circuits, and red-teaming. |
| [02-responsible-ai-security.md](02-responsible-ai-security.md) | §8.2 | Bias & fairness metrics, privacy (DP, memorization), OWASP LLM Top 10, prompt injection attacks and defenses, jailbreaks, data exfiltration, insecure output handling, and production guardrail patterns. |
| [03-multimodal-models.md](03-multimodal-models.md) | §8.3 | CLIP contrastive training, ViT patchification, VLM connector architectures (linear, MLP, Q-Former, Flamingo cross-attention), native early fusion, audio (Whisper), video, and visual hallucination evaluation. |
| [04-frontier-directions.md](04-frontier-directions.md) | §8.4 | Agentic systems and reliability, test-time compute scaling (Best-of-N, PRM, MCTS), world models, continual learning, MoE scaling, synthetic data, long context, and mid-2026 model landscape. |

## Improvement Themes (woven throughout)

- **Securing LLM Applications in Production**: concrete attack examples and mitigations, input/output guardrail code, sandboxing, least-privilege agents, and safety evaluation frameworks.
- **Interpretability → Debugging**: SAE-based feature inspection, circuit ablation, and activation monitoring as production debugging tools.
- **Reliability over Capability**: evaluation-first agentic design, Best-of-N + verifier patterns, and cost budgeting for agents.

## Capstone Project

**A: Red-team and harden an LLM app.** Take your Part 6 RAG agent, build an attack suite (direct + indirect prompt injection, jailbreaks, insecure output), measure attack success rate, add layered defenses, and re-measure. Use the OWASP LLM Top 10 as a checklist.

**B: Build a multimodal app.** Use a VLM to build a document/image Q&A tool, add CLIP zero-shot routing, and evaluate for visual hallucination using an LLM-as-judge.

## Further Navigation

- [← Course home](../README.md)
- [Part 7 — LLMOps & Production](../part-7-production-llmops/README.md)
- [Part 9 — Visual Deep Dives](../part-9-visual-deep-dives/README.md)
- [Appendix](../appendix/README.md)
