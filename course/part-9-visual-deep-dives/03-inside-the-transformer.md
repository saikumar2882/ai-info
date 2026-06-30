# 9.3 Inside the Transformer — What Each "Node" Does

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** A Transformer is a stack of identical **blocks**. Within a block there are two sub-layers, and inside those are the actual "nodes": attention heads (which mix information *across* tokens) and FFN neurons (which transform information *within* each token).

![transformer_block diagram](../../assets/transformer_block.svg)

*Figure 9.3a — One decoder block: masked multi-head self-attention, then a feed-forward network, each wrapped in a residual connection and normalization.*

- **Sub-layer 1 — Multi-Head Self-Attention** is the *only* part where tokens talk to each other. Each token forms a **Query, Key, Value**; it scores its query against every key, softmaxes those scores, and takes the weighted sum of values ([§4.1–4.2](../part-4-transformers-llms/01-self-attention.md)). "Multi-head" means several of these run in parallel subspaces and are concatenated — different heads specialize (one tracks the subject, another nearby words, etc.).
- **Sub-layer 2 — Feed-Forward Network (FFN)** is applied to **each token independently**. It's a small 2-layer MLP (expand ~4×, non-linearity like GELU/SwiGLU, project back). This is where most parameters live and where much "knowledge" is stored. **The individual neurons here are the LLM's "nodes":** each computes `activation(weights · input + bias)` (exactly [§9.5](05-neurons-activations.md)).
- **Residual connections** (`output = input + sublayer(input)`) and **normalization** (LayerNorm/RMSNorm) keep gradients flowing and training stable in deep stacks — the same residual idea from [ResNet (§3.4)](../part-3-deep-learning/04-cnns.md).

Here is the attention step itself, expanded:

![attention diagram](../../assets/attention.svg)

*Figure 9.3b — Self-attention: the token "it" forms a query, matches it against every key, and gathers a weighted blend of values — learning that "it" refers to "animal".*

So "how each node works" has two answers: **attention heads** mix information *across* tokens, while **FFN neurons** transform information *within* each token. Stack ~30–100 such blocks and you get a frontier LLM.

## Go deeper
- Full block + a minimal GPT in code: [§4.4 Transformer Block & MiniGPT](../part-4-transformers-llms/04-transformer-block-minigpt.md)
- What FFN neurons actually represent (interpretability): [Part 8 — Safety & Frontier](../part-8-safety-frontier/README.md)

## Related Topics
[Self-Attention](../part-4-transformers-llms/01-self-attention.md) · [Multi-Head Attention](../part-4-transformers-llms/02-multi-head-attention.md) · [Neurons & Activations](05-neurons-activations.md)
