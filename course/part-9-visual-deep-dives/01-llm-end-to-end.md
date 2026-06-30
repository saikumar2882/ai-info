# 9.1 The Big Picture — How an LLM Works End-to-End

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** An LLM is a **next-token predictor**: given the text so far, it outputs a probability for every possible next token, picks one, appends it, and repeats. Everything else is detail in service of that loop.

![llm_overview diagram](../../assets/llm_overview.svg)

*Figure 9.1 — The full path from prompt text to the next token, then the loop that produces the token after that.*

## Walkthrough of one step (top of the figure to bottom)

1. **Text → tokens.** The tokenizer (BPE) splits your prompt into subword **tokens** and maps each to an integer **ID** (see [§4.5 Tokenization](../part-4-transformers-llms/05-tokenization.md)). "The cat sat on the" might become 5 tokens.
2. **Tokens → vectors.** An **embedding** table turns each ID into a dense vector, and **positional information** (e.g., RoPE, [§4.3](../part-4-transformers-llms/03-positional-encodings.md)) is added so the model knows the order of tokens.
3. **Context mixing.** The vectors pass through **N Transformer blocks**. In each block, **self-attention** lets every position pull in information from all *earlier* tokens — this is literally how the model "uses the context" — and a feed-forward network transforms each position (see [§9.3](03-inside-the-transformer.md)).
4. **Final token → logits.** The model takes the final vector of the **last** position (it has now "read" the whole prompt) and multiplies by the **unembedding** matrix to produce one raw score (**logit**) per vocabulary token.
5. **Logits → probabilities.** **Softmax** converts logits into a probability distribution over the entire vocabulary.
6. **Pick the next token.** **Sample** (with temperature/top-p) or take the **argmax** → e.g. " mat". Append it and **go back to step 3** for the next word.

That repeat-until-done loop is **autoregressive generation**. The model never "plans the whole sentence" up front — it commits one token at a time, each one conditioned on everything before it.

## Go deeper
- The math and code for every block: [Part 4 — The Transformer & LLM Architecture](../part-4-transformers-llms/README.md)
- How the loop is made fast in production: [§9.4 The KV Cache](04-kv-cache.md) and [Part 7 — Production & LLMOps](../part-7-production-llmops/README.md)

## Related Topics
[Next-token prediction](02-next-token-prediction.md) · [Inside the Transformer](03-inside-the-transformer.md) · [Self-Attention](../part-4-transformers-llms/01-self-attention.md)
