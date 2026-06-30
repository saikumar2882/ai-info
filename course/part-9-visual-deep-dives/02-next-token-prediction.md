# 9.2 How the Next Token Is Predicted (context & the division into tokens)

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** Two ideas are the crux of "how does an LLM use my prompt": **why text is split into tokens**, and **how attention turns context into a better next-token distribution**.

## Why split into tokens at all?

Models can't operate on raw letters efficiently or on whole words (the vocabulary would be enormous and brittle). **Subword tokens** are the compromise: common words are one token, rare words split into pieces, and *any* string is representable. The model's entire world is this fixed vocabulary (often 30k–200k tokens). Cost and context limits are measured in tokens, and quirks like weak arithmetic trace back to how numbers get split (see [§4.5 Tokenization](../part-4-transformers-llms/05-tokenization.md)).

## How is "context" actually used?

The only place tokens exchange information is **attention**. For predicting the token after "The cat sat on the", the last position's vector attends back over "The/cat/sat/on/the", deciding how much each matters, and blends them in. After several layers of this, that vector encodes "a noun that a cat sits on" — so "mat"/"floor"/"rug" get high logits. **Longer or better context → a more informed distribution.** This is why prompt quality and retrieval ([RAG, §6.3](../part-6-applied-llm-engineering/03-rag.md)) change outputs so much: they change what's in the context the last token can see.

## The decoding loop, in code (greedy + temperature)

```python
# Runnable with Hugging Face transformers. Shows the next-token loop explicitly.
# pip install transformers torch
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

prompt = "The cat sat on the"
ids = tok(prompt, return_tensors="pt").input_ids        # text -> token IDs (step 1)

for _ in range(5):                                       # generate 5 tokens
    with torch.no_grad():
        logits = model(ids).logits                      # (1, seq_len, vocab)  (steps 2-4)
    next_logits = logits[0, -1]                          # logits of the LAST position
    probs = torch.softmax(next_logits / 0.8, dim=-1)    # temperature 0.8        (step 5)
    next_id = torch.multinomial(probs, 1)               # sample one token       (step 6)
    ids = torch.cat([ids, next_id[None]], dim=1)        # append, then repeat
    # peek at the top candidates this step:
    topk = torch.topk(probs, 3)
    print([tok.decode(t) for t in topk.indices], topk.values.round(decimals=3).tolist())

print("\nGenerated:", tok.decode(ids[0]))
```

Run it and you'll *see* the candidate distribution at each step — the model is just repeatedly answering "what token comes next?"

## Go deeper
- Sampling controls (temperature, top-p, top-k): [§6.1 Prompt Engineering](../part-6-applied-llm-engineering/01-prompt-engineering.md)
- Why the last position has "read" everything: [Self-Attention](../part-4-transformers-llms/01-self-attention.md)

## Related Topics
[LLM end-to-end](01-llm-end-to-end.md) · [KV Cache](04-kv-cache.md) · [Tokenization](../part-4-transformers-llms/05-tokenization.md)
