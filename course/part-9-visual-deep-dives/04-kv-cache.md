# 9.4 The KV Cache — Step by Step

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** Naively re-running attention over the whole sequence at every generation step would cost $O(n^2)$ — you'd redo all past work for each new token. The **KV cache** stores each token's Keys and Values once, so each new step is $O(\text{current length})$ instead.

![kv_cache diagram](../../assets/kv_cache.svg)

*Figure 9.4 — Prefill computes and stores K,V for the prompt once; decode computes only the new token's Q,K,V, reuses the cached K,V, and appends.*

## Two phases

- **Prefill:** the prompt is processed in parallel; the model computes the **Keys and Values for every token and stores them** in a per-layer cache. This produces the first new token. Cost scales with prompt length but happens once.
- **Decode:** for each new token, the model computes **only that token's** Q, K, V; it reads **all cached K,V** to do attention, then **appends** the new token's K,V to the cache. Each step is $O(\text{current length})$, not $O(n^2)$ — that's why generation is fast.

**The cost of the cache** is memory: it grows with `layers × kv_heads × head_dim × sequence_length × batch`. That's exactly why modern models use **GQA/MQA** (fewer KV heads → smaller cache, [§4.6](../part-4-transformers-llms/06-modern-architectural-improvements.md)) and why serving engines use **PagedAttention** to pack it efficiently ([§7.1](../part-7-production-llmops/01-inference-optimization.md)).

## In code it's a one-line concept

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2"); model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

ids = tok("The cat sat on the", return_tensors="pt").input_ids
past = None                                   # this will hold the KV cache
out_ids = ids
for _ in range(5):
    with torch.no_grad():
        out = model(out_ids[:, -1:] if past else ids,   # after step 1, feed ONLY the new token
                    past_key_values=past, use_cache=True)
    past = out.past_key_values                # <-- cached K,V reused next step (no recompute)
    nxt = out.logits[0, -1].argmax(keepdim=True)
    out_ids = torch.cat([out_ids, nxt[None]], dim=1)
print(tok.decode(out_ids[0]))
# `use_cache=True` + passing `past_key_values` IS the KV cache. Without it, each step recomputes everything.
```

## Go deeper
- PagedAttention, continuous batching, vLLM: [§7.1 Inference Optimization](../part-7-production-llmops/01-inference-optimization.md)
- Why KV-cache memory caps your batch size / context: [§4.6 Modern Architectural Improvements](../part-4-transformers-llms/06-modern-architectural-improvements.md)

## Related Topics
[Next-token prediction](02-next-token-prediction.md) · [Inference Optimization](../part-7-production-llmops/01-inference-optimization.md)
