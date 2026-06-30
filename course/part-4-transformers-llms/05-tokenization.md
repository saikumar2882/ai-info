# 4.5 Tokenization

> [← Part 4 index](README.md) · [Course home](../README.md)

**TL;DR.** Tokenization is the bridge between raw text and the integer sequences that language models process. Subword algorithms — BPE, WordPiece, and the Unigram LM — balance vocabulary size against coverage: frequent sequences get single tokens while rare ones decompose into pieces. Byte-level BPE (used by GPT-4 and Llama) eliminates unknown tokens entirely by starting from raw bytes. Mastering tokenization matters for cost estimation (every API call is priced per token), context budget management, and avoiding subtle bugs like mismatched tokenizers or arithmetic failures caused by number splits.

---

## Definition

Tokenization converts a string of text into an ordered sequence of integer token IDs drawn from a fixed vocabulary $V$ of size $|V|$. Each ID indexes an entry in an embedding table. The tokenization function $\text{tok}: \Sigma^* \to \mathbb{Z}^n$ maps a string over alphabet $\Sigma$ to a sequence of $n$ integers; the inverse $\text{detok}: \mathbb{Z}^n \to \Sigma^*$ maps back. Models see only the integer sequence; they never receive raw characters.

More formally, given a vocabulary $V = \{v_1, v_2, \ldots, v_{|V|}\}$ where each entry is a string (a "token"), tokenization finds a segmentation of input string $s$ such that:

$$s = v_{i_1} \| v_{i_2} \| \cdots \| v_{i_n}$$

where $\|$ denotes string concatenation, and each $v_{i_j} \in V$. The output is the integer sequence $(i_1, i_2, \ldots, i_n)$ — the token IDs.

Modern tokenizers use **subword units** learned from data rather than whitespace words or individual characters. This achieves a Goldilocks balance between:

- **Vocabulary size**: affects model parameter count (the embedding matrix is $|V| \times d_{\text{model}}$), memory footprint, and softmax cost at the output layer
- **Sequence length**: affects compute (attention is $O(n^2)$), context utilization, and how much information fits in a fixed context window
- **Coverage**: pure word vocabularies fail on OOV words; character vocabularies produce very long sequences; subword hits the middle ground

A vocabulary of 50,000–200,000 subword units represents a mature engineering tradeoff: common words get a single token, rare or morphologically complex words decompose into 2–5 pieces, and any string in any script can be represented exactly.

---

## Intuition

### Compression with a Dictionary

The most useful mental model for tokenization is **dictionary-based compression** (like ZIP or LZW). Consider what ZIP does: it scans a file, finds frequently repeated byte sequences, and replaces each with a short code stored in a header dictionary. The dictionary is the vocabulary. The compressed stream of codes is the token ID sequence.

BPE works the same way:
- "the" appears 10,000 times in training corpus → assigned a single code → `the` is one token
- "tokenization" appears rarely → no single code → decomposed into `token` + `ization` → two codes
- "antidisestablishmentarianism" is very rare → further decomposed → `anti` + `dis` + `establish` + `ment` + `arian` + `ism` → six tokens

The quality of the vocabulary is determined by how well it compresses the training distribution. A tokenizer trained on English prose will be inefficient on Python code (many short tokens like `(`, `)`, `:`, `    ` will not merge efficiently). This is why code-specialized models often train or fine-tune their tokenizers on mixed code+text corpora.

### The Scrabble Tile Analogy

Imagine a set of Scrabble tiles, but extended. Standard Scrabble gives you individual letter tiles. An extended version pre-prints common prefixes and suffixes on special tiles: `un-`, `-ing`, `-tion`, `-ness`, `pre-`, and common words like `the`, `and`, `is`.

- You can always spell any word from individual letter tiles (characters), but it takes many tiles
- Pre-printed tiles let you express common patterns with fewer tiles
- The vocabulary is the set of available tiles
- Tokenization is the task of covering the word with the fewest tiles, using the best (most efficient) available tiles from left to right

This analogy also captures the **greedy** nature of most tokenizers: they scan left to right, matching the longest available tile at each position.

### Mental Model for Debugging

When you need to debug tokenization behavior, imagine the tokenizer as a sliding window that:

1. Looks at the current position in the string
2. Finds the longest prefix that exists as an entry in the vocabulary
3. Emits that token and advances the position
4. Repeats

This greedy longest-match approach means the same characters can tokenize differently depending on what comes before them. The string `" lower"` (with a leading space) may tokenize as a single token `▁lower`, while `"lower"` (no leading space) may split as `low` + `er` — because the vocabulary was trained on text where words usually follow spaces, so `▁lower` accumulated enough frequency to merit its own token.

---

## The Math

### 4.5.1 Byte-Pair Encoding (BPE)

BPE was introduced for NMT by Sennrich et al. (2016), adapting a data compression algorithm. It is the foundation of GPT-2, GPT-3, GPT-4, Llama, and most major LLMs.

#### Training Algorithm

1. **Initialize** vocabulary with all unique characters (or bytes): $V_0 = \{c_1, c_2, \ldots, c_k\}$

2. **Pre-tokenize** the corpus into words and attach an end-of-word symbol `</w>` to each word. Represent each word as a space-separated sequence of characters:
   - "low" → `l o w </w>`

3. For merge step $t = 1, \ldots, M$:
   - **Count** frequency of all adjacent symbol pairs $(a, b)$ across the corpus:
     $$\text{count}(a, b) = \sum_{w \in \text{corpus}} \text{freq}(w) \cdot \#(a, b \text{ adjacent in } w)$$
   - **Select** the most frequent pair:
     $$(a^*, b^*) = \arg\max_{(a,b)} \text{count}(a, b)$$
   - **Merge**: add merged token $a^*b^*$ to vocabulary:
     $$V_t = V_{t-1} \cup \{a^*b^*\}$$
   - **Replace** all occurrences of adjacent $(a^*, b^*)$ in the corpus with $a^*b^*$

4. Final vocabulary: $V = V_0 \cup \{\text{merges}\}$, so $|V| = k + M$

At inference, the tokenizer applies merges in the **exact training order**. This is critical: later merges produce tokens that can only appear after earlier merges have run.

#### Worked Example

Corpus: `{"low": 5, "lower": 2, "lowest": 1, "newer": 6, "wider": 3}`

**Initial character split:**

| Word form | Freq |
|-----------|------|
| `l o w </w>` | 5 |
| `l o w e r </w>` | 2 |
| `l o w e s t </w>` | 1 |
| `n e w e r </w>` | 6 |
| `w i d e r </w>` | 3 |

**Pair counts (initial):**

| Pair | Count |
|------|-------|
| `(e, r)` | 2+6+3 = 11 |
| `(e, </w>)` | — (none directly) |
| `(l, o)` | 5+2+1 = 8 |
| `(o, w)` | 5+2+1 = 8 |
| `(w, e)` | 2+1+6 = 9 |
| `(n, e)` | 6 |
| `(r, </w>)` | 2+6+3 = 11 |

**Merge 1**: `(e, r)` — tied with `(r, </w>)`, let's say we break ties by first occurrence → merge `(e, r)` → new token `er`

After merge 1, `newer` → `n e w er </w>`, `lower` → `l o w er </w>`, `wider` → `w i d er </w>`

**Merge 2**: Recount. Now `(er, </w>)` has count 11. Merge → `er</w>`

After merge 2, `newer` → `n e w er</w>`, `lower` → `l o w er</w>`, `wider` → `w i d er</w>`

**Merge 3**: `(l, o)` and `(o, w)` both have count 8. Merge `(l, o)` → `lo`.

After merge 3, `low` → `lo w </w>`, `lower` → `lo w er</w>`, `lowest` → `lo w e s t </w>`

**Merge 4**: `(lo, w)` now has count 8. Merge → `low`.

And so on. After ~10 merges, "low" becomes a single token `low</w>`, and "newer" becomes `n` + `ew` + `er</w>` or `new` + `er</w>` depending on the exact merge order.

#### Inference Time Complexity

Naive BPE inference applies $M$ merge rules sequentially, each pass scanning the full token sequence. With $n$ tokens and $M$ merges, this is $O(nM)$. For large vocabularies ($M \approx 100{,}000$) and long sequences, this is slow. Production tokenizers (tiktoken) use a priority-queue approach to achieve near-$O(n \log n)$ by processing merges in parallel using a heap ordered by merge priority.

---

### 4.5.2 WordPiece

WordPiece (Schuster & Nakamura 2012, popularized by BERT) differs from BPE in **which pair to merge**. Rather than choosing the most frequent pair, WordPiece chooses the pair that maximizes the **increase in training corpus log-likelihood**.

#### Merge Criterion

For candidate pair $(A, B)$ producing merged token $AB$:

$$\text{score}(A, B) = \log \frac{P(AB)}{P(A) \cdot P(B)}$$

where:
$$P(X) = \frac{\text{freq}(X)}{\sum_{y \in V} \text{freq}(y)}$$

This is the **pointwise mutual information (PMI)** of the pair. A high score means $A$ and $B$ co-occur far more often than chance — they form a meaningful linguistic unit.

Equivalently:
$$\text{score}(A, B) = \log P(AB) - \log P(A) - \log P(B)$$

At each step, merge the pair $(A^*, B^*)$ with:
$$(A^*, B^*) = \arg\max_{(A,B)} \left[\log P(AB) - \log P(A) - \log P(B)\right]$$

#### Continuation Tokens

WordPiece uses `##` prefix to denote tokens that appear in the middle of a word (not word-initial). This makes the segmentation unambiguous:

- "playing" → `["play", "##ing"]`
- "tokenization" → `["token", "##ization"]`
- "unbelievable" → `["un", "##believe", "##able"]`

The `##` prefix is part of the token string, not a special character — it is in the vocabulary like any other piece.

#### WordPiece vs BPE

| Property | BPE | WordPiece |
|----------|-----|-----------|
| Merge criterion | Frequency | PMI / log-likelihood gain |
| Result | Frequency-biased | Linguistically coherent |
| OOV handling | Rare with byte-level | Falls back to `[UNK]` in old BERT |
| Used by | GPT family, Llama | BERT, DistilBERT, Electra |

---

### 4.5.3 Unigram Language Model (SentencePiece)

The Unigram LM tokenizer (Kudo 2018) takes a fundamentally different approach: rather than building a vocabulary by greedy merging, it **starts with a large vocabulary and prunes it**.

#### Model

Given string $s$, and a tokenization $\mathbf{x} = (x_1, \ldots, x_n)$, define the probability under the unigram assumption:

$$P(\mathbf{x}) = \prod_{i=1}^{n} p(x_i)$$

where $p(x_i)$ is the learned probability of token $x_i \in V$.

The **optimal tokenization** is found via Viterbi decoding:
$$\mathbf{x}^* = \arg\max_{\mathbf{x} \in \mathcal{S}(s)} \sum_{i=1}^{n} \log p(x_i)$$

where $\mathcal{S}(s)$ is the set of all valid segmentations of $s$ (all ways to cover $s$ with vocabulary entries). The Viterbi algorithm runs in $O(|s|^2)$ time using dynamic programming:

$$\text{dp}[j] = \max_{i < j, s[i:j] \in V} \left(\text{dp}[i] + \log p(s[i:j])\right)$$

#### Vocabulary Training via EM + Pruning

**Initialization**: Start with a large seed vocabulary $V_{\text{init}}$ containing all substrings of the training corpus up to length 16, plus all unigrams. Typically $|V_{\text{init}}| \approx 10^6$.

**EM loop** (repeat until $|V| = $ target size):

- **E-step**: For each sentence $s$ in the corpus, compute the posterior over segmentations:
  $$P(\mathbf{x} \mid s) = \frac{P(\mathbf{x})}{\sum_{\mathbf{x}' \in \mathcal{S}(s)} P(\mathbf{x}')}$$
  The denominator is computed via the forward-backward algorithm.

- **M-step**: Update token probabilities using expected counts:
  $$p(x) \propto \sum_{s \in \text{corpus}} \sum_{\mathbf{x}} P(\mathbf{x} \mid s) \cdot \mathbb{1}[x \in \mathbf{x}]$$

- **Pruning step**: Compute the loss increase $\Delta L_i$ from removing token $x_i$:
  $$\Delta L_i = L - L_{-i}$$
  where $L = \sum_s \log P(s)$ and $L_{-i}$ is the corpus log-likelihood after removing $x_i$ and re-segmenting. Remove the bottom $\eta\%$ of tokens (typically $\eta = 20$).

- Repeat EM + pruning until $|V|$ reaches the target.

#### Subword Regularization

A key advantage of the Unigram model: at training time, instead of always using the optimal segmentation $\mathbf{x}^*$, we **sample** a segmentation from $P(\mathbf{x} \mid s)$ with a temperature parameter $\alpha$:

$$P_\alpha(\mathbf{x} \mid s) \propto P(\mathbf{x} \mid s)^\alpha$$

With $\alpha < 1$, this creates a smoothed distribution over segmentations. The model sees the same sentence tokenized differently on different training steps, improving robustness to tokenization noise — a form of data augmentation built into the tokenizer.

This is particularly valuable for morphologically rich languages (Finnish, Turkish, Japanese) where many valid segmentations exist.

---

### 4.5.4 Byte-Level BPE

Standard BPE initializes the vocabulary with Unicode characters, which still leaves the possibility of rare characters being absent from the vocabulary (producing `<unk>` tokens). Byte-level BPE (used in GPT-2 onward) solves this completely.

#### Construction

Initialize the vocabulary with all 256 possible byte values:
$$V_0 = \{b_0, b_1, \ldots, b_{255}\}$$

where $b_i$ represents raw byte value $i$.

Any Unicode string $s$ is first encoded to UTF-8 bytes $s_{\text{bytes}} = \text{UTF8}(s)$, then BPE merges are applied to the byte sequence.

**Guarantees**:
1. **No `<unk>` token ever**: every possible string maps to a valid byte sequence, which maps to a valid sequence of byte tokens
2. **Lossless round-trip**: $\text{detok}(\text{tok}(s)) = s$ for any string $s$
3. **Minimal vocabulary**: the base 256 entries cover all possible input before any merges

#### Vocabulary Sizes in Practice

| Model | Tokenizer | Base | Vocab Size |
|-------|-----------|------|------------|
| GPT-2 | Byte-level BPE | `r50k_base` | 50,257 |
| GPT-3.5 / GPT-4 | Byte-level BPE | `cl100k_base` | 100,277 |
| GPT-4o, o1, o3 | Byte-level BPE | `o200k_base` | 200,019 |
| Llama 1 / 2 | SentencePiece BPE | — | 32,000 |
| Llama 3 | tiktoken byte-level BPE | — | 128,256 |
| Qwen 3 | tiktoken byte-level BPE | — | 152,064 |
| Gemma 3 | SentencePiece | — | 256,000 |

The trend is toward larger vocabularies as training data scales, multilingual and code coverage improves, and the amortized cost of a larger embedding table becomes worthwhile.

#### Why the Odd Numbers?

GPT-2's 50,257 = 50,000 merges + 256 bytes + 1 special token `<|endoftext|>`. The extra 1 is intentional: certain hardware optimizations prefer vocabulary sizes divisible by 64 — but the actual 50,257 was chosen before those optimizations, and the number stuck. Modern tokenizers are sized more deliberately: o200k_base's 200,019 = 200,000 merges + 256 bytes + various special tokens, rounded to a hardware-friendly number.

---

### 4.5.5 Token Count Economics

Understanding token counts is not just academic — it directly determines API cost, latency, and whether your application fits within the context window.

#### Characters per Token (Empirical Rules of Thumb)

| Content Type | Characters/Token | Notes |
|--------------|-----------------|-------|
| English prose | ~4 chars/token | ~0.75 tokens/word |
| Python code | ~3–4 chars/token | Indentation merges well |
| Dense Python (one-liners) | ~2–3 chars/token | Short identifiers |
| JSON | ~3–4 chars/token | Punctuation adds overhead |
| Markdown | ~4–5 chars/token | Headings/bullets efficient |
| Chinese (cl100k) | ~1.5–2 chars/token | CJK chars often 1-2 tokens |
| Japanese (cl100k) | ~1–2 chars/token | Kanji often single tokens |
| Arabic | ~2–3 chars/token | RTL, complex script |
| SQL | ~3–4 chars/token | Keywords tokenize well |

#### API Cost Formula

For any API call with $n_{\text{input}}$ input tokens and $n_{\text{output}}$ output tokens, with per-million-token prices $p_{\text{input}}$ and $p_{\text{output}}$ (in USD):

$$\text{cost} = \left(n_{\text{input}} \cdot p_{\text{input}} + n_{\text{output}} \cdot p_{\text{output}}\right) \times 10^{-6}$$

#### Worked Cost Example

GPT-4o at \$2.50/M input, \$10.00/M output:
- System prompt: 500 tokens
- User message: 200 tokens
- Expected output: 1,000 tokens

$$\text{cost} = (700 \times 2.50 + 1{,}000 \times 10.00) \times 10^{-6}$$
$$= (1{,}750 + 10{,}000) \times 10^{-6}$$
$$= 11{,}750 \times 10^{-6}$$
$$= \$0.01175 \text{ per call}$$

At 100,000 calls/day: $\$1{,}175$/day, $\$35{,}250$/month. A seemingly small per-call cost compounds rapidly at production scale.

#### Context Window Budget

For a model with context limit $C$ tokens:

$$n_{\text{input}} + n_{\text{output}} \leq C$$

In practice, leave headroom for:
- Chat format overhead (~4–10 tokens per turn for role markers)
- Safety margin (never assume you hit exactly $C$)
- Multi-turn history (every prior turn counts)

A good rule: plan for at most $0.9 \times C$ usable tokens total. For GPT-4o's 128K context, target $\leq 115{,}200$ usable tokens.

---

## Code

### Block 1: tiktoken Basics

```python
# Block 1: tiktoken basics — encode/decode, compare vocab sizes
import tiktoken

def demo_tiktoken():
    # Load two common encodings
    enc_cl100k = tiktoken.get_encoding("cl100k_base")   # GPT-4, GPT-3.5
    enc_o200k  = tiktoken.get_encoding("o200k_base")    # GPT-4o, o-series

    texts = [
        "Hello, world!",
        "def fibonacci(n):\n    if n <= 1: return n",
        "tokenization is fascinating",
        "1 + 1 = 2",
        "   leading spaces matter",
        "🦙 llama emoji",
        "日本語テスト",
        "100000000",
    ]

    print(f"{'Text':<35} {'cl100k':>8} {'o200k':>8}")
    print("-" * 55)
    for text in texts:
        n_cl = len(enc_cl100k.encode(text))
        n_o  = len(enc_o200k.encode(text))
        print(f"{repr(text):<35} {n_cl:>8} {n_o:>8}")

if __name__ == "__main__":
    demo_tiktoken()
```

### Block 2: Visualize Token Boundaries

```python
# Block 2: Visualize token boundaries
import tiktoken

def visualize_tokens(text: str, encoding_name: str = "cl100k_base") -> None:
    enc = tiktoken.get_encoding(encoding_name)
    token_ids = enc.encode(text)

    # Decode each token individually to see boundaries
    COLORS = ["\033[41m", "\033[42m", "\033[43m", "\033[44m", "\033[45m"]
    RESET  = "\033[0m"

    print(f"\nText: {repr(text)}")
    print(f"Token count: {len(token_ids)}")
    print("Tokens (colored boundaries):")

    colored = ""
    for i, tid in enumerate(token_ids):
        piece = enc.decode([tid])
        colored += COLORS[i % len(COLORS)] + repr(piece)[1:-1] + RESET
    print(colored)
    print("\nToken IDs:", token_ids)

if __name__ == "__main__":
    visualize_tokens("tokenization is fascinating")
    visualize_tokens("def fibonacci(n):\n    if n <= 1: return n")
    visualize_tokens("1000000 + 999999 = 1999999")
```

### Block 3: BPE from Scratch

```python
# Block 3: BPE from scratch — full training loop
from collections import defaultdict
import re

def get_vocab(corpus: dict[str, int]) -> dict[str, int]:
    """
    Convert word frequencies to character-level representation.
    'low' (freq 5) -> {'l o w </w>': 5}
    The </w> marker denotes end of word — critical for BPE to know
    word boundaries so merges don't cross them.
    """
    vocab = {}
    for word, freq in corpus.items():
        chars = " ".join(list(word)) + " </w>"
        vocab[chars] = freq
    return vocab

def get_stats(vocab: dict[str, int]) -> dict[tuple, int]:
    """Count frequency of every adjacent symbol pair across the vocabulary."""
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i+1])] += freq
    return pairs

def merge_vocab(pair: tuple[str, str], vocab: dict[str, int]) -> dict[str, int]:
    """Replace all occurrences of `pair` in vocab with the merged symbol."""
    new_vocab = {}
    # Build a regex that matches the exact pair with word boundaries
    bigram = re.escape(" ".join(pair))
    pattern = re.compile(r"(?<!\S)" + bigram + r"(?!\S)")
    replacement = "".join(pair)
    for word in vocab:
        new_word = pattern.sub(replacement, word)
        new_vocab[new_word] = vocab[word]
    return new_vocab

def train_bpe(corpus: dict[str, int], num_merges: int) -> list[tuple[str, str]]:
    """
    Train BPE on a word-frequency corpus.
    Returns the ordered list of merge rules.
    """
    vocab = get_vocab(corpus)
    merges = []

    print("Initial vocabulary (character-split words):")
    for w, f in vocab.items():
        print(f"  {w!r:30s} freq={f}")

    for i in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        best_pair = max(pairs, key=pairs.get)
        vocab = merge_vocab(best_pair, vocab)
        merges.append(best_pair)
        print(f"\nMerge {i+1}: {best_pair} (freq={pairs[best_pair]})")
        print("  New vocab:", list(vocab.keys()))

    return merges

def apply_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """
    Tokenize a word using trained merge rules.
    Applies merges in order — important! Later merges depend on earlier ones.
    """
    tokens = list(word) + ["</w>"]
    for merge in merges:
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == merge:
                new_tokens.append(tokens[i] + tokens[i+1])
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
    return tokens

# --- Demo ---
if __name__ == "__main__":
    corpus = {"low": 5, "lower": 2, "lowest": 1, "newer": 6, "wider": 3}
    merges = train_bpe(corpus, num_merges=10)

    print("\n=== Inference ===")
    for word in ["low", "newer", "lowest", "newest"]:
        tokens = apply_bpe(word, merges)
        print(f"  {word!r:12s} -> {tokens}")
```

### Block 4: Token Budget Calculator

```python
# Block 4: Token budget calculator with cost estimation
import tiktoken
from dataclasses import dataclass

@dataclass
class ModelPricing:
    name: str
    input_per_million:  float   # USD
    output_per_million: float   # USD
    context_limit: int          # tokens
    encoding: str

MODELS = {
    "gpt-4o":          ModelPricing("gpt-4o",          2.50,  10.00, 128_000, "o200k_base"),
    "gpt-4o-mini":     ModelPricing("gpt-4o-mini",     0.15,   0.60, 128_000, "o200k_base"),
    "gpt-4-turbo":     ModelPricing("gpt-4-turbo",    10.00,  30.00, 128_000, "cl100k_base"),
    "gpt-3.5-turbo":   ModelPricing("gpt-3.5-turbo",  0.50,   1.50,  16_385, "cl100k_base"),
}

def count_tokens(text: str, encoding_name: str) -> int:
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))

def estimate_cost(
    system_prompt:    str,
    user_message:     str,
    expected_output_tokens: int,
    model_key: str = "gpt-4o",
) -> dict:
    """
    Estimate token counts and API cost for a single inference call.

    Note: actual token counts vary by model due to special tokens
    for chat formatting (e.g., <|im_start|>system adds ~4 tokens).
    This gives a close approximation — add ~10 tokens overhead for safety.
    """
    model = MODELS[model_key]
    enc_name = model.encoding

    n_system  = count_tokens(system_prompt, enc_name)
    n_user    = count_tokens(user_message,  enc_name)
    n_input   = n_system + n_user + 10   # +10 for chat format overhead
    n_output  = expected_output_tokens
    n_total   = n_input + n_output

    cost_input  = n_input  * model.input_per_million  / 1_000_000
    cost_output = n_output * model.output_per_million / 1_000_000
    cost_total  = cost_input + cost_output

    remaining_context = model.context_limit - n_total

    return {
        "model":             model.name,
        "tokens_system":     n_system,
        "tokens_user":       n_user,
        "tokens_input":      n_input,
        "tokens_output":     n_output,
        "tokens_total":      n_total,
        "context_limit":     model.context_limit,
        "context_remaining": remaining_context,
        "cost_input_usd":    cost_input,
        "cost_output_usd":   cost_output,
        "cost_total_usd":    cost_total,
        "warning":           "NEAR CONTEXT LIMIT" if remaining_context < 1000 else None,
    }

# --- Demo ---
if __name__ == "__main__":
    result = estimate_cost(
        system_prompt="You are a helpful assistant. Answer concisely.",
        user_message="Explain the difference between BPE and WordPiece tokenization.",
        expected_output_tokens=400,
        model_key="gpt-4o",
    )
    for k, v in result.items():
        if v is not None:
            print(f"  {k:<25}: {v}")
```

### Block 5: Tokenization Gotchas

```python
# Block 5: Quirky tokenization examples — numbers, spaces, code
import tiktoken

def tokenization_gotchas():
    """
    Illustrate common tokenization surprises that cause bugs in practice.
    """
    enc = tiktoken.get_encoding("cl100k_base")

    cases = {
        # Numbers: small numbers are often single tokens, large ones split
        "1":                "small number",
        "100":              "medium number",
        "1000000":          "large number — likely splits",
        "3.14159265":       "float — splits at digit boundaries",

        # Leading/trailing spaces affect tokenization significantly
        "hello":            "word without leading space",
        " hello":           "word WITH leading space (different token!)",

        # Arithmetic — models struggle partly because of this
        "1+1=2":            "arithmetic expression",
        "1 + 1 = 2":        "spaced arithmetic",

        # Code
        "def foo():":       "python def line",
        "    return None":  "indented return",

        # Emoji
        "👍":               "thumbs up emoji",
        "🏳️‍🌈":             "rainbow flag (multi-codepoint)",

        # Repeated characters
        "aaa":              "3 a's",
        "aaaaaaa":          "7 a's",
        "           ":      "lots of spaces",
    }

    print(f"{'Text':<30} {'Tokens':>6}  {'IDs'}")
    print("-" * 80)
    for text, desc in cases.items():
        ids = enc.encode(text)
        pieces = [enc.decode([i]) for i in ids]
        print(f"{repr(text):<30} {len(ids):>6}  {pieces}  # {desc}")

if __name__ == "__main__":
    tokenization_gotchas()
```

---

## Diagrams

### BPE Merge Tree

![BPE merge process step by step](../../assets/part4-bpe-merge.svg)

*Figure 4.5.1: BPE iteratively merges the most frequent adjacent pair. After 3 merges on "low/lower/newest/newer/wider", the pairs (e, r), (n, ew), (low, \</w>) have been absorbed into single tokens.*

### Token Boundary Visualization (ASCII fallback)

For the string `"tokenization is neat"` with `cl100k_base`:

| Token | ID | Bytes (hex) |
|-------|----|-------------|
| `token` | 3239 | `74 6f 6b 65 6e` |
| `ization` | 1634 | `69 7a 61 74 69 6f 6e` |
| ` is` | 374 | `20 69 73` |
| ` neat` | 25990 | `20 6e 65 61 74` |

Note how `tokenization` splits into exactly 2 tokens. The leading space on ` is` and ` neat` is absorbed into the token — this is the GPT tokenizer convention, inherited from the pre-tokenization step that splits on whitespace but keeps the space attached to the following word.

### Vocabulary Hierarchy Diagram

```
ALL POSSIBLE STRINGS (infinite)
         │
         ▼
  UTF-8 BYTES (256 base symbols)
         │  byte-level BPE merges
         ▼
  SUBWORD TOKENS (~50K–200K)
         │  tokenizer lookup
         ▼
  TOKEN IDs (integers 0 to |V|-1)
         │  embedding lookup
         ▼
  EMBEDDING VECTORS (d_model floats each)
```

### Algorithm Comparison

```
                  BPE          WordPiece        Unigram LM
──────────────────────────────────────────────────────────
Direction:        bottom-up    bottom-up        top-down
Merge criterion:  frequency    PMI / ΔLL        EM + pruning
Handles OOV:      no (char)    no (char)        no (char)
Byte-level:       yes (GPT)    no               no
Sampling:         no           no               yes
Used by:          GPT, Llama   BERT, DeBERTa    T5, SentencePiece
Vocab size:       50K–200K     30K–50K          32K–256K
```

---

## Best Practices & How to Improve

### 1. Always Count Tokens Exactly Before API Calls

Never estimate token counts by dividing character count by 4 or word count by 0.75 — these rules of thumb fail on code, multilingual text, and edge cases. Use tiktoken directly:

```python
import tiktoken

def exact_token_count(text: str, model: str = "gpt-4o") -> int:
    # Map model names to encodings
    encoding_map = {
        "gpt-4o": "o200k_base",
        "gpt-4o-mini": "o200k_base",
        "gpt-4-turbo": "cl100k_base",
        "gpt-3.5-turbo": "cl100k_base",
    }
    enc_name = encoding_map.get(model, "cl100k_base")
    enc = tiktoken.get_encoding(enc_name)
    return len(enc.encode(text))
```

### 2. Match the Encoding to the Exact Model

- `o200k_base`: GPT-4o, o1, o3, o4-mini (anything with "o" in the name)
- `cl100k_base`: GPT-4-turbo, GPT-3.5-turbo, text-embedding-ada-002
- Llama 3+: use the HuggingFace `AutoTokenizer` from the model repo — do not use tiktoken for Llama
- Mistral / Mixtral: SentencePiece, 32K vocab — load from the model repo
- Claude (Anthropic): use the `anthropic-tokenizer` package or the Anthropic API's token counting endpoint

Using the wrong encoding can cause 5–20% estimation error, and in pathological cases (very long numbers, dense Unicode) even more.

### 3. Understand Special Tokens

Every tokenizer has special tokens with semantic meaning. In tiktoken:

```python
enc = tiktoken.get_encoding("cl100k_base")
print(enc.special_tokens_set)
# {'<|endoftext|>', '<|fim_prefix|>', '<|fim_middle|>', '<|fim_suffix|>', '<|endofprompt|>'}
```

Key special tokens and their roles:

| Token | Role |
|-------|------|
| `BOS` (beginning of sequence) | Marks start of model input; sets positional context |
| `EOS` (end of sequence) | Signals the model to stop generating |
| `PAD` | Padding for fixed-length batching; excluded from attention via mask |
| `UNK` | Unknown token (absent in byte-level BPE) |
| `<|endoftext|>` | Document separator in GPT tokenizers |

For HuggingFace tokenizers, always call:
```python
tokenizer(text, add_special_tokens=True)  # explicit is better than implicit
```

### 4. Handle Chat Templates Correctly

Every instruction-tuned model wraps user/assistant/system content in a specific format. Getting this wrong silently degrades model quality.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "What is tokenization?"},
]

# apply_chat_template handles all model-specific formatting
formatted = tokenizer.apply_chat_template(
    messages,
    tokenize=False,       # False returns the string; True returns token IDs
    add_generation_prompt=True,  # appends the assistant turn opener
)
print(formatted)
```

For GPT models via the OpenAI API, the API applies chat formatting internally — but you still need to account for its overhead when estimating token counts (~4 tokens per turn).

### 5. Use Attention Masks for Fine-tuning

When fine-tuning on padded batches, never let the model compute loss over padding tokens:

```python
import torch
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

batch = ["Hello world", "Short text", "Much longer text that needs padding to batch"]
enc = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")

# enc["attention_mask"] is 0 for pad tokens, 1 for real tokens
# Pass this to the model; HuggingFace loss functions respect it automatically
labels = enc["input_ids"].clone()
labels[enc["attention_mask"] == 0] = -100  # -100 = ignore in CrossEntropyLoss
```

### 6. Plan Your Context Budget Explicitly

For any application using a finite context window, build a budget planner:

- System prompt: track its token count and keep it stable
- Retrieved context (RAG): cap at a fixed fraction (e.g., 60% of budget)
- Conversation history: implement rolling truncation or summarization
- User message: cap or warn when it exceeds a threshold
- Generation: reserve a fixed output budget

Frameworks like LangChain and LlamaIndex have context window managers — use them rather than discovering truncation errors at 2 AM in production.

### 7. Be Careful with Byte-Level Edge Cases

Byte-level BPE is generally robust, but multi-codepoint Unicode sequences (emoji with skin tone modifiers, combined characters, right-to-left overrides) may produce unexpected token counts. Always test your tokenizer on representative samples from your real input distribution, not just ASCII text.

---

## Common Pitfalls & Debugging

### Pitfall 1: Wrong Encoding for Cost Estimation

**Symptom**: Your cost estimates are consistently 5–15% low for GPT-4o calls.

**Cause**: You are using `cl100k_base` to count tokens, but GPT-4o uses `o200k_base`. The newer encoding is slightly more efficient, so actual token counts (and costs) are lower — but if you use the old encoding for budgeting, you will over-estimate costs while under-estimating context usage in edge cases.

**Fix**: Map model names to encodings explicitly (see Best Practices §2).

### Pitfall 2: System Prompt Not Counted in Context Budget

**Symptom**: Multi-turn conversations hit context limits earlier than expected.

**Cause**: The system prompt is re-sent with every API call in a conversation. Its tokens consume context budget every single turn. A 1,000-token system prompt in a 128K context model leaves only 127K for conversation — and at turn 100 with 500 tokens per turn, you have consumed: $1{,}000 + 100 \times 500 = 51{,}000$ tokens of context from system + history alone.

**Fix**: Measure your system prompt once. Account for it in every turn's budget. Consider compressing system prompts aggressively.

### Pitfall 3: "1 Word ≈ 1 Token" Is Wrong for Technical Content

**Symptom**: Your token count estimates are 2–4× too low for code, JSON, or non-English text.

**Cause**: The 0.75 tokens/word estimate is calibrated on English newspaper prose. It breaks for:
- Camel-case identifiers: `getBestTokenizationStrategy` → 6–8 tokens
- URLs: `https://example.com/api/v2/users?id=12345` → 15+ tokens
- Dense JSON: `{"id":1,"name":"Alice"}` → ~12 tokens for 22 characters
- Chinese: characters are ~1–2 tokens each, but each character is a "word"

**Fix**: Always use exact token counting, not word-count heuristics.

### Pitfall 4: Number Tokenization Causes Arithmetic Failures

**Symptom**: The model makes arithmetic errors on simple problems involving medium-to-large numbers.

**Cause**: Number tokenization is irregular. In `cl100k_base`:
- `127` → 1 token
- `128` → `12` + `8` (2 tokens — different split than you'd expect!)
- `1000` → 1 token
- `1001` → `100` + `1` (2 tokens)

The model never sees `128` as a unit; it sees the sequence `["12", "8"]`. Addition of `128 + 1` requires the model to reason across token boundaries — a task it was not explicitly trained for.

**Fix**: For arithmetic tasks, use tools (Python code execution via function calling) rather than asking the model to compute in its head. Format numbers consistently and use chain-of-thought to reduce errors.

### Pitfall 5: Off-by-One Context Errors

**Symptom**: API calls fail with "context length exceeded" errors even when your input seems well within the limit.

**Cause**: Common sources of extra tokens:
- Chat format overhead (4–10 tokens per turn for role markers like `<|im_start|>user<|im_end|>`)
- Special tokens prepended/appended by the API
- The generation itself (the expected output tokens must fit too)
- BOS/EOS tokens counted by the API but not by your tiktoken call

**Fix**: Always leave a buffer. Count: `n_input + 10 (overhead) + n_expected_output ≤ 0.9 × context_limit`.

### Pitfall 6: Special Token String Injection

**Symptom**: Unusual model behavior, unexpected early termination, or garbled outputs when processing user content.

**Cause**: Including the literal string `<|endoftext|>` or `<|im_end|>` in user-provided input can confuse some tokenizer + API combinations. While the OpenAI API sanitizes most of these, self-hosted models may not.

**Fix**: Strip or escape special token strings from untrusted user input before constructing your API payload:
```python
def sanitize_for_llm(text: str) -> str:
    special_tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", 
                      "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"]
    for tok in special_tokens:
        text = text.replace(tok, "")
    return text
```

### Pitfall 7: Tokenizer-Model Mismatch in Fine-tuning

**Symptom**: Fine-tuned model produces nonsensical outputs from the very first token, even though training loss decreases normally.

**Cause**: You loaded the base model weights with the correct tokenizer, but during inference you used a different (e.g., default HuggingFace) tokenizer. The embedding layer maps token IDs to vectors, and if the IDs don't match, the model receives a completely different semantic input than intended.

**Fix**: Always save and load the tokenizer from the same checkpoint as the model. In HuggingFace:
```python
# Saving
model.save_pretrained("./my-fine-tuned-model")
tokenizer.save_pretrained("./my-fine-tuned-model")  # ALWAYS save with model

# Loading
from transformers import AutoModelForCausalLM, AutoTokenizer
model     = AutoModelForCausalLM.from_pretrained("./my-fine-tuned-model")
tokenizer = AutoTokenizer.from_pretrained("./my-fine-tuned-model")  # same path
```

### Pitfall 8: Leading Space Sensitivity (Completion Mode)

**Symptom**: Completion mode outputs start with a space character; or the model generates output that doesn't connect naturally to the prompt.

**Cause**: In byte-level BPE, `"hello"` and `" hello"` are different tokens. When the model is trained on text where words follow spaces, it learns that after `"the"`, the next token is likely `" cat"` (with leading space), not `"cat"`. If your prompt ends without a space, the model may produce one as its first token.

**Fix**: For completion mode, end prompts with a space before the expected completion. For chat mode, let the API handle formatting.

---

## 2026 State of the Art

### tiktoken `o200k_base` (GPT-4o, o-series)

The `o200k_base` encoding, introduced with GPT-4o, expands the vocabulary to 200,019 entries. Key improvements over `cl100k_base`:
- More aggressive merging of code tokens: Python keywords, common library names, and indentation patterns form single tokens
- Better multilingual coverage: CJK characters, Arabic script, and Indic scripts are handled more efficiently
- Typical real-world workloads see ~10% fewer tokens vs. `cl100k_base`
- Special token space expanded for multi-modal use (image patches, audio tokens can be added to the same sequence)

### Llama 3 Tokenizer (128K Vocab)

Llama 3 switched from SentencePiece (32K vocab used in Llama 1/2) to a tiktoken-based byte-level BPE with 128,256 tokens. The vocabulary quadrupling dramatically improves:
- Code tokenization efficiency (fewer tokens per line of Python/JS/Go)
- Multilingual support (dozens more languages get dedicated tokens)
- Arithmetic: more numbers are single tokens, reducing split-number arithmetic errors

### Qwen 3 (152K Vocab)

Qwen 3 uses a 152,064-token vocabulary with strong CJK coverage. Chinese and Japanese text tokenizes at nearly 1:1 character-to-token ratio for common characters, making Qwen family models highly efficient for East Asian language tasks.

### Gemma 3 (256K Vocab)

Google's Gemma 3 uses a SentencePiece vocabulary of 256,000 tokens — one of the largest in production. At this scale, most common English words, German compound words, and Japanese hiragana/katakana sequences are single tokens. The embedding matrix costs ($256{,}000 \times d_{\text{model}}$) are offset by shorter sequences and better quality.

### Byte Latent Transformers (BLT, Meta 2024)

The most radical development in tokenization is the **Byte Latent Transformer** (Wang et al. 2024), which **eliminates the tokenizer entirely**.

Architecture:
1. Input text is converted to raw UTF-8 bytes
2. A local byte encoder groups bytes into variable-length "patches" based on **entropy**: low-entropy byte sequences (predictable characters in common words) get large patches; high-entropy sequences (rare words, numbers, code) get small patches
3. The main transformer processes patches, not bytes or subword tokens
4. A local byte decoder maps patch representations back to bytes

Formally, the patching function $\phi: \mathbb{B}^* \to \mathcal{P}^*$ where $\mathcal{P}$ is the space of patches is learned end-to-end, not pre-specified.

**Results**: BLT outperforms BPE-based models at equal FLOP budget in early experiments. It is naturally robust to:
- Typos and character-level perturbations
- Novel words not in any vocabulary
- Byte-level tasks (file formats, binary protocols)
- Morphologically rich languages

**Status (2026)**: BLT is in active research; no production API currently uses it, but it represents the most credible challenge to the BPE dominance established since 2016.

### ByT5 and Character-Aware Models

**ByT5** (Xue et al. 2022) processes individual bytes with a local encoder that aggregates representations into word-level patches. It naturally handles:
- Out-of-vocabulary words in any language
- Spelling correction (the model "sees" individual characters)
- Romanization and transliteration

The trade-off is longer effective sequence lengths, but with efficient local attention this is manageable.

### Tokenizer-Free Math Models

Research in 2024–2025 demonstrated that operating on digit-by-digit or byte-by-byte representations dramatically improves arithmetic accuracy. When each digit is its own token (`1`, `2`, `8` instead of `128`), the model can learn positional arithmetic algorithms explicitly — effectively re-learning long addition and multiplication in the token space.

The implication: for math-heavy fine-tuning, it may be worth using a character-level tokenizer rather than subword BPE, accepting the longer sequences in exchange for accurate arithmetic.

### Vocabulary Size Trend

| Year | Dominant Model | Vocab Size |
|------|----------------|-----------|
| 2019 | GPT-2 | 50,257 |
| 2020 | GPT-3 | 50,257 |
| 2022 | GPT-3.5 (cl100k) | 100,277 |
| 2023 | Llama 2 | 32,000 |
| 2024 | GPT-4o (o200k) | 200,019 |
| 2024 | Llama 3 | 128,256 |
| 2025 | Gemma 3 | 256,000 |

The trend is clear: as model scale and training data grow, larger vocabularies become economically justified. The crossover point — where the embedding table cost exceeds the sequence-length savings — keeps moving toward larger vocabularies as training becomes more data-efficient.

---

## Hands-On Exercise

### Exercise 1: Token Count Comparison Across Content Types

Use tiktoken to encode the same information expressed as: (a) English prose (b) Python code (c) JSON (d) Chinese text (e) SQL. Compute characters/token and tokens/word for each content type. Which representation is most token-efficient?

**Starter code:**

```python
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

content_versions = {
    "english_prose": """
        The Fibonacci sequence is a series of numbers where each number 
        is the sum of the two preceding ones, starting from zero and one. 
        It appears in many natural phenomena and mathematical contexts.
    """,
    "python_code": """
def fibonacci(n: int) -> list[int]:
    if n <= 0:
        return []
    seq = [0, 1]
    while len(seq) < n:
        seq.append(seq[-1] + seq[-2])
    return seq[:n]
    """,
    "json": """
{
    "sequence_name": "Fibonacci",
    "description": "Each number is the sum of the two preceding ones",
    "starting_values": [0, 1],
    "first_ten": [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
}
    """,
    "chinese": """
        斐波那契数列是一系列数字，其中每个数字都是前两个数字之和，
        从零和一开始。它出现在许多自然现象和数学背景中。
    """,
    "sql": """
SELECT n, fib_value 
FROM fibonacci_sequence 
WHERE n BETWEEN 1 AND 10 
ORDER BY n ASC;
    """,
}

print(f"{'Type':<20} {'Chars':>8} {'Tokens':>8} {'Chars/Token':>12} {'Approx Words':>14}")
print("-" * 70)
for content_type, text in content_versions.items():
    text = text.strip()
    tokens = enc.encode(text)
    chars = len(text)
    words = len(text.split())
    chars_per_token = chars / len(tokens) if tokens else 0
    print(f"{content_type:<20} {chars:>8} {len(tokens):>8} {chars_per_token:>12.2f} {words:>14}")
```

**What to look for**: JSON tends to be token-inefficient due to repeated structural characters (`"`, `:`, `{`, `}`). SQL keywords merge well. Chinese has high information density per character but may token-inefficiently compared to raw character count.

### Exercise 2: BPE from Scratch with Visualization

Implement the full BPE training loop for the extended corpus:
```python
corpus = {"low": 5, "lower": 2, "lowest": 1, "newer": 6, "wider": 3, "newe": 1}
```

After each merge, print the vocabulary. After 15 merges, test inference on `"newest"`, `"lowest"`, `"lowered"`. Print the merge tree as ASCII art showing which merges depend on earlier merges.

**Challenge**: implement the inference function and verify that `apply_bpe("newest", merges)` produces a reasonable segmentation even though "newest" was never in the training corpus. This demonstrates BPE's generalization via shared subwords.

### Exercise 3: Production-Grade Token Budget CLI

Build a CLI tool that:
1. Takes a JSONL file where each line has fields: `system_prompt`, `user_message`, `max_output_tokens`, `model`
2. Counts tokens for each record using the correct encoding
3. Estimates API cost
4. Flags records that exceed 90% of the context limit
5. Outputs a summary table with per-record stats and aggregate totals

```python
#!/usr/bin/env python3
"""
token_budget_cli.py — Token budget analyzer for LLM API calls.

Usage:
    python token_budget_cli.py requests.jsonl [--model gpt-4o]

Example JSONL line:
    {"system_prompt": "You are helpful.", "user_message": "Hello", 
     "max_output_tokens": 500, "model": "gpt-4o"}
"""
import json
import sys
import argparse
import tiktoken
from dataclasses import dataclass

# [Extend the ModelPricing dataclass and MODELS dict from Block 4]
# [Add: load JSONL, iterate, call estimate_cost, collect results]
# [Print tabular summary with flagged records highlighted]
# [Print aggregate: total input tokens, total output tokens, total estimated cost]
```

**Expected output:**
```
Record  Model       Sys  User  Out   Total   Cost($)  Status
------  ----------  ---  ----  ----  ------  -------  ------
1       gpt-4o      12   45    500   567     0.0057   OK
2       gpt-4o      12   890   500   1402    0.0054   OK  
3       gpt-4o      12   115000 500 115512   0.3154   ⚠ NEAR LIMIT
...
TOTAL   —           —    —     —     —       $1.2345  3 warnings
```

---

## Further Reading

- Sennrich, R., Haddow, B., & Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units.* ACL 2016. [arXiv:1508.07909](https://arxiv.org/abs/1508.07909) — the paper that introduced BPE to NLP.

- Schuster, M., & Nakamura, K. (2012). *Japanese and Korean Voice Search.* ICASSP 2012. — the original WordPiece paper; describes the PMI-based merge criterion used by BERT.

- Kudo, T. (2018). *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates.* ACL 2018. [arXiv:1804.10959](https://arxiv.org/abs/1804.10959) — introduces the Unigram LM tokenizer and subword regularization.

- Kudo, T., & Richardson, J. (2018). *SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing.* EMNLP 2018. [arXiv:1808.06226](https://arxiv.org/abs/1808.06226) — the library implementing both BPE and Unigram LM; used by T5, Llama 1/2, and many others.

- Wang, B., Ma, S., et al. (2024). *Byte Latent Transformer: Patches Scale Better Than Tokens.* [arXiv:2412.09871](https://arxiv.org/abs/2412.09871) — Meta's tokenizer-free transformer architecture; the most significant challenge to BPE in recent years.

- Xue, L., Barua, A., et al. (2022). *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models.* TACL. [arXiv:2105.13626](https://arxiv.org/abs/2105.13626) — byte-level models and their trade-offs.

- Karpathy, A. (2023). *Let's build the GPT Tokenizer.* YouTube. [https://www.youtube.com/watch?v=zduSFxRajkE](https://www.youtube.com/watch?v=zduSFxRajkE) — 2-hour walkthrough of BPE from scratch; the best hands-on tutorial available.

- OpenAI tiktoken repository. [https://github.com/openai/tiktoken](https://github.com/openai/tiktoken) — production-grade Rust/Python BPE tokenizer; source of `cl100k_base` and `o200k_base`.

- HuggingFace tokenizers documentation. [https://huggingface.co/docs/tokenizers](https://huggingface.co/docs/tokenizers) — fast Rust-backed tokenizers; covers BPE, WordPiece, Unigram, and custom vocabularies.

---

## Related Topics

- [4.4 The Transformer Block & miniGPT](04-transformer-block-minigpt.md) — the architecture that consumes token sequences; understanding tokenization connects directly to how embeddings and positional encodings work
- [4.7 Model Families: GPT, Llama, Mistral, Gemini](07-model-families.md) — each model family uses a different tokenizer; this chapter gives you the foundation to understand the differences
- [Part 6: Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — practical applications including RAG, agents, and prompt engineering all require token budgeting
- [Part 7: Production LLMOps](../part-7-production-llmops/README.md) — cost tracking, context management, and observability in production LLM systems

---

*Section 4.5 · Part 4: Transformers & LLMs · AI Engineer Course*
