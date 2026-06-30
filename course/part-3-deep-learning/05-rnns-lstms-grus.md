# 3.5 RNNs, LSTMs, and GRUs

> [← Part 3 index](README.md) · [Course home](../../README.md)

**TL;DR.** Recurrent Neural Networks (RNNs) process sequences by maintaining a hidden state that compresses history — elegant in theory, broken in practice for long sequences due to vanishing/exploding gradients. LSTMs and GRUs added gating mechanisms that solved this for medium-length sequences (up to ~500 tokens), enabling the first wave of practical NLP. They were superseded by Transformers (2017) because Transformers parallelize across the sequence during training and handle arbitrary-length dependencies in one attention step. Understanding why RNNs fail is exactly what motivates the Transformer's design; and state-space models (Mamba, RWKV) are reviving efficient recurrence for very long contexts as of 2024–2026.

---

## Definition

A **Recurrent Neural Network (RNN)** processes a sequence $(\mathbf{x}_1, \mathbf{x}_2, \ldots, \mathbf{x}_T)$ step by step, updating a **hidden state** $\mathbf{h}_t \in \mathbb{R}^d$ at each step:

$$\mathbf{h}_t = \phi\!\left(W_h \mathbf{h}_{t-1} + W_x \mathbf{x}_t + \mathbf{b}\right), \quad \mathbf{h}_0 = \mathbf{0}$$

The same weights $(W_h, W_x, \mathbf{b})$ are reused at every step — **parameter sharing across time**, analogous to how CNNs share parameters across space.

An **LSTM (Long Short-Term Memory)** (Hochreiter & Schmidhuber 1997) extends the vanilla RNN with a separate **cell state** $\mathbf{c}_t$ and three learnable gates (forget, input, output) that control information flow, enabling gradients to propagate over much longer sequences.

A **GRU (Gated Recurrent Unit)** (Cho et al. 2014) is a simplified LSTM with two gates (reset, update) that merges the cell state and hidden state.

---

## Intuition

**The hidden state as a compressed memory.** An RNN reads a sentence left to right; at each word it updates its "mental state" $\mathbf{h}_t$. After the full sentence, $\mathbf{h}_T$ is a fixed-size summary of everything read. The challenge: a fixed-size vector must compress arbitrarily long histories.

**Why vanilla RNNs fail.** Over $T$ steps the gradient of the loss with respect to $\mathbf{h}_1$ involves the product $\prod_{t=2}^T W_h^\top \cdot \phi'(\mathbf{z}_t)$ — a $T$-fold matrix power. If the spectral radius of $W_h$ is < 1, this product vanishes exponentially; if > 1, it explodes. For $T = 100$, this is $10^{\pm n}$ — catastrophic.

**LSTMs: the cell state as a memory highway.** The key insight: add a separate cell state $\mathbf{c}_t$ that is updated by **addition** (not multiplication), creating a gradient highway analogous to ResNet's skip connection. Gates selectively allow information to flow in, persist, or be expelled.

**GRUs: LSTM without a separate memory cell.** GRUs merge $\mathbf{c}_t$ and $\mathbf{h}_t$ into a single state, controlled by two gates. Slightly fewer parameters, similar performance in practice, slightly easier to implement.

**Why Transformers won.** Even LSTMs struggle past ~500 tokens (gates can only hold so much). More critically, RNNs are inherently **sequential** — step $t$ depends on step $t-1$, so you cannot parallelize across time. On a GPU with thousands of cores, this is devastating for training speed. Transformers compute all token representations simultaneously.

---

## The Math

### 3.5.1 Vanilla RNN — Full Derivation

At step $t$:
$$\mathbf{z}_t = W_h \mathbf{h}_{t-1} + W_x \mathbf{x}_t + \mathbf{b}_h$$
$$\mathbf{h}_t = \tanh(\mathbf{z}_t)$$
$$\hat{\mathbf{y}}_t = W_y \mathbf{h}_t + \mathbf{b}_y \quad \text{(optional per-step output)}$$

Parameter sharing: same $W_h, W_x, W_y$ for all $t$. Total parameters: $d_h d_h + d_h d_x + d_h + d_y d_h + d_y$ — constant regardless of sequence length $T$.

### 3.5.2 Backpropagation Through Time (BPTT)

For a sequence loss $\mathcal{L} = \sum_t \mathcal{L}_t$, the gradient of the loss with respect to $W_h$ sums contributions from all time steps:

$$\frac{\partial \mathcal{L}}{\partial W_h} = \sum_{t=1}^T \frac{\partial \mathcal{L}_t}{\partial W_h}$$

Each term requires propagating backward through time to step 1:

$$\frac{\partial \mathcal{L}_t}{\partial W_h} = \sum_{k=1}^t \frac{\partial \mathcal{L}_t}{\partial \mathbf{h}_t} \left(\prod_{j=k+1}^t \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}}\right) \frac{\partial \mathbf{h}_k}{\partial W_h}$$

The Jacobian of $\mathbf{h}_j$ with respect to $\mathbf{h}_{j-1}$:

$$\frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}} = \text{diag}(\tanh'(\mathbf{z}_j)) \cdot W_h$$

So the product $\prod_{j=k+1}^t \frac{\partial \mathbf{h}_j}{\partial \mathbf{h}_{j-1}}$ involves $t-k$ matrix multiplications. Since $|\tanh'(z)| \leq 1$, for large $t-k$ this product vanishes exponentially if the singular values of $W_h$ are $< 1$.

**Truncated BPTT:** in practice, backpropagate only $K$ steps back (typical $K = 20$–$50$) and treat $\mathbf{h}_{t-K}$ as constant. Reduces memory and avoids the worst vanishing gradient cases.

### 3.5.3 LSTM — Complete Gate Equations

The LSTM cell at time step $t$ (all sigmoid/tanh applied elementwise; $[\mathbf{h}_{t-1}, \mathbf{x}_t]$ denotes concatenation):

**Forget gate** — how much of the old cell state to keep:
$$\mathbf{f}_t = \sigma\!\left(W_f [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f\right)$$

**Input gate** — how much of the new candidate to incorporate:
$$\mathbf{i}_t = \sigma\!\left(W_i [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i\right)$$

**Candidate cell state** — new information:
$$\tilde{\mathbf{c}}_t = \tanh\!\left(W_c [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_c\right)$$

**Cell state update** — additive update (the gradient highway):
$$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$

**Output gate** — what to expose as the hidden state:
$$\mathbf{o}_t = \sigma\!\left(W_o [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o\right)$$

**Hidden state output:**
$$\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$$

**Why the cell state $\mathbf{c}_t$ solves vanishing gradients:**

$$\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \mathbf{f}_t$$

The gradient of $\mathbf{c}_t$ with respect to $\mathbf{c}_{t-k}$ is $\prod_{j=t-k+1}^{t} \mathbf{f}_j$ (elementwise product of forget gates). Since $\mathbf{f}_j \in (0, 1)$ is learned, the network learns to keep the forget gates near 1 for information it wants to remember — allowing gradients to persist over hundreds of steps. Compare to the vanilla RNN where the product involves $W_h$, which cannot be reliably controlled.

**LSTM parameter count:** Four weight matrices of shape $[d_h, d_h + d_x]$ plus four bias vectors → $4 \times d_h(d_h + d_x) + 4 d_h = 4 d_h(d_h + d_x + 1)$.

For $d_h = 256, d_x = 64$: $4 \times 256 \times (256 + 64 + 1) = 4 \times 256 \times 321 = 328{,}704$ parameters.

### 3.5.4 GRU — Complete Gate Equations

The GRU (Cho et al. 2014) uses two gates:

**Reset gate** — how much past hidden state to use in computing the candidate:
$$\mathbf{r}_t = \sigma\!\left(W_r [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_r\right)$$

**Update gate** — how much to blend old and new hidden state:
$$\mathbf{z}_t = \sigma\!\left(W_z [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_z\right)$$

**Candidate hidden state:**
$$\tilde{\mathbf{h}}_t = \tanh\!\left(W_h [\mathbf{r}_t \odot \mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_h\right)$$

**Hidden state update:**
$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

Note: $\mathbf{z}_t$ being the update gate means $\mathbf{z}_t \approx 0$ → "copy" past, $\mathbf{z}_t \approx 1$ → "write" new.

**GRU parameter count:** $3 \times d_h(d_h + d_x) + 3 d_h$ — 25% fewer parameters than LSTM (3 matrices vs 4).

### 3.5.5 LSTM vs GRU vs Vanilla RNN Comparison

| Property | Vanilla RNN | LSTM | GRU |
|---|---|---|---|
| Gates | None | 3 (forget, input, output) | 2 (reset, update) |
| Cell state | No (only $\mathbf{h}$) | Yes ($\mathbf{c}_t$ and $\mathbf{h}_t$) | No (merged) |
| Vanishing gradients | Severe | Largely solved | Largely solved |
| Parameters (same $d$) | $d^2 + d \cdot d_x$ | $4d(d+d_x)$ | $3d(d+d_x)$ |
| Long-range deps | Poor (>10 steps) | Good (~200–500 steps) | Good (~200–500 steps) |
| Parallelism | Sequential | Sequential | Sequential |
| Relative speed | Fastest | Slowest | Middle |
| Best use cases | Toy tasks | Sequence labeling, LM | Similar to LSTM |

### 3.5.6 Bidirectional and Stacked RNNs

**Bidirectional RNN:** run one RNN forward ($\overrightarrow{\mathbf{h}}_t$) and one backward ($\overleftarrow{\mathbf{h}}_t$); concatenate: $\mathbf{h}_t = [\overrightarrow{\mathbf{h}}_t; \overleftarrow{\mathbf{h}}_t]$. Used in BERT's predecessor models (ELMo), encoder-side NLP.

**Stacked RNNs:** the output sequence of one RNN is the input to the next. Used in seq2seq models (Sutskever et al. 2014), machine translation before Transformers.

---

## Code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────
# 1. Vanilla RNN from scratch (no nn.RNN)
# ─────────────────────────────────────────────
class VanillaRNN(nn.Module):
    """
    Vanilla RNN cell.
    h_t = tanh(W_h h_{t-1} + W_x x_t + b)
    """
    def __init__(self, d_x: int, d_h: int, d_y: int):
        super().__init__()
        self.d_h = d_h
        self.W_h = nn.Linear(d_h, d_h, bias=False)
        self.W_x = nn.Linear(d_x, d_h, bias=True)
        self.W_y = nn.Linear(d_h, d_y)

    def forward(self, x: torch.Tensor):
        """x: (batch, seq_len, d_x)"""
        B, T, _ = x.shape
        h = torch.zeros(B, self.d_h, device=x.device)
        outputs = []
        for t in range(T):
            h = torch.tanh(self.W_h(h) + self.W_x(x[:, t, :]))
            outputs.append(self.W_y(h))             # per-step output
        return torch.stack(outputs, dim=1), h        # (B, T, d_y), (B, d_h)

rnn_manual = VanillaRNN(d_x=16, d_h=32, d_y=8)
x_seq = torch.randn(4, 10, 16)    # (batch=4, seq_len=10, features=16)
out, h_final = rnn_manual(x_seq)
print(f"VanillaRNN: output={out.shape}, h_final={h_final.shape}")


# ─────────────────────────────────────────────
# 2. LSTM from scratch (all 6 equations)
# ─────────────────────────────────────────────
class LSTMCell(nn.Module):
    """
    LSTM cell implementing all 6 equations explicitly.
    Useful for understanding and custom modifications.
    """
    def __init__(self, d_x: int, d_h: int):
        super().__init__()
        self.d_h = d_h
        # Concatenate all 4 gates into one matrix for efficiency
        # W_combined: [d_h + d_x] -> [4 * d_h]  (f, i, g/~c, o)
        self.W_combined = nn.Linear(d_h + d_x, 4 * d_h)

    def forward(self, x_t, h_prev, c_prev):
        """
        x_t:    (B, d_x)
        h_prev: (B, d_h)
        c_prev: (B, d_h)
        Returns: h_t (B, d_h), c_t (B, d_h)
        """
        combined = torch.cat([h_prev, x_t], dim=-1)   # (B, d_h + d_x)
        gates = self.W_combined(combined)               # (B, 4 * d_h)

        # Split into 4 chunks
        f, i, g, o = gates.chunk(4, dim=-1)

        f = torch.sigmoid(f)                    # forget gate
        i = torch.sigmoid(i)                    # input gate
        g = torch.tanh(g)                       # candidate cell (also called ~c)
        o = torch.sigmoid(o)                    # output gate

        c_t = f * c_prev + i * g               # cell state: additive update = gradient highway
        h_t = o * torch.tanh(c_t)              # hidden state

        return h_t, c_t


class LSTM(nn.Module):
    """Single-layer LSTM over a full sequence."""
    def __init__(self, d_x: int, d_h: int):
        super().__init__()
        self.d_h = d_h
        self.cell = LSTMCell(d_x, d_h)

    def forward(self, x: torch.Tensor):
        """x: (B, T, d_x)"""
        B, T, _ = x.shape
        h = torch.zeros(B, self.d_h, device=x.device)
        c = torch.zeros(B, self.d_h, device=x.device)
        hiddens = []
        for t in range(T):
            h, c = self.cell(x[:, t, :], h, c)
            hiddens.append(h)
        return torch.stack(hiddens, dim=1), (h, c)  # (B, T, d_h), final states

lstm_manual = LSTM(d_x=16, d_h=32)
out_lstm, (h_n, c_n) = lstm_manual(x_seq)
print(f"Manual LSTM: output={out_lstm.shape}, h_n={h_n.shape}, c_n={c_n.shape}")


# ─────────────────────────────────────────────
# 3. GRU from scratch (all 3 equations)
# ─────────────────────────────────────────────
class GRUCell(nn.Module):
    """GRU cell implementing all 3 equations."""
    def __init__(self, d_x: int, d_h: int):
        super().__init__()
        self.d_h = d_h
        # Reset and update gates share [h_{t-1}, x_t] input
        self.W_rz = nn.Linear(d_h + d_x, 2 * d_h)   # r and z together
        # Candidate uses reset gate on h_{t-1}
        self.W_h  = nn.Linear(d_h, d_h, bias=False)
        self.W_x  = nn.Linear(d_x, d_h)

    def forward(self, x_t, h_prev):
        combined = torch.cat([h_prev, x_t], dim=-1)
        rz = self.W_rz(combined)
        r, z = rz.chunk(2, dim=-1)
        r = torch.sigmoid(r)   # reset gate
        z = torch.sigmoid(z)   # update gate

        # Candidate: reset gate modulates how much past h to use
        h_cand = torch.tanh(self.W_h(r * h_prev) + self.W_x(x_t))

        # Interpolate between old and new
        h_t = (1 - z) * h_prev + z * h_cand
        return h_t


class GRU(nn.Module):
    def __init__(self, d_x, d_h):
        super().__init__()
        self.d_h = d_h
        self.cell = GRUCell(d_x, d_h)

    def forward(self, x):
        B, T, _ = x.shape
        h = torch.zeros(B, self.d_h, device=x.device)
        hiddens = []
        for t in range(T):
            h = self.cell(x[:, t, :], h)
            hiddens.append(h)
        return torch.stack(hiddens, dim=1), h

gru_manual = GRU(d_x=16, d_h=32)
out_gru, h_gru = gru_manual(x_seq)
print(f"Manual GRU: output={out_gru.shape}, h_final={h_gru.shape}")


# ─────────────────────────────────────────────
# 4. PyTorch built-in LSTM / GRU (production)
# ─────────────────────────────────────────────
lstm_pt = nn.LSTM(input_size=16, hidden_size=64, num_layers=2,
                  batch_first=True, bidirectional=False, dropout=0.1)
gru_pt  = nn.GRU( input_size=16, hidden_size=64, num_layers=2,
                  batch_first=True, dropout=0.1)

x_long = torch.randn(4, 50, 16)   # seq_len=50
out_l, (h_l, c_l) = lstm_pt(x_long)
out_g, h_g         = gru_pt(x_long)
print(f"\nPyTorch LSTM: output={out_l.shape}, h={h_l.shape}, c={c_l.shape}")
print(f"PyTorch GRU:  output={out_g.shape}, h={h_g.shape}")
# Note: h shape is (num_layers * num_directions, batch, hidden_size)


# ─────────────────────────────────────────────
# 5. Seq2Seq architecture (encoder-decoder)
# ─────────────────────────────────────────────
class Seq2SeqEncoder(nn.Module):
    def __init__(self, vocab_size, d_embed, d_h, n_layers=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_embed, padding_idx=0)
        self.lstm  = nn.LSTM(d_embed, d_h, n_layers, batch_first=True,
                             bidirectional=True, dropout=dropout)
        self.proj  = nn.Linear(2 * d_h, d_h)   # bidirectional: 2*d_h -> d_h

    def forward(self, src):
        emb = self.embed(src)                    # (B, T, d_embed)
        out, (h, c) = self.lstm(emb)             # out: (B, T, 2*d_h)
        # Mean pool all encoder states as context
        context = self.proj(out.mean(dim=1))     # (B, d_h)
        return out, context


class Seq2SeqDecoder(nn.Module):
    def __init__(self, vocab_size, d_embed, d_h, n_layers=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_embed)
        self.lstm  = nn.LSTM(d_embed + d_h, d_h, n_layers,   # input = embed + context
                             batch_first=True, dropout=dropout)
        self.out   = nn.Linear(d_h, vocab_size)

    def forward(self, tgt, context, h=None, c=None):
        emb = self.embed(tgt)                              # (B, T, d_embed)
        ctx = context.unsqueeze(1).expand(-1, emb.size(1), -1)  # (B, T, d_h)
        inp = torch.cat([emb, ctx], dim=-1)                # (B, T, d_embed + d_h)
        out, (h, c) = self.lstm(inp, (h, c) if h is not None else None)
        logits = self.out(out)                             # (B, T, vocab_size)
        return logits, (h, c)

enc = Seq2SeqEncoder(vocab_size=1000, d_embed=64, d_h=128)
dec = Seq2SeqDecoder(vocab_size=1000, d_embed=64, d_h=128)
src = torch.randint(1, 1000, (4, 20))   # (B=4, src_len=20)
tgt = torch.randint(1, 1000, (4, 15))   # (B=4, tgt_len=15)
_, context = enc(src)
logits, _ = dec(tgt, context)
print(f"\nSeq2Seq logits: {logits.shape}")   # (4, 15, 1000)


# ─────────────────────────────────────────────
# 6. Vanishing gradient demonstration in RNNs
# ─────────────────────────────────────────────
def rnn_gradient_over_time(seq_len=50):
    """Show how gradients vanish in vanilla RNN vs LSTM."""
    d_h, d_x = 32, 16

    # Vanilla RNN
    rnn = nn.RNN(d_x, d_h, batch_first=True)
    x5 = torch.randn(1, seq_len, d_x, requires_grad=True)
    out5, _ = rnn(x5)
    out5[:, -1, :].sum().backward()   # loss at last step
    rnn_grad_norm = x5.grad.norm(dim=-1).squeeze()   # (seq_len,)

    # LSTM
    lstm5 = nn.LSTM(d_x, d_h, batch_first=True)
    x6 = torch.randn(1, seq_len, d_x, requires_grad=True)
    out6, _ = lstm5(x6)
    out6[:, -1, :].sum().backward()
    lstm_grad_norm = x6.grad.norm(dim=-1).squeeze()

    print(f"\nGradient norms at early positions (higher=better signal):")
    print(f"  RNN  first step: {rnn_grad_norm[0]:.2e}, last: {rnn_grad_norm[-1]:.2e}")
    print(f"  LSTM first step: {lstm_grad_norm[0]:.2e}, last: {lstm_grad_norm[-1]:.2e}")
    # RNN first step ≈ 1e-12 (vanished); LSTM first step ≈ similar to last step

rnn_gradient_over_time(seq_len=50)
```

---

## Diagrams

LSTM cell with all gates:

![LSTM cell gates diagram](../../assets/rnn_lstm.svg)

Detailed LSTM gate flow:

![LSTM gate equations](../../assets/part3-lstm-gates.svg)

---

## Best Practices & How to Improve

### When to still use RNNs/LSTMs (2024–2026)
- **Streaming inference / online learning:** RNNs process one token at a time — useful when you cannot buffer the full sequence (real-time audio, sensor streams).
- **Very long sequences with memory-constrained inference:** $O(1)$ memory per step vs. $O(n)$ for attention.
- **Edge deployment:** small LSTM models run well on microcontrollers where Transformers are too large.
- **Structured prediction baselines:** CRF over LSTM features is still a competitive baseline for NER on small datasets.

### Training stability for RNNs
- **Always use gradient clipping** (max_norm=5.0 for RNNs — more lenient than Transformers since exploding gradients are more common).
- **Orthogonal initialization for $W_h$**: $W_h$ initialized as a random orthogonal matrix keeps singular values = 1, preventing gradient explosion at init.
- **Forget gate bias = 1.0**: initializing the forget gate bias to 1 ensures the LSTM starts by remembering everything, then learns what to forget. Common best practice.
- **Zoneout** (Krueger et al. 2016): randomly prevent hidden states from being updated (LSTM version of dropout) — better than standard dropout for RNNs.

```python
# Orthogonal init for RNN weight matrix
def init_rnn_weights(rnn):
    for name, param in rnn.named_parameters():
        if 'weight_hh' in name:          # hidden-to-hidden weight
            nn.init.orthogonal_(param)
        elif 'weight_ih' in name:
            nn.init.xavier_uniform_(param)
        elif 'bias' in name:
            nn.init.zeros_(param)
            # Set forget gate bias to 1.0 (bias layout: [f, i, g, o])
            n = param.size(0)
            param.data[n//4:n//2].fill_(1.0)   # forget gate is second quarter

lstm_init = nn.LSTM(16, 32, batch_first=True)
init_rnn_weights(lstm_init)
```

### Connecting to Transformers
The limitations of RNNs directly motivate every design decision in the Transformer:
- **Sequential → Parallel:** attention computes all positions simultaneously via matrix operations.
- **Fixed hidden state → Full attention:** instead of compressing all history into $\mathbf{h}_t$, attention computes pairwise similarity between all tokens.
- **Gating → Normalization + Residual:** LayerNorm + residual replace the role of gates in controlling information flow.
- **LSTM cell state highway → Residual stream:** the additive update $\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \ldots$ is a sequence-level analog of the Transformer's additive residual stream.

### State-space models (the 2024–2026 RNN revival)
**Mamba** (Gu & Dao 2023) achieves competitive quality with Transformers while processing sequences in $O(N)$ time using a **selective state-space model**: a structured recurrence (HiPPO-inspired) with input-dependent transitions. Key properties:
- Trains as efficiently as Transformers (parallelizable via hardware-aware scan algorithms).
- Infers in $O(1)$ per step.
- Handles sequences of 100K+ tokens that Transformers cannot.

**RWKV** (Peng et al. 2023): Transformer architecture where attention is reformulated as a linear RNN — combines Transformer training with RNN inference.

---

## Common Pitfalls & Debugging

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss diverges early | Exploding gradients in RNN | Gradient clipping (max_norm=5); orthogonal $W_h$ init |
| Model doesn't capture long-range deps | Vanishing gradients in vanilla RNN | Switch to LSTM/GRU |
| LSTM hidden state identical across all inputs | Saturated tanh in cell state | Reduce initialization scale; check data normalization |
| Slow training on GPU | Sequential computation, not parallel | Cannot be fully fixed for RNNs; use PyTorch's CuDNN LSTM (fastest option); or switch to Transformer |
| Different results between training and eval | Dropout active at eval | `model.eval()` before inference |
| High memory during BPTT | Long sequence, not truncating | Use truncated BPTT; `detach()` hidden state between chunks |
| batch_first confusion | PyTorch LSTM expects (seq, batch, d) unless batch_first=True | Always set `batch_first=True` and verify with print shapes |

**Truncated BPTT implementation:**
```python
def train_rnn_truncated_bptt(model, optimizer, x, y, chunk_size=50):
    """Process a long sequence in chunks, detaching the hidden state between chunks."""
    T = x.size(1)
    h = None   # will be initialized inside model
    total_loss = 0.0
    for start in range(0, T, chunk_size):
        x_chunk = x[:, start:start+chunk_size, :]
        y_chunk = y[:, start:start+chunk_size]
        logits, h = model(x_chunk, h)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               y_chunk.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        h = h.detach()    # detach: don't backprop into previous chunk
        total_loss += loss.item()
    return total_loss
```

---

## 2026 State of the Art

*Snapshot: mid-2026.*

- **LSTMs and GRUs are no longer used for new NLP tasks** at scale — all state-of-the-art language models are Transformer-based.
- **Mamba and RWKV** represent the frontier of efficient recurrence research. Mamba-3 and Jamba (Mamba + Transformer hybrid) show competitive perplexity with significantly faster long-context inference.
- **Structured State Space Models (S4, S5, H3)** — the theoretical backbone of Mamba — provide a principled framework for long-range sequence modeling with $O(N \log N)$ training.
- **RetNet and xLSTM** (2024) attempt to recombine LSTM-style recurrence with modern Transformer design. xLSTM (Beck et al. 2024, from Hochreiter's group) scales matrix-valued cell states and reports competitive results with Transformers on language modeling benchmarks.
- **Audio and time-series:** LSTMs remain competitive for short-context streaming tasks (speech recognition endpointing, sensor anomaly detection), though Conformer (CNN + Transformer) and recent SSM-based models are pushing them out.

---

## Hands-On Exercise

1. **LSTM from scratch:** Implement the 6-equation LSTM cell in NumPy (no PyTorch). Run it on a simple sequence (e.g., counting brackets — a classic long-range dependency task). Verify gradient flow by checking that gradients at time step 1 are non-negligible after backprop.

2. **Gradient comparison:** Use the `rnn_gradient_over_time` function above on sequences of length 20, 50, and 100. Plot gradient norms per time step for vanilla RNN vs. LSTM vs. GRU. At what sequence length do vanishing gradients become severe for each architecture?

3. **Character-level language model:** Build a character-level LSTM LM on a small text corpus (Shakespeare, ~1MB). Train to minimize cross-entropy on next-character prediction. Sample from the model. Then replace the LSTM with a 2-layer Transformer (use PyTorch's `nn.TransformerEncoderLayer`) and compare quality and training speed. This is Karpathy's nanoGPT path.

---

## Further Reading

- Elman, J. (1990) — *Finding Structure in Time* — original RNN paper. Cognitive Science.
- Hochreiter, S. & Schmidhuber, J. (1997) — *Long Short-Term Memory*. Neural Computation, 9(8).
- Cho, K., et al. (2014) — *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation* (GRU). arXiv:1406.1078.
- Sutskever, I., Vinyals, O., Le, Q. (2014) — *Sequence to Sequence Learning with Neural Networks* (seq2seq). NeurIPS. arXiv:1409.3215.
- Pascanu, R., Mikolov, T., Bengio, Y. (2013) — *On the difficulty of training recurrent neural networks*. arXiv:1211.5063.
- Olah, C. (2015) — *Understanding LSTM Networks*. colah.github.io/posts/2015-08-Understanding-LSTMs. (The definitive visual explanation.)
- Gu, A. & Dao, T. (2023) — *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. arXiv:2312.00752.
- Beck, M., et al. (2024) — *xLSTM: Extended Long Short-Term Memory*. arXiv:2405.04517.
- Peng, B., et al. (2023) — *RWKV: Reinventing RNNs for the Transformer Era*. arXiv:2305.13048.

---

## Related Topics

- [Neurons & MLPs](01-neurons-mlps.md) — each RNN step applies an MLP
- [Backpropagation](02-backpropagation.md) — BPTT is backprop unrolled through time
- [Training Dynamics](03-training-dynamics.md) — gradient clipping is especially critical for RNNs
- [Transformers & LLMs](../part-4-transformers-llms/README.md) — attention was invented as the solution to RNN limitations
- [Generative Models](06-generative-models.md) — RNNs were early sequence generative models; now superseded by diffusion/Transformers
