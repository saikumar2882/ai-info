# 9.7 RNNs & LSTMs at a Glance

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** Before attention, sequences were modeled with **recurrence**: a hidden state passed forward through time. RNNs forget long-range information; LSTMs/GRUs add gates to remember longer; Transformers replaced both by processing all positions in parallel.

![rnn_lstm diagram](../../assets/rnn_lstm.svg)

*Figure 9.7 — Top: an RNN passes a hidden state forward through time. Bottom: an LSTM cell uses forget/input/output gates and a cell-state "highway" to remember longer.*

- **RNN:** maintains a **hidden state** $h_t$ updated at each step from the previous state and the current input. Elegant, but it must run **strictly in order** (can't parallelize across time) and **forgets long-range** information as gradients vanish over many steps.
- **LSTM / GRU:** add **gates** (sigmoid "valves") and a **cell-state highway** so information and gradients can persist across many time steps — fixing much of the vanishing-gradient problem and enabling longer memory.
- **Why attention replaced them:** Transformers process all positions **in parallel** (fast on GPUs) and connect any two positions in **one step** (no long-range decay), so they train faster and model long contexts better ([§3.5](../part-3-deep-learning/05-rnns-lstms-grus.md), [§4.1](../part-4-transformers-llms/01-self-attention.md)). *(State-space models like Mamba, [§4.8](../part-4-transformers-llms/08-state-space-models-mamba.md), are now reviving efficient linear-time recurrence.)*

## Go deeper
- BPTT, full gate equations, and why attention won: [§3.5 RNNs, LSTMs & GRUs](../part-3-deep-learning/05-rnns-lstms-grus.md)
- The linear-time recurrence comeback: [§4.8 State-Space Models (Mamba)](../part-4-transformers-llms/08-state-space-models-mamba.md)

## Related Topics
[RNNs/LSTMs (full)](../part-3-deep-learning/05-rnns-lstms-grus.md) · [Self-Attention](../part-4-transformers-llms/01-self-attention.md)
