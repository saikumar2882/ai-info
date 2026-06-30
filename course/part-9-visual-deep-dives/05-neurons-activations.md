# 9.5 Neurons, Nodes & Activation Functions

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** The atomic unit of every neural network — including the FFN inside a Transformer — is the **neuron** (a "node"): it computes a weighted sum of inputs plus a bias, then applies a non-linear activation.

![neuron_activations diagram](../../assets/neuron_activations.svg)

*Figure 9.5 — A neuron computes a weighted sum of its inputs plus a bias, then applies a non-linear activation. Right: common activation shapes.*

- **What a neuron computes:** $a = \varphi\!\left(\sum_i w_i x_i + b\right)$ — multiply each input by a learned **weight**, add them up, add a **bias**, then apply an **activation** $\varphi$. A layer is just many neurons in parallel; a network is layers stacked (see [§3.1](../part-3-deep-learning/01-neurons-mlps.md)).
- **Why the activation is essential:** without a non-linearity, stacking layers collapses to a single linear map (no added power). The non-linearity is what lets networks approximate complex functions.
- **The common activations** (right side of the figure):
  - **ReLU** $\max(0,x)$ — cheap, avoids vanishing gradients, the default for many nets.
  - **GELU / SiLU(Swish)** — smooth variants; standard *inside Transformers* (often as **SwiGLU**, [§4.6](../part-4-transformers-llms/06-modern-architectural-improvements.md)).
  - **Sigmoid / Tanh** — squash to $(0,1)$/$(-1,1)$; mostly used now for **gates** (LSTM, [§9.7](07-rnns-lstms-at-a-glance.md)) and binary outputs, not hidden layers (they saturate → vanishing gradients).

Training adjusts the weights/biases of every neuron via [backpropagation (§3.2)](../part-3-deep-learning/02-backpropagation.md) so the whole network minimizes the loss.

## Go deeper
- Neurons, MLPs and the universal approximation idea: [§3.1 Neurons & MLPs](../part-3-deep-learning/01-neurons-mlps.md)
- How weights are learned: [§3.2 Backpropagation](../part-3-deep-learning/02-backpropagation.md)

## Related Topics
[Inside the Transformer](03-inside-the-transformer.md) · [Neurons & MLPs](../part-3-deep-learning/01-neurons-mlps.md) · [Backpropagation](../part-3-deep-learning/02-backpropagation.md)
