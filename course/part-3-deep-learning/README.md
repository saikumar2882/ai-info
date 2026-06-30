# Part 3 — Deep Learning Foundations

> [← Course home](../../README.md)

Deep learning stacks simple, differentiable building blocks into very expressive functions trained by gradient descent. This Part takes you from a single artificial neuron — the atom of all modern AI — through convolutional networks, recurrent networks with LSTM gating, and the generative models (VAEs, GANs, diffusion) powering today's image and video systems. It closes with a hands-on capstone that trains a CNN on CIFAR-10 and builds the character-level MLP language model that is the direct on-ramp to the Transformer in Part 4.

Every section is designed to be **rigorous and self-contained**: full mathematical derivations (the neuron equation, the complete backprop algorithm with a worked numeric example, all six LSTM gate equations, the DDPM training objective), runnable PyTorch code, training diagnostics, and up-to-date connections to the 2024–2026 frontier.

---

## Topics

| File | Section | Description |
|---|---|---|
| [01-neurons-mlps.md](01-neurons-mlps.md) | §3.1 | The artificial neuron, MLP layer equations, all activation functions (ReLU, GELU, SiLU, SwiGLU, Sigmoid, Tanh), Universal Approximation Theorem, the FFN block inside Transformers |
| [02-backpropagation.md](02-backpropagation.md) | §3.2 | Chain rule, the delta recurrence, fully worked numeric backprop on a 2-layer net, PyTorch autograd, vanishing/exploding gradients and their fixes |
| [03-training-dynamics.md](03-training-dynamics.md) | §3.3 | Weight initialization (He, Xavier), BatchNorm, LayerNorm, RMSNorm, Dropout, AdamW, warmup + cosine LR schedule, gradient clipping, training diagnostics |
| [04-cnns.md](04-cnns.md) | §3.4 | 2D convolution math, output size formula, pooling, receptive fields, LeNet → AlexNet → VGG → ResNet lineage, residual blocks, transfer learning |
| [05-rnns-lstms-grus.md](05-rnns-lstms-grus.md) | §3.5 | RNN unrolling, BPTT, full LSTM gate equations, GRU equations, seq2seq, why Transformers superseded RNNs, Mamba/SSM revival |
| [06-generative-models.md](06-generative-models.md) | §3.6 | Autoencoders, VAE + ELBO + reparameterization trick, GAN minimax, DDPM forward/reverse process, latent diffusion, classifier-free guidance, DiT |
| [99-project.md](99-project.md) | Project | Part A: train a ResNet-style CNN on CIFAR-10 (target >90% val acc); Part B: build bigram → MLP language model over Shakespeare (direct on-ramp to GPT) |

---

## Key Concepts Map

```
Neuron (§3.1)
  └─► MLP / FFN block (in every Transformer)
        └─► Backpropagation (§3.2)
              └─► Training Dynamics (§3.3)
                    ├─► CNN (§3.4) ──► ResNet skip = Transformer residual
                    ├─► RNN/LSTM/GRU (§3.5) ──► why attention was invented
                    └─► VAE / GAN / Diffusion (§3.6) ──► DiT / Latent Diffusion
```

---

## Improvement Themes (woven throughout)

- **Training stability and diagnosis** — how to read loss curves, detect dead ReLUs, fix NaN gradients, and diagnose overfitting. See §3.3 and the project.
- **Regularization** — dropout, weight decay, BatchNorm as implicit regularizer, data augmentation. See §3.3, §3.4.
- **Transfer learning and fine-tuning** — pretrained CNNs, LoRA as MLP weight surgery. See §3.4, §3.1.
- **Connection to Transformers** — residual connections (ResNet → Transformer), LayerNorm/RMSNorm, the FFN sub-block, positional encoding, attention as the fix for RNN limitations. See §3.1, §3.4, §3.5.

---

## Prerequisites

- [Part 1 — Foundations](../part-1-foundations/README.md): probability, linear algebra, gradient descent.
- [Part 2 — Classical ML](../part-2-classical-ml/README.md): logistic regression (a single neuron), optimization basics.

## What Comes Next

- [Part 4 — Transformers & LLMs](../part-4-transformers-llms/README.md): self-attention, the full Transformer architecture, GPT, BERT — building directly on the MLP LM from the Part 3 project.
- [Part 5 — Training & Alignment](../part-5-training-alignment/README.md): large-scale distributed training of the models introduced here.
- [Part 9 — Visual Deep Dives](../part-9-visual-deep-dives/README.md): animated architecture diagrams for CNNs and Transformers.
