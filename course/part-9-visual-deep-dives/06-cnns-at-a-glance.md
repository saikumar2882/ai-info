# 9.6 CNNs at a Glance

> [← Part 9 index](README.md) · [Course home](../README.md)

**TL;DR.** **Convolutional Neural Networks** are the classic architecture for images (and the lineage behind Vision Transformers and the vision encoders in multimodal models, [§8.3](../part-8-safety-frontier/03-multimodal-models.md)). They detect local patterns with shared filters, downsample with pooling, and build edges → shapes → objects with depth.

![cnn diagram](../../assets/cnn.svg)

*Figure 9.6 — Convolutions detect local patterns; pooling downsamples; repeated layers build edges → shapes → objects; dense layers + softmax classify.*

- **Convolution:** slide a small learnable **filter** across the image; the same filter is reused everywhere (**parameter sharing** + **translation invariance**) — far fewer parameters than a dense net.
- **Pooling:** downsample (e.g., max-pool) for efficiency and robustness to small shifts.
- **Depth builds abstraction:** early layers detect edges/textures; deeper layers compose them into shapes and objects.
- **Head:** flatten the final feature maps → dense layers → **softmax** over classes.

Key models to know: **ResNet** (residual connections that made very deep nets trainable — the same idea Transformers use), EfficientNet, and **ViT** (applies a Transformer to image patches). Full conv math is in [§3.4](../part-3-deep-learning/04-cnns.md).

## Go deeper
- Convolution arithmetic, pooling, and the LeNet→ResNet lineage: [§3.4 CNNs](../part-3-deep-learning/04-cnns.md)
- How CNNs became vision encoders for multimodal models: [§8.3 Multimodal Models](../part-8-safety-frontier/03-multimodal-models.md)

## Related Topics
[CNNs (full)](../part-3-deep-learning/04-cnns.md) · [Generative Models](../part-3-deep-learning/06-generative-models.md)
