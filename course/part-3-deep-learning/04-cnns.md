# 3.4 Convolutional Neural Networks (CNNs)

> [← Part 3 index](README.md) · [Course home](../../README.md)

**TL;DR.** CNNs exploit two ideas that make deep learning tractable for images: **local connectivity** (a small kernel looks at a small patch) and **parameter sharing** (the same kernel is applied everywhere). The result: far fewer parameters than a fully-connected network, translation invariance, and a feature hierarchy from edges to objects. This section derives the convolution operation fully (output size formula, arithmetic for padding and stride), covers every pooling type, traces the lineage from LeNet through AlexNet/VGG to ResNet (the key architectural insight that enabled 100+ layer networks), and connects CNNs directly to Transformers via the Vision Transformer (ViT) and the ubiquitous residual connection.

---

## Definition

A **Convolutional Neural Network** is a neural network in which at least one layer performs a **discrete convolution** — a sliding dot-product of a learned filter (kernel) with an input feature map. CNN layers are characterized by:

- **Local receptive fields:** each output neuron depends only on a spatial neighborhood of the input.
- **Parameter sharing:** the same kernel weights are used at every spatial position.
- **Translation equivariance:** shifting the input shifts the feature map by the same amount; pooling + depth creates approximate invariance.

---

## Intuition

**Why not just use a fully-connected MLP for images?**

A $224 \times 224 \times 3$ image has $150{,}528$ input values. A fully-connected layer with $1{,}000$ hidden units would need $150{,}528 \times 1{,}000 = 150.5\text{M}$ parameters for just the first layer, almost all of which learn spatially redundant detectors. A cat-ear detector trained in the top-left corner provides no information about a cat ear in the bottom-right.

**CNNs fix this with three inductive biases:**
1. **Locality:** natural images have local structure — edges, textures, and shapes are defined by nearby pixels.
2. **Translation invariance:** a detector for "horizontal edge" is useful everywhere in the image, not just at one location.
3. **Hierarchy:** stacking conv layers builds features of increasing complexity and spatial scale — edges (layer 1) → textures (layer 2) → object parts (layer 3) → objects (layer 4+).

**Residual connections (ResNet)** solved the deeper problem: as networks got much deeper to capture more abstraction, gradients vanished. The skip connection $\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$ allows gradients to bypass layers entirely, enabling networks of 100–1000 layers.

---

## The Math

### 3.4.1 Discrete 2D Convolution

For input feature map $I \in \mathbb{R}^{H \times W}$ and kernel $K \in \mathbb{R}^{k \times k}$:

$$(I * K)_{i,j} = \sum_{m=0}^{k-1}\sum_{n=0}^{k-1} I_{i+m,\;j+n} \cdot K_{m,n}$$

**Note:** deep learning libraries use **cross-correlation**, not technically convolution (the kernel is not flipped). The difference doesn't matter for learning since the kernel is learned anyway.

For multi-channel input $I \in \mathbb{R}^{C_\text{in} \times H \times W}$ and $C_\text{out}$ output channels (each output channel has its own $C_\text{in}$ kernels):

$$O_{c,i,j} = \sum_{c'=0}^{C_\text{in}-1}\sum_{m=0}^{k-1}\sum_{n=0}^{k-1} I_{c',\;i \cdot s + m,\;j \cdot s + n} \cdot K_{c,c',m,n} + b_c$$

where $s$ is the stride. The parameter count for this layer: $C_\text{out} \times C_\text{in} \times k \times k + C_\text{out}$ (bias).

### 3.4.2 Output Size Formula

For input spatial size $H$ (or $W$), kernel size $k$, padding $p$, stride $s$:

$$H_\text{out} = \left\lfloor\frac{H + 2p - k}{s}\right\rfloor + 1$$

Key special cases:
- **Same padding** (output same size as input, $s=1$): $p = \lfloor k/2 \rfloor$ → $H_\text{out} = H$.
- **Valid convolution** (no padding, $p=0$): $H_\text{out} = H - k + 1$.
- **Strided convolution** (downsampling, $s=2$, $p=1$, $k=3$): $H_\text{out} = H/2$.

**Example:** ImageNet input $224 \times 224$, first AlexNet conv: $k=11, p=0, s=4$:
$$H_\text{out} = \lfloor(224 - 11)/4\rfloor + 1 = \lfloor 213/4\rfloor + 1 = 53 + 1 = 54$$

### 3.4.3 Receptive Field

The **receptive field** of a neuron is the region of the input that influences its output. For a stack of $L$ conv layers with kernel size $k_l$ and stride $s_l = 1$:

$$\text{RF} = 1 + \sum_{l=1}^{L}(k_l - 1)$$

For $L = 5$ layers with $k = 3$: $\text{RF} = 1 + 5 \times 2 = 11$.

With stride $s > 1$ or pooling, the effective receptive field grows faster. For a max-pool-2 after 2 conv layers: effectively doubles the RF.

**Intuition:** a neuron in layer 5 "sees" a $11 \times 11$ patch of the original image; in layer 10 it sees a $21 \times 21$ patch. Deeper = wider context.

### 3.4.4 Pooling

**Max pooling** selects the maximum value in each pool window:

$$(M_\text{pool})_{i,j} = \max_{m,n \in \text{window}} I_{i \cdot s + m,\; j \cdot s + n}$$

- Non-parametric (no weights).
- Achieves spatial downsampling and translation invariance.
- Backward pass: gradient flows to the max-position only (indicator function).

**Average pooling:** uses mean instead of max. Softer, retains more information about the whole window.

**Global Average Pooling (GAP):** pools the entire spatial dimension to a single vector. Used in modern networks (ResNet, ViT) to replace the final fully-connected layers:

$$\text{GAP}(F) = \frac{1}{H \times W}\sum_{i,j} F_{:,i,j} \in \mathbb{R}^{C}$$

This drastically reduces parameters (no $\text{features} \times \text{classes}$ matrix) and adds spatial regularization.

### 3.4.5 The Residual Block (ResNet)

The central idea of ResNet (He et al. 2015): instead of learning the desired mapping $\mathbf{y} = \mathcal{H}(\mathbf{x})$, let the block learn the **residual** $F(\mathbf{x}) = \mathcal{H}(\mathbf{x}) - \mathbf{x}$, so:

$$\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$$

**Why this helps:**
1. **Gradient highway:** $\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \cdot \left(I + \frac{\partial F}{\partial \mathbf{x}}\right)$. Even if $\frac{\partial F}{\partial \mathbf{x}} \approx 0$, gradients flow through the identity path.
2. **Identity initialization:** at init, $F(\mathbf{x}) \approx 0$ (weights near zero), so the block starts as an identity. This is a much better starting point than random transformations.
3. **Ensemble interpretation (Veit et al.):** an $L$-block ResNet can be viewed as an ensemble of $2^L$ shallow networks of different depths — paths through the skip connections.

**Bottleneck residual block** (ResNet-50/101/152):
$$\mathbf{y} = \text{Conv}_{1\times1}(\text{ReLU}(\text{BN}(\text{Conv}_{3\times3}(\text{ReLU}(\text{BN}(\text{Conv}_{1\times1}(\mathbf{x}))))))) + \text{ProjectionIfNeeded}(\mathbf{x})$$

The $1\times1$ convolutions reduce channels before the expensive $3\times3$ conv and restore them after — a "bottleneck" that cuts parameters by 4× vs. a naive $3\times3$ stack.

### 3.4.6 CNN Architecture Lineage

| Year | Model | Key Innovation | ImageNet Top-5 |
|---|---|---|---|
| 1998 | LeNet-5 | Convolution + pooling for digits | — (MNIST) |
| 2012 | AlexNet | Deep CNN, GPU, ReLU, dropout | 15.3% → 3rd party, then 36.7% improvement |
| 2014 | VGG-16/19 | Stacked $3\times3$ convs (deeper = better) | 7.3% |
| 2014 | GoogLeNet/Inception | Inception modules (multi-scale kernels) | 6.7% |
| 2015 | ResNet-152 | Residual connections, 152 layers | 3.57% (human ~5%) |
| 2017 | DenseNet | Dense connections (every layer to every) | competitive |
| 2019 | EfficientNet-B7 | Compound scaling of depth/width/resolution | 1.8% |
| 2020 | ViT (Vision Transformer) | Split image into patches, apply Transformer | ~1.0% at scale |
| 2021 | ConvNeXt | Modernized ResNet with Transformer design choices | <1% |
| 2022+ | ViT-G / EVA / DINO v2 | Self-supervised ViT at scale | <0.5% |

---

## Code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────
# 1. Manual 2D convolution (shows the math)
# ─────────────────────────────────────────────
def manual_conv2d(I: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    I: (H, W)  — single-channel input (no batch)
    K: (k, k)  — single kernel
    Returns: valid convolution output (no padding, stride=1)
    """
    H, W = I.shape
    k, _ = K.shape
    H_out = H - k + 1
    W_out = W - k + 1
    out = torch.zeros(H_out, W_out)
    for i in range(H_out):
        for j in range(W_out):
            out[i, j] = (I[i:i+k, j:j+k] * K).sum()
    return out

# Test on a simple example
I = torch.tensor([[1., 0., 2., 1., 0.],
                   [0., 3., 1., 2., 1.],
                   [1., 0., 1., 4., 0.],
                   [2., 2., 0., 1., 3.],
                   [0., 1., 3., 0., 2.]])

K_edge = torch.tensor([[1., 0., -1.],   # vertical edge detector
                        [1., 0., -1.],
                        [1., 0., -1.]])

out_manual = manual_conv2d(I, K_edge)
print("Manual conv output (3x3):\n", out_manual)

# Verify with PyTorch:
out_pt = F.conv2d(I[None, None], K_edge[None, None])   # add batch & channel dims
print("PyTorch match:", torch.allclose(out_manual, out_pt.squeeze()))


# ─────────────────────────────────────────────
# 2. Output size formula, demonstrated
# ─────────────────────────────────────────────
def conv_out_size(H, k, p=0, s=1):
    return (H + 2*p - k) // s + 1

cases = [(28, 3, 1, 1), (28, 3, 0, 1), (224, 3, 1, 2), (224, 11, 0, 4)]
print("\nOutput size formula:")
for H, k, p, s in cases:
    print(f"  Input {H}, kernel {k}, pad {p}, stride {s} → {conv_out_size(H,k,p,s)}")


# ─────────────────────────────────────────────
# 3. LeNet-5 (classic architecture, MNIST)
# ─────────────────────────────────────────────
class LeNet5(nn.Module):
    """LeCun et al. 1998 — adapted for modern PyTorch."""
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),   # 28→28
            nn.Tanh(),
            nn.AvgPool2d(2),                              # 28→14
            nn.Conv2d(6, 16, kernel_size=5),              # 14→10
            nn.Tanh(),
            nn.AvgPool2d(2),                              # 10→5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.Tanh(),
            nn.Linear(120, 84),         nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

lenet = LeNet5()
x_mnist = torch.randn(4, 1, 28, 28)
print(f"\nLeNet-5 output: {lenet(x_mnist).shape}")   # (4, 10)
print(f"LeNet-5 params: {sum(p.numel() for p in lenet.parameters()):,}")   # ~61K


# ─────────────────────────────────────────────
# 4. Modern SmallCNN with BatchNorm (CIFAR-10 style)
# ─────────────────────────────────────────────
class SmallCNN(nn.Module):
    """3-block CNN with BatchNorm, ReLU, MaxPool, GAP."""
    def __init__(self, num_classes=10):
        super().__init__()

        def conv_block(c_in, c_out, k=3, p=1):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, k, padding=p, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        self.body = nn.Sequential(
            conv_block(3, 32),  conv_block(32, 32),  nn.MaxPool2d(2),  # 32→16
            conv_block(32, 64), conv_block(64, 64),  nn.MaxPool2d(2),  # 16→8
            conv_block(64, 128),conv_block(128, 128),nn.MaxPool2d(2),  # 8→4
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # Global Average Pool → (B, 128, 1, 1)
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x): return self.head(self.body(x))

cnn = SmallCNN()
x_cifar = torch.randn(4, 3, 32, 32)
print(f"\nSmallCNN output: {cnn(x_cifar).shape}")    # (4, 10)
print(f"SmallCNN params: {sum(p.numel() for p in cnn.parameters()):,}")  # ~600K


# ─────────────────────────────────────────────
# 5. ResNet building block (full implementation)
# ─────────────────────────────────────────────
class BasicBlock(nn.Module):
    """ResNet basic block (ResNet-18/34)."""
    expansion = 1

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(c_out)
        # Projection shortcut: if spatial dims or channels change, resize skip
        self.shortcut = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)          # skip connection: F(x) + x
        return F.relu(out)


class BottleneckBlock(nn.Module):
    """ResNet bottleneck block (ResNet-50/101/152). Reduces compute."""
    expansion = 4

    def __init__(self, c_in, c_mid, stride=1):
        super().__init__()
        c_out = c_mid * self.expansion
        self.conv1 = nn.Conv2d(c_in,  c_mid, 1, bias=False); self.bn1 = nn.BatchNorm2d(c_mid)
        self.conv2 = nn.Conv2d(c_mid, c_mid, 3, stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(c_mid)
        self.conv3 = nn.Conv2d(c_mid, c_out, 1, bias=False); self.bn3 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Sequential()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        return F.relu(out)

# Quick shape test
block = BasicBlock(64, 64)
x_test = torch.randn(2, 64, 32, 32)
print(f"\nBasicBlock output: {block(x_test).shape}")   # (2, 64, 32, 32)

bottleneck = BottleneckBlock(64, 64)
print(f"BottleneckBlock output: {bottleneck(x_test).shape}")  # (2, 256, 32, 32)


# ─────────────────────────────────────────────
# 6. Transfer learning with a pretrained ResNet
# ─────────────────────────────────────────────
import torchvision.models as models

def fine_tune_resnet(num_classes: int, freeze_backbone: bool = True):
    """
    Load pretrained ResNet-50, replace the classification head.
    Strategy: freeze backbone for fast training; unfreeze for full fine-tuning.
    """
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False  # freeze all

    # Replace the final fully-connected layer
    in_features = model.fc.in_features  # 2048
    model.fc = nn.Linear(in_features, num_classes)   # only this is trained if frozen

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
    return model

# model_ft = fine_tune_resnet(num_classes=5, freeze_backbone=True)
# With freeze: only 10K params trained (fast); unfreeze for full fine-tuning
print("\nResNet transfer learning: (uncomment to run with torchvision)")


# ─────────────────────────────────────────────
# 7. Receptive field computation
# ─────────────────────────────────────────────
def compute_rf(kernel_sizes, strides=None):
    """Compute effective receptive field for a sequence of conv layers."""
    if strides is None: strides = [1] * len(kernel_sizes)
    rf = 1
    total_stride = 1
    for k, s in zip(kernel_sizes, strides):
        rf += (k - 1) * total_stride
        total_stride *= s
    return rf

# SmallCNN: 6 conv layers of 3x3, then MaxPool(2) x 3
k_sizes = [3]*6
strides = [1, 1, 2, 1, 1, 2]   # MaxPool after every 2 convs
rf = compute_rf(k_sizes, strides)
print(f"\nSmallCNN receptive field: {rf} pixels")
```

---

## Diagrams

CNN feature hierarchy:

![CNN architecture diagram](../../assets/cnn.svg)

Convolution sliding window with output size formula:

![Convolution sliding window](../../assets/part3-convolution-window.svg)

ResNet residual skip connection:

![ResNet block with skip connection](../../assets/part3-resnet-block.svg)

---

## Best Practices & How to Improve

### Architecture design
- **Prefer many small kernels to one large kernel.** Two $3\times3$ layers have the same RF as one $5\times5$ but fewer parameters ($2 \times 9 = 18 < 25$) and an extra nonlinearity. This is VGG's key lesson.
- **Use `bias=False` before BatchNorm** — BN's $\beta$ parameter absorbs the bias, making it redundant.
- **GlobalAvgPool before classifier** instead of `Flatten → Linear` — reduces parameters and adds implicit spatial regularization.
- **Batch size for BatchNorm:** BN statistics degrade significantly for batch sizes < 8. Use GroupNorm or LayerNorm for small-batch settings.

### Data augmentation for CNNs
Data augmentation is regularization at the data level:
```python
from torchvision import transforms
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])
# For large datasets: also use RandomErasing, MixUp, CutMix
```

**MixUp** (Zhang et al. 2017) linearly interpolates two images and their labels: improves generalization significantly with minimal cost.

### Transfer learning strategy
1. **Always start from pretrained weights** for image tasks unless you have millions of labeled images.
2. **Stage 1 — head only:** freeze backbone, train just the new head for a few epochs. Fast, prevents destroying pretrained features.
3. **Stage 2 — full fine-tuning:** unfreeze all, use a 10–100× lower LR for the backbone vs. the head (discriminative fine-tuning).
4. **Domain gap:** if your images are very different from ImageNet (medical scans, satellite imagery), fine-tune more layers; if similar, fine-tune fewer.

### Diagnosing CNN training
- **Loss not decreasing:** check that input normalization matches the pretrained model's expected range (usually `[-1, 1]` or ImageNet mean/std).
- **Feature map inspection:** visualize the first-layer filters — for a well-trained model, they should resemble Gabor filters (oriented edges). Random-looking filters often indicate training issues.
- **Activation maps (Grad-CAM):** visualize which image regions most influence the prediction — a powerful debugging and explainability tool.

### Connecting to Transformers
- **Residual connections** invented in ResNet appear in every Transformer layer.
- **Layer normalization** can replace BatchNorm in ConvNets for batch-size-independent training.
- **ViT (Vision Transformer):** splits a $224\times224$ image into $16\times16$ patches ($14\times14 = 196$ patches), flattens each, adds positional embeddings, and feeds into a Transformer encoder. Achieves state-of-the-art at large scale; requires much more data than CNNs from scratch.
- **Hybrid architectures (ConvNeXt, CaFormer):** CNNs redesigned with Transformer-style design choices (depthwise convolutions, LayerNorm, GELU, larger kernels) match or beat ViT at standard scale.

---

## Common Pitfalls & Debugging

| Symptom | Likely cause | Fix |
|---|---|---|
| Spatial dimensions wrong after conv | Padding/stride miscalculation | Use the output size formula; verify with print(x.shape) after each layer |
| Model outputs all same class | Head learning bias; backbone frozen too early | Train longer, reduce weight decay, check class imbalance |
| BN inference gives different results than training | Not calling `model.eval()` | Always `model.eval()` at inference; `model.train()` during training |
| Transfer learning worse than from scratch | LR too high (destroying pretrained features) | Reduce LR 10× for backbone; use separate param groups |
| Very large memory usage | Large feature maps, not using gradient checkpointing | Reduce input size, use GAP early, gradient checkpointing |
| Overfitting quickly on small dataset | Too many params, no augmentation | Use pretrained model + fine-tune head only; add aggressive augmentation |

**Visualize feature maps:**
```python
# Hook to capture output of any layer
activations = {}
def get_activation(name):
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook

cnn.body[0].register_forward_hook(get_activation('conv1'))
_ = cnn(x_cifar)
fmap = activations['conv1']   # (4, 32, 32, 32)
print(f"Feature map: {fmap.shape}, mean={fmap.mean():.3f}")
```

---

## 2026 State of the Art

*Snapshot: mid-2026.*

- **ConvNeXt V2 / ConvNeXt-XXL** matches or exceeds ViT-L on ImageNet with fully-convolutional architecture using modern design choices (inverted bottleneck, GELU, LayerNorm, sparse coding pretraining).
- **ViT-G / SigLIP / DINOv2** — large self-supervised ViT models are the dominant vision backbone for transfer learning and multimodal tasks (CLIP, LLaVA).
- **EfficientViT** — merges CNN efficiency with Transformer global attention for mobile-scale deployment.
- **For most practical vision tasks (fine-grained classification, detection, segmentation):** use a DINOv2 or ViT-L backbone pretrained with self-supervision (MAE or DINO), then fine-tune.
- **Medical imaging:** CNNs (UNet and variants) remain dominant for segmentation due to pixel-level precision and robustness with smaller datasets.
- **Video:** 3D convolutions (C3D, SlowFast) now compete with video Transformers (TimeSformer, VideoMAE).

---

## Hands-On Exercise

1. **MNIST from scratch:** Implement `SmallCNN` and train on MNIST for 10 epochs. Track per-epoch train/val accuracy. Add data augmentation (random rotation, horizontal flip). How much does augmentation help?

2. **Transfer learning ablation:** Fine-tune a pretrained ResNet-18 on CIFAR-10. Compare: (a) only train the final FC layer, (b) train all layers from scratch with ResNet-18 architecture. How many epochs does transfer learning take to match or exceed from-scratch training?

3. **Grad-CAM visualization:** Apply Grad-CAM to a pretrained ResNet-50 on one of your own images. Observe which image regions are most relevant for the top predicted class. Does it align with your intuition?

---

## Further Reading

- LeCun, Y., et al. (1998) — *Gradient-Based Learning Applied to Document Recognition* (LeNet). Proc. IEEE.
- Krizhevsky, A., Sutskever, I., Hinton, G.E. (2012) — *ImageNet Classification with Deep Convolutional Neural Networks* (AlexNet). NeurIPS.
- Simonyan, K. & Zisserman, A. (2014) — *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG). arXiv:1409.1556.
- He, K., et al. (2016) — *Deep Residual Learning for Image Recognition* (ResNet). CVPR. arXiv:1512.03385.
- Huang, G., et al. (2017) — *Densely Connected Convolutional Networks* (DenseNet). arXiv:1608.06993.
- Tan, M. & Le, Q. (2019) — *EfficientNet: Rethinking Model Scaling for CNNs*. arXiv:1905.11946.
- Dosovitskiy, A., et al. (2020) — *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT). arXiv:2010.11929.
- Liu, Z., et al. (2022) — *A ConvNet for the 2020s* (ConvNeXt). arXiv:2201.03545.
- Stanford CS231N — *Convolutional Neural Networks for Visual Recognition* (course notes, free online).

---

## Related Topics

- [Neurons & MLPs](01-neurons-mlps.md) — conv layers are local MLPs with shared weights
- [Backpropagation](02-backpropagation.md) — conv backprop is a strided correlation
- [Training Dynamics](03-training-dynamics.md) — BatchNorm is essential for CNN stability
- [RNNs & LSTMs](05-rnns-lstms-grus.md) — sequential alternative; both superseded for many tasks by attention
- [Transformers & LLMs](../part-4-transformers-llms/README.md) — residual connections and patch embeddings (ViT) connect directly to Transformers
- [Visual Deep Dives](../part-9-visual-deep-dives/README.md) — architecture diagrams and visual comparisons
