# 3.6 Generative Models: Autoencoders, VAEs, GANs, and Diffusion

> [← Part 3 index](README.md) · [Course home](../../README.md)

**TL;DR.** Generative models learn to produce new data that looks like the training distribution. Autoencoders learn compressed representations; VAEs add a probabilistic latent space that can be sampled; GANs pit a generator against a discriminator in an adversarial game; diffusion models learn to reverse a gradual noising process. As of 2024–2026, diffusion models (and their latent variants powering Stable Diffusion, DALL·E 3, Sora) are the dominant approach for high-quality image, video, and audio generation. Understanding all four families is essential because they embody different trade-offs: reconstruction quality, sampling speed, training stability, and latent space interpretability.

---

## Definition

A **generative model** learns a distribution $p_\theta(\mathbf{x})$ over data $\mathbf{x}$ such that new samples $\mathbf{x} \sim p_\theta(\mathbf{x})$ resemble the training data. Four paradigms:

1. **Autoencoder (AE):** encoder-decoder pair trained to reconstruct its input via a compressed bottleneck. No explicit generative distribution — useful for representation learning, not generation.
2. **Variational Autoencoder (VAE):** probabilistic AE; encoder outputs a distribution $q_\phi(\mathbf{z}|\mathbf{x})$; decoder models $p_\theta(\mathbf{x}|\mathbf{z})$. Training maximizes the ELBO (evidence lower bound). Enables smooth latent sampling.
3. **Generative Adversarial Network (GAN):** generator $G$ maps noise $\mathbf{z} \sim p(\mathbf{z})$ to fake samples; discriminator $D$ distinguishes real from fake. Trained via adversarial minimax game.
4. **Diffusion model (DDPM):** defines a Markov chain that gradually adds Gaussian noise to data, then trains a neural network to reverse this process step by step.

---

## Intuition

### Autoencoders
Think of AEs as compression algorithms that learn the best way to compress data for a specific distribution. An autoencoder for faces learns that the latent code needs to capture identity, age, lighting, and pose — not pixel values. The decoder is a learned decompressor.

### VAEs
A VAE adds uncertainty to the latent code: instead of encoding $\mathbf{x}$ to a fixed point $\mathbf{z}$, it encodes to a Gaussian ball $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2 I)$. The KL term acts like a regularizer that keeps all these balls overlapping around the origin — so any point sampled from $\mathcal{N}(0, I)$ will decode to a plausible output. Without KL, each example collapses to a different small region and most of the space is "dead" (decodes to garbage).

### GANs
A GAN is like a counterfeiter (generator) and a detective (discriminator). The counterfeiter gets better at fooling the detective; the detective gets better at spotting fakes. In equilibrium, the generator produces samples indistinguishable from real data. The problem: this game is unstable — the counterfeiter might produce only a few convincing outputs (mode collapse) and never learn the full distribution.

### Diffusion models
Imagine corrupting an image with increasing amounts of noise over 1000 steps until it's pure static. Then train a neural network to look at noisy images and predict "what noise was added?" — equivalently, predict the clean image. To generate, start from pure noise and iteratively apply the denoiser 1000 times. The network learns a score function (direction toward higher-density regions) and generation traces the gradient of the log-density.

---

## The Math

### 3.6.1 Autoencoder

Encoder $f_\phi: \mathcal{X} \to \mathcal{Z}$, decoder $g_\theta: \mathcal{Z} \to \mathcal{X}$, bottleneck $\mathbf{z} = f_\phi(\mathbf{x})$:

$$\mathcal{L}_{\text{AE}} = \mathbb{E}_{\mathbf{x}}[\|\mathbf{x} - g_\theta(f_\phi(\mathbf{x}))\|^2]$$

No sampling, no regularization — the network can "cheat" by mapping each input to a unique, widely-separated code. This is why pure AEs don't generate new samples smoothly.

**Denoising Autoencoder (DAE)** (Vincent et al. 2008): corrupt input with noise before encoding; train to reconstruct the clean input. Forces the representation to be robust. This turns out to be connected to score matching and is a conceptual precursor to diffusion.

### 3.6.2 Variational Autoencoder (VAE)

**Objective:** maximize the marginal log-likelihood $\log p_\theta(\mathbf{x})$.

**The problem:** $\log p_\theta(\mathbf{x}) = \log \int p_\theta(\mathbf{x}|\mathbf{z}) p(\mathbf{z}) d\mathbf{z}$ is intractable.

**Solution:** introduce an approximate posterior $q_\phi(\mathbf{z}|\mathbf{x}) \approx p_\theta(\mathbf{z}|\mathbf{x})$ and optimize the **Evidence Lower BOund (ELBO)**:

$$\log p_\theta(\mathbf{x}) \geq \mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q_\phi(\mathbf{z}|\mathbf{x})}\!\left[\log p_\theta(\mathbf{x}|\mathbf{z})\right] - D_\mathrm{KL}\!\left(q_\phi(\mathbf{z}|\mathbf{x}) \,\|\, p(\mathbf{z})\right)$$

**Term 1 — Reconstruction loss:** maximize the log-likelihood of the data given the latent code. For Gaussian decoder: equivalent to MSE; for Bernoulli: binary cross-entropy.

**Term 2 — KL divergence:** penalize the posterior for deviating from the prior $p(\mathbf{z}) = \mathcal{N}(0, I)$. For Gaussian $q_\phi(\mathbf{z}|\mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$, the KL has a closed form:

$$D_\mathrm{KL} = -\frac{1}{2}\sum_{j=1}^{d_z}\left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

**The reparameterization trick:** to backpropagate through the sampling step $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$, write:

$$\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, I)$$

Now $\mathbf{z}$ is a differentiable function of $\phi$ (through $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}$) — gradients flow through the sampling step.

**$\beta$-VAE:** multiply the KL term by $\beta > 1$ to encourage more disentangled representations:
$$\mathcal{L}_{\beta\text{-VAE}} = \mathbb{E}[\log p_\theta(\mathbf{x}|\mathbf{z})] - \beta \cdot D_\mathrm{KL}(q_\phi \| p)$$

### 3.6.3 GANs

**Minimax objective (Goodfellow et al. 2014):**

$$\min_G \max_D \; V(D, G) = \mathbb{E}_{\mathbf{x} \sim p_\text{data}}[\log D(\mathbf{x})] + \mathbb{E}_{\mathbf{z} \sim p_z}[\log(1 - D(G(\mathbf{z})))]$$

**Training:**
- **Discriminator update:** given real batch and fake batch, maximize the log-probability of correctly classifying each. In practice: minimize $-\log D(\mathbf{x}) - \log(1 - D(G(\mathbf{z})))$.
- **Generator update:** given fake batch, minimize $\log(1 - D(G(\mathbf{z})))$ — equivalently, maximize $\log D(G(\mathbf{z}))$ (the "non-saturating" loss that provides stronger gradients early in training).

**Nash equilibrium:** the optimal solution has $D(\mathbf{x}) = 1/2$ everywhere — the discriminator can't distinguish real from fake. At this point, $G$ exactly models $p_\text{data}$.

**Practical training challenges:**
- **Mode collapse:** $G$ finds a few modes the discriminator finds convincing and generates only those.
- **Training instability:** discriminator can become too strong (loss → 0 for $G$, gradients vanish) or too weak.

**Wasserstein GAN (WGAN):** replaces the discriminator with a "critic" and uses the Wasserstein-1 distance as the objective, with gradient penalty (WGAN-GP). Provides meaningful gradients even when distributions don't overlap — much more stable training.

### 3.6.4 Denoising Diffusion Probabilistic Models (DDPM)

**Forward process (fixed, not learned):** gradually add Gaussian noise over $T$ steps:

$$q(\mathbf{x}_t | \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\; \beta_t I\right)$$

where $\beta_t$ is a noise schedule ($\beta_1 < \beta_2 < \ldots < \beta_T$, typical range: $0.0001$–$0.02$).

**Closed-form marginal** (sample $\mathbf{x}_t$ directly from $\mathbf{x}_0$):

$$q(\mathbf{x}_t | \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\; (1-\bar{\alpha}_t) I\right)$$

where $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$.

**Rearranging for the noising equation:**

$$\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(0, I)$$

**Reverse process (learned):** the network $\epsilon_\theta(\mathbf{x}_t, t)$ is trained to predict the noise $\boldsymbol{\epsilon}$ that was added:

$$\mathcal{L}_\text{DDPM} = \mathbb{E}_{\mathbf{x}_0,\,\boldsymbol{\epsilon}\sim\mathcal{N}(0,I),\,t}\!\left[\left\|\boldsymbol{\epsilon} - \epsilon_\theta(\mathbf{x}_t, t)\right\|^2\right]$$

This deceptively simple MSE loss is derived from a variational lower bound and can be shown to be equivalent to learning the score function $\nabla_{\mathbf{x}} \log p(\mathbf{x})$ (denoising score matching, Song & Ermon 2019).

**Sampling (inference):** starting from $\mathbf{x}_T \sim \mathcal{N}(0, I)$, iteratively denoise:

$$\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\!\left(\mathbf{x}_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon_\theta(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\mathbf{z}, \quad \mathbf{z} \sim \mathcal{N}(0, I)$$

Typical: $T = 1{,}000$ steps for training; 20–50 steps at inference with DDIM.

**DDIM (Denoising Diffusion Implicit Models, Song et al. 2020):** a non-Markovian sampling process that allows generation in ~20 steps without retraining, by making the reverse process deterministic.

### 3.6.5 Latent Diffusion Models (Rombach et al. 2022)

Running DDPM in pixel space for $512\times512$ images is expensive (each denoising step processes 786K pixels). **Latent diffusion** compresses images to a small latent space first:

1. Train a VAE: $\mathbf{x} \to \mathbf{z} = \mathcal{E}(\mathbf{x})$ (typical compression: $512\times512\times3 \to 64\times64\times4$, 48× reduction).
2. Run all diffusion in latent space: train $\epsilon_\theta(\mathbf{z}_t, t, \mathbf{c})$ where $\mathbf{c}$ is conditioning (text, class label).
3. Decode: $\hat{\mathbf{x}} = \mathcal{D}(\hat{\mathbf{z}}_0)$.

**Text conditioning via cross-attention:** the diffusion U-Net includes cross-attention layers that attend to text embeddings (from CLIP or T5) at each spatial scale — the same cross-attention mechanism as in Transformers.

**This is the architecture of Stable Diffusion, DALL·E 3 (latent), and most text-to-image models.**

### 3.6.6 Comparison Table

| Property | AE | VAE | GAN | DDPM | Latent Diffusion |
|---|---|---|---|---|---|
| Training stability | Very stable | Stable | Often unstable | Very stable | Very stable |
| Sample quality | N/A | Blurry | Sharp (when working) | Excellent | State-of-the-art |
| Sampling speed | $O(1)$ | $O(1)$ | $O(1)$ | Slow ($T$ steps) | Fast ($T$ steps, small latent) |
| Latent space | Discrete, no prior | Smooth, sampleable | Not meaningful | N/A | VAE latent |
| Likelihood estimate | No | Yes (ELBO) | No | Yes (VLB) | Yes |
| Mode coverage | N/A | Good | Mode collapse risk | Excellent | Excellent |
| Use cases | Compression, anomaly | VAE-based generation | StyleGAN faces | Image/audio/video gen | All modern text-to-image |

---

## Code

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────
# 1. Autoencoder for MNIST-like data
# ─────────────────────────────────────────────
class Autoencoder(nn.Module):
    def __init__(self, d_in=784, d_latent=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_in, 256), nn.ReLU(),
            nn.Linear(256, 128),  nn.ReLU(),
            nn.Linear(128, d_latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_latent, 128), nn.ReLU(),
            nn.Linear(128, 256),      nn.ReLU(),
            nn.Linear(256, d_in),     nn.Sigmoid(),  # output in [0, 1]
        )

    def forward(self, x):
        z    = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z

ae = Autoencoder()
x = torch.randn(32, 784).clamp(0, 1)  # simulated images
x_hat, z = ae(x)
loss_ae = F.mse_loss(x_hat, x)
print(f"AE: z.shape={z.shape}, reconstruction loss={loss_ae.item():.4f}")


# ─────────────────────────────────────────────
# 2. Variational Autoencoder (VAE) — full
# ─────────────────────────────────────────────
class VAEEncoder(nn.Module):
    def __init__(self, d_in=784, d_hidden=256, d_latent=16):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU())
        self.mu_head  = nn.Linear(d_hidden, d_latent)
        self.log_var_head = nn.Linear(d_hidden, d_latent)

    def forward(self, x):
        h = self.shared(x)
        mu      = self.mu_head(h)
        log_var = self.log_var_head(h)
        return mu, log_var


class VAEDecoder(nn.Module):
    def __init__(self, d_latent=16, d_hidden=256, d_out=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_latent, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_out),   nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class VAE(nn.Module):
    def __init__(self, d_in=784, d_hidden=256, d_latent=16):
        super().__init__()
        self.encoder = VAEEncoder(d_in, d_hidden, d_latent)
        self.decoder = VAEDecoder(d_latent, d_hidden, d_in)

    def reparameterize(self, mu, log_var):
        """z = mu + sigma * epsilon, epsilon ~ N(0, I)"""
        if self.training:
            sigma = torch.exp(0.5 * log_var)          # std
            eps   = torch.randn_like(sigma)            # ~ N(0, I)
            return mu + sigma * eps                   # reparameterized sample
        else:
            return mu  # at inference, use the mean

    def forward(self, x):
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        x_hat = self.decoder(z)
        return x_hat, mu, log_var

    def sample(self, n: int, device="cpu"):
        """Generate n new samples from prior p(z) = N(0, I)."""
        z = torch.randn(n, self.encoder.mu_head.out_features, device=device)
        return self.decoder(z)


def vae_loss(x, x_hat, mu, log_var, beta=1.0):
    """
    ELBO = Reconstruction - beta * KL
    Reconstruction: binary cross-entropy per pixel (sum, then mean over batch)
    KL: closed-form for Gaussian posterior vs N(0,I)
    """
    # Reconstruction (using BCE as proxy for -log p(x|z))
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum") / x.size(0)
    # KL divergence (closed form)
    kl = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp()).sum(dim=-1).mean()
    return recon + beta * kl, recon, kl


vae = VAE()
x_flat = torch.rand(32, 784)
x_hat, mu, log_var = vae(x_flat)
loss, recon, kl = vae_loss(x_flat, x_hat, mu, log_var, beta=1.0)
print(f"\nVAE: loss={loss:.3f}, recon={recon:.3f}, kl={kl:.3f}")
samples = vae.sample(n=4)
print(f"VAE samples: {samples.shape}")   # (4, 784)


# ─────────────────────────────────────────────
# 3. GAN — generator and discriminator
# ─────────────────────────────────────────────
class Generator(nn.Module):
    def __init__(self, d_noise=100, d_out=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_noise, 256), nn.ReLU(),
            nn.Linear(256, 512),     nn.ReLU(),
            nn.Linear(512, d_out),   nn.Tanh(),    # output in [-1, 1]
        )
    def forward(self, z): return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, d_in=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 512),   nn.LeakyReLU(0.2),
            nn.Linear(512, 256),    nn.LeakyReLU(0.2),
            nn.Linear(256, 1),      # logit: real (high) vs fake (low)
        )
    def forward(self, x): return self.net(x)


def gan_train_step(G, D, opt_G, opt_D, real_batch, d_noise=100):
    B = real_batch.size(0)
    real = real_batch * 2 - 1   # scale [0,1] to [-1,1]

    # ─── Discriminator update ───
    z = torch.randn(B, d_noise)
    fake = G(z).detach()        # detach: don't update G during D step
    d_real = D(real)
    d_fake = D(fake)
    # Binary cross-entropy: D should output high for real, low for fake
    loss_D = F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real)) + \
             F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake))
    opt_D.zero_grad(); loss_D.backward(); opt_D.step()

    # ─── Generator update ───
    z = torch.randn(B, d_noise)
    fake = G(z)
    d_fake_for_G = D(fake)
    # G wants D to predict "real" (1) for its fakes
    loss_G = F.binary_cross_entropy_with_logits(d_fake_for_G, torch.ones_like(d_fake_for_G))
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()

    return loss_D.item(), loss_G.item()


G = Generator(); D = Discriminator()
opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

real_data = torch.rand(32, 784)
loss_D, loss_G = gan_train_step(G, D, opt_G, opt_D, real_data)
print(f"\nGAN step: loss_D={loss_D:.4f}, loss_G={loss_G:.4f}")
fake_sample = G(torch.randn(4, 100))
print(f"GAN fake sample: {fake_sample.shape}")   # (4, 784)


# ─────────────────────────────────────────────
# 4. Diffusion DDPM training step
# ─────────────────────────────────────────────
def cosine_noise_schedule(T: int):
    """Cosine schedule from Nichol & Dhariwal 2021 — smoother than linear."""
    steps = torch.arange(T + 1)
    f = torch.cos(((steps / T) + 0.008) / 1.008 * torch.pi / 2) ** 2
    alphas_cumprod = f / f[0]
    betas = torch.clamp(1 - alphas_cumprod[1:] / alphas_cumprod[:-1], max=0.999)
    return betas, alphas_cumprod[1:]


def ddpm_train_step(model, x0, betas, alphas_cumprod):
    """
    One DDPM training step.
    model: noise-predicting network epsilon_theta(x_t, t)
    x0: (B, C, H, W) clean images
    Returns: MSE loss
    """
    B = x0.size(0)
    T = len(betas)
    t = torch.randint(0, T, (B,), device=x0.device)     # random timestep per sample
    a_bar = alphas_cumprod[t].view(B, 1, 1, 1)

    noise = torch.randn_like(x0)
    x_t = a_bar.sqrt() * x0 + (1 - a_bar).sqrt() * noise    # closed-form noising

    pred_noise = model(x_t, t)                               # predict the noise
    return F.mse_loss(noise, pred_noise)                     # simple MSE objective


class TinyDiffusionNet(nn.Module):
    """Toy noise-predictor (in practice: U-Net with attention)."""
    def __init__(self, d_img=4096, T=1000):
        super().__init__()
        self.time_embed = nn.Embedding(T, 64)
        self.net = nn.Sequential(
            nn.Linear(d_img + 64, 512), nn.SiLU(),
            nn.Linear(512, d_img),
        )

    def forward(self, x_t, t):
        B = x_t.size(0)
        x_flat = x_t.view(B, -1)
        t_emb  = self.time_embed(t)
        return self.net(torch.cat([x_flat, t_emb], dim=-1)).view_as(x_t)


T = 200   # small T for demo
betas, alphas_cumprod = cosine_noise_schedule(T)
diffusion_model = TinyDiffusionNet(d_img=4096, T=T)

x0_demo = torch.randn(4, 1, 64, 64)   # fake images (B, C, H, W)
diff_loss = ddpm_train_step(diffusion_model, x0_demo, betas, alphas_cumprod)
print(f"\nDDPM train step loss: {diff_loss.item():.4f}")


# ─────────────────────────────────────────────
# 5. Using Diffusers for pretrained models
# ─────────────────────────────────────────────
# pip install diffusers accelerate
"""
from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2-1",
    torch_dtype=torch.float16
).to("cuda")

image = pipe(
    "a photograph of an astronaut riding a horse on mars, photorealistic",
    num_inference_steps=30,   # DDIM: 30 steps is typically sufficient
    guidance_scale=7.5,       # classifier-free guidance: higher = more faithful to prompt
).images[0]

image.save("astronaut_horse.png")
"""
print("\nStable Diffusion: uncomment and run with GPU + diffusers installed")
```

---

## Diagrams

Generative model comparison (AE, VAE, GAN, Diffusion):

![Generative models comparison](../../assets/part3-vae-gan-diffusion.svg)

---

## Best Practices & How to Improve

### Choosing the right generative model
- **Need highest image/video quality?** Use latent diffusion (Stable Diffusion, DALL·E, Flux).
- **Need fast inference (< 10ms)?** GAN (StyleGAN3 for faces, SDXL-Turbo for images).
- **Need a smooth, interpretable latent space?** VAE or $\beta$-VAE.
- **Anomaly detection or representation learning only (no generation needed)?** Autoencoder or VAE.
- **Audio generation?** WaveNet/AudioLM (autoregressive), DiffWave/Voicebox (diffusion).

### VAE best practices
- Use **$\beta$-VAE with $\beta > 1$** for more disentangled and interpretable latent representations.
- **KL annealing:** start training with $\beta = 0$ (pure AE), gradually increase to $\beta = 1$. Prevents **posterior collapse** (where the encoder ignores the input and the KL term dominates).
- **Free bits:** ignore KL for latent dimensions where $D_\mathrm{KL} < \lambda$ — ensures all latent dimensions are used.
- **Use a stronger decoder (flow-based or AR)** if reconstruction quality is critical.

### GAN best practices
- **Use Wasserstein loss (WGAN-GP)** — far more stable than the original binary cross-entropy.
- **Spectral normalization** on discriminator weights prevents the discriminator from becoming too strong.
- **Use gradient penalty** (WGAN-GP) instead of weight clipping.
- **Don't update $G$ and $D$ equally:** typical ratio is 1 $G$ update per 5 $D$ updates.
- **Monitor FID (Fréchet Inception Distance)** — measures distribution-level quality; don't rely on training loss alone.

### Diffusion best practices
- **Use cosine noise schedule** (Nichol & Dhariwal 2021) over linear schedule — avoids too-rapid information destruction at the end of the forward process.
- **Classifier-free guidance (CFG):** jointly train unconditional and conditional models; at inference scale the conditional direction: $\epsilon_\theta(\mathbf{x}_t, t, c) + w \cdot (\epsilon_\theta(\mathbf{x}_t, t, c) - \epsilon_\theta(\mathbf{x}_t, t, \emptyset))$. Guidance scale $w \in [3, 10]$ trades diversity for prompt fidelity.
- **DDIM for fast sampling:** 20–50 inference steps vs. 1000 DDPM steps, identical quality.
- **EMA (Exponential Moving Average) of model weights** is standard for diffusion — keeps a running average of parameters; use this EMA model for evaluation and inference.
- **Use a VAE compression stage** (latent diffusion) for any image larger than $64\times64$.

### Connecting to Transformers
- **DiT (Diffusion Transformer)** (Peebles & Xie 2023): replaces the U-Net denoiser with a Transformer. The denoising objective is unchanged; the architecture uses patch tokens and cross-attention for conditioning. State-of-the-art for class-conditional and text-to-image generation (Stable Diffusion 3, Flux).
- **Cross-attention text conditioning** in U-Nets is architecturally identical to the cross-attention in Transformer encoder-decoder models.
- **VAE latent space** learned jointly with or before diffusion is the foundation of all modern text-to-image and text-to-video systems.

---

## Common Pitfalls & Debugging

| Symptom | Likely cause | Fix |
|---|---|---|
| VAE produces blurry outputs | KL term too strong (posterior collapse) or MSE loss | KL annealing; use perceptual loss instead of pixel MSE |
| VAE: all outputs look the same | Posterior collapse | KL annealing; free bits; increase decoder capacity |
| GAN: training loss goes to zero quickly | Discriminator too strong | Lower D learning rate; add noise to real labels (label smoothing) |
| GAN: mode collapse | Generator finds easy fooling strategy | Use minibatch discrimination; Wasserstein loss; more D updates |
| Diffusion: very noisy samples | Too few inference steps or wrong schedule | Increase steps; try DDIM |
| Diffusion: artifacts/checkerboard | VAE compression artifacts | Check VAE reconstruction quality; tune KL weight |
| Diffusion NaN at training | Large gradient spikes at high noise levels | Clip gradients; check noise schedule; reduce LR |
| CFG produces oversaturated images | Guidance scale too high | Reduce guidance_scale (try 5.0–7.5) |

---

## 2026 State of the Art

*Snapshot: mid-2026.*

- **Text-to-image:** DALL·E 3 (OpenAI, late 2023), Stable Diffusion 3 / Flux (Black Forest Labs, 2024), Imagen 3 (Google). All use latent diffusion with DiT architectures and T5/CLIP dual-text-conditioning.
- **Text-to-video:** Sora (OpenAI, 2024), Runway Gen-3, Kling, and Veo 3 (Google, 2025) — all latent video diffusion with Transformer denoising networks, processing video as spatiotemporal patches.
- **Consistency models** (Song et al. 2023): distill a diffusion model into a one-step generator by training on the consistency function (mapping any point on the ODE trajectory to $\mathbf{x}_0$). Enables 1–4 step generation with diffusion-level quality.
- **Flow matching** (Lipman et al. 2022): replaces the DDPM Markov chain with straight-line optimal transport flows. Simpler derivation, faster training, fewer inference steps. Used in Stable Diffusion 3 and Flux.
- **Audio generation:** Voicebox (Meta), MusicGen, AudioCraft — all diffusion-based or flow-based.
- **Protein structure:** AlphaFold 3 uses diffusion over atomic coordinates.

---

## Hands-On Exercise

1. **VAE on MNIST:** Train the VAE above on MNIST (available in `torchvision.datasets.MNIST`). After training, (a) visualize reconstructions; (b) sample from $\mathcal{N}(0, I)$ and decode; (c) interpolate between two latent codes and visualize the path. Observe how the KL term creates a smooth, traversable latent space.

2. **GAN stability:** Train the simple GAN above and monitor `loss_D` and `loss_G`. Try (a) standard BCE loss, (b) Wasserstein loss with gradient penalty. Compare training stability (does `loss_D` collapse to near-zero? does `loss_G` diverge?).

3. **Diffusion toy 2D:** Implement a 2D diffusion model where the data distribution is a mixture of 5 Gaussians. The network $\epsilon_\theta$ is a 2-layer MLP that takes $(x_t, t)$ and predicts noise. After training, visualize the learned score field and run DDPM sampling. Compare the distribution of generated samples to the original Gaussians.

---

## Further Reading

- Kingma, D. & Welling, M. (2013) — *Auto-Encoding Variational Bayes*. arXiv:1312.6114. The VAE paper.
- Goodfellow, I., et al. (2014) — *Generative Adversarial Networks*. NeurIPS. arXiv:1406.2661.
- Arjovsky, M., Chintala, S., Bottou, L. (2017) — *Wasserstein GAN*. arXiv:1701.07875.
- Ho, J., Jain, A., Abbeel, P. (2020) — *Denoising Diffusion Probabilistic Models* (DDPM). NeurIPS. arXiv:2006.11239.
- Song, J., Meng, C., Ermon, S. (2020) — *Denoising Diffusion Implicit Models* (DDIM). arXiv:2010.02502.
- Nichol, A. & Dhariwal, P. (2021) — *Improved Denoising Diffusion Probabilistic Models*. arXiv:2102.09672.
- Rombach, R., et al. (2022) — *High-Resolution Image Synthesis with Latent Diffusion Models*. CVPR. arXiv:2112.10752.
- Ho, J. & Salimans, T. (2022) — *Classifier-Free Diffusion Guidance*. NeurIPS Workshop.
- Peebles, W. & Xie, S. (2023) — *Scalable Diffusion Models with Transformers* (DiT). arXiv:2212.09748.
- Lipman, Y., et al. (2022) — *Flow Matching for Generative Modeling*. arXiv:2210.02747.
- Song, Y., et al. (2023) — *Consistency Models*. arXiv:2303.01469.
- Weng, L. (2021) — *What are Diffusion Models?* lilianweng.github.io. (Comprehensive blog post.)

---

## Related Topics

- [Neurons & MLPs](01-neurons-mlps.md) — VAE encoder/decoder and GAN networks are MLPs or CNNs
- [Backpropagation](02-backpropagation.md) — reparameterization trick enables backprop through sampling
- [Training Dynamics](03-training-dynamics.md) — KL annealing and GAN training tricks
- [CNNs](04-cnns.md) — U-Net (the diffusion denoiser) is a CNN with skip connections
- [RNNs & LSTMs](05-rnns-lstms-grus.md) — RNN-based generative models (historical)
- [Transformers & LLMs](../part-4-transformers-llms/README.md) — DiT uses Transformer architecture for diffusion; cross-attention for conditioning
- [Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — multimodal LLMs (GPT-4V, LLaVA) use VAE/CLIP encoders
