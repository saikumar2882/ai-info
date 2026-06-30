# 8.3 Multimodal Models

> [← Part 8 index](README.md) · [Course home](../README.md)

**TL;DR.** Multimodal models process and generate more than one modality — text, images, audio, video, and increasingly arbitrary combinations. CLIP established the shared embedding space that powers most vision-language systems. Modern Vision-Language Models (VLMs) either bolt a pretrained vision encoder onto an LLM via a connector (LLaVA, BLIP-2, Flamingo) or train natively multimodal from scratch (Gemini, GPT-4o, Llama 4). Audio and video extend these ideas with temporal encoders. Understanding the connector architectures, training objectives, and failure modes is essential for building reliable multimodal applications.

## Definition

**Multimodal models** are neural networks that accept inputs from or produce outputs in more than one modality (text, images, audio, video, 3D, code, etc.). The key technical problem is *grounding*: establishing a shared representational space so that semantically related content across modalities is close together.

**Vision-Language Models (VLMs)** are the dominant subclass (mid-2026): they take images and text as input and produce text output (captions, answers, reasoning). Frontier models now extend to audio/video input and multimodal generation.

**CLIP** (Contrastive Language-Image Pretraining, Radford et al. 2021) is the foundational vision-language alignment technique: a dual encoder trained with a contrastive objective to bring matching image-text pairs together and push mismatched pairs apart in a shared embedding space.

## Intuition

Imagine a bilingual dictionary, except instead of mapping English words to French words, it maps images to sentences. CLIP builds such a dictionary by training on 400 million image-caption pairs scraped from the web: push "a photo of a dog" and an actual dog photo close together; push "a photo of a dog" and a car photo far apart.

Once you have this shared space, zero-shot classification becomes trivial: to classify an image, embed the image and all candidate class names, then find the closest text label. No task-specific training required.

VLMs take the next step: instead of just retrieving the closest text, they generate free-form text conditioned on the image. The challenge is connecting the vision encoder's output (a set of patch vectors) to an LLM's input (a sequence of token embeddings). The connector architecture is the key engineering decision.

## The Math

### CLIP Contrastive Loss

Given a batch of $N$ (image, text) pairs:
- Image embeddings: $\{\mathbf{i}_k\}_{k=1}^N$ from image encoder $f_I$
- Text embeddings: $\{\mathbf{t}_k\}_{k=1}^N$ from text encoder $f_T$
- Normalize: $\hat{\mathbf{i}}_k = \mathbf{i}_k / \|\mathbf{i}_k\|_2$, similarly for $\hat{\mathbf{t}}_k$

Compute the $N \times N$ similarity matrix scaled by learned temperature $\tau$:

$$S_{jk} = \hat{\mathbf{i}}_j^\top \hat{\mathbf{t}}_k / \tau$$

The diagonal entries $S_{kk}$ are the similarities of matched pairs. Apply cross-entropy in both directions:

$$\mathcal{L}_I = -\frac{1}{N}\sum_{k=1}^N \log \frac{\exp(S_{kk})}{\sum_{j=1}^N \exp(S_{kj})} \qquad \text{(image → text)}$$

$$\mathcal{L}_T = -\frac{1}{N}\sum_{k=1}^N \log \frac{\exp(S_{kk})}{\sum_{j=1}^N \exp(S_{jk})} \qquad \text{(text → image)}$$

$$\mathcal{L}_\text{CLIP} = \frac{1}{2}(\mathcal{L}_I + \mathcal{L}_T)$$

The temperature $\tau$ is learned (initialized at $\exp(-\ln(0.07))$ in the original paper) and is critical: too high makes all pairs similar; too low leads to numeric instability and collapse.

**Why symmetric?** Because "which text matches this image?" and "which image matches this text?" are dual tasks; optimizing both makes the embedding space more symmetric and useful for retrieval in either direction.

### ViT: Patchifying Images

The Vision Transformer (ViT, Dosovitskiy et al. 2020) divides an image $\mathbf{X} \in \mathbb{R}^{H \times W \times C}$ into $P \times P$ patches. With patch size $P=16$, a $224 \times 224$ image produces $N_p = (224/16)^2 = 196$ patches. Each patch is flattened and linearly projected:

$$\mathbf{e}_k = W_p \cdot \text{vec}(\mathbf{X}_{k}) + \mathbf{b}_p, \quad k=1,\ldots,N_p$$

A learnable $[\text{CLS}]$ token is prepended. Position embeddings are added. The resulting $(N_p + 1) \times d$ sequence is fed through standard Transformer layers. The $[\text{CLS}]$ token output is used as the global image representation $\mathbf{i}$.

### LLaVA Connector (MLP Projection)

LLaVA-1.5 (Liu et al. 2023) uses a two-layer MLP to project patch features into LLM token space:

$$\mathbf{v}_k = W_2\;\sigma(W_1 \mathbf{p}_k + \mathbf{b}_1) + \mathbf{b}_2, \quad k = 1,\ldots,N_p$$

where $\mathbf{p}_k \in \mathbb{R}^{d_\text{vis}}$ is the patch embedding from the CLIP ViT and $\mathbf{v}_k \in \mathbb{R}^{d_\text{llm}}$ is the corresponding visual token. These visual tokens are simply prepended to the text token sequence: $[\mathbf{v}_1, \ldots, \mathbf{v}_{N_p}, \mathbf{t}_1, \ldots, \mathbf{t}_L]$.

### Q-Former (BLIP-2)

BLIP-2's Q-Former uses $N_q$ learnable query tokens $\mathbf{Q} \in \mathbb{R}^{N_q \times d}$ that attend to image patch embeddings via cross-attention (image features are frozen):

$$\mathbf{Q}' = \text{CrossAttn}(\mathbf{Q}, \mathbf{P}, \mathbf{P}) = \text{softmax}\!\left(\frac{\mathbf{Q} W_Q \cdot ({\mathbf{P} W_K})^\top}{\sqrt{d_k}}\right) \mathbf{P} W_V$$

The $N_q$ output tokens (typically $N_q=32$, much smaller than the full $N_p=196+$ patch set) are then projected into LLM token space. This compresses the visual information substantially, reducing LLM context usage.

### Flamingo Cross-Attention

Flamingo (Alayrac et al. 2022) adds gated cross-attention layers between the LLM's existing self-attention layers. Each gate $\alpha$ starts at zero:

$$\mathbf{h}' = \mathbf{h} + \tanh(\alpha) \cdot \text{CrossAttn}(\mathbf{h}, \mathbf{V}, \mathbf{V})$$

where $\mathbf{h}$ is the text hidden state and $\mathbf{V}$ is the visual feature sequence. This preserves the pretrained LLM's behavior at initialization and allows the visual pathway to be smoothly introduced during training.

### Audio: Whisper Architecture

Whisper (Radford et al. 2022) processes 80-channel log-Mel spectrograms computed from 30-second audio windows. The spectrogram is patchified with patch size 2 along the time axis and fed through a convolutional stem before a Transformer encoder. The decoder generates tokens autoregressively. The audio tokens can be projected into a shared LLM space using the same connector techniques as vision.

## Code

```python
"""
Multimodal Models: From CLIP Zero-Shot to VLM Connectors
=========================================================
Runnable with: pip install transformers torch pillow requests
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import requests
from io import BytesIO


# ── 1. CLIP Zero-Shot Classification ─────────────────────────────────────────

def clip_zero_shot(image_url: str, candidate_labels: list[str]) -> dict[str, float]:
    """
    Classify an image without any task-specific training using CLIP.
    Returns a dict {label: probability}.
    """
    from transformers import CLIPProcessor, CLIPModel

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model.eval()

    # Fetch image
    response = requests.get(image_url, timeout=10)
    image = Image.open(BytesIO(response.content)).convert("RGB")

    # Wrap labels in template (improves zero-shot accuracy significantly)
    label_texts = [f"a photo of {label}" for label in candidate_labels]

    inputs = processor(
        text=label_texts,
        images=image,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        outputs = model(**inputs)
        # logits_per_image: (1, n_labels) — temperature-scaled dot products
        logits = outputs.logits_per_image
        probs = logits.softmax(dim=-1).squeeze()

    return {label: prob.item() for label, prob in zip(candidate_labels, probs)}


# ── 2. CLIP Image-Text Retrieval ─────────────────────────────────────────────

class CLIPRetriever:
    """
    Index a corpus of texts by their CLIP embeddings, then retrieve the closest
    match for a given image. This is the foundation of image search and
    cross-modal retrieval systems.
    """
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        self.text_embeddings: torch.Tensor = None
        self.texts: list[str] = []

    @torch.no_grad()
    def index_texts(self, texts: list[str]) -> None:
        """Encode and store text embeddings."""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        text_feats = self.model.get_text_features(**inputs)
        self.text_embeddings = F.normalize(text_feats, dim=-1)
        self.texts = texts

    @torch.no_grad()
    def retrieve(self, image: Image.Image, top_k: int = 3) -> list[tuple[str, float]]:
        """Find the top-k texts most similar to the image."""
        inputs = self.processor(images=image, return_tensors="pt")
        img_feat = F.normalize(self.model.get_image_features(**inputs), dim=-1)
        # Cosine similarities
        sims = (img_feat @ self.text_embeddings.T).squeeze()
        top_indices = sims.topk(min(top_k, len(self.texts))).indices.tolist()
        return [(self.texts[i], sims[i].item()) for i in top_indices]


# ── 3. VLM Connector Architectures ───────────────────────────────────────────

class LinearConnector(nn.Module):
    """Simplest connector: single linear projection (LLaVA-1.0 style)."""
    def __init__(self, vision_dim: int = 768, llm_dim: int = 4096):
        super().__init__()
        self.proj = nn.Linear(vision_dim, llm_dim)

    def forward(self, patch_features: torch.Tensor) -> torch.Tensor:
        # patch_features: (batch, num_patches, vision_dim)
        return self.proj(patch_features)  # (batch, num_patches, llm_dim)


class MLPConnector(nn.Module):
    """
    Two-layer MLP with GELU (LLaVA-1.5 style).
    Superior to linear for complex visual concepts.
    """
    def __init__(self, vision_dim: int = 1024, llm_dim: int = 4096):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, patch_features: torch.Tensor) -> torch.Tensor:
        return self.mlp(patch_features)


class QFormerConnector(nn.Module):
    """
    Simplified Q-Former (BLIP-2 style): learnable query tokens that
    cross-attend to image patch features, compressing N_patches → N_queries.
    """
    def __init__(
        self,
        vision_dim: int = 1408,
        llm_dim: int = 4096,
        n_queries: int = 32,
        n_heads: int = 8,
        n_layers: int = 6,
    ):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, vision_dim))
        # Cross-attention: queries attend to vision features
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=vision_dim,
            num_heads=n_heads,
            batch_first=True,
        )
        # Self-attention among queries
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=vision_dim, nhead=n_heads, batch_first=True
        )
        self.self_attn = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.proj = nn.Linear(vision_dim, llm_dim)

    def forward(self, patch_features: torch.Tensor) -> torch.Tensor:
        # patch_features: (batch, num_patches, vision_dim)
        B = patch_features.size(0)
        queries = self.queries.unsqueeze(0).expand(B, -1, -1)

        # Cross-attend: queries (Q) attend to patches (K, V)
        q_out, _ = self.cross_attn(queries, patch_features, patch_features)
        # Self-attend among queries
        q_out = self.self_attn(q_out)
        # Project to LLM dim
        return self.proj(q_out)  # (batch, n_queries, llm_dim)


class GatedCrossAttentionConnector(nn.Module):
    """
    Flamingo-style gated cross-attention: text hidden states attend
    to visual features, with a learned gate initialized to zero.
    """
    def __init__(self, d_model: int = 4096, n_heads: int = 16):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(1))  # starts at 0: pure LLM initially

    def forward(
        self,
        text_hidden: torch.Tensor,    # (batch, seq_len, d_model)
        visual_features: torch.Tensor, # (batch, n_patches, d_model)
    ) -> torch.Tensor:
        attn_out, _ = self.cross_attn(text_hidden, visual_features, visual_features)
        return text_hidden + torch.tanh(self.gate) * attn_out


# ── 4. Full Mini VLM Forward Pass ─────────────────────────────────────────────

class MiniVLM(nn.Module):
    """
    Toy VLM: CLIP ViT encoder + MLP connector + frozen-LLM prefix.
    For illustration — a real VLM needs a full autoregressive LLM decoder.
    """
    def __init__(self, vision_dim: int = 768, llm_dim: int = 2048):
        super().__init__()
        self.connector = MLPConnector(vision_dim=vision_dim, llm_dim=llm_dim)
        # In a real model: self.llm = AutoModelForCausalLM.from_pretrained(...)

    def prepare_inputs(
        self,
        patch_features: torch.Tensor,   # (B, N_patches, vision_dim)
        text_token_embeddings: torch.Tensor,  # (B, T, llm_dim)
    ) -> torch.Tensor:
        """
        Convert patch features to visual tokens and prepend to text tokens.
        The combined sequence is: [v_1, ..., v_N, t_1, ..., t_T]
        """
        visual_tokens = self.connector(patch_features)  # (B, N, llm_dim)
        combined = torch.cat([visual_tokens, text_token_embeddings], dim=1)
        return combined


# ── 5. Audio Spectrogram Processing (Whisper style) ──────────────────────────

def compute_log_mel_spectrogram(
    audio: torch.Tensor,  # (samples,) at 16kHz
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
) -> torch.Tensor:
    """
    Compute log-Mel spectrogram — the standard audio representation for
    Whisper-style audio encoders. Returns (n_mels, frames).
    """
    try:
        import torchaudio
        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        mel = mel_transform(audio.unsqueeze(0))
        log_mel = torch.log10(torch.clamp(mel, min=1e-10))
        # Normalize to [-1, 1] range
        log_mel = (log_mel + 4.0) / 4.0
        return log_mel.squeeze(0)
    except ImportError:
        print("torchaudio not installed; skipping spectrogram demo.")
        return torch.zeros(n_mels, 300)


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== VLM Connector Architecture Comparison ===\n")

    B, N_patches = 2, 196   # batch=2, 196 patches from a 224×224 / P=16 ViT
    vision_dim = 768         # CLIP ViT-B/32 output dim

    patch_feats = torch.randn(B, N_patches, vision_dim)

    # Linear connector
    linear = LinearConnector(vision_dim=vision_dim, llm_dim=4096)
    out = linear(patch_feats)
    print(f"Linear connector:   {patch_feats.shape} → {out.shape}")

    # MLP connector
    mlp = MLPConnector(vision_dim=vision_dim, llm_dim=4096)
    out = mlp(patch_feats)
    print(f"MLP connector:      {patch_feats.shape} → {out.shape}")

    # Q-Former connector (compresses 196 → 32 tokens)
    qformer = QFormerConnector(vision_dim=vision_dim, llm_dim=4096, n_queries=32, n_layers=2)
    out = qformer(patch_feats)
    print(f"Q-Former connector: {patch_feats.shape} → {out.shape}  (compressed!)")

    print("\n=== Mini VLM Forward Pass ===")
    vlm = MiniVLM(vision_dim=vision_dim, llm_dim=2048)
    text_embeds = torch.randn(B, 20, 2048)  # 20 text tokens
    combined = vlm.prepare_inputs(patch_feats, text_embeds)
    print(f"Combined VLM input: {combined.shape}  (196 visual + 20 text tokens)")

    print("\n=== Audio Spectrogram ===")
    audio = torch.zeros(16000 * 3)  # 3 seconds of silence
    spec = compute_log_mel_spectrogram(audio)
    print(f"Log-Mel spectrogram: {spec.shape}  (80 mels × {spec.shape[1]} frames)")
```

```python
"""
Hallucination Evaluation for VLMs
==================================
LLM-as-judge approach to detect visual hallucination:
the model claims things not present in the image.
"""

import json


HALLUCINATION_JUDGE_PROMPT = """You are an objective judge evaluating whether an AI assistant's
description of an image contains hallucinations — claims about objects, people, text, or
attributes that are NOT present in the actual image.

You will be given:
1. A list of objects and attributes ACTUALLY PRESENT in the image (ground truth)
2. The AI assistant's description of the image

Evaluate the description for:
- Object hallucination: mentions objects not in the image
- Attribute hallucination: wrong color, count, size, position
- Relation hallucination: wrong spatial or semantic relationships
- Text hallucination: claims text that doesn't exist

Respond in JSON: {{
  "hallucinated_claims": [list of specific hallucinated statements],
  "severity": "none" | "minor" | "major",
  "explanation": "brief explanation"
}}

GROUND TRUTH (what's actually in the image):
{ground_truth}

AI DESCRIPTION TO EVALUATE:
{description}"""


def evaluate_hallucination(
    ground_truth: list[str],
    model_description: str,
    judge_fn,   # callable(prompt: str) -> str
) -> dict:
    """
    Use an LLM judge to evaluate whether a VLM's description hallucinates.
    Returns structured hallucination report.
    """
    prompt = HALLUCINATION_JUDGE_PROMPT.format(
        ground_truth="\n".join(f"- {item}" for item in ground_truth),
        description=model_description,
    )
    response = judge_fn(prompt)
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        return {"error": "Judge returned invalid JSON", "raw": response}


# Example usage (with mock judge):
def mock_judge(prompt: str) -> str:
    # In production: call your LLM API here
    return json.dumps({
        "hallucinated_claims": ["a red bicycle leaning against the wall"],
        "severity": "minor",
        "explanation": "The description mentions a bicycle not present in the ground truth.",
    })

ground_truth = ["a brown dog sitting on grass", "a tennis ball near the dog", "sunny weather"]
description = "A brown dog sits on grass with a tennis ball. There is a red bicycle leaning against the wall behind the dog."
result = evaluate_hallucination(ground_truth, description, mock_judge)
print("Hallucination evaluation:", json.dumps(result, indent=2))
```

## Diagrams

![CLIP Dual Encoder Architecture](../../assets/part8-clip-dual-encoder.svg)

The diagram above shows CLIP's dual-encoder structure: image patches flow through a ViT image encoder; text tokens flow through a Transformer text encoder; both produce embeddings that are projected into a shared space. The contrastive training objective maximizes similarity on the diagonal of the similarity matrix (matched pairs) and minimizes it off-diagonal (mismatched pairs).

## Best Practices & How to Improve

### Building Reliable VLM Applications

**1. Choose the right connector for your compute budget.**
- **Linear connector**: fastest inference, lowest quality, sufficient for simple classification or retrieval tasks.
- **MLP (LLaVA-1.5 style)**: best quality-to-cost ratio for most production use cases; 2-3% quality gain over linear with negligible extra cost.
- **Q-Former**: reduces visual tokens (196 → 32), cutting LLM context length; useful when LLM context is expensive.
- **Gated cross-attention (Flamingo)**: preserves LLM text quality best; good for few-shot multimodal in-context learning.
- **Native early fusion** (Gemini, GPT-4o style): best overall quality, requires training from scratch.

**2. Always evaluate on visual hallucination explicitly.**
VLMs routinely hallucinate objects, text, colors, and counts. Add a hallucination evaluation to every benchmark suite: use POPE (object hallucination), MME (multi-task evaluation), or an LLM-as-judge setup as shown above.

**3. Use higher resolution for document/OCR tasks.**
CLIP ViT-B/32 at 224×224 is too low-resolution for reading text in images. For documents: use LLaVA-HD, InternVL, or Qwen-VL which tile the image into higher-resolution crops. Alternatively, combine a dedicated OCR step with VLM reasoning.

**4. Handle image preprocessing consistently.**
The CLIP image preprocessor (specific resize, center crop, normalization) must match exactly what was used during training. Never use different preprocessing at inference. This is a very common bug.

**5. Leverage CLIP embeddings as a routing/filtering layer.**
Before sending an image to an expensive VLM API, use CLIP similarity to: (a) filter out irrelevant images, (b) route to specialized models (medical images → medical VLM), (c) check image quality. CLIP inference is ~10ms on CPU; VLM inference is ~500ms-5s.

**6. For production video, process keyframes not every frame.**
Video VLMs (LLaVA-Video, Video-LLaVA) typically sample 8-32 keyframes from a video. Use scene change detection (PySceneDetect) to select informative frames rather than uniform sampling. This cuts cost by 10-50x with minimal quality loss for most tasks.

**7. Evaluate cross-modal retrieval quality before building on it.**
When building an image search system on CLIP embeddings, evaluate Recall@K (e.g., R@1, R@5) on a held-out query set. A common failure mode: CLIP performs well on typical photos but poorly on domain-specific imagery (medical scans, satellite images, technical diagrams) — fine-tune CLIP on domain data in these cases.

**8. Fine-tune the connector before the full model.**
When adapting a VLM to a new domain: first train only the connector (with both vision encoder and LLM frozen) for 1-2 epochs; then unfreeze the LLM for joint fine-tuning. This prevents catastrophic forgetting of the LLM's language abilities.

**9. For audio+text models, handle token budgets carefully.**
Audio tokenization produces many tokens (Whisper: ~30 tokens/second). For long audio, use summarization or hierarchical chunking to stay within context limits.

## Common Pitfalls & Debugging

| Pitfall | Symptom | Fix |
|---|---|---|
| Wrong image preprocessing | Model gives nonsensical answers for all images | Verify you're using the exact preprocessor from `from_pretrained()` |
| Hallucination on text in images | VLM confidently reads wrong text (OCR errors) | Use dedicated OCR (Tesseract, AWS Textract) + VLM reasoning |
| Context length overflow with many patches | Out-of-memory or truncated context | Use Q-Former connector or dynamic resolution |
| CLIP poor on domain-specific images | Zero-shot accuracy collapses on medical/satellite imagery | Fine-tune CLIP vision encoder on domain data |
| Visual tokens dominating LLM context | Text understanding degrades for long documents | Apply Q-Former compression; reduce image resolution |
| Temporal confusion in video | Model confuses order of events in video | Explicitly encode frame indices as text tokens alongside visual tokens |
| Multi-image confusion | Model conflates information from different images | Separate images with clear delimiters; use image-specific prefixes |
| Inference speed issues | VLM too slow for real-time use | Use quantized models (GGUF, AWQ), reduce image resolution, cache KV |
| Dataset contamination | VLM evaluates too high on benchmarks | Use contamination-aware datasets or manually curated test sets |

## 2026 State of the Art

*Mid-2026 snapshot — multimodal is one of the fastest-moving areas.*

**Vision-Language:**
- **GPT-4o** (OpenAI), **Claude Opus 4.5 + vision** (Anthropic), **Gemini Ultra** (Google): frontier closed models with native multimodality trained end-to-end.
- **Llama 4 Scout/Maverick** (Meta, 2025): open-weight natively multimodal models with 10M context; Llama 4 uses a Mixture of Experts architecture with an Early Fusion design.
- **Qwen-VL-Max** (Alibaba), **InternVL2** (Shanghai AI Lab): top open-weight VLMs as of mid-2026.
- **LLaVA-NeXT / LLaVA-HD**: continued iterative improvement on the open-source LLaVA line.

**Audio and Video:**
- **Whisper v3** remains the gold standard open-source ASR; **Gemini** and **GPT-4o** handle audio natively (live conversation, music understanding).
- **Video-LLaMA**, **Video-LLaVA**, **LLaVA-Video**: open-weight video VLMs; Gemini handles long video natively (multi-hour context).

**Any-to-Any:**
- **GPT-4o** can generate speech, images, and text jointly — the first mainstream any-to-any system.
- **Unified-IO 2** (Allen AI): research system for any-to-any generation across text, image, audio, video, 3D.

**Benchmarks (mid-2026 snapshot):**
- **MMMU** (Massive Multidisciplinary Multimodal Understanding): top models ~72–78% (snapshot).
- **MMBench**, **MME**, **POPE**: standard VLM quality benchmarks.
- **OCRBench**: text reading in images; specialized models (GOT-OCR) outperform general VLMs.

**Architecture trends:**
- Native early fusion is replacing bolt-on approaches for frontier models.
- Dynamic resolution (processing high-res crops) is becoming standard.
- Video and audio are being integrated natively, not as separate modalities.

## Hands-On Exercise

**Exercise 1: CLIP zero-shot benchmark.**
Use `openai/clip-vit-base-patch32` to run zero-shot classification on ImageNet-1k (or a subset). Compare performance with 10 label templates vs. 1 simple template. Try domain-specific images (medical, satellite) and observe where CLIP fails. Report Accuracy@1 for each condition.

**Exercise 2: Build a multimodal document Q&A system.**
Using LLaVA (open via `llava-hf/llava-1.5-7b-hf` on HuggingFace) or a VLM API, build a system that: (a) accepts a PDF or image of a document, (b) answers natural-language questions about it, (c) cites the relevant region of the document. Evaluate on 20 manual question-answer pairs.

**Exercise 3: Measure and mitigate hallucination.**
Take a VLM (LLaVA or an API) and evaluate it on the POPE benchmark (download from HuggingFace). Measure object hallucination rate. Experiment with prompt engineering (e.g., "Only describe what you can see with certainty. Do not infer or assume.") and measure whether hallucination drops.

## Further Reading

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP, arXiv:2103.00020, 2021)
- Dosovitskiy et al., *An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ViT, arXiv:2010.11929, 2020)
- Liu et al., *Visual Instruction Tuning* (LLaVA, arXiv:2304.08485, 2023)
- Liu et al., *Improved Baselines with Visual Instruction Tuning* (LLaVA-1.5, arXiv:2310.03744, 2023)
- Li et al., *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models* (arXiv:2301.12597, 2023)
- Alayrac et al., *Flamingo: a Visual Language Model for Few-Shot Learning* (arXiv:2204.14198, 2022)
- Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper, arXiv:2212.04356, 2022)
- Llama 4 Technical Report (Meta AI, 2025) — native multimodal MoE
- OpenAI GPT-4o System Card (2024) — any-to-any multimodality

## Related Topics

- [Safety, Alignment & Interpretability](01-safety-alignment-interpretability.md)
- [Frontier Directions](04-frontier-directions.md)
- [Transformers & Attention](../part-4-transformers-llms/README.md)
- [Applied LLM Engineering](../part-6-applied-llm-engineering/README.md) — multimodal RAG
- [Visual Deep Dives](../part-9-visual-deep-dives/README.md)
