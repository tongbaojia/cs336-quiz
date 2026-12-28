# Lecture 17: Multimodal Models

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 17 (Spring 2026) |
| **Title** | Multimodal Models |
| **Unit** | [Unit 5: Alignment](../units/05-alignment.md) *(Spring 2026 Lecture 17 slot; conceptually a standalone bridge beyond text-only LMs)* |
| **Instructor** | Percy Liang |
| **Type** | Executable lecture (`lecture_17.py`) |
| **Edition** | Spring 2026 *(new; replaced Spring 2025's Policy Gradients walkthrough, now at [Extra lecture: Policy Gradients](20-policy-gradients-2025.md))* |
| **Spring 2026 Video** | [YouTube (`26FtD08ZpOU`, ~1:17)](https://www.youtube.com/watch?v=26FtD08ZpOU) |
| **Assignment** | None (no multimodal homework) |

---

## 2. Core Thesis & Big Picture

Every lecture through Lecture 16 built text-in, text-out models. The long-term north star is an **omni model**: any mix of text, images, audio, and video in (*understanding*), and any mix out (*generation*). Because Transformers scale best across modalities and expect a sequence of vectors, multimodal modeling reduces to two foundational questions:

1. **How do non-text modalities get *in*?** Convert raw signals (pixels, frames) into meaningful **continuous** or **discrete** tokens, then align them to a pretrained language model.
2. **How do non-text modalities get *out*?** Either discretize images into a shared autoregressive vocabulary (**Chameleon** / VQ-VAE) or pair continuous representations with a **diffusion** objective (**Transfusion** / external diffusion generator).

Across ViT, CLIP, SigLIP, LLaVA, LLaVA-OneVision, Qwen-VL/2-VL/3-VL, and Chameleon, two recurring laws dominate:
- **Detail costs context tokens:** higher resolution preserves OCR and fine graphics only by spending more sequence length (and KV cache).
- **Understanding and generation want opposite encoders:** semantic recognition can discard texture, whereas OCR and image generation depend on high-frequency pixel detail.

---

## 3. Key Concepts & Mechanics

### 3.1 Tokenizing Images: Continuous vs. Discrete & ViT

Raw pixels are too fine-grained for self-attention: a $336\times336$ RGB image has $112{,}896$ pixels ($338{,}688$ values) and $\approx 12.7\text{B}$ attention pairs, while a single pixel carries little meaning.

| Choice | What it is | Into the LM | Out of the LM | What it loses | Used by |
|---|---|---|---|---|---|
| **Continuous token** | Encoder output vector per patch | Project to LM width $d_L$ | Needs separate output head (e.g., diffusion) | Whatever the encoder's training goal didn't need | LLaVA, Qwen-VL family (most open VLMs) |
| **Discrete token** | Codebook ID from fixed vocabulary | Standard embedding lookup | Standard vocabulary softmax | Fine detail beyond codebook bits/patch | Chameleon |

**Vision Transformer (ViT)** ([Dosovitskiy et al. 2020](https://arxiv.org/abs/2010.11929)) slices an $H\times W\times 3$ image into non-overlapping $P\times P$ patches, flattens each to $\mathbb{R}^{3P^2}$, applies one learned linear projection $E\in\mathbb{R}^{d\times 3P^2}$, adds position embeddings, and runs a **bidirectional** Transformer encoder (no causal mask).

| Encoder | Input | Patch grid | Patch tokens |
|---|---|---|---|
| ViT-B/16 | $224\times224$ | $14\times14$ | 196 |
| ViT-L/14 | $224\times224$ | $16\times16$ | 256 |
| CLIP ViT-L/14@336px | $336\times336$ | $24\times24$ | 576 |
| SigLIP SO400M/14 | $384\times384$ | $27\times27$ | 729 |

- **No information has to be lost at projection:** $336\times336\times3 = 338{,}688$ floats map to $576\times1{,}024 = 589{,}824$ floats. Loss happens later, dictated by the training objective.
- **1D vs. 2D positions in fixed-size ViT:** On ImageNet 5-shot (ViT-B/16), learned 1D positions score `64.2%`, 2D `64.0%`, and none `61.4%`. With a fixed 196-slot grid the model learns layout implicitly; 2D positions become essential once resolution varies.
- **Resolution upscaling:** Keep $P$, feed a larger image, and interpolate position embeddings (CLIP trained at $224\times224$ then ran one extra epoch at $336\times336$: $256 \to 576$ tokens).

### 3.2 CLIP: Learning Semantics from Captions

**CLIP** ([Radford et al. 2021](https://arxiv.org/abs/2103.00020)) replaces manual class annotation (ImageNet: 1.28M images, 1,000 classes) with **400M** web `(image, caption)` pairs mined from 500K queries (up to 20K pairs each; unreleased, later reproduced by **OpenCLIP** on public **LAION-5B**, which itself used CLIP for filtering).

- **Encoders:** Best vision encoder is ViT-L/14@336px, a standard ViT with one extra layer norm before the transformer; its image vector comes from the class token. (The paper's **attention pooling** is in its ResNet encoders.) Text encoder is a 63M, 12-layer GPT-2 Transformer taking `[BOS] ... [EOS]` and outputting the top-layer `[EOS]` vector.
- **Objective:** Given a batch of $N = 32{,}768$ pairs, L2-normalize image and text vectors, form the $N\times N$ temperature-scaled cosine similarity matrix $S_{ij} = v_i^\top t_j / \tau$ (learned $\tau$, init `0.07`), and minimize symmetric cross-entropy along rows (image $\to$ caption) and columns (caption $\to$ image) — $2N$ coupled multiclass problems.
- **Why contrastive ranking wins:** OpenAI found predicting caption bag-of-words learned **3× faster** than autoregressive caption generation, and contrastive matching gave another **4×** (**12×** total). Exact caption wording is mostly noise. Unlike image-only contrastive learning (SimCLR), text supplies semantic abstraction ("dog" links a beagle and a poodle, which no crop or color jitter can).
- **Zero-shot classification:** Embed `"a photo of a {label}"` for each class and pick $\arg\max_k v^\top t_k$. CLIP reaches **76.2%** zero-shot on ImageNet, matching a supervised ResNet-50 without seeing ImageNet labels.
- **Limitations:**
  1. *Semantic compression:* captions rarely mention counts, spatial left/right, or small print, so CLIP drops them.
  2. *Preprocessing:* resize shorter side to 336 (bicubic) + center crop to $336\times336$ trims a third of a 3:2 photo and destroys dense text.
  3. *Batch coupling:* softmax couples every cell to all $N$ entries in its row/column, so it works best with large batches ($N=32{,}768$) and needs embeddings from every device.

### 3.3 SigLIP: Pairwise Binary Classification

**SigLIP** ([Zhai et al. 2023](https://arxiv.org/abs/2303.15343)) keeps the dual encoders and replaces the $2N$ softmaxes with $N^2$ **independent binary sigmoid losses** ($z_{ij}=+1$ on diagonal, $-1$ off-diagonal).

- **Why bias initialization matters:** At $N=32{,}768$, negatives outnumber positives $32{,}767:1$. Starting at $b=0$ produces an initial loss of $\approx 22{,}713$ per image (99.997% from negatives). Initializing scale $a=10$ and bias $b=-10$ predicts "no" at step 0, dropping initial loss to **11.5** per image (`10.0` positive + `1.5` negative).
- **System & batch-size payoffs:**
  - *Block-ring parallelism:* each device holds its local image/text shard, scores its diagonal block, then rotates text shards around a ring (as in [Lecture 8](08-parallelism-at-scale.md)) to score off-diagonal blocks and sum partial losses—no device ever materializes the full $N\times N$ matrix.
  - *Batch-size decoupling:* shrinking $N$ increases gradient variance without changing the objective. SigLIP clearly beats CLIP below 16K; authors scaled to 1M and found **32K is sufficient** (analogous to critical batch size in [Lecture 9](09-scaling-laws-basics.md)).
  - *Speed & data:* B/16 reaches `73.4%` zero-shot ImageNet in **5 days on 32 TPUv4** chips (paper compares CLIP at ~10 days on 256 TPUv3 cores). Trained on the English pairs of **WebLI** (10 billion images, 12 billion alt-texts, 109 languages; its builders trained PaLI on the best-matching 10%). **SigLIP 2** keeps the architecture and the sigmoid loss and adds captioning, self-distillation and masked-prediction losses for better per-patch features. The two are the usual vision encoders of open VLMs.
- **Using encoders inside VLMs:** Drop the final pooled vector and extract the **grid of patch vectors** from the last layers so spatial layout survives.

### 3.4 Standard VLM Recipe: LLaVA

**LLaVA** ([Liu et al. 2023](https://arxiv.org/abs/2304.08485)) established the modular **vision encoder + projector + pretrained LM** template (CLIP ViT-L/14 + linear matrix $W$ + Vicuna):

1. **Stage 1 (Alignment):** Freeze encoder and LM; train only $W$ on **595K** image-caption pairs. Freezing prevents a randomly initialized projector from sending destructive gradients into a pretrained LM (which only works because the LM is already pretrained).
2. **Stage 2 (Visual instruction tuning):** Keep encoder frozen; train $W$ and LM on **158K** visual conversations.
3. **Synthetic data from text-only GPT-4:** Feed MS COCO human captions + object bounding boxes as *text* into text-only GPT-4 to generate conversations (`58K`), detailed descriptions (`23K`), and complex reasoning (`77K`), then pair them back with the images. (Classic demo: identifying that a man ironing clothes on the back of a moving taxi is unusual.)
4. **Connector simplicity won:** LLaVA-1.5 beat elaborate resamplers (Flamingo Perceiver, BLIP-2 Q-Former) by switching to a **2-layer MLP**, raising resolution to 336, and adding task data.
5. **Where parameters live:** In LLaVA-OneVision 72B, the LM holds **72.7B**, the SigLIP encoder **~0.4B**, and the projector **72M**. Vision patch processing is local; world knowledge and reasoning live in the LM.

### 3.5 Resolution, Token Budgets & Video: LLaVA-OneVision

Fixed $336\times336$ inputs break OCR (`J` blurs into `I`). Models trade context tokens for resolution in three ways:

| Strategy | Example | Mechanism | Token cost |
|---|---|---|---|
| **Fixed budget** | Qwen-VL | Resize to $448\times448$ (1,024 patches) $\to$ 256 cross-attention queries | Fixed 256 (squeezes fine detail) |
| **Tiles (AnyRes)** | LLaVA-1.5-HD / NeXT / OneVision | Cut into crops of the encoder's size ($384\times384$ in OneVision) + 1 downsized overview; up to $6\times6$ crops, pooled beyond 9 | $729\,(1 + \text{crops})$, up to $7{,}290$ |
| **Native + 2×2 merge** | Qwen2-VL, Qwen3-VL | 2D RoPE ViT accepts arbitrary $H\times W$; MLP merges every $2\times2$ patches | $(H/(2P))(W/(2P)) + 2$, sides rounded to the nearest multiple of $2P$ |

**LLaVA-OneVision** ([Li et al. 2024](https://arxiv.org/abs/2408.03326); SigLIP + 2-layer MLP + Qwen2-72B) allocates roughly matched token budgets across modalities so repetitive video frames do not drown out training:
- **Single image:** 729 tokens/view, max $(1 + 9)\times729 = 7{,}290$.
- **Multi-image:** 729 tokens/image, max $12\times729 = 8{,}748$.
- **Video:** 196 tokens/frame, max $32\times196 = 6{,}272$.

**Data curriculum & transfer:** Quality over quantity, easy to hard (middle stage adds 4M "high-quality knowledge" examples, 99.8% synthetic captions from an earlier LLaVA). Skills compose across modalities: single-image charts transfer to multi-image table+chart comparison; single-image OCR + multi-image relational reasoning generalize to GUI screenshot agents; single-image visual prompting (circled region) generalizes to highlighted players in video.

**Does resolution pay off? (Qwen2-VL-7B ablation):**

| Tokens / image | InfoVQA (dense graphics) | OCRBench | MMMU (reasoning) |
|---:|---:|---:|---:|
| 64 | 28.9 | 572 | 53.3 |
| 576 | 65.7 | 828 | 52.8 |
| 1,600 | 75.0 | 824 | 52.9 |
| 3,136 | 77.3 | 786 | 53.4 |
| Native (avg 1,924) | 75.9 | **866** | 53.4 |

OCR and dense graphics require high token budgets; diagram reasoning (MMMU) barely moves, and upscaling small images too far hurts OCR (`828 → 786`).

### 3.6 The Qwen-VL Family (Qwen-VL → Qwen2-VL → Qwen3-VL)

| Dimension | Qwen-VL (2023) | Qwen2-VL (2024) | Qwen3-VL (2025) |
|---|---|---|---|
| **Vision encoder** | OpenCLIP ViT-bigG (1.9B) | DFN ViT (675M), 2D RoPE | SigLIP 2 SO400M ($P=16$) |
| **Connector** | 1-layer cross-attn (256 queries) | $2\times2$ merge + MLP | $2\times2$ merge + MLP + **DeepStack** |
| **Image tokens** | Fixed 256 | Dynamic ($28\times28$ px/tok) | Dynamic ($32\times32$ px/tok) |
| **LM positions** | 1D | **M-RoPE** (blocked) | **Interleaved M-RoPE** + text timestamps |
| **LM backbone** | Qwen-7B | Qwen2 (up to 72B) | Qwen3 dense & MoE (up to 235B-A22B) |
| **Max context** | 2K | 16K, tested to 80K (video capped at 16,384 tokens, 2 fps) | 256K (235B-A22B: 100% needle in 30-min video) |
| **Stages** | 1: enc+adapt (1.4B noisy) → 2: all (448px) → 3: adapt+LM (SFT) | 1: enc → 2: all → 3: LM (SFT) | Pretrain: merger (67B@8K) → all (~1T@8K, ~1T@32K, 100B@256K); Post: long-CoT SFT, distillation, RL |

*Note:* Grounding outputs (`<img>`, `<box>`, `<ref>`) in Qwen-VL are emitted as **plain text coordinates**—none of these VLMs generate pixels.

**Key architectural upgrades in Qwen2-VL & Qwen3-VL:**
- **M-RoPE (Multimodal RoPE):** Assigns every token a 3D position triple $(t, h, w)$ and splits rotary dimensions across the three axes. For text, $t = h = w$, reducing **identically to 1D RoPE** so pretrained LMs work unchanged. The next token resumes at $\max(t,h,w)+1$: a $32\times32$ image consumes **32** position IDs instead of 1,024, preserving long-context extrapolation.
- **Interleaved M-RoPE (Qwen3-VL):** RoPE pair $k \in \{0,\dots,63\}$ rotates at $\theta^{-k/64}$ (fast on low $k$, slow on high $k$). Qwen2-VL-7B ($\theta=10^6$) allocated blocks `[16 T, 24 H, 24 W]`:
  - *Time* (pairs `0–15`): wavelengths `6.3`–`160` positions $\Rightarrow$ no slow bands, long videos wrap.
  - *Height* (pairs `16–39`): wavelengths `199`–`28,000` $\Rightarrow$ no fast local bands.
  - *Width* (pairs `40–63`): wavelengths `35,000`–`5M` $\Rightarrow$ fastest pair turns only `0.0002 rad/step`, making a 40-column image nearly flat.
  - Qwen3-VL deals pairs out interleaved (`t, h, w, t, h, w, ...`) and uses $\theta=5\times10^6$, split `[24 T, 20 H, 20 W]`; the four slowest pairs go to time. Wavelengths: time `6.3`–`25M`, height `8.0`–`7.4M`, width `10`–`9.4M`, so every axis gets fast and slow pairs.
- **Explicit text timestamps:** Prefix each video step with text tokens like `<3.0 seconds>`, turning temporal queries into direct lookups instead of relying on implicit position IDs.
- **Square-root-normalized loss:** The paper names it without a formula. Read as dividing an example's summed token loss by $\sqrt{n}$ (also the lecture's reading), it sits between per-token averaging (a 10,000-token video counts 100× a 100-token chat) and per-example averaging (counts 1×), giving a 10× ratio.
- **DeepStack** ([Meng et al. 2024](https://arxiv.org/abs/2406.04334)): Extract features from multiple encoder depths (layers 8, 16 and 24 of 27 in Qwen3-VL-8B; the original method stacked features of a higher-resolution image), pass each through its own merger, and **add** them to the image token positions in the first three LM layers—injecting early edge/stroke features alongside late semantics with **zero extra tokens**.

### 3.7 Practical Systems Issues in Multimodal Training

- **I/O & media decoding:** Video/image decoding is far heavier than text tokenization; async preprocessing and data loading must overlap GPU compute or accelerators stall.
- **Information density & length imbalance:** Video produces thousands of redundant patch tokens while text is dense; handle via lower FPS (e.g., 2 fps), spatial pooling, token caps (16K), data-mixture reweighting, and square-root loss weighting.
- **KV cache cost:** Visual tokens are ordinary context tokens (see §4.5).

### 3.8 Chameleon, Early Fusion & Image Generation

**Chameleon** ([Chameleon Team 2024](https://arxiv.org/abs/2405.09818)) replaces late fusion with **early fusion**: discretize images into token IDs from a shared vocabulary, train a single autoregressive decoder on mixed text and image streams (Stage 1, 80%: 2.9T text, 1.5T text-image pairs, 400B interleaved; Stage 2, 20%: 50% Stage 1 + 50% higher quality), and generate interleaved text and images with one softmax.

- **VQ-VAE image tokenizer** ([van den Oord et al. 2017](https://arxiv.org/abs/1711.00937)): Encoder maps image to continuous latent grid $\to$ round each vector to nearest learned codebook entry (straight-through gradient estimator + codebook & commitment losses) $\to$ decoder reconstructs pixels. Chameleon encodes $512\times512$ RGB into $32\times32 = 1{,}024$ tokens from an **8,192-entry codebook** ($\log_2 8192 = 13$ bits/token = **1,664 bytes**, a **473× compression** vs. 786,432 bytes raw RGB). Small text inside $16\times16$ patches cannot fit in 13 bits, capping OCR.
- **Multimodal training instability:** Text has low next-token entropy while image patches have high entropy (exact shades/textures are hard to predict). Because softmax is shift-invariant, logits drifted and norms grew across modalities until bf16 diverged (~20% of an epoch on 7B without fixes). Required **QK-norm** (bounds attention logits), **z-loss** ($10^{-5}\log^2 Z$, anchors output softmax), and at 34B moving layer norms to block outputs (connecting directly to [Lecture 3](03-architectures-hyperparameters.md)).
- **Three routes to image generation:**

| Route | Mechanism | Trade-off |
|---|---|---|
| **Discrete tokens** (Chameleon) | Predict 1,024 codebook IDs autoregressively, then VQ-VAE decode | One model, one loss; quality & OCR capped by codebook |
| **In-transformer diffusion** (Transfusion) | One transformer: next-token CE on text + denoising loss on continuous patches | No quantization loss; two losses to balance; beat Chameleon at **<1/3 compute** |
| **Separate generator** | LM writes prompt or features $\to$ external diffusion model paints | High visual quality, modular; text bottleneck drops fine conditioning |

Percy Liang's assessment of frontier "natively multimodal" models: likely **continuous encoders on the way in, a Transformer in the middle, and diffusion on the way out**.

---

## 4. Equations & Back-of-the-Envelope Rules

### 4.1 ViT Patch Count & Projection
$$N = \frac{H}{P}\cdot\frac{W}{P}, \qquad z_i = E\,x_i + e^{\mathrm{pos}}_i, \quad x_i\in\mathbb{R}^{3P^2},\; E\in\mathbb{R}^{d\times 3P^2}$$
- Halving $P$ or doubling image side $\Rightarrow$ **4× tokens**, **16× attention pairs**.

### 4.2 CLIP Symmetric Contrastive Loss
$$\mathcal{L}_{\mathrm{CLIP}} = -\frac{1}{2N}\sum_{i=1}^{N}\left[\log\frac{e^{v_i^\top t_i/\tau}}{\sum_{j=1}^N e^{v_i^\top t_j/\tau}} + \log\frac{e^{v_i^\top t_i/\tau}}{\sum_{j=1}^N e^{v_j^\top t_i/\tau}}\right]$$
- Guessing loss at $N = 32{,}768$: $\ln(32{,}768) \approx 10.4\text{ nats}$.

### 4.3 SigLIP Pairwise Sigmoid Loss & Bias Check
$$\mathcal{L}_{\mathrm{SigLIP}} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{N}\log\sigma\!\left(z_{ij}\,(a\,v_i^\top t_j + b)\right), \qquad z_{ij} = \begin{cases}+1 & i=j\\-1 & i\neq j\end{cases}$$
- At $v_i^\top t_j = 0$, $N = 32{,}768$:
  - $b = 0$: $\ln 2 + 32{,}767\ln 2 = 0.69 + 22{,}712 \approx 22{,}713$ per image.
  - $b = -10$: $\ln(1+e^{10}) + 32{,}767\ln(1+e^{-10}) \approx 10.0 + 1.5 = 11.5$ per image.

### 4.4 Resolution Token Counts & KV Cache Cost
$$N_{\mathrm{AnyRes}} = 729\,(1 + \text{crops}), \qquad N_{\mathrm{native}} = \frac{H}{P m}\cdot\frac{W}{P m} + 2 \quad (m = 2)$$
- **Qwen2-VL ($P=14$, $m=2$, $28\times28$ px/token):** $224\times224 \to 16\times16 = 256$ patches $\to 64 + 2 = 66$ tokens.
- **Qwen3-VL ($P=16$, $m=2$, $32\times32$ px/token):** $1024\times1024 \to 32\times32 = 1{,}024$ tokens ($1920\times1080 \to 60\times34 = 2{,}040$ tokens after rounding; images under $256\times256$ are enlarged first).
- **KV cache (Qwen3-VL-8B, bf16):** $36\text{ layers} \times 8\text{ KV heads} \times 128\text{ dim} \times 2\text{ (K,V)} \times 2\text{ B} = 147{,}456\text{ B/token}$. A $1024\times1024$ image ($1{,}024$ tokens) occupies **151 MB** of KV cache (comparable to ~1.5 pages of text).

### 4.5 M-RoPE Wavelengths & Next-Position Rule
For head dim 128 (64 pairs) with base $\theta = 10^6$ (Qwen2-VL), pair $k$ has wavelength $\lambda_k = 2\pi\,\theta^{k/64}$:
- $k=0$: $\lambda = 6.3$; $k=15$: $\lambda = 160$; $k=16$: $\lambda = 199$; $k=39$: $\lambda \approx 28{,}000$; $k=40$: $\lambda \approx 35{,}000$ ($0.0002\text{ rad/step}$); $k=63$: $\lambda \approx 5\text{M}$.
- Next token position after an $H'\times W'$ grid starting at $p_0$: $p_{\text{next}} = p_0 + \max(H', W')$.

### 4.6 Square-Root Loss Normalization & VQ-VAE Compression
- **Qwen3-VL length weighting (likely form, not printed in the paper):** $\mathcal{L}_i \propto \frac{1}{\sqrt{n_i}}\sum_{j=1}^{n_i}\ell_{ij}$ (100× token ratio $\Rightarrow$ 10× weight ratio).
- **VQ-VAE loss:** $\mathcal{L}_{\mathrm{VQ}} = \|x - D(z_q)\|^2 + \|\mathrm{sg}[z_e] - e_{k^*}\|^2 + \beta\|z_e - \mathrm{sg}[e_{k^*}]\|^2$.
- **Chameleon compression:** $1{,}024\text{ tokens} \times \log_2(8{,}192)\text{ bits} = 13{,}312\text{ bits} = 1{,}664\text{ B}$ vs. $512\times512\times3 = 786{,}432\text{ B}$ (**473×**).

---

## 5. Code & Implementation Patterns

### 5.1 CLIP vs. SigLIP Loss Core

```python
# CLIP: coupled symmetric softmax (N x N)
v = normalize(image_encoder(images))        # [N, d]
t = normalize(text_encoder(captions))       # [N, d]
logits = (v @ t.T) / tau                    # [N, N], tau init 0.07
labels = torch.arange(N, device=v.device)
loss_clip = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

# SigLIP: independent pairwise sigmoid (a init 10, b init -10)
logits_sig = a * (v @ t.T) + b              # [N, N]
z = 2 * torch.eye(N, device=v.device) - 1   # +1 diagonal, -1 off-diagonal
loss_siglip = -F.logsigmoid(z * logits_sig).sum() / N
```

### 5.2 Standard VLM Sequence Splicing (LLaVA Style)

```python
img = vision_encoder(image)                 # [576, 1024] patch grid (no pooling)
img = projector(img)                        # [576, 4096] map to LM width
txt = lm.embed(tokens)                      # [T, 4096]
x = torch.cat([txt[:k], img, txt[k:]], dim=0)  # replace <image> placeholder
logits = lm(x)                              # next-token loss only on assistant text
```

---

## 6. What Changed from 2025

- **Curriculum swap:** Spring 2026 replaced Spring 2025's Lecture 17 (*Alignment — RL: Policy Gradients* in PyTorch) with this brand-new **Multimodal Models** lecture, noting the course would feel incomplete without covering how frontier models handle images and video. The 2025 Policy Gradients walkthrough is preserved on this site as [Extra lecture: Policy Gradients](20-policy-gradients-2025.md).
- **Minor source errata noted while verifying `lecture_17.py` and the recording:**
  - `lecture_17.py` writes `ViT-bigC` for Qwen-VL's OpenCLIP vision encoder; the actual model is **ViT-bigG** (1.9B).
  - In the lecture recording, DeepStack is casually attributed to the DeepSeek team; the cited paper ([Meng et al. 2024](https://arxiv.org/abs/2406.04334)) is by Meng et al. (not DeepSeek).

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Blaming patch projection for lost visual detail:** Projecting $14\times14\times3=588$ floats to $d=1{,}024$ is an *expansion*, not a bottleneck. Detail disappears because contrastive caption matching never asks the encoder to preserve counts or tiny text.
2. **Thinking VLMs generate images or bounding-box pixels:** LLaVA, OneVision, and Qwen-VL/2-VL/3-VL are multimodal **only on input**; bounding boxes are text tokens containing numbers.
3. **Training the projector and LM together from step 1:** Without freezing the pretrained LM during Stage 1 alignment, random projector outputs produce large garbage gradients that damage LM weights.
4. **Assuming more tokens always improve OCR:** In Qwen2-VL's ablation, forcing small images up to 3,136 tokens *hurt* OCRBench (`828 → 786`), while native resolution (`1,924` avg) hit `866`.
5. **Treating discrete image tokens as statistically identical to text tokens:** Higher patch entropy caused Chameleon's logits to drift and norms to explode until QK-norm, z-loss, and (at 34B) output-norm placement were added.
6. **Using CLIP's pooled vector in a VLM:** Always take the **patch grid** from the late ViT layers so spatial structure reaches the LM, not the single pooled classification vector.

---

## 8. Cross-Lecture Connections & Assignments

- **Tokenization ([Lecture 1](01-overview-tokenization.md)):** ViT patches and VQ-VAE codebooks play the role of BPE for pixels—choosing a semantic unit between raw bytes/pixels and whole documents/images.
- **Architecture & stability ([Lecture 3](03-architectures-hyperparameters.md)):** RoPE generalizes to 2D/3D **M-RoPE** and interleaved frequency bands; **QK-norm** and **z-loss** move from optional tricks to survival requirements in Chameleon.
- **Parallelism ([Lecture 8](08-parallelism-at-scale.md)):** SigLIP's distributed block-rotation loss reuses the ring communication pattern from Lecture 8.
- **Scaling & critical batch size ([Lecture 9](09-scaling-laws-basics.md)):** SigLIP decouples batch size from the objective and empirically hits saturation around 32K.
- **Inference & KV cache ([Lecture 10](10-inference.md)):** Image and video tokens consume ordinary KV cache (151 MB for one $1024\times1024$ image in Qwen3-VL-8B).
- **Data curation & mixing ([Lecture 13](13-data-curation.md), [Lecture 14](14-data-processing.md)):** Synthetic task data (LLaVA GPT-4 synthesis, OneVision's 99.8% synthetic middle stage) and modality balancing dominate VLM performance.
- **Alignment & RL ([Lecture 15](15-alignment-sft-rlhf.md), [Lecture 16](16-alignment-rlvr.md), [Extra lecture](20-policy-gradients-2025.md)):** Qwen3-VL finishes with long-CoT SFT, distillation, and RL.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Sources & References

- **Spring 2026 executable lecture:** [`lecture_17.py`](https://cs336.stanford.edu/lectures/?trace=lecture_17)
- **Spring 2026 video:** [YouTube (`26FtD08ZpOU`)](https://www.youtube.com/watch?v=26FtD08ZpOU)
- **Community notes (Spring 2026):** [narain1 Lecture 17](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-17.md)
- **Companion lesson and quiz:** [Lecture 17](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=17)
- **Key Papers Cited:**
  - Dosovitskiy et al. (2020), *ViT* ([arXiv:2010.11929](https://arxiv.org/abs/2010.11929))
  - Radford et al. (2021), *CLIP* ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020))
  - Cherti et al. (2022), *OpenCLIP* ([arXiv:2212.07143](https://arxiv.org/abs/2212.07143))
  - Chen et al. (2022), *PaLI / WebLI* ([arXiv:2209.06794](https://arxiv.org/abs/2209.06794))
  - Zhai et al. (2023), *SigLIP* ([arXiv:2303.15343](https://arxiv.org/abs/2303.15343))
  - Tschannen et al. (2025), *SigLIP 2* ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786))
  - Liu et al. (2023), *LLaVA* ([arXiv:2304.08485](https://arxiv.org/abs/2304.08485)) & *LLaVA-1.5* ([arXiv:2310.03744](https://arxiv.org/abs/2310.03744))
  - Li et al. (2024), *LLaVA-OneVision* ([arXiv:2408.03326](https://arxiv.org/abs/2408.03326))
  - Bai et al. (2023), *Qwen-VL* ([arXiv:2308.12966](https://arxiv.org/abs/2308.12966))
  - Wang et al. (2024), *Qwen2-VL* ([arXiv:2409.12191](https://arxiv.org/abs/2409.12191))
  - Bai et al. (2025), *Qwen3-VL* ([arXiv:2511.21631](https://arxiv.org/abs/2511.21631))
  - Meng et al. (2024), *DeepStack* ([arXiv:2406.04334](https://arxiv.org/abs/2406.04334))
  - van den Oord et al. (2017), *VQ-VAE* ([arXiv:1711.00937](https://arxiv.org/abs/1711.00937))
  - Chameleon Team (2024), *Chameleon* ([arXiv:2405.09818](https://arxiv.org/abs/2405.09818))
  - Zhou et al. (2024), *Transfusion* ([arXiv:2408.11039](https://arxiv.org/abs/2408.11039))
