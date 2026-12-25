# Lecture 03: Architectures, Hyperparameters

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 3 (`s2025-L03`) |
| **Title** | Architectures, hyperparameters |
| **Unit** | Unit 1: Basics |
| **Instructor** | Tatsunori Hashimoto |
| **Date (Spring 2025)** | 2025-04-08 |
| **Type** | Slides |
| **Editions** | Spring 2025 (2nd offering), Spring 2026 (3rd offering) |
| **Spring 2025 Video** | https://www.youtube.com/watch?v=ptFiH_bHnJw |
| **Spring 2026 Video** | https://www.youtube.com/watch?v=lVynu4bo1rY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=3 (1:29:14) |
| **Spring 2025 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_ |
| **Spring 2026 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignment** | Assignment 1: Basics ([GitHub](https://github.com/stanford-cs336/assignment1-basics/tree/spring2025)) |

---

## 2. Core Thesis & Big Picture

*Theme:* "The best way to learn is hands-on experience; the second best way is to learn from others' experience."

Across 19+ dense model releases in the year preceding Spring 2025, there is **low consensus** on many architectural details—**except pre-norm**—and a general convergence toward **LLaMA-like** decoders:

| Axis | Original Transformer (2017) | Modern Decoder (LLaMA-like) | Confidence / Driver |
|---|---|---|---|
| **Norm placement** | Post-norm | **Pre-norm** (unnormalized residual) | **Strong consensus** (gradient stability) |
| **Norm type** | LayerNorm | **RMSNorm** | Cheap efficiency (memory traffic) |
| **Biases** | Present | **None** | Memory + stability |
| **FFN activation** | ReLU, $d_{ff} = 4 d_{\text{model}}$ | **SwiGLU**, $d_{ff} \approx \frac{8}{3} d_{\text{model}}$ | Small consistent gain |
| **Positions** | Sinusoidal absolute | **RoPE** (rotary) | Relative inner product; context-extendable |
| **Attention** | MHA | **GQA** (or MQA) | Hard inference win (KV cache bandwidth) |
| **Stability** | Warmup | QK-norm, z-loss, soft-capping | Prevents softmax blow-ups |

The major remaining differences across modern frontier models concentrate in **position embeddings, activations, and tokenization**.

---

## 3. Key Concepts & Mechanics

### 3.1 Normalization: Pre-Norm vs. Post-Norm, "Double Norm", and RMSNorm
- **Post-norm** puts normalization *on* the residual highway: $x_{l+1} = \mathrm{Norm}(x_l + F(x_l))$. Almost no modern LM does this (OPT-350M is an exception; BERT was post-norm). Post-norm suffers gradient attenuation and spikes (Xiong 2020; Salazar & Nguyen 2019). When it does train, it is not worse: Liu et al. (2020) found it better than pre-norm in 7 of the 8 machine-translation settings where it converged, but it diverged in the other 7 of 15.
- **Pre-norm** moves normalization *inside* the sublayer: $x_{l+1} = x_l + F(\mathrm{Norm}(x_l))$, keeping an **unnormalized identity residual path**. Originally praised for removing warmup; today valued for stability and larger learning rates (large runs still use warmup).
- **Non-residual post-norm / "Double norm":** Grok and Gemma 2 apply norms *both* before and after the sublayer (but *outside* the residual stream: $x_{l+1} = x_l + \mathrm{Norm}(F(\mathrm{Norm}(x_l)))$). OLMo 2 uses *only* non-residual post-norm ($x_{l+1} = x_l + \mathrm{Norm}(F(x_l))$).
- **RMSNorm vs. LayerNorm:** RMSNorm (Zhang & Sennrich 2019) drops mean subtraction and the additive bias term:
  $$\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot \gamma$$
  *Why does it matter if norms are only ~0.17% of FLOPs?* Because **FLOPs ≠ runtime**! Norms are memory-bandwidth-bound (Ivanov et al. 2020, BERT-large training profile: statistical normalization ops — LayerNorm and softmax combined — are ~0.17% of FLOPs but **~25.5% of runtime**). RMSNorm trims part of that bandwidth share. Narang et al. (2021) also report a small quality gain.
- **Dropping bias terms:** Most modern linear layers drop biases for the same reasons (memory traffic + optimization stability), with little measured cost in quality.

### 3.2 Activations & Gated Linear Units (*GLU)
- **ReLU:** $\max(0, xW_1)W_2$ (Original Transformer, T5, Gopher, Chinchilla, OPT).
- **GeLU:** $x\,\Phi(x)$ (GPT-1/2/3, GPT-J, GPT-NeoX, BLOOM).
- **Gated variants (GLU family):** Augment the first projection with an elementwise linear gate $xV$, adding a **third** weight matrix:
  $$\mathrm{FF}_{\text{SwiGLU}}(x) = \big(\mathrm{SiLU}(xW_1) \odot xV\big) W_2, \qquad \mathrm{SiLU}(z) = z\,\sigma(z)$$
  - **GeGLU:** T5 v1.1, mT5, LaMDA, Gemma 2/3.
  - **SwiGLU:** LLaMA 1/2/3, PaLM, Mistral, OLMo, Phi-3, most post-2023 models.
  - **Outliers:** Nemotron-340B (squared ReLU), Falcon 2 11B (ungated GeLU).
- Shazeer (2020) and Narang et al. (2021) show small but consistent parameter-matched gains from *GLU ("divine benevolence"—empirical, not derived from theory).

### 3.3 Serial vs. Parallel Transformer Blocks
- Standard blocks are serial (Attention → FFN).
- **Parallel blocks** (GPT-J, PaLM, GPT-NeoX, Cohere Command A, Command R+, Falcon 2 11B) compute Attention and FFN in parallel. They can share one LayerNorm (PaLM does; GPT-NeoX uses two), and their matmuls can be fused for a compute win.

### 3.4 Position Embeddings & RoPE
| Scheme | Mechanism | Notable Models |
|---|---|---|
| **Sinusoidal absolute** | Add fixed sine/cosine vector $PE_i$ | Original Transformer |
| **Learned absolute** | Add learned vector $u_i$ | GPT-1/2/3, OPT |
| **Relative** | Add a relative-offset term to the attention logits | T5, Gopher, Chinchilla |
| **RoPE** (Su et al. 2021) | Rotate 2-D coordinate pairs of $Q, K$ by $i\theta_k$ at **every layer** | GPT-J, PaLM, LLaMA, most 2024+ |

- **Design goal:** $\langle f(x,i), f(y,j)\rangle = g(x, y, i-j)$ (purely relative). Absolute schemes leave cross-terms like $\langle PE_i, v_y\rangle$.
- **Trick:** Inner products are invariant to rotation, so RoPE rotates pairs of coordinates in 2-D by angle $i\theta_k$:
  $$(R_i q)^\top (R_j k) = q^\top R_{j-i} k$$
- Reapplied at **every attention layer** (not just the input) to preserve relative-position invariance.
- **Beyond the trained length**, quality drops because the *low-frequency* pairs reach angles never seen in training; high-frequency pairs have already gone through full circles. NTK-aware scaling raises the base, position interpolation compresses all positions equally, and YaRN slows the low-frequency pairs while leaving the high-frequency ones alone (`arxiv:2309.00071`).

### 3.5 Hyperparameters: Broad Basins vs. Systems Constraints
| Hyperparameter | Consensus Range | Exceptions / Empirical Data (from [Lecture 3 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%203%20-%20architecture.pdf)) |
|---|---|---|
| **$d_{ff} / d_{\text{model}}$** | `4` (ungated), `8/3 ≈ 2.67` (GLU) | Flat basin ~1–10× (Kaplan 2020). GLU examples: PaLM `4`, Mistral 7B / LLaMA-2 70B `3.5`, LLaMA-1 65B (listed as 70B on slide) / DeepSeek 67B `2.69` (slide: `2.68`), Qwen 14B `2.67`, Yi 34B `2.85`, T5 v1.1 `2.5`. Outlier: **T5-11B** (`d_ff=65536, d_model=1024`, **64×**), reverted in T5 v1.1. Gemma 2 `8×` (per GLU branch this holds for 27B; for 2B and 9B, `8×` sums the two branches and the per-branch ratio is `4×`). |
| **$(n_{\text{heads}} \cdot d_{\text{head}}) / d_{\text{model}}$** | `1.0` ($d_{\text{head}} \approx 64\text{–}128$) | GPT-3 (`96×128 = 12288`, `1`), LLaMA-2 (`64×128 = 8192`, `1`), T5 v1.1 (`64×64 = 4096`, `1`). Exceptions: **T5** (`128×128` vs `1024`, ratio **16**), LaMDA (`2`), PaLM (`48×256` vs `18432`, `0.67`; the slide has a typo, see §9). |
| **Aspect ratio ($d_{\text{model}} / n_{\text{layer}}$)** | `100–200` | BLOOM `205`, T5 v1.1 `171`, PaLM 540B `156`, GPT-3/OPT/Mistral/Qwen `128`, LLaMA/LLaMA-2/Chinchilla `102`, T5-11B `43`, GPT-2 `33`. Deep models hurt parallelism & latency (Tay 2021). |
| **Vocab size** | `30–50k` mono; `100–250k` multi | Mono: T5 `32,128`, LLaMA `32,000`, Orig. Transformer `37,000`, GPT `40,478`, GPT-2/3 `50,257`. Multi: Yi `64,000`, DeepSeek `100,000`, GPT-4 `100,276`, Qwen `152,064`, mT5 `250,000`, Command A `255,000`, PaLM `256,000`. |
| **Dropout / Weight decay** | Dropout `0` (modern); WD `0.1` | Older models (Orig. Transformer, GPT-2/3, T5, OPT) used dropout `0.1`. Newer models (LLaMA, PaLM, T5 v1.1) drop dropout (single-epoch, trillions of tokens) except Qwen 14B (`0.1`). Standard LLM AdamW uses decoupled WD `0.1` ($\beta_1 = 0.9, \beta_2 = 0.95, \epsilon = 10^{-8}$); Andriushchenko et al. (2023) show WD controls **optimization dynamics** (interacting with cosine LR), *not* overfitting. |

### 3.6 Stability Tricks (Taming Softmaxes)
Softmaxes explode due to exponentials and near-zero denominators. Three defenses:
1. **Output z-loss** (PaLM, Baichuan 2, DCLM, OLMo 2): add $c \cdot (\log Z)^2$ ($c \approx 10^{-4}$ in PaLM) where $Z = \sum_j e^{z_j}$ is the output softmax partition function, anchoring $\log Z \approx 0$ so shift-invariant logits cannot drift into numerical instability.
2. **QK-norm** (Dehghani 2023, Idefics, Chameleon, DCLM, OLMo 2, Gemma 3): apply RMSNorm/LayerNorm to $Q$ and $K$ *before* attention softmax.
3. **Logit soft-capping** (Gemma 2): soft-cap logits via $c \cdot \tanh(\cdot / c)$ (may incur slight perf overhead).

### 3.7 Attention Variants: MQA, GQA & Sliding Window
- **Prefill / Training attention:** parallel over sequence → high arithmetic intensity → **compute-bound**.
- **Incremental decoding:** one token at a time, re-reading the entire **KV cache** → arithmetic intensity drops to $O\big((\frac{n}{d} + \frac{1}{b})^{-1}\big)$ → **memory-bandwidth-bound**!
- **MQA** (Shazeer 2019): $H$ query heads share **1** K/V head. Cuts KV cache by $H\times$; small perplexity hit.
- **GQA** (Ainslie 2023): $H$ query heads share **$G$** K/V heads ($G=H$ is MHA, $G=1$ is MQA). Cuts KV cache by $H/G\times$ with negligible quality loss (e.g., LLaMA-2 70B, LLaMA 3, Mistral 7B, Qwen2). DeepSeek-V2/V3 use MLA instead.
- **Sparse / Sliding Window Attention (SWA):** Restricts attention to local window (Mistral lets depth extend effective context). Modern hybrid trick: interleave **NoPE** full attention (long-range) with **RoPE + SWA** (short-range), e.g., every 4th layer full in **Cohere Command A**. LLaMA 4 and Gemma also interleave full and restricted layers; the slides list them as SWA + full attention with RoPE.

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Parameter-matched GLU width:**
   - Standard FFN has 2 matrices ($2 d_{\text{model}} d_{ff}$); GLU has 3 matrices ($3 d_{\text{model}} d'_{ff}$).
   $$3 d'_{ff} = 2 \cdot (4 d_{\text{model}}) \implies d'_{ff} = \frac{8}{3} d_{\text{model}} \approx 2.67\, d_{\text{model}}$$

2. **RoPE 2-D rotation block:**
   $$R_{i,k} = \begin{pmatrix} \cos i\theta_k & -\sin i\theta_k \\ \sin i\theta_k & \cos i\theta_k \end{pmatrix}, \qquad (R_i q)^\top (R_j k) = q^\top R_{j-i} k$$

3. **KV-cache footprint:**
   $$\text{KV bytes} = 2 \cdot b \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot T \cdot (\text{bytes/elem})$$
   - *Worked example (LLaMA-2 70B style: $n_{\text{layers}}=80, n_{kv}=8, d_{\text{head}}=128, b=1, T=4096$, bf16 = 2 B):*
     $2 \times 1 \times 80 \times 8 \times 128 \times 4096 \times 2 = 1.34 \times 10^9$ bytes ≈ **1.34 GB** (vs. **10.7 GB** with MHA $n_{kv}=64$, an **8×** savings!).

4. **Attention arithmetic intensity (Shazeer 2019 / [Lecture 3 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%203%20-%20architecture.pdf)):**
   Let $b$ = batch size, $n$ = sequence length, $d = d_{\text{model}}$, $h$ = query heads, $k = d_{\text{head}}$ ($d = hk$):
   - Training/prefill: $\Theta\big((\frac{1}{k} + \frac{1}{bn})^{-1}\big)$ (high; compute-bound)
   - Incremental decode (MHA): $\Theta\big((\frac{n}{d} + \frac{1}{b})^{-1}\big)$ (low; memory-bound — maximized by large batch $b$ and short length $n$)
   - Incremental decode (MQA): $\Theta\big((\frac{1}{d} + \frac{n}{dh} + \frac{1}{b})^{-1}\big)$ (reduces the $n/d$ KV-cache term by factor $h$; GQA with $n_{kv}$ KV heads gives $\frac{n \cdot n_{kv}}{dh}$)

---

## 5. Code & Implementation Patterns

Note: Lecture 3 is a **slides-only** lecture with no official code. The snippet below was written for these notes to illustrate the RoPE and SwiGLU specs:

```python
# SwiGLU FFN (no bias; d_ff ≈ 8/3 * d_model)
def swiglu(x, W1, V, W2):
    return (F.silu(x @ W1) * (x @ V)) @ W2

# GQA KV-head expansion
def repeat_kv(k, num_groups):  # k: (B, n_kv, T, d_head)
    return k.repeat_interleave(num_groups, dim=1)
```

*(More snippets in the [companion lesson](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=3).)*

---

## 6. Spring 2025 → Spring 2026 Delta

- Spring 2026 also uses [slides](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf).
- Based on [narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-03.md), **no major structural change** occurred in Lecture 3: the core topics (pre-norm/double-norm, RMSNorm, *GLU, serial/parallel blocks, RoPE, consensus hyperparameters, z-loss/QK-norm/soft-capping, MHA/MQA/GQA, sliding-window/hybrid attention) are virtually identical to Spring 2025.
- Note that the long-context *attention alternatives* (linear attention, Mamba-2, Gated DeltaNet, DeepSeek Sparse Attention) were placed in **Spring 2026 Lecture 4** (covered in [Lecture 04](04-mixture-of-experts.md)).

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **"Double norm" ≠ post-norm:** Putting a second norm *after* the sublayer but *before* the residual addition ($x + \mathrm{Norm}(F(x))$) keeps the residual stream clean. Original post-norm ($\mathrm{Norm}(x + F(x))$) sits *on* the residual path.
2. **Don't judge RMSNorm by FLOPs alone:** Statistical normalization (LayerNorm + softmax) is only ~0.17% of FLOPs in BERT-large yet ~25.5% of runtime (Ivanov et al. 2020); RMSNorm cuts low-intensity HBM traffic.
3. **RoPE is applied at every layer, not once at the input.** And unlike absolute embeddings, it is multiplicative (no cross-terms).
4. **Weight decay in LLM pretraining is for optimization dynamics**, not classic overfitting prevention (single-epoch, $D \gg N$).
5. **Convergence ≠ optimality proof:** Tatsu emphasizes that many teams copy LLaMA defaults because they lie in a broad flat basin set by systems constraints—not because every exact number was rigorously ablated.

---

## 8. Cross-Lecture Connections & Assignments

- **Prev:** [Lecture 02: PyTorch, Resource Accounting](02-pytorch-resource-accounting.md) explains arithmetic intensity and why memory-bound norms/KV-cache reads dominate wall-clock time.
- **Next:** [Lecture 04: Mixture of Experts](04-mixture-of-experts.md) replaces the dense FFN with sparse experts (and in S2026 adds attention alternatives).
- **Downstream Across Units:** [Lecture 06: Kernels, Triton](06-kernels-triton.md) (fusing memory-bound norms & activations), [Lecture 10: Inference](10-inference.md) (KV-cache footprint & GQA/MQA bandwidth savings during decode), [Lecture 11: Scaling Laws (Details)](11-scaling-laws-details.md) (hyperparameter scaling, LR/WD & QK-norm stability at scale), and [Lecture 18: Guest — Dan Fu (S2026)](18-guest-dan-fu-inference-2026.md) (production attention & RoPE/serving kernels).
- **Unit Synthesis:** [Unit 1: Basics](../units/01-basics.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 1 (Basics)](../assignments.md) implements the modern pre-norm + RMSNorm + SwiGLU + RoPE decoder-only Transformer without biases.

---

## 9. Errata in the Official Materials

- S2025 slides, attention-head table: PaLM is listed with head dimension 258 (it is 256) and ratio 1.48. That ratio is $d_{\text{model}} / (n_{\text{heads}} \cdot d_{\text{head}})$, the inverse of the other rows; the consistent value is about 0.67.
- S2025 slides, norms: PaLM is listed under RMSNorm. The PaLM paper describes LayerNorm without biases.
- S2025 slides, activations: Falcon 2 11B is listed as ReLU and Phi-3 as GeGLU. Their released configs use an ungated GeLU and SiLU gating (SwiGLU).
- S2025 slides, QK-norm: Gemma 2 is listed. Gemma 2 uses logit soft-capping; the Gemma 3 report says QK-norm replaced it.
- S2025 slides, vocabulary table: GPT is listed as 40,257. The released GPT-1 vocabulary has 40,478 entries.
- S2025 slides, RMSNorm formula: the $1/d$ under the square root is missing.
- S2025 slides, FFN ratio table: lists "LLaMA 70B" at `2.68` — LLaMA-1 maxed out at 65B (`22016/8192 = 2.6875`), whereas LLaMA-2 70B uses `28672/8192 = 3.5`.
- S2025 slides, citation dates: "Narang et al 2020" is `arxiv:2102.11972` (February 2021), and "Ivanov et al 2023" is `arxiv:2007.00072` (June 2020, MLSys 2021).

---

## 10. Sources & References

- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%203%20-%20architecture.pdf)
- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec03.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-03.md)
- **Companion lesson and quiz:** [Lecture 3](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=3)
- Key papers cited: Vaswani et al. 2017 (`arxiv:1706.03762`), Xiong et al. 2020 (`arxiv:2002.04745`), Zhang & Sennrich 2019 (`arxiv:1910.07467`), Shazeer 2020 (`arxiv:2002.05202`), Su et al. 2021 (`arxiv:2104.09864`), Shazeer 2019 (MQA), Ainslie et al. 2023 (GQA, `arxiv:2305.13245`), Ivanov et al. 2020 (`arxiv:2007.00072`), Narang et al. 2021 (`arxiv:2102.11972`), Liu et al. 2020 (`arxiv:2004.08249`), Andriushchenko et al. 2023, Tay et al. 2021.
