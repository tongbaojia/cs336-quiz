# Lecture 03: Architectures and Hyperparameters

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 3 |
| **Title** | Architectures and Hyperparameters |
| **Unit** | Unit 1: Basics ([Unit 1 Overview](../units/01-basics.md)) |
| **Instructor** | Tatsunori Hashimoto |
| **Type** | Slides |
| **Video (Spring 2026)** | https://www.youtube.com/watch?v=lVynu4bo1rY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=3 (1:29:14) |
| **Slides (Spring 2026)** | [`lecture_03.pdf`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf) |
| **Assignment** | Assignment 1: Basics ([overview](../assignments.md)) |

---

## 2. Core Thesis & Big Picture

*Theme:* "The best way to learn is hands-on experience; the second best way is to learn from others' experience."

Across 19+ dense model releases in 2024–2025 plus newer families (Gemma 4, OLMo 3, Qwen 3 / 3.5), teams have converged on a **LLaMA-like** decoder template, with **pre-norm** as the near-universal choice and two strong newer trends: **QK-norm** and **hybrid/interleaved attention**.

| Axis | Original Transformer (2017) | Modern Decoder (LLaMA-like) | Driver |
|---|---|---|---|
| **Norm placement** | Post-norm | **Pre-norm** (unnormalized residual) | Near-universal consensus (gradient stability) |
| **Norm type** | LayerNorm | **RMSNorm** | Lower memory traffic at equal quality |
| **Biases** | Present | **None** | Less memory traffic + optimization stability |
| **FFN activation** | ReLU, $d_{ff} = 4 d_{\text{model}}$ | **SwiGLU / GeGLU**, $d_{ff} \approx \frac{8}{3} d_{\text{model}}$ | Small, steady parameter-matched gain |
| **Positions** | Sinusoidal absolute | **RoPE** (plus p-RoPE / NoPE in global layers) | Purely relative inner product |
| **Attention** | Full MHA | **GQA** + interleaved local/full layers | Hard inference win (KV cache bandwidth & size) |
| **Stability** | Warmup | **QK-norm**, **z-loss** (and soft-capping) | Tames attention and output softmax blow-ups |

The major remaining differences across frontier dense models concentrate in **position embeddings, activations, tokenization, and attention-layer mixing**.

---

## 3. Key Concepts & Mechanics

### 3.1 Normalization: Pre-Norm, Post-Sublayer Norms, and RMSNorm
- **Post-norm** puts normalization *on* the residual path: $x_{l+1} = \mathrm{Norm}(x_l + F(x_l))$. BERT used it; among modern LMs, OPT-350M is the rare outlier. Post-norm causes gradient attenuation across layers (Xiong et al. 2020: at initialization in a 6-layer model, FFN gradients are below 0.1 in layer 1 and ~1.25 in layer 6, versus ~0.2 across all layers for pre-norm) and gradient spikes (Nguyen & Salazar 2019). When it converges, post-norm is competitive: in Liu et al. (2020) it beat pre-norm in 7 of 8 translation settings, but it diverged in the other 7 of 15. They find that fixing the vanishing gradients alone does not stabilize it, and blame its heavy reliance on each sublayer, which amplifies small parameter changes.
- **Pre-norm** moves normalization *inside* the branch: $x_{l+1} = x_l + F(\mathrm{Norm}(x_l))$, keeping an **unnormalized identity residual path**. The stream then grows with depth, so each later sublayer changes it by a smaller fraction. Originally introduced to remove warmup; today used for stability and larger learning rates (large runs still warm up and place one final norm before the output head).
- **Non-residual post-norm / "double norm":** Grok and Gemma 2/3/4 place norms at *both* ends of the branch, still off the residual stream: $x_{l+1} = x_l + \mathrm{Norm}(F(\mathrm{Norm}(x_l)))$. OLMo 2 and OLMo 3 keep only the second: $x_{l+1} = x_l + \mathrm{Norm}(F(x_l))$. Both preserve the clean residual highway.
- **RMSNorm vs. LayerNorm:** RMSNorm (Zhang & Sennrich 2019) drops mean subtraction and the additive bias:
  $$\mathrm{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \odot \gamma + \beta, \qquad \mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \varepsilon}} \odot \gamma$$
  GPT-1/2/3, OPT, GPT-J, and BLOOM used LayerNorm; LLaMA, Gemma, Qwen, and OLMo use RMSNorm.
- **Why RMSNorm matters when norms are tiny in FLOPs:** **FLOPs $\neq$ runtime.** In Ivanov et al. (2020), profiling BERT-large training:
  | Operation | Share of FLOPs | Share of runtime |
  |---|---:|---:|
  | Matrix multiplication | 99.80% | 61.0% |
  | Normalization (LayerNorm + softmax) | 0.17% | 25.5% |
  | Elementwise (dropout, add, activation) | 0.03% | 13.5% |
  Multi-head attention executes ~153 FLOPs per value moved, versus ~3.5 for LayerNorm. Norms are memory-bandwidth-bound, so dropping mean computation and bias reads cuts wall-clock time. Narang et al. (2021) measured 3.68 vs. 3.50 steps/s with RMSNorm and slightly lower loss (1.821 vs. 1.838).
- **Dropping biases:** Modern linear layers compute $W_2 \sigma(W_1 x)$ without biases for lower memory traffic and cleaner optimization stability.

### 3.2 Activations & Gated Linear Units (*GLU)
- **ReLU:** $\max(0, xW_1)W_2$ (Original Transformer, T5, Gopher, Chinchilla, OPT).
- **GeLU:** $x\,\Phi(x)$ (GPT-1/2/3, GPT-J, GPT-NeoX, BLOOM, Falcon 2 11B).
- **Gated variants (*GLU):** Add a second linear branch $xV$ multiplied elementwise (3 weight matrices total, shrinking hidden width by $2/3$ to match parameters):
  $$\mathrm{FF}_{\text{SwiGLU}}(x) = \big(\mathrm{Swish}(xW_1) \odot xV\big) W_2, \qquad \mathrm{Swish}(z) = z\,\sigma(z)$$
  - **GeGLU:** T5 v1.1, mT5, LaMDA, Gemma 2, Gemma 3, Gemma 4.
  - **SwiGLU:** LLaMA 1/2/3, PaLM, Mistral, OLMo, Qwen, Phi-3, most post-2023 models.
  - **Outliers:** Nemotron-4 340B (squared ReLU), Falcon 2 11B (ungated GeLU).
- **Empirical evidence:** Shazeer (2020) (ReLU 83.80, GeLU 83.86, ReGLU 84.67, GeGLU 84.12, SwiGLU 84.36; seed std ~0.24) and Narang et al. (2021) (ReLU/GeLU 1.838, GLU 1.814, ReGLU 1.803, GeGLU 1.792, SwiGLU 1.789) show modest, steady parameter-matched gains for gated over ungated layers, with no theoretical derivation ("divine benevolence").

### 3.3 Serial vs. Parallel Transformer Blocks
- Standard blocks run attention then FFN serially.
- **Parallel blocks** (GPT-J, PaLM, GPT-NeoX, Command R+, Falcon 2 11B, Command A) compute both on the same input:
  $$y = x + \mathrm{MLP}(\mathrm{LN}(x)) + \mathrm{Attn}(\mathrm{LN}(x))$$
  Sharing one norm lets the input projections fuse into one large matmul. PaLM reported ~15% faster large-scale training with a small quality drop at 8B and none at 62B; most recent models stay serial.

### 3.4 Position Embeddings, RoPE, p-RoPE, and NoPE
| Scheme | Mechanism | Notable Models |
|---|---|---|
| **Sinusoidal absolute** | Add fixed $PE_i$ to input | Original Transformer |
| **Learned absolute** | Add learned $u_i$ to input | GPT-1/2/3, OPT |
| **Relative** | Add relative offset term to attention logits | T5, Gopher, Chinchilla |
| **RoPE** (Su et al. 2021) | Rotate 2-D coordinate pairs of $Q, K$ by $i\theta_k$ every layer | GPT-J, PaLM, LLaMA, most 2024+ |

- **Design goal:** $\langle f(x,i), f(y,j)\rangle = g(x, y, i-j)$. Additive schemes leave absolute cross-terms like $\langle PE_i, v_y\rangle$. Rotations preserve inner products, so pairing coordinates with frequencies $\theta_k = 10000^{-2k/d}$ yields:
  $$(R_i q)^\top (R_j k) = q^\top R_{j-i} k$$
- Applied to $Q$ and $K$ at **every** attention layer (values $V$ are not rotated).
- **Partial RoPE (p-RoPE) & NoPE:** Gemma 4 uses **p-RoPE** in its global layers, rotating only the fastest quarter of each head's coordinates (2 of 8 in the slide diagram) so the remaining coordinates compare pure content regardless of distance. Command A uses **NoPE** (no position encoding at all) in its global layers, relying on the causal mask plus local RoPE layers.
- **Context-length extension:** Beyond the trained length, low-frequency pairs reach unseen angles and perplexity degrades. Fixes include NTK-aware base scaling, position interpolation, and **YaRN** (slowing only low-frequency pairs; used in OLMo 3's full-attention layers, `arxiv:2309.00071`).

### 3.5 Hyperparameters: Wide Basins vs. Systems Constraints
| Hyperparameter | Default / Basin | Examples & Exceptions |
|---|---|---|
| **$d_{ff} / d_{\text{model}}$** | `4` (ungated), `8/3 ≈ 2.67` (GLU) | Flat basin ~1–10× (Kaplan et al. 2020). Gated examples: PaLM / SmolLM / Gemma 3 / Gemma 4 `4`, Mistral 7B / LLaMA-2 70B `3.5`, Yi 34B `2.86`, LLaMA-1 65B / DeepSeek 67B / OLMo 3 7B `2.69`, Qwen 14B `2.67`, T5 v1.1 `2.5`. Outliers: Gemma 2 27B (`8×`), **T5-11B** (`d_ff=65536, d_model=1024`, **64×**), reverted in T5 v1.1. |
| **$(n_{\text{heads}} \cdot d_{\text{head}}) / d_{\text{model}}$** | `1.0` | GPT-3 (`96×128 = 12288`), LLaMA-2 70B (`64×128 = 8192`), T5 v1.1 (`64×64 = 4096`). Exceptions: T5 (`128×128` vs `1024`, ratio `16`), LaMDA (`2`), Qwen 3.5 27B (`24×256` vs `5120`, ratio `1.2`), PaLM (`48×256` vs `18432`, ratio `0.67`). |
| **Aspect ratio ($d_{\text{model}} / n_{\text{layer}}$)** | `100–200` | BLOOM `205`, T5 v1.1 `171`, PaLM 540B `156`, GPT-3 / OPT / Mistral 7B / Qwen / OLMo 3 7B `128`, LLaMA / LLaMA-2 `102`, Gemma 3 27B `87`, Gemma 4 E4B `61`. Deep models add serial latency and harder parallelization (Tay et al. 2021; [Lecture 8](08-parallelism-at-scale.md)). |
| **Vocab size** | `30–50k` mono; `100–262k` multi | Mono: LLaMA `32,000`, T5 `32,128`, Orig. Transformer `37,000`, GPT-1 `40,478`, GPT-2/3 `50,257`. Multi: Yi `64,000`, DeepSeek `100,000`, GPT-4 `100,276`, Qwen `152,064`, mT5 `250,000`, Command A `255,000`, PaLM `256,000`, Gemma 4 `262,144`. |
| **Dropout & weight decay** | Dropout `0`; WD `0.1` | Single-epoch pretraining over trillions of tokens rarely overfits, so modern models drop dropout (T5 v1.1, PaLM, LLaMA; Qwen 14B kept `0.1`). Andriushchenko et al. (2023) show WD regulates **optimization dynamics** with cosine LR decay—achieving lower *training* loss—rather than closing a train–val gap. |

### 3.6 Stability Tricks: Taming Softmaxes
Gradient-norm spikes (contrasting spiky OLMo 0424 against smooth OLMo 2) often originate in the two softmaxes (output and attention):
1. **Output z-loss** (Devlin et al. 2014; PaLM $\alpha = 10^{-4}$, Baichuan 2, DCLM, OLMo 2, OLMo 3 $\alpha = 10^{-5}$):
   $$\mathcal{L} = -\log P(y \mid x) + \alpha \log^2 Z(x), \qquad Z(x) = \sum_v e^{U_v(x)}$$
   Anchors $\log Z \approx 0$ so shift-invariant logits cannot drift. (If $\log Z = 20$ and $\alpha = 10^{-4}$, the penalty is $0.04$.)
2. **QK-norm** (Dehghani et al. 2023, Idefics, Chameleon, DCLM, OLMo 2/3, Gemma 3/4, Qwen 3): normalize $Q$ and $K$ before their dot product so attention logits stay bounded (by $\sqrt{d_{\text{head}}} \approx 11$ for 128 dimensions, before the learned gain):
   $$\mathrm{softmax}\!\left(\frac{\mathrm{Norm}(Q)\,\mathrm{Norm}(K)^\top}{\sqrt{d_{\text{head}}}}\right)V$$
3. **Logit soft-capping** (Gemma 2: $c \cdot \tanh(\text{logits}/c)$ with $c = 50$ in attention, $30$ at output): bounds logits cleanly. In Rybakov et al. (2024) on an 830M model (perplexity $\pm 0.1$): baseline `11.19`, soft cap `11.24`, **QK-norm `10.84`**, QK-norm + cap `11.00`. Both survived higher LRs, while only QK-norm also lowered perplexity; Gemma 3 replaced the attention cap with QK-norm, and Gemma 4 caps only final logits.

### 3.7 Attention Heads, KV Cache, and Hybrid Interleaving
- **Training/prefill** processes all tokens in parallel (high arithmetic intensity, compute-bound). **Incremental decoding** processes one token at a time while re-reading the entire **KV cache** (memory-bandwidth-bound).
- **MQA** (Shazeer 2019): all $H$ query heads share 1 KV head (small PPL hit: 30.2 vs. 29.9).
- **GQA** (Ainslie et al. 2023): $H$ query heads share $G$ KV heads ($G=1$ is MQA, $G=H$ is MHA). On T5-XXL: MHA `1.51 s` / `47.2`, GQA-8 `0.28 s` / `47.1`, MQA `0.24 s` / `46.6`. DeepSeek's MLA compresses the cache instead ([Lecture 4](04-attention-alternatives-moe.md)).
- **Interleaved local & full attention:** Most layers attend to a bounded window (or linear attention); every $k$-th layer runs full attention:
  | Model | Local layers | Full layers |
  |---|---|---|
  | **Command A** | Sliding window, RoPE | Every 4th, NoPE |
  | **OLMo 3** | 4,096-token window, RoPE | Every 4th, RoPE + YaRN |
  | **Gemma 4 31B** | 1,024-token window, RoPE | Every 6th, p-RoPE |
  | **gpt-oss-120b** | 128-token window, RoPE + YaRN | Every 2nd, RoPE + YaRN |
  | **Qwen 3.5 27B** | Linear attention ([Lecture 4](04-attention-alternatives-moe.md)) | Every 4th, partial RoPE |
  At 65,536 tokens, OLMo 3's local layers cache $4096/65536 = 1/16$ of a full layer, so average cache per layer is $\frac{1}{4} + \frac{3}{4}\cdot\frac{1}{16} \approx 0.30$ of full attention (a **3.4×** reduction).

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Parameter-matched GLU width:**
   $$3\, d'_{ff} = 2 \cdot (4\, d_{\text{model}}) \implies d'_{ff} = \frac{8}{3}\, d_{\text{model}} \approx 2.67\, d_{\text{model}}$$

2. **RoPE 2-D rotation block:**
   $$R_{i,k} = \begin{pmatrix} \cos i\theta_k & -\sin i\theta_k \\ \sin i\theta_k & \cos i\theta_k \end{pmatrix}, \qquad (R_i q)^\top (R_j k) = q^\top R_{j-i} k$$

3. **KV-cache footprint:**
   $$\text{KV bytes} = 2 \cdot b \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot T \cdot (\text{bytes/elem})$$
   - *Worked example (LLaMA-2 70B: $n_{\text{layers}}=80, n_{kv}=8, d_{\text{head}}=128, b=1, T=4096$, bf16 = 2 B):*
     $2 \times 1 \times 80 \times 8 \times 128 \times 4096 \times 2 \approx \mathbf{1.34\text{ GB}}$ (vs. **10.7 GB** with MHA $n_{kv}=64$, an **8×** saving).

4. **Attention arithmetic intensity (Shazeer 2019):**
   With batch $b$, length $n$, width $d = h k$ ($h$ query heads, head dim $k$):
   - Training/prefill (MHA): $\Theta\big((\frac{1}{k} + \frac{1}{bn})^{-1}\big)$ (~128 at $d=4096, h=32, n=4096, b=32$)
   - Decoding (MHA): $\Theta\big((\frac{n}{d} + \frac{1}{b})^{-1}\big)$ (~1 at the same shape)
   - Decoding (MQA): $\Theta\big((\frac{1}{d} + \frac{n}{dh} + \frac{1}{b})^{-1}\big)$ (~16; GQA with $n_{kv}$ heads scales the cache term by $n_{kv}/h$)

---

## 5. Code & Implementation Patterns

Lecture 3 is slides-only. Illustrative PyTorch snippets matching the lecture specs:

```python
# SwiGLU FFN (no bias; d_ff ≈ 8/3 * d_model)
def swiglu(x, W1, V, W2):
    return (F.silu(x @ W1) * (x @ V)) @ W2

# RoPE on paired coordinates: q, k (B, H, T, d_head); cos, sin (T, d_head/2)
def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

# GQA KV-head expansion: k (B, n_kv, T, d_head), g = H // n_kv
def repeat_kv(k, g):
    return k.repeat_interleave(g, dim=1)
```

---

## 6. Common Pitfalls, Gotchas & Subtle Facts

1. **"Double norm" and post-sublayer norm $\neq$ 2017 post-norm:** Putting a norm after $F$ before the residual sum ($x + \mathrm{Norm}(F(x))$) keeps the residual stream clean; 2017 post-norm ($\mathrm{Norm}(x + F(x))$) sits *on* the stream.
2. **Don't judge RMSNorm by FLOPs alone:** Normalization (LayerNorm + softmax) is 0.17% of FLOPs in BERT-large yet 25.5% of runtime (Ivanov et al. 2020) because it is memory-bandwidth-bound.
3. **RoPE is applied at every layer, only to $Q$ and $K$:** Values $V$ stay unrotated; re-applying at every layer preserves relative-offset scores without additive cross-terms.
4. **Weight decay in LLM pretraining regulates optimization, not overfitting:** Train and val loss stay on the same curve across WD values; higher WD reaches lower *training* loss via interaction with cosine LR decay.
5. **Convergence $\neq$ optimality proof:** Many teams copy LLaMA defaults because the hyperparameter basins are wide and systems constraints matter more than small ratio tweaks.

---

## 7. Cross-Lecture Connections & Assignments

- **Prev:** [Lecture 02: PyTorch, Resource Accounting](02-pytorch-resource-accounting.md) introduces arithmetic intensity and explains why memory-bound norms and KV-cache reads dominate wall-clock time.
- **Next:** [Lecture 04: Attention Alternatives & MoE](04-attention-alternatives-moe.md) extends hybrid attention (MLA, linear attention, Mamba-2, Gated DeltaNet) and replaces dense FFNs with sparse experts.
- **Downstream Across Units:** [Lecture 06: Kernels, Triton](06-kernels-triton.md) (fusing memory-bound norms and activations), [Lecture 08: Parallelism at Scale](08-parallelism-at-scale.md) (why aspect ratio affects pipeline vs. tensor parallelism), [Lecture 10: Inference](10-inference.md) (KV-cache bandwidth ceilings during decode), [Lecture 11: Scaling Laws (Details)](11-scaling-laws-details.md) (LR/WD scaling and stability), and [Lecture 18: Guest — Dan Fu](18-guest-dan-fu-inference-2026.md) (production attention and RoPE kernels).
- **Unit Synthesis:** [Unit 1: Basics](../units/01-basics.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 1 (Basics)](../assignments.md) implements the pre-norm + RMSNorm + SwiGLU + RoPE decoder-only Transformer without biases.

---

## 8. Sources & References

- **Lecture slides:** [`lecture_03.pdf`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf)
- **Community notes:** [narain1 (Spring 2026)](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-03.md), [Qihong Ruan (Spring 2025)](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec03.md)
- **Companion lesson and quiz:** [Lecture 3](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=3)
- Key papers: Vaswani et al. 2017 (`arxiv:1706.03762`), Xiong et al. 2020 (`arxiv:2002.04745`), Zhang & Sennrich 2019 (`arxiv:1910.07467`), Shazeer 2020 (`arxiv:2002.05202`), Su et al. 2021 (`arxiv:2104.09864`), Shazeer 2019 (`arxiv:1911.02150`), Ainslie et al. 2023 (`arxiv:2305.13245`), Ivanov et al. 2020 (`arxiv:2007.00072`), Narang et al. 2021 (`arxiv:2102.11972`), Liu et al. 2020 (`arxiv:2004.08249`), Andriushchenko et al. 2023 (`arxiv:2310.04415`), Dehghani et al. 2023 (`arxiv:2302.05442`), Rybakov et al. 2024 (`arxiv:2410.16682`), Peng et al. 2023 (`arxiv:2309.00071`), OLMo team 2025 (`arxiv:2512.13961`).

---

## 9. Errata in the Official Materials

- Slides, attention-head table: PaLM is listed with head dimension 258 (it is 256) and ratio 1.48. That ratio is $d_{\text{model}} / (n_{\text{heads}} \cdot d_{\text{head}})$, the inverse of the other rows; the consistent value is 0.67.
- Slides, norms: PaLM is listed under RMSNorm; the PaLM paper uses LayerNorm without biases.
- Slides, activations: Phi-3 is listed under GeGLU; its released config uses SiLU gating (SwiGLU).
- Slides, QK-norm: Gemma 2 is listed. Gemma 2 uses logit soft-capping; Gemma 3 replaced the attention cap with QK-norm.
- Slides, vocabulary table: GPT is listed as 40,257; the released GPT-1 vocabulary has 40,478 entries.
- Slides, RMSNorm formula: the $1/d$ factor inside the square root is omitted.
- Slides, FFN ratio table: lists "LLaMA 70B" at `2.68`; LLaMA-1 maxed out at 65B (`22016/8192 = 2.6875`), whereas LLaMA-2 70B uses `28672/8192 = 3.5`.
- Slides, aspect-ratio table: lists T5-11B as `33` (`1024/24 = 42.7`; `33` is GPT-2 XL's `1600/48`).
- Slides, citation dates: "Narang et al 2020" is `arxiv:2102.11972` (Feb 2021), and "Ivanov et al 2023" is `arxiv:2007.00072` (June 2020, MLSys 2021).

---

## 10. What Changed from 2025

The core lecture structure is unchanged from Spring 2025. Spring 2026 updates the architecture survey and hyperparameter tables with newer dense releases (**Gemma 4**, **OLMo 3**, **Qwen 3 / 3.5**, **gpt-oss-120b**, **SmolLM**), highlights **QK-norm** and **hybrid/interleaved attention** as the two dominant recent trends, adds **partial RoPE (p-RoPE)** in Gemma 4 and interleaved attention diagrams, and points ahead to Lecture 4 for long-context attention alternatives (linear attention, Mamba-2, Gated DeltaNet).
