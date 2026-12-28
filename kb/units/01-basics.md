# Unit 1: Basics — Synthesis (Lectures 01–04)

Unit 1 builds the mathematical and architectural foundation of a modern language model before GPU kernels, distributed parallelism, scaling laws, data pipelines, and alignment.

- **Unifying lens:** $\text{accuracy} = \text{efficiency} \times \text{resources}$. Every choice here extracts more capability per FLOP, per byte of HBM, and per byte of memory bandwidth.
- **Transfer across 1000× scale ([L01](../lectures/01-overview-tokenization.md)):** *Mechanics* (Transformer math, accounting) and *mindset* (squeezing hardware, measuring scaling) transfer from <1B to frontier scale; *intuitions* transfer only partially because attention-vs.-MLP shares and capabilities shift with scale.
- **Assignment alignment:** [Assignment 1 (*Basics*)](../assignments.md) implements Lectures 01–03 from scratch—byte-level BPE, pre-norm + RMSNorm + SwiGLU + RoPE decoder without biases, cross-entropy, AdamW, and resource accounting (2026 leaderboard: **45 min on 1× B200**, provided OpenWebText only).

| Lecture | Title | Core Mental Model |
|---|---|---|
| [L01](../lectures/01-overview-tokenization.md) | Overview, tokenization | Efficiency framing; reversible text ↔ integers via byte-level BPE |
| [L02](../lectures/02-pytorch-resource-accounting.md) | PyTorch, resource accounting | `bytes = numel × elem_size`, `6ND` FLOPs, MFU, roofline intensity, mixed-precision memory |
| [L03](../lectures/03-architectures-hyperparameters.md) | Architectures, hyperparameters | Modern decoder convergence (pre-norm, RMSNorm, SwiGLU, RoPE, GQA); wide basins vs. systems bottlenecks |
| [L04](../lectures/04-attention-alternatives-moe.md) | Attention Alternatives & MoE | Sub-quadratic/sparse attention hybrids + sparse MoE routing, load balancing, EP & LatentMoE |

---

## How L01–L04 Connect: What Works in 2026 & Why Older Ideas Gave Way

1. **Tokenization: raw bytes → byte-level BPE ([L01](../lectures/01-overview-tokenization.md)):** Character and raw UTF-8 byte tokenization (`vocab = 256`, compression `1.0` B/tok) inflate sequence length ~4×, blowing up quadratic attention. Word-level tokenizers suffer from huge vocabularies and `UNK` tokens. **Byte-level BPE** (GPT-1 used BPE with 40k merges / `40,478` vocab; GPT-2 moved it onto raw UTF-8 bytes) greedily merges frequent adjacent pairs inside regex chunks, reaching ~`4` B/tok with zero `UNK`s. Modern frontier vocabularies sit around **`100–260K`** (e.g., `o200k_base` cuts a Hindi greeting from `90` → `31` tokens while English drops `27` → `24`), trading larger embedding/LM-head tables for much shorter sequences.
2. **Resource accounting & precision ([L02](../lectures/02-pytorch-resource-accounting.md)):** Every tensor takes `numel × elem_size` bytes in HBM and every dense matmul takes $2mnk$ FLOPs, summing to $C_{\text{train}} \approx 6ND$ (`2ND` forward + `4ND` backward; `~8ND` with full activation checkpointing). Comparing **arithmetic intensity** ($\text{FLOPs}/\text{byte}$) to the hardware ridge point (`295.4 FLOP/B` on H100 SXM BF16 dense) explains why large matmuls are compute-bound while activations, norms, and autoregressive decoding are bandwidth-bound. Precision evolved from `fp32` (4 B) → `fp16` (2 B, fragile exponent range requiring loss scaling) → **`bf16`** (same exponent range as `fp32`, standard default; keep an `fp32` master copy so small updates aren't lost) → **`fp8` / `NVFP4`** (`4.5` bits/value with block scales) on Blackwell.
3. **Dense architecture convergence ([L03](../lectures/03-architectures-hyperparameters.md)):** Compared to the 2017 Transformer, 2026 decoders converged on choices driven as much by **stability and HBM traffic** as raw FLOPs:
   - **Pre-norm** keeps an unnormalized identity residual path so gradients don't vanish (post-norm on 12 layers can shrink gradients by $2^{-12} = 1/4096$); Gemma's extra norms and OLMo 2/3's non-residual post-norm likewise stay off the residual highway.
   - **RMSNorm & no biases** target low-intensity HBM traffic: LayerNorm + softmax are only `~0.17%` of BERT-large FLOPs yet `~25.5%` of runtime (Ivanov et al. 2020).
   - **SwiGLU** adds a third gate matrix and shrinks $d_{ff}$ from $4d$ to $\frac{8}{3}d \approx 2.67d$ to match parameters for a consistent quality win.
   - **RoPE** rotates $Q, K$ in 2-D pairs at every layer so dot products depend strictly on relative offset $j - i$.
   - **GQA / MQA** cut decode KV-cache memory and bandwidth by $H/G\times$ (LLaMA-2 70B at `b=1, T=4096`, BF16: `1.34 GB` GQA vs. `10.7 GB` MHA).
   - **Stability guards** (QK-norm, output z-loss, logit soft-capping) tame softmax spikes; decoupled weight decay (`0.1`) regulates optimization dynamics with cosine LR rather than overfitting.
4. **Breaking the dense compute-vs.-capacity tie ([L04](../lectures/04-attention-alternatives-moe.md)):**
   - **Sub-quadratic & sparse attention:** Full attention overtakes the FFN once $n \gtrsim 4\text{–}8\,d_{\text{model}}$. Vanilla linear attention cuts cost from $n^2(d_k+d_v)$ to $2 n d_k d_v$ MACs ($4 n d_k d_v$ FLOPs, $n/d$ speedup, with causal chunkwise parallel/recurrent duality) but struggles with recall because a fixed-size state blurs old memories. Modern designs add learned decay and delta-rule overwrites (**Mamba-2**, **Gated DeltaNet**) and **interleave periodic full attention**—e.g., **Qwen 3.5** (3:1 GDN:full), **Nemotron 3 Nano** (52 layers: 23 Mamba-2, 23 MoE, 6 attention), **MiniMax M1** (7:1, ~25% of R1 FLOPs at 100K–128K; MiniMax M2 later returned to full attention)—or keep full KV caches with a cheap FP8 top-`k=2,048` indexer (**DeepSeek Sparse Attention / DSA**, still $O(n^2)$ in the indexer).
   - **Sparse MoE:** Replaces the dense FFN with $N$ experts and routes each token to top-$k \ll N$ experts, decoupling total capacity from active FLOPs (while **not** saving VRAM—all experts live in HBM—and adding `all-to-all` communication). Older coarse MoEs with Switch auxiliary loss ($\alpha N \sum f_i P_i$) suffered gradient interference and token dropping; 2026 frontier MoEs combine **fine-grained + shared experts**, **normalized sigmoid gating**, and **auxiliary-loss-free bias balancing** (DeepSeek-V3: `671B` total / `37B` active, `256` routed + `1` shared, $\gamma = 0.001$ + light sequence-wise $\alpha = 0.0001$, top-`4` nodes), plus **LatentMoE** (Nemotron 3 Super: `4,096 → 1,024` projection before `all-to-all` across 512/22 experts).

---

## Master Cheat Sheet: Unit 1 Numbers & Equations

| Quantity / Rule | Formula or Value | Lecture |
|---|---|---|
| Course objective & BPE ratio | $\text{accuracy} = \text{efficiency} \times \text{resources}$; typical BPE ≈ `4` B/tok (`100–260K` vocab) | [L01](../lectures/01-overview-tokenization.md) |
| Training / inference FLOPs | $C_{\text{train}} \approx 6ND$ (`~8ND` w/ full recompute); $C_{\text{infer}} \approx 2N$/token | [L02](../lectures/02-pytorch-resource-accounting.md) |
| AdamW static memory (no acts) | `12 B/param` w/ bf16 params & no fp32 master (`53.3B` on 8×H100 sharded) · **`16 B/param`** w/ fp32 master (`40B` sharded; needed so small updates aren't lost) | [L02](../lectures/02-pytorch-resource-accounting.md) |
| 70B × 15T on 1024 H100s @ MFU 0.5 | $6.30\times 10^{24}$ FLOPs ÷ $4.377\times 10^{22}$ FLOP/day = **`143.93` days** | [L02](../lectures/02-pytorch-resource-accounting.md) |
| H100 / B200 dense peaks | H100 BF16: `989.5 TFLOP/s`, `3.35 TB/s`, ridge `295.4 FLOP/B`. B200 dense: `2.25` (BF16), `4.5` (FP8), `9` (FP4) PFLOP/s | [L02](../lectures/02-pytorch-resource-accounting.md) |
| SwiGLU width & RoPE | $d'_{ff} = \frac{8}{3} d_{\text{model}} \approx 2.67\,d_{\text{model}}$; $(R_i q)^\top (R_j k) = q^\top R_{j-i} k$ (every layer) | [L03](../lectures/03-architectures-hyperparameters.md) |
| KV-cache bytes | $2 \cdot b \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot T \cdot \text{elem\_bytes}$ (LLaMA-2 70B, $b=1, T=4096$: `1.34 GB` GQA vs. `10.7 GB` MHA) | [L03](../lectures/03-architectures-hyperparameters.md) |
| Linear attention & DSA | Linear: $2 n d_k d_v$ MACs ($4 n d_k d_v$ FLOPs, $n/d$ speedup); DSA: FP8 top-`k=2,048` indexer + exact softmax over selected tokens | [L04](../lectures/04-attention-alternatives-moe.md) |
| Switch aux loss & DeepSeek-V3 | $\mathcal{L}_{\text{bal}} = \alpha N \sum f_i P_i$ ($\partial/\partial p_i = \frac{\alpha N}{T} f_i$). DeepSeek-V3: `671B/37B` (`~5.5%`), `256` routed (`k=8`, width `2,048`) + `1` shared, $\gamma=0.001$, seq-wise $\alpha=0.0001$, top-`4` nodes | [L04](../lectures/04-attention-alternatives-moe.md) |
| LatentMoE (Nemotron 3 Super) | Projects `4,096 → 1,024` before EP `all-to-all` across `512` routed / `22` active experts | [L04](../lectures/04-attention-alternatives-moe.md) |

---

## Spring 2025 → Spring 2026 Unit Evolution *(see [Editions 2025 vs 2026](../editions-2025-vs-2026.md))*

- **L01:** Together AI / H100 (`90 min`) → Modal / B200 (`45 min`, OpenWebText only); `gpt2` → `o200k_base` (`200,019` tokens); added `AGENTS.md` AI policy and explicit `6ND` snippet.
- **L02:** Added roofline/arithmetic intensity, gradient accumulation, $O(\sqrt{L})$ activation checkpointing, and `NVFP4`; fixed the 8×H100 2-week FLOP bug (`4.79e21` → `9.58e21`); napkin static memory `12 B/param` (no fp32 master).
- **L03:** Updated modern model references (Gemma 3/4, OLMo 3, Qwen 3/3.5, QK-norm); long-context attention alternatives placed in L04.
- **L04:** Expanded from MoE-only to **Attention Alternatives and Mixture of Experts** (Linear Attention, Mamba-2, Gated DeltaNet, DSA, hybrids, LatentMoE).

---

## Cross-Unit Links & Official Errata

- **Next Unit:** [Unit 2: Systems](02-systems.md) ([L05](../lectures/05-gpus.md)–[L08](../lectures/08-parallelism-at-scale.md), [L10](../lectures/10-inference.md)) turns Unit 1's rooflines, KV-cache, and `all-to-all` bottlenecks into kernels, collectives, and serving systems.
- **Downstream Bridges:** [Unit 3: Scaling Laws](03-scaling-laws.md) formalizes `6ND` and Chinchilla allocation; [Unit 4: Data](04-data.md) pairs with L01's tokenization/BPB framing; [L18: Dan Fu (2026)](../lectures/18-guest-dan-fu-inference-2026.md) carries attention and MoE trade-offs into production serving.
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts Glossary](../concepts.md) · [Formulas Cheat Sheet](../formulas.md) · [Assignments](../assignments.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Errata in official materials:** see [L02](../lectures/02-pytorch-resource-accounting.md#9-errata-in-the-official-materials) (2-week FLOP bug, `2.3 GB` vs. `2.25 GiB`), [L03](../lectures/03-architectures-hyperparameters.md#9-errata-in-the-official-materials) (PaLM head dim `256` / ratio `0.67` / LayerNorm w/o bias, Phi-3 SwiGLU, Gemma 3 QK-norm, GPT-1 vocab `40,478`, LLaMA-1 65B `2.69×` vs. LLaMA-2 70B `3.5×`, T5-11B aspect `42.7`, RMSNorm $1/d$), and [L04](../lectures/04-attention-alternatives-moe.md#9-errata-in-the-official-materials) (DeepSeek-V3 sigmoid gating, V2 vs. V3 `256` experts label).
