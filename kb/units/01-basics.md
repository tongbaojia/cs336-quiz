# Unit 1: Basics — Synthesis (Lectures 01–04)

## 1. Unit Scope & Guiding Thesis

Unit 1 builds the end-to-end mathematical and architectural foundation of a modern language model before GPU kernels, distributed parallelism, scaling laws, data pipelines, and alignment.

- **Unifying lens:** $\text{accuracy} = \text{efficiency} \times \text{resources}$. Every representational and architectural choice in Unit 1 extracts more capability from fixed **compute (FLOPs)**, **memory (bytes)**, and **memory bandwidth (bytes/s)**.
- **Transfer across the 1000× scale gap ([L01](../lectures/01-overview-tokenization.md)):** *Mechanics* (Transformer math, parallelism) and *mindset* (hardware squeezing, scaling laws) transfer reliably from <1B to frontier scale; *intuitions* transfer only partially because attention-vs.-MLP FLOP shares shift with scale and capabilities can emerge nonlinearly.
- **Assignment alignment:** [Assignment 1 (*Basics*)](../assignments.md) implements Lectures 01–03 from scratch—byte-level BPE tokenizer, pre-norm + RMSNorm + SwiGLU + RoPE decoder without biases, cross-entropy loss, AdamW, FLOP/memory accounting, and training on TinyStories / OpenWebText.

| Lecture | Title | Core Output / Mental Model |
|---|---|---|
| [L01](../lectures/01-overview-tokenization.md) | Overview, tokenization | Efficiency framing; mechanics/mindset vs. intuitions; reversible strings ↔ integers via byte-level BPE |
| [L02](../lectures/02-pytorch-resource-accounting.md) | PyTorch, resource accounting | `bytes = numel × elem_size`, `6ND` matmul FLOPs, MFU, arithmetic intensity / roofline, mixed-precision memory |
| [L03](../lectures/03-architectures-hyperparameters.md) | Architectures, hyperparameters | LLaMA-like decoder convergence (pre-norm + RMSNorm + SwiGLU + RoPE + GQA); wide basins vs. systems bottlenecks |
| [L04](../lectures/04-attention-alternatives-moe.md) | Attention Alternatives & Mixture of Experts | Sub-quadratic attention (linear, Mamba-2, Gated DeltaNet, DSA hybrids) + sparse MoE top-$k$ routing, load balancing, EP & LatentMoE |

---

## 2. How L01–L04 Connect: The Efficiency Chain

1. **From bytes to tokens ([L01](../lectures/01-overview-tokenization.md)):** UTF-8 bytes have vocab `256` and compression ratio `1.0` bytes/token, inflating sequence length under quadratic attention. Byte-level BPE greedily merges frequent adjacent byte pairs inside regex pre-tokenization chunks, trading a fixed vocab (`30–50k` monolingual, `100–250k` multilingual in [L03](../lectures/03-architectures-hyperparameters.md)) for shorter sequences (~`4` bytes/token) with zero `UNK` tokens.
2. **From tokens to hardware budgets ([L02](../lectures/02-pytorch-resource-accounting.md)):** Every tensor occupies `numel × bytes/elem` in HBM and every dense matmul costs $2mnk$ FLOPs. Summing non-embedding matmuls across forward ($2ND$) and backward ($4ND$) gives $C_{\text{train}} \approx 6ND$ FLOPs (omitting quadratic attention, norms, and activation recomputation; full checkpointing pushes cost toward $8ND$, while input embedding lookup costs no matmul). Comparing **arithmetic intensity** ($\text{FLOPs}/\text{byte}$) to the hardware ridge point (`~295.4 FLOP/byte` on H100 SXM BF16 dense) separates **compute-bound** training/prefill from **memory-bound** activations, norms, and decoding.
3. **Reshaping the dense block around hardware limits ([L03](../lectures/03-architectures-hyperparameters.md)):**
   - **Pre-norm** (the one axis with strong frontier consensus) keeps an unnormalized identity residual path for gradient stability; "double norm" (Gemma 2, Grok) and OLMo 2's non-residual post-norm likewise stay *off* the residual stream.
   - **RMSNorm & bias removal** attack low-intensity HBM traffic ("FLOPs ≠ runtime"): statistical normalization ops (LayerNorm + softmax combined) are only `~0.17%` of BERT-large FLOPs yet `~25.5%` of runtime (Ivanov et al. 2020), and RMSNorm drops mean subtraction and biases.
   - **SwiGLU** adds a third linear gate matrix and shrinks $d_{ff}$ from $4d$ to $\frac{8}{3}d \approx 2.67d$ to match parameter count for a consistent empirical quality gain (Shazeer 2020).
   - **RoPE** rotates $Q, K$ in 2-D coordinate pairs at *every* attention layer so inner products depend strictly on relative offset $j-i$.
   - **GQA / MQA** directly target memory-bandwidth-bound autoregressive decoding by shrinking KV-cache footprint and traffic by $H/G\times$ (or $H\times$ for MQA).
   - **Stability guards** (output z-loss, QK-norm, logit soft-capping) bound softmax exponentials; weight decay (`0.1`) controls optimization dynamics with cosine LR rather than preventing overfitting in single-epoch pretraining (Andriushchenko et al. 2023).
4. **Breaking the dense compute-vs.-capacity tie ([L04](../lectures/04-attention-alternatives-moe.md)):**
   - Dense models lock parameter capacity to per-token compute ($N_{\text{active}} = N_{\text{total}}$). Sparse **MoEs** replace the dense FFN with $N$ experts and route each token to $k \ll N$ experts—buying lower loss per FLOP (and ~3–7× training speedups over matched dense models), while **not** saving VRAM (all $N$ experts stay resident in HBM) and introducing **all-to-all** expert-parallel communication, fp32 router stability requirements, and load balancing.
   - Switch Transformer's auxiliary loss $\alpha N \sum f_i P_i$ balances load via gradients through the soft probability $P_i$ ($\partial \mathcal{L}_{\text{bal}}/\partial p_i(x) = \frac{\alpha N}{T} f_i$, penalizing overloaded experts hardest; uniform load is *not* its unconstrained global minimum). DeepSeek-V3's "aux-loss-free" online bias $b_i$ adjusts selection scores only (not sigmoid-normalized top-$k$ gate weights) and still pairs with a light sequence-wise auxiliary loss.
   - **S2026 bridge to long context:** Just as MoE sparsifies the FFN, S2026 L04's attention alternatives—Linear Attention ($Q(K^\top V)$, $O(n d_k d_v)$), Mamba-2, Gated DeltaNet, and DeepSeek Sparse Attention (DSA)—make attention sub-quadratic or sparsely selected, interleaved with periodic full softmax attention in frontier hybrids.

---

## 3. Master Cheat Sheet: Unit 1 Numbers & Equations

| Quantity / Rule | Formula or Value | Lecture |
|---|---|---|
| Course objective | $\text{accuracy} = \text{efficiency} \times \text{resources}$ | [L01](../lectures/01-overview-tokenization.md) |
| Compression ratio | $\text{UTF-8 bytes} / \text{num\_tokens}$ (byte-level = `1.0`, typical BPE ≈ `4`) | [L01](../lectures/01-overview-tokenization.md) |
| Chinchilla preview | $D^* \approx 20 N^*$ (training-compute-optimal; ignores inference) | [L01](../lectures/01-overview-tokenization.md) |
| Training / inference FLOPs | $C_{\text{train}} \approx 6ND$ (`~8ND` with full recompute); $C_{\text{infer}} \approx 2N$/token | [L02](../lectures/02-pytorch-resource-accounting.md) |
| AdamW static memory (no acts) | **Both** fp32 (`4p+4g+4m+4v`) and mixed precision w/ fp32 master (`2p+2g+4master+4m+4v`) = **`16 B/param`** (`40B` max on 8×80 GB sharded; `5B` replicated). Mixed precision halves acts & boosts FLOP/s. *(S2026 napkin omits master: `12 B/param` → `53.3B`.)* | [L02](../lectures/02-pytorch-resource-accounting.md) |
| 70B × 15T on 1024 H100s @ MFU 0.5 | $6.30\times 10^{24}$ FLOPs ÷ $4.377\times 10^{22}$ FLOP/day = **`143.93` days** (~144 days) | [L02](../lectures/02-pytorch-resource-accounting.md) |
| H100 SXM BF16 dense peak / BW | `989.5 TFLOP/s` (`1979/2` sparse); `3.35 TB/s`; ridge ≈ **`295.4 FLOP/byte`** (square BF16 matmul crosses at $n \approx 886$) | [L02](../lectures/02-pytorch-resource-accounting.md) |
| Parameter-matched GLU width | $d'_{ff} = \frac{8}{3} d_{\text{model}} \approx 2.67\,d_{\text{model}}$ (3 matrices vs. 2) | [L03](../lectures/03-architectures-hyperparameters.md) |
| RoPE relative inner product | $(R_i q)^\top (R_j k) = q^\top R_{j-i} k$ (applied at every layer) | [L03](../lectures/03-architectures-hyperparameters.md) |
| KV-cache bytes | $2 \cdot b \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot T \cdot (\text{bytes/elem})$ (LLaMA-2 70B, $b=1, T=4096$, BF16: `1.34 GB` GQA vs. `10.7 GB` MHA) | [L03](../lectures/03-architectures-hyperparameters.md) |
| Switch aux balance loss | $\mathcal{L}_{\text{bal}} = \alpha N \sum_{i=1}^N f_i P_i$; $\frac{\partial \mathcal{L}_{\text{bal}}}{\partial p_i(x)} = \frac{\alpha N}{T} f_i$ (gradient via soft $P_i$ only) | [L04](../lectures/04-attention-alternatives-moe.md) |
| DeepSeek-V3 MoE scale | `671B` total / `37B` active (`~5.5%`); `256` routed (`k=8`, sigmoid normalized over top-$k$) + `1` shared + MLA + MTP (1 step) | [L04](../lectures/04-attention-alternatives-moe.md) |
| Linear attention & DSA | Linear: $Q(K^\top V)$ in $O(n d_k d_v)$ (fixed recurrent state $S_t = \sum_{j\le t} \phi(k_j) v_j^\top$); DSA: cheap FP8 lightning indexer selects top-$k$ past tokens before exact softmax attention | [L04](../lectures/04-attention-alternatives-moe.md) |
| LatentMoE (Nemotron 3) | Projects activations down into a smaller latent dimension before EP `all-to-all` dispatch, cutting communication volume | [L04](../lectures/04-attention-alternatives-moe.md) |

---

## 4. Spring 2025 → Spring 2026 Unit Evolution *(see [Editions 2025 vs 2026](../editions-2025-vs-2026.md))*

- **L01:** Together AI / H100 (`90 min`) → Modal / B200 (`45 min`, `2.25 PFLOP/s` BF16 dense, `8 TB/s` HBM); `gpt2` → `o200k_base` (`200,019` tokens); added formal `AGENTS.md` AI policy, autonomous-agent framing, and explicit `6ND` snippet (`6 * 70e9 * 1e12 = 4.2e23`).
- **L02:** Added **Roofline / arithmetic intensity** (ReLU `0.25`, GeLU `5.0`, dot `0.50`, mat-vec `1.00`, 1024² matmul `341.17` FLOP/B), **gradient accumulation**, **activation checkpointing** ($O(\sqrt{L})$ memory / $O(L)$ recompute), and **NVFP4**; fixed the 8×H100 2-week FLOP bug (`4.79e21` → `9.58e21`); shifted napkin static memory to `12 B/param` (omitting fp32 master).
- **L03:** No major structural change (long-context attention alternatives placed in S2026 L04).
- **L04:** Expanded from MoE-only to **Attention Alternatives and Mixture of Experts** (Linear Attention, Mamba-2, Gated DeltaNet, DeepSeek Sparse Attention, hybrid interleaving).

---

## 5. Cross-Unit Links & Holistic Maps

- **Next Unit:** [Unit 2: Systems](02-systems.md) ([L05](../lectures/05-gpus.md)–[L07](../lectures/07-parallelism-in-code.md), [L10](../lectures/10-inference.md)) turns Unit 1's arithmetic-intensity, KV-cache, and all-to-all bottlenecks into hardware kernels, collectives, and serving systems.
- **Downstream Bridges:** [Unit 3: Scaling Laws](03-scaling-laws.md) ([L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md)) formalizes `6ND` and Chinchilla allocation; [Unit 4: Data](04-data.md) ([L12](../lectures/12-evaluation.md)–[L14](../lectures/14-data-processing.md)) pairs with L01's tokenization/BPB framing; [L18: Dan Fu (S2026)](../lectures/18-guest-dan-fu-inference-2026.md) carries L03/L04's attention and MoE trade-offs into production serving.
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts Glossary](../concepts.md) · [Formulas Cheat Sheet](../formulas.md) · [Assignments](../assignments.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Errata in the official materials:** see [L02](../lectures/02-pytorch-resource-accounting.md#9-errata-in-the-official-materials) (2-week FLOP bug, 2.3 GB vs. 2.25 GiB), [L03](../lectures/03-architectures-hyperparameters.md#9-errata-in-the-official-materials) (PaLM head ratio/LayerNorm, Falcon/Phi-3 activations, Gemma 2 QK-norm, RMSNorm `1/d`, LLaMA 65B vs. 70B), and [L04](../lectures/04-attention-alternatives-moe.md#9-errata-in-the-official-materials) (DeepSeek-V3 sigmoid-only gating, V2 vs. V3 671B/256 experts label).
