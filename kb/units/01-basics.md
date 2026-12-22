# Unit 1: Basics — Synthesis (Lectures 01–04)

## 1. Unit Scope & Guiding Thesis

Unit 1 builds a complete conceptual and mathematical foundation for modern language models before diving into GPU kernels, parallelism, scaling laws, data pipelines, and alignment.

- **Single unifying lens:** *$\text{accuracy} = \text{efficiency} \times \text{resources}$.* Every architectural and representational choice in Unit 1 exists to squeeze more capability out of fixed **compute (FLOPs)**, **memory (bytes)**, and **memory bandwidth (bytes/s)**.
- **Assignment alignment:** [Assignment 1 (*Basics*)](../assignments.md) puts Lectures 01–03 into code—implementing a byte-level BPE tokenizer, a modern decoder-only Transformer (pre-norm + RMSNorm + SwiGLU + RoPE, no biases), cross-entropy loss, AdamW, FLOP/memory accounting, and a training loop on TinyStories / OpenWebText.

| Lecture | Title | Core Output / Mental Model |
|---|---|---|
| [L01](../lectures/01-overview-tokenization.md) | Overview, tokenization | Course framing (mechanics & mindset transfer); strings ↔ integers via BPE |
| [L02](../lectures/02-pytorch-resource-accounting.md) | PyTorch, resource accounting | `bytes = numel × elem_size`, `6ND` FLOPs, MFU, arithmetic intensity / roofline |
| [L03](../lectures/03-architectures-hyperparameters.md) | Architectures, hyperparameters | 2025 consensus decoder (`pre-norm + RMSNorm + SwiGLU + RoPE + GQA`); wide basins vs. systems bottlenecks |
| [L04](../lectures/04-mixture-of-experts.md) | Mixture of experts *(S2026: + Attention Alternatives)* | Decouple total params from active FLOPs via top-$k$ routing, load balancing & EP (+ sub-quadratic linear/sparse hybrids in S2026) |

---

## 2. How L01–L04 Connect: The Efficiency Chain

1. **From bytes to tokens ([L01](../lectures/01-overview-tokenization.md)):** Raw UTF-8 bytes have vocab 256 but compression ratio `1.0`, blowing up sequence length under quadratic attention. BPE greedily merges frequent adjacent byte pairs to trade a larger fixed vocab (typically `30–50k` mono, `100–250k` multi in [L03](../lectures/03-architectures-hyperparameters.md)) for shorter sequences (~4 bytes/token).
2. **From tokens to hardware budgets ([L02](../lectures/02-pytorch-resource-accounting.md)):** Once tokenized, every tensor sits in memory (`numel × bytes/elem`) and every dense matmul costs `2mnk` FLOPs. Forward (`2ND`) + backward (`4ND`) = **`6ND` FLOPs** (ignoring $O(T^2)$ attention). Comparing **arithmetic intensity** ($\text{FLOPs}/\text{byte}$) to hardware intensity (`~295 FLOP/byte` on H100 bf16 dense) separates **compute-bound** training/prefill from **memory-bound** norms and decoding.
3. **Reshaping the dense block around hardware limits ([L03](../lectures/03-architectures-hyperparameters.md)):**
   - **Pre-norm** keeps the residual highway clean → stable gradients at scale.
   - **RMSNorm & no-bias** barely change FLOPs (~0.17%), but cut memory-bound data movement ("FLOPs ≠ runtime").
   - **SwiGLU** adds a gate matrix and shrinks $d_{ff}$ from $4d$ to $\frac{8}{3}d$ to hold params constant.
   - **RoPE** rotates Q/K in 2-D pairs every layer so dot products depend only on relative offset $j-i$.
   - **GQA / MQA** directly attack memory-bound autoregressive decoding by shrinking KV-cache bandwidth $H/G\times$.
4. **Breaking the dense compute-vs-capacity tie ([L04](../lectures/04-mixture-of-experts.md)):**
   - Standard dense models tie capacity to compute ($N$ active = $N$ total). Sparse **MoEs** replace the dense FFN (which dominates dense params) with $N$ experts and activate only $k \ll N$ per token—buying more knowledge/capacity at fixed FLOPs, at the cost of VRAM, all-to-all communication, and heuristic load balancing (Switch aux loss or DeepSeek-V3's bias trick).
   - **S2026 bridge to long context:** Just as MoE makes the *FFN* sparse, S2026 L04's attention alternatives (Linear Attention, Mamba-2, Gated DeltaNet, DeepSeek Sparse Attention) make *attention* sub-quadratic or sparsely selected, interleaved with periodic full softmax attention.

---

## 3. Master Cheat Sheet: Unit 1 Numbers & Equations

| Quantity / Rule | Formula or Value | Lecture |
|---|---|---|
| Course objective | $\text{accuracy} = \text{efficiency} \times \text{resources}$ | L01 |
| Compression ratio | $\text{UTF-8 bytes} / \text{num\_tokens}$ (byte-level = `1.0`, typical BPE ≈ `4`) | L01 |
| Chinchilla preview | $D^* \approx 20 N^*$ | L01 |
| Training / Inference FLOPs | $C_{\text{train}} \approx 6ND$; $C_{\text{infer}} \approx 2N$/token | L02 |
| Naive AdamW memory (no acts) | `16 B/param` (4p + 4g + 4m + 4v, or 2p + 2g + 4master + 4m + 4v) | L02 |
| 70B × 15T on 1024 H100s @ MFU 0.5 | $6.30\times 10^{24}$ FLOPs → **~144 days** | L02 |
| H100 bf16 dense peak / BW | `989.5 TFLOP/s` (`1979/2` sparse); `3.35 TB/s`; ridge ≈ `295 FLOP/byte` | L02 |
| Parameter-matched GLU width | $d_{ff} = \frac{8}{3} d_{\text{model}} \approx 2.67 d_{\text{model}}$ | L03 |
| KV-cache bytes | $2 \cdot b \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot T \cdot (\text{bytes/elem})$ | L03 |
| Switch aux balance loss | $\alpha N \sum_{i=1}^N f_i P_i$ (gradient flows through soft $P_i$) | L04 |
| DeepSeek-V3 MoE scale | `671B` total / `37B` active; `256` routed (`k=8`) + `1` shared + MLA + MTP | L04 |

---

## 4. Spring 2025 → Spring 2026 Unit Evolution *(see [Editions 2025 vs 2026](../editions-2025-vs-2026.md))*

- **L01:** Together AI / H100 (90 min) → Modal / B200 (45 min); GPT-2 tokenizer → GPT-5 (`o200k_base`); added formal AI policy (`AGENTS.md`), agentic LM framing, and explicit `6ND` syllabus preview.
- **L02:** Added **Roofline / arithmetic intensity**, **gradient accumulation**, **activation checkpointing** ($O(\sqrt{L})$), and **nvfp4**; fixed the 2-week H100 FLOP typo (`* 2`).
- **L03:** Largely stable (no major structural change).
- **L04:** Expanded from MoE-only to **Attention Alternatives + MoE** (Linear Attention, Mamba-2, Gated DeltaNet, DeepSeek Sparse Attention, hybrids).

---

## 5. Cross-Unit Links & Holistic Maps

- **Next Unit:** [Unit 2: Systems](02-systems.md) ([L05](../lectures/05-gpus.md)–[L08](../lectures/08-parallelism-implementation.md), [L10](../lectures/10-inference.md)) turns Unit 1's arithmetic-intensity, KV-cache, and all-to-all bottlenecks into concrete hardware algorithms.
- **Downstream Bridges:** [Unit 3: Scaling Laws](03-scaling-laws.md) ([L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md)) formalizes L01/L02's `6ND` and Chinchilla previews; [Unit 4: Data](04-data.md) ([L12](../lectures/12-evaluation.md)–[L14](../lectures/14-data-processing.md)) pairs with L01's tokenization/BPB framing; [L18: Dan Fu (S2026)](../lectures/18-guest-dan-fu-inference-2026.md) carries L03/L04's attention and MoE choices into serving.
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts Glossary](../concepts.md) · [Formulas Cheat Sheet](../formulas.md) · [Assignments](../assignments.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Errata in the official materials:** see [L02](../lectures/02-pytorch-resource-accounting.md#9-errata-in-the-official-materials), [L03](../lectures/03-architectures-hyperparameters.md#9-errata-in-the-official-materials) and [L04](../lectures/04-mixture-of-experts.md#9-errata-in-the-official-materials).
