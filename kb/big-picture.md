# CS336 Big Picture: End-to-End LLM Stack & Cross-Cutting Themes

This page connects all **5 Units**, **18 core + guest lectures** (plus two [2025 guest lectures](lectures/19-guest-qwen-llama-status.md) with no public materials), and **5 Assignments** of Stanford CS336 into a single system-level view.

> **On the site:** [lessons and quizzes](https://tongbaojia.github.io/cs336-quiz/index.html) (L01–L17) · [*The Why*](https://tongbaojia.github.io/cs336-quiz/book.html), short essays in English and 中文 (Chapters 1–18) · [Knowledge Base explorer](https://tongbaojia.github.io/cs336-quiz/kb.html) with diagrams, search and a dependency graph.
>
> **Quick Navigation:** [Dependency Graph](dependency-graph.md) · [Concepts Glossary](concepts.md) · [Formulas Cheat Sheet](formulas.md) · [Assignments Guide](assignments.md) · [S2025 vs. S2026](editions-2025-vs-2026.md) · **Units:** [01 Basics](units/01-basics.md) · [02 Systems](units/02-systems.md) · [03 Scaling Laws](units/03-scaling-laws.md) · [04 Data](units/04-data.md) · [05 Alignment](units/05-alignment.md)

---

## 1. End-to-End LLM Lifecycle Diagram

In the syllabus, you study *Basics → Systems → Scaling → Data → Alignment*. In **production**, data flows through the stack in lifecycle order—and **evaluation + serving economics feed back into every upstream decision**:

```mermaid
flowchart TD
  subgraph S1["Data Pipeline (Unit 4)"]
    RAW["Raw Web & Code<br/>(WARC, GitHub, PDFs)<br/>L13"] --> CUR["Filter, Dedup & Mix<br/>(KenLM, fastText, MinHash+LSH)<br/>L14"]
  end

  subgraph S2["Representation & Model (Unit 1)"]
    TOK["Tokenization<br/>(Byte-Level BPE, ~4 B/tok)<br/>L01"] --> ARCH["Architecture & MoE<br/>(RMSNorm, SwiGLU, RoPE, GQA, MoE)<br/>L03, L04"]
  end

  subgraph S3["Execution Stack (Unit 2)"]
    KERN["GPUs, TPUs & Kernels<br/>(Roofline, FlashAttn, Triton / XLA)<br/>L05, L06"] --> PAR["3D Parallelism<br/>(TP+SP, PP, ZeRO/FSDP, NCCL)<br/>L07, L08"]
  end

  subgraph S4["Compute Planning (Unit 3)"]
    SCALE["Scaling Laws & HPs<br/>(IsoFLOP, 6ND, WSD, muP, Muon)<br/>L09, L11"]
  end

  CUR --> TRAIN["Pretraining Run<br/>(Tokens x FLOPs x Cluster)<br/>L02, L07, L08, L11"]
  ARCH --> TRAIN
  PAR --> TRAIN
  SCALE --> TRAIN

  TRAIN --> EVAL["Evaluation<br/>(PPL/BPB, Exams, Elo, Agents)<br/>L12"]
  EVAL --> POST["Post-Training & Alignment<br/>(Mid-train, SFT, RLHF/DPO, RLVR/GRPO)<br/>L15, L16, L17"]
  POST --> SERVE["Inference & Serving<br/>(Prefill/Decode, KV Cache, GQA/MLA, vLLM)<br/>L10"]
  SERVE --> DAN["Full-Stack Production<br/>(Cache-Aware Routing, Megakernels, Parcae)<br/>L18 Dan Fu"]

  EVAL -.->|"Benchmark & Data Feedback"| CUR
  SERVE -.->|"Lifetime Inference Cost<br/>Drives Over-Training"| SCALE
  POST -.->|"RLVR Rollouts Are<br/>Inference-Bound"| SERVE
```

**Core Mental Model:** A frontier LLM is a closed optimization loop, not a linear pipeline.
- **L02's `6ND`**, **L10's decode cost**, and **L11's over-training** tie hardware math to training budget allocation.
- **L12's evaluation constructs** determine both what **L14 filters for** and what **L16's RLVR optimizes**.
- **L18 (Dan Fu)** closes the loop by treating inference as a full-stack co-design problem across routing, KV memory hierarchy, megakernels, and looped-transformer recurrence (**Parcae**).

---

## 2. Six Cross-Cutting Themes

### Theme 1: Efficiency = Accuracy / Resources
*Governing lectures:* [L01](lectures/01-overview-tokenization.md) · [L02](lectures/02-pytorch-resource-accounting.md) · [L09](lectures/09-scaling-laws-basics.md) · [L11](lectures/11-scaling-laws-details.md) · [L10](lectures/10-inference.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md) · [Formulas](formulas.md)

$$\text{accuracy} = \text{efficiency} \times \text{resources}$$

| Stage | How Efficiency Shows Up | Key Number |
|---|---|---|
| **L01 (Overview & BPE)** | Course thesis; algorithmic gains rival hardware scaling (`44×` ImageNet efficiency gain). BPE cuts sequence length ~`4×` vs. raw UTF-8 bytes. | Compression ratio ≈ `4` B/token |
| **L02 (Accounting)** | Translate every run into FLOPs ($C_{\text{train}} \approx 6ND$, $C_{\text{infer}} \approx 2N$/tok) and real hardware utilization (**MFU**). | 70B × 15T = $6.30\times 10^{24}$ FLOPs → **143.93 days** on 1024 H100s @ MFU 0.5 |
| **L09 (Scaling I)** | Allocate compute $C$ efficiently between parameters $N$ and tokens $D$ via **IsoFLOP** U-curves. | Train-optimal Chinchilla: **$D^* \approx 20N^*$** |
| **L10 & L11 (Serving → Over-training)** | Include deployment compute $C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$. Training smaller models longer minimizes *total lifecycle* cost. | Llama 3 70B: **215:1** · Llama 3 8B: **1,875:1** tok/param |
| **L18 (Dan Fu)** | Production efficiency = routing + kernels + architecture co-design ("turning electricity into intelligence"). | Cache-aware prefill routing: **up to 40% faster** serving |

---

### Theme 2: Compute-Bound vs. Memory-Bandwidth-Bound
*Governing lectures:* [L02](lectures/02-pytorch-resource-accounting.md) · [L05](lectures/05-gpus.md) · [L06](lectures/06-kernels-triton.md) · [L08](lectures/08-parallelism-implementation.md) · [L10](lectures/10-inference.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md) · [Formulas](formulas.md)

$$\text{Attainable FLOP/s} \le \min(P_{\max},\; B \cdot I), \qquad I_{\text{ridge}} = \frac{P_{\max}}{B}$$

| Hardware / Op | Arithmetic Intensity / Bandwidth | Regime |
|---|---|---|
| **H100 SXM BF16 dense** | `989.5 TFLOP/s / 3.35 TB/s` = **`295.37 FLOP/B`** (L02) · `989 / 3.35 = 295.22` (L10) | Crossover ridge |
| **A100 BF16 dense** | `312 TFLOP/s / 2.0 TB/s` = **`~156 FLOP/B`** | Crossover ridge |
| **L02 (BF16 ops)** | ReLU `0.25`, dot `0.50`, mat-vec `1.00`, GeLU `5.0`, square matmul `n=1024` → `341.17` | Elementwise = mem-bound; large matmul = compute-bound |
| **L05 (FlashAttention)** | Keeps **$O(N)$ memory** and **$O(N^2 d^2 / M)$ HBM IO** (never materializes $N\times N$ attention in HBM) | IO-aware SRAM tiling |
| **L06 (Fused softmax)** | Naive `5MN+M` R, `3MN+2M` W vs. fused `MN` R, `MN` W (**~4× traffic cut**) | Fusion defeats bandwidth wall |
| **L08 (NCCL collectives)** | S2025 AR `272–278 GB/s` (RS true `~306 GB/s`); S2026 AR `366–426 GB/s`, RS `450–490 GB/s` | Inter-GPU BW governs scaling |
| **L10 (Prefill vs. Decode)** | $I_{\text{attn}} = \frac{ST}{S+T}$ → prefill ($T=S$): **`S/2`**; decode ($T=1$): **`S/(S+1) < 1`** | Prefill = compute-bound; decode = mem-bound |
| **L18 (Megakernels)** | Persistent ThunderKittens kernel overlaps KV loads, RoPE, and projections across SMs | **30–70%** attn speedup; **72%** H100 BW utilization |

---

### Theme 3: Sequence Length & KV Cache Economics
*Governing lectures:* [L01](lectures/01-overview-tokenization.md) · [L03](lectures/03-architectures-hyperparameters.md) · [L04](lectures/04-mixture-of-experts.md) · [L05](lectures/05-gpus.md) · [L10](lectures/10-inference.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md) · [Formulas](formulas.md)

$$M_{\text{KV}} = 2 \cdot B \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot S \cdot \text{elem\_bytes}$$

- **L01 (Tokenization):** Raw UTF-8 bytes yield compression ratio `1.0`—multiplying $S$ by `~4×` and blowing up $O(S^2)$ attention cost. Higher-compression BPE directly shrinks $S$ and KV cache size.
- **L03 (Architecture):** **GQA/MQA** cuts KV-cache bytes and decode bandwidth by **$H/G\times$**; **RoPE** handles relative positions cleanly across growing $S$.
- **L04 (MoE & S2026 Attention Alternatives):** MoE makes the FFN sparse; S2026 attention alternatives (Linear Attention, Mamba-2, Gated DeltaNet, DeepSeek Sparse Attention) make sequence mixing sub-quadratic or sparse to tame long-context cost.
- **L05 (GPUs & FlashAttention):** Eliminates the $O(N^2)$ HBM memory bottleneck during training/prefill via tiled online softmax and recomputation.
- **L10 (Inference):** Llama 2 13B decode (`1× H100, S=1024`): MHA `B=64` requires **`79.72 GB`** (`53.69 GB` decimal / `50.00 GiB` KV cache) → `23.80 ms`, **`2,689.48 tok/s`**; GQA `K=8, B=256` fits in **`65.63 GB`** → `19.59 ms`, **`13,068.16 tok/s`**. PagedAttention & continuous batching stop KV fragmentation.
- **L18 (Dan Fu):** Treats KV cache as an **OS memory hierarchy** (HBM → CPU DRAM → SSD), separates cold vs. warm prefill pools for cache-aware routing, and notes **Parcae**'s fewer unique parameters free HBM specifically for larger KV headroom.

---

### Theme 4: Batch Size as a Universal Lever
*Governing lectures:* [L02](lectures/02-pytorch-resource-accounting.md) · [L07](lectures/07-parallelism-basics.md) · [L09](lectures/09-scaling-laws-basics.md) · [L10](lectures/10-inference.md) · [L11](lectures/11-scaling-laws-details.md) · [L17](lectures/17-alignment-policy-gradients.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md)

| Context | How Batch Size Acts as a Lever | Core Tradeoff / Anchor |
|---|---|---|
| **L02 (Training memory)** | **Gradient accumulation** decouples logical batch size from per-step activation memory. | Higher micro-batch raises MFU but inflates activation VRAM. |
| **L07 (Pipeline parallelism)** | Bubble fraction is $\frac{p - 1}{m}$. Larger global batch allows more micro-batches $m$. | $p=4, m=4 \implies 57\%$ util; $m=32 \implies 91\%$ util. |
| **L09 & L11 (Scaling laws)** | Fixed batch size distorts Kaplan vs. Chinchilla exponents (Porian et al., 2024); optimal $B^*(C)$ grows with compute $C$. | Too small = noisy/slow; too large = diminishing data efficiency past critical batch size. |
| **L10 (Inference)** | Batching raises MLP intensity ($I_{\text{MLP}} \approx B$) to amortize weight reads—but decode attention stays $S/(S+1) < 1$ per sequence. | Throughput rises with $B$ until KV cache exhausts HBM or latency SLA breaks. |
| **L17 (Policy gradients / RL)** | Larger rollout batch / group size $G$ reduces gradient variance of REINFORCE / GRPO estimates. | Must balance variance reduction against rollout wall-clock latency & stragglers. |
| **L18 (Megakernels)** | Decode megakernels specialize tightly around small batches (**`B=1–16`**). | *"You go batch size 17, you're like, nope, start over."* |

---

### Theme 5: Numerical Precision & Training Stability
*Governing lectures:* [L02](lectures/02-pytorch-resource-accounting.md) · [L03](lectures/03-architectures-hyperparameters.md) · [L04](lectures/04-mixture-of-experts.md) · [L05](lectures/05-gpus.md) · [L11](lectures/11-scaling-laws-details.md) · [L15](lectures/15-alignment-sft-rlhf.md) · [L17](lectures/17-alignment-policy-gradients.md) · [Formulas](formulas.md)

- **L02 (Tensor sizes & AdamW):** `fp32`=4 B, `bf16/fp16`=2 B, `fp8/int8`=1 B (S2026 adds `nvfp4`). Static AdamW memory shifts from **16 B/param** (S2025) to **12 B/param** (S2026 mixed-precision moments), moving the `8× H100` (640 GB) ceiling from `40B` → **`53.3B`** params.
- **L03 (Architecture stability):** **Pre-norm + RMSNorm** keeps the residual stream clean so gradients do not explode/vanish at depth; no-bias & Z-loss help prevent logit spikes.
- **L04 (MoE routing stability):** Discrete top-$k$ routing can collapse onto a few experts; Switch aux loss $\alpha N \sum f_i P_i$ (or DeepSeek-V3's aux-loss-free bias update) stabilizes routing without harming quality.
- **L05 (Hardware formats):** S2026 adds **FP8 / MXFP8 / MXFP4** on modern GPUs/TPUs—doubling tensor-core throughput at the cost of dynamic-range management.
- **L11 ($\mu$P & optimizers):** $\mu$P preserves feature/update scale across widths (Adam LR $\Theta(1/n_{l-1})$) but breaks under **RMSNorm learnable gains**, **Lion**, or **strong WD (`0.1`)**; S2026 also introduces **Muon** (orthogonalized 2D momentum updates via 5 Newton–Schulz iterations) and emphasizes fair optimizer comparisons across both compute scale $C$ and $D/N$.
- **L15 & L17 (RL stability):** KL regularization constrains policy drift; PPO clipping bounds $\rho_t = \pi_\theta / \pi_{\theta_{\text{old}}}$; **k3 KL estimator** $r - \log r - 1 \ge 0$ guarantees non-negative variance-reduced penalties; GRPO adds $\epsilon$ (`1e-4` in L16 slide / `1e-5` in `lecture_17.py`) to avoid divide-by-zero when all rewards tie.

---

### Theme 6: Data, Measurement & Verifiability
*Governing lectures:* [L12](lectures/12-evaluation.md) · [L13](lectures/13-data-curation.md) · [L14](lectures/14-data-processing.md) · [L15](lectures/15-alignment-sft-rlhf.md) · [L16](lectures/16-alignment-rlvr.md) · [L17](lectures/17-alignment-policy-gradients.md) · [Formulas](formulas.md)

- **L12 (Measurement):** Every metric encodes a policy choice. **BPB** (unlike PPL) is tokenizer-invariant; **Elo** translates pairwise win rates via $P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$ (`Δ=400 → 0.9091`). Fresh/private evals combat contamination.
- **L13 (Provenance & rights):** Live web → WARC/dumps → curated corpora (C4 → DCLM, Nemotron-CC, Stack v2, CommonPile). Active litigation (*Bartz v. Anthropic* $1.5B settlement; *Kadrey v. Meta* fair use summary judgment) makes data lineage a first-class engineering constraint.
- **L14 (Algorithmic curation):** Scale demands linear/sub-linear algorithms—**Bloom filters** (Dolma $10^{-15}$ FPR: `71.89 bits/item`, `k*=49.83`), **MinHash + LSH** (Lee+ 2021 `b=20,r=450`: `s*=0.993365`), and **realized epoch tracking** $\text{epochs}(s) = \frac{p(s)T_{\text{train}}}{N_s}$ to stop silent overfitting of small high-quality domains.
- **L15 (Human preferences):** Learned Bradley-Terry reward models inherit annotator style/length confounders and suffer **Goodhart overoptimization** if pushed too far from $\pi_{\text{ref}}$.
- **L16 & L17 (Verifiable rewards ≠ ungameable oracles):** RLVR replaces learned RMs with automated checkers (unit tests, Lean, math graders)—enabling Qwen3-Coder-Next (`3B` active) to hit **~70.6% SWE-bench**—yet S2026 documents **verifier exploits** (Git-history leaks and Lean checker loopholes). Auditing the verifier is part of alignment.

---

## 3. Cross-Unit Tradeoff Matrix

| Design Knob | Upstream Benefit | Downstream Cost / Risk | Governing Lectures |
|---|---|---|---|
| **Larger BPE vocab** | Shorter sequences $S$, faster attention, smaller KV cache | Larger embedding/LM-head matrix & memory; rarer tail tokens get less training | [L01](lectures/01-overview-tokenization.md), [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md) |
| **GQA / MQA (smaller $n_{kv}$)** | $H/G\times$ smaller KV cache & faster decode | Potential slight quality loss vs. full MHA (especially if too aggressive) | [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md) |
| **Sparse MoE (vs. dense)** | Higher total capacity $N_{\text{total}}$ at fixed active FLOPs | Higher VRAM footprint, all-to-all comm, load-balance loss / collapse risk | [L04](lectures/04-mixture-of-experts.md), [L07](lectures/07-parallelism-basics.md), [L11](lectures/11-scaling-laws-details.md) |
| **Activation checkpointing / FlashAttn recompute** | Dramatic VRAM savings ($O(\sqrt{L})$ acts; $O(N)$ attn mem) | Extra forward FLOPs (~+33% recompute) | [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L07](lectures/07-parallelism-basics.md) |
| **Lower precision (`bf16` → `fp8`/`fp4`)** | Higher tensor-core FLOP/s, smaller static & KV memory | Rounding error, loss spikes, kernel/hardware compatibility limits | [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md) |
| **Higher parallelism (TP / PP / ZeRO-3)** | Fits larger models beyond single-GPU HBM | Comm overhead (NVLink vs. IB cliff), PP bubbles $(p-1)/m$, deadlocks | [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md) |
| **Over-training ($D \gg 20N$)** | Cheaper lifetime inference (smaller serving model) | Higher one-time pretraining FLOPs & data-repetition saturation past ~4 epochs | [L09](lectures/09-scaling-laws-basics.md), [L10](lectures/10-inference.md), [L11](lectures/11-scaling-laws-details.md) |
| **Aggressive data filtering** | Higher per-token quality & faster benchmark gains | Drops code/minority domains; shrinks unique pool $U_D$ → hidden epoching | [L13](lectures/13-data-curation.md), [L14](lectures/14-data-processing.md) |
| **Tight KL penalty ($\beta$)** | Prevents reward hacking & mode collapse | Limits policy exploration and maximum achievable task reward | [L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md), [L17](lectures/17-alignment-policy-gradients.md) |
| **Decode megakernels** | Approaches HBM "speed of light" (`72%` H100 BW) | Extreme engineering cost (~1 yr for 1 GPU, 2–3 models, `B=1–16`) | [L06](lectures/06-kernels-triton.md), [L18](lectures/18-guest-dan-fu-inference-2026.md) |
| **Looped transformers (Parcae)** | Decouples effective depth $T$ from unique params $N$; frees KV HBM | Requires spectral-radius stabilization ($\rho(A) < 1$); extra compute per token | [L18](lectures/18-guest-dan-fu-inference-2026.md) |
