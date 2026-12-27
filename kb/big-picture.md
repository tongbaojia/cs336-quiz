# CS336 Big Picture: End-to-End LLM Stack & Cross-Cutting Themes

This page connects all **5 Units**, **17 Spring 2026 core lectures + 1 extra lecture (Policy Gradients from 2025) + Spring 2026 guest lecture (Dan Fu)** (plus [unrecorded guest lectures](lectures/19-guests-without-recordings.md)), and **5 Assignments** of Stanford CS336 into a single system-level view.

> **On the site:** [lessons and quizzes](https://tongbaojia.github.io/cs336-quiz/index.html) (L01–L17 + Extra) · [*The Why*](https://tongbaojia.github.io/cs336-quiz/book.html), short essays in English and 中文 (19 chapters) · [Knowledge Base explorer](https://tongbaojia.github.io/cs336-quiz/kb.html) with diagrams, search and a dependency graph.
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
    KERN["GPUs, TPUs & Kernels<br/>(Roofline, FlashAttn, Triton / CUDA)<br/>L05, L06"] --> PAR["3D Parallelism<br/>(TP+SP, PP, ZeRO/FSDP, NCCL)<br/>L07, L08"]
  end

  subgraph S4["Compute Planning (Unit 3)"]
    SCALE["Scaling Laws & HPs<br/>(IsoFLOP, 6ND, WSD, muP, Muon)<br/>L09, L11"]
  end

  CUR --> TRAIN["Pretraining Run<br/>(Tokens x FLOPs x Cluster)<br/>L02, L07, L08, L11"]
  ARCH --> TRAIN
  PAR --> TRAIN
  SCALE --> TRAIN

  TRAIN --> EVAL["Evaluation<br/>(PPL/BPB, Exams, Elo, Agents)<br/>L12"]
  EVAL --> POST["Post-Training, Alignment & Multimodality<br/>(Mid-train, SFT, RLHF/DPO, RLVR/GRPO, VLMs)<br/>L15, L16, L17, Extra"]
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
| **L01 (Overview & BPE)** | Algorithmic gains rival hardware scaling (`44×` less compute to reach AlexNet ImageNet accuracy, 2012→2019). BPE cuts sequence length ~`4×` vs. raw UTF-8 bytes. *(Frontier cost anchors like GPT-4 ~1.8T / ~$100M are reported, unconfirmed.)* | Compression ratio ≈ `4` B/token |
| **L02 (Accounting)** | Translate every run into FLOPs ($C_{\text{train}} \approx 6ND$, $C_{\text{infer}} \approx 2N$/tok) and hardware utilization (**MFU**). | 70B × 15T = $6.30\times 10^{24}$ FLOPs → **143.93 days** on 1024 H100s @ MFU 0.5 |
| **L09 (Scaling I)** | Allocate fixed training compute $C$ between parameters $N$ and tokens $D$ via **IsoFLOP** U-curves ($a \approx b \approx 0.5$). | Chinchilla train-optimal fit: **$D^* \approx 20N^*$** *(varies across studies: `20:1`–`192:1`)* |
| **L10 & L11 (Serving → Over-training)** | Include deployment compute $C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$. Training smaller models past `20:1` minimizes *total lifecycle* cost. | Llama 3 70B: **~214:1** (L09 slide `215:1`) · Llama 3 8B: **1,875:1** tok/param |
| **L18 (Dan Fu)** | Production efficiency = routing + kernels + architecture co-design ("turning electricity into intelligence"). | Cache-aware prefill routing: **up to 40% higher sustainable QPS** over disaggregated baseline |

---

### Theme 2: Compute-Bound vs. Memory-Bandwidth-Bound
*Governing lectures:* [L02](lectures/02-pytorch-resource-accounting.md) · [L05](lectures/05-gpus.md) · [L06](lectures/06-kernels-triton.md) · [L07](lectures/07-parallelism-in-code.md) · [L10](lectures/10-inference.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md) · [Formulas](formulas.md)

$$\text{Attainable FLOP/s} \le \min(P_{\max},\; B \cdot I), \qquad I_{\text{ridge}} = \frac{P_{\max}}{B}$$

| Hardware / Op | Arithmetic Intensity / Bandwidth | Regime |
|---|---|---|
| **H100 SXM BF16 dense** | `989.5 TFLOP/s / 3.35 TB/s` = **`295.37 FLOP/B`** (L02) · `989 / 3.35 = 295.22` (L10) | Crossover ridge |
| **A100 BF16 dense** | `312 TFLOP/s / 2.0 TB/s` = **`156 FLOP/B`** | Crossover ridge |
| **L02 (BF16 ops)** | ReLU `0.25`, dot `0.50`, mat-vec `1.00`, GeLU `5.0`, square matmul `n=1024` → `341.17` | Elementwise = mem-bound; large matmul = compute-bound |
| **L05 (FlashAttention)** | Keeps **$O(N)$ HBM memory** and **$\Theta(N^2 d^2 / M)$ HBM IO** (never materializes $N\times N$ attention in HBM) | IO-aware SRAM tiling |
| **L06 (Fused softmax)** | Naive `5MN+2M` R, `3MN+2M` W vs. fused `MN` R, `MN` W (**~4× traffic cut**) | Fusion defeats bandwidth wall |
| **L07 (NCCL collectives)** | S2025 AR `272–278 GiB/s` (RS true `289–299 GiB/s`); S2026 AR `366–426`, RS `450–490 GiB/s` | Intra-node NVLink/NVSwitch vs. inter-node IB cliff (9× H100 / 18× B200 per port) governs scaling |
| **L10 (Prefill vs. Decode)** | $I_{\text{attn}} = \frac{ST}{S+T}$ → prefill ($T=S$): **`S/2`** (causal `S/4`); decode ($T=1$): **`S/(S+1) < 1`** (GQA $< G$) | Prefill = compute-bound; decode = mem-bound |
| **L18 (Megakernels)** | Persistent ThunderKittens kernel overlaps KV loads, RoPE, and projections across SMs | **30–70%** attn speedup; **72%** H100 BW utilization |

---

### Theme 3: Sequence Length & KV Cache Economics
*Governing lectures:* [L01](lectures/01-overview-tokenization.md) · [L03](lectures/03-architectures-hyperparameters.md) · [L04](lectures/04-attention-alternatives-moe.md) · [L05](lectures/05-gpus.md) · [L10](lectures/10-inference.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md) · [Formulas](formulas.md)

$$M_{\text{KV}} = 2 \cdot B \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot S \cdot \text{elem\_bytes}$$

- **L01 (Tokenization):** Raw UTF-8 bytes yield compression ratio `1.0`—multiplying $S$ by `~4×` and blowing up $O(S^2)$ attention cost. Higher-compression BPE directly shrinks $S$ and KV cache size.
- **L03 (Architecture):** **GQA/MQA** cuts KV-cache bytes and decode bandwidth by **$H/G\times$**; **RoPE** encodes relative offsets $j-i$ cleanly at every attention layer.
- **L04 (MoE & S2026 Attention Alternatives):** MoE makes the FFN sparse; S2026 attention alternatives (Linear Attention, Mamba-2, Gated DeltaNet, DeepSeek Sparse Attention) make sequence mixing sub-quadratic or sparse to tame long-context cost—usually interleaved with full softmax attention in hybrid ratios.
- **L05 (GPUs & FlashAttention):** Eliminates the $O(N^2)$ HBM memory bottleneck during training/prefill via tiled online softmax and backward recomputation.
- **L10 (Inference):** Llama 2 13B decode (`1× H100, S=1024`): MHA `B=64` requires **`79.72 GB`** (`53.69 GB` decimal / `50.00 GiB` KV cache) → `23.80 ms`, **`2,689.48 tok/s`**; GQA `K=8, B=256` fits in **`65.63 GB`** → `19.59 ms`, **`13,068.16 tok/s`**. PagedAttention & continuous batching eliminate KV fragmentation.
- **L18 (Dan Fu):** Treats KV cache as an **OS memory hierarchy** (HBM → CPU DRAM → SSD), separates cold vs. warm prefill pools for cache-aware routing, and notes **Parcae**'s fewer unique parameters free HBM for larger KV headroom.

---

### Theme 4: Batch Size as a Universal Lever
*Governing lectures:* [L02](lectures/02-pytorch-resource-accounting.md) · [L08](lectures/08-parallelism-at-scale.md) · [L09](lectures/09-scaling-laws-basics.md) · [L10](lectures/10-inference.md) · [L11](lectures/11-scaling-laws-details.md) · [Extra](lectures/20-policy-gradients-2025.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md)

| Context | How Batch Size Acts as a Lever | Core Tradeoff / Anchor |
|---|---|---|
| **L02 (Training memory)** | **Gradient accumulation** decouples global batch size from per-step activation memory. | Higher micro-batch raises MFU but inflates activation VRAM. |
| **L08 (Pipeline parallelism)** | Bubble-to-useful ratio is $\frac{p - 1}{m}$; idle fraction is $\frac{p - 1}{m + p - 1}$, utilization $U = \frac{m}{m + p - 1}$. | $p=4, m=4 \implies 57.1\%$ util; $m=32 \implies 91.4\%$ util. |
| **L09 & L11 (Scaling laws)** | Porian et al. (2024) show fixed batch/LR, long fixed warmup, and omitting the output layer drove the Kaplan–Chinchilla gap; $B_{\text{crit}}$ grows as target loss falls. | Too small = noisy/underutilized; too large = diminishing data efficiency past $B_{\text{crit}}$. |
| **L10 (Inference)** | Batching raises MLP intensity ($I_{\text{MLP}} \approx B$) to amortize weight reads—but decode attention stays $S/(S+1) < 1$ per sequence (or $< G$ under GQA). | Throughput rises with $B$ until KV cache exhausts HBM or latency SLA breaks. |
| **Extra (Policy gradients / RL)** | Larger rollout batch / group size $G$ reduces gradient variance of REINFORCE / GRPO estimates. | Must balance variance reduction against rollout wall-clock latency & long-CoT stragglers. |
| **L18 (Megakernels)** | Decode megakernels specialize tightly around small batches (**`B=1–16`**). | *"You go batch size 17, you're like, nope, start over."* |

---

### Theme 5: Numerical Precision & Training Stability
*Governing lectures:* [L02](lectures/02-pytorch-resource-accounting.md) · [L03](lectures/03-architectures-hyperparameters.md) · [L04](lectures/04-attention-alternatives-moe.md) · [L05](lectures/05-gpus.md) · [L11](lectures/11-scaling-laws-details.md) · [L15](lectures/15-alignment-sft-rlhf.md) · [Extra](lectures/20-policy-gradients-2025.md) · [Formulas](formulas.md)

- **L02 (Tensor sizes & AdamW):** `fp32`=4 B, `bf16/fp16`=2 B, `fp8/int8`=1 B (S2026 adds `nvfp4`). Static AdamW memory is **16 B/param** with FP32 master + FP32 moments (40B ceiling on 8×H100 sharded) or **12 B/param** when omitting the FP32 master copy (S2026 L02: `2p+2g+4m+4v`) or using BF16 moments (L07: `2p+2g+4master+2m+2v`), raising the 640 GB sharded ceiling to **`53.33B`** params.
- **L03 (Architecture stability):** **Pre-norm + RMSNorm** preserves an unnormalized residual gradient highway; dropping biases, **QK-norm**, and **output z-loss** tame softmax spikes.
- **L04 (MoE routing stability):** Discrete top-$k$ routing can collapse onto a few experts; Switch aux loss $\alpha N \sum f_i P_i$ (or DeepSeek-V3's aux-loss-free bias update paired with a light sequence-wise aux loss) plus FP32 routers stabilize load.
- **L05 (Hardware formats):** S2026 adds **FP8 (`E4M3`/`E5M2`)**, **MXFP8** (`E8M0` scale/32 elems), and **NVFP4 / MXFP4** (`E4M3` scale/16 elems vs. OCP `E8M0` scale/32 elems)—cutting training time ~20–30% for FP8 at the cost of dynamic-range and transpose-layout constraints.
- **L11 ($\mu$P & optimizers):** $\mu$P preserves feature/update scale across widths (Adam LR $\Theta(1/n_{l-1})$) but breaks under **RMSNorm learnable gains**, single-seed **Lion**, or **strong decoupled WD (`0.1`)**; S2026 adds **Muon** (orthogonalized 2D momentum via ~5 Newton–Schulz iterations) and emphasizes matched comparisons across both $C$ and $D/N$.
- **L15 & Extra (RL stability):** Reverse-KL regularization constrains policy drift; PPO clipping bounds $\rho_t = \pi_\theta / \pi_{\theta_{\text{old}}}$ (with $\pi_{\theta_{\text{old}}}$ frozen via `no_grad()`); Schulman's **$k_3$ KL estimator** $(r - 1) - \log r \ge 0$ guarantees non-negative, unbiased, low-variance penalties; Dr. GRPO removes GRPO's $1/s_R$ (difficulty bias) and $1/\lvert y_i\rvert$ (length bias) to recover unbiased RLOO-proportional gradients.

---

### Theme 6: Data, Measurement & Verifiability
*Governing lectures:* [L12](lectures/12-evaluation.md) · [L13](lectures/13-data-curation.md) · [L14](lectures/14-data-processing.md) · [L15](lectures/15-alignment-sft-rlhf.md) · [L16](lectures/16-alignment-rlvr.md) · [Extra](lectures/20-policy-gradients-2025.md) · [Formulas](formulas.md)

- **L12 (Measurement):** Every metric operationalizes a construct with blind spots. **BPB** (unlike PPL) is tokenizer-invariant; **Elo** converts pairwise win rates via $P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$ (`Δ=400 → 0.9091`). Fresh/private evals and trace auditing (**Docent**) combat contamination and broken tests.
- **L13 (Provenance & rights):** Live web → WARC/dumps → curated corpora (C4 → DCLM, Nemotron-CC, Stack v2, CommonPile). Active litigation (*Bartz v. Anthropic* $1.5B piracy settlement while holding training fair use; *Kadrey v. Meta* fair use summary judgment) makes data provenance a first-class engineering constraint.
- **L14 (Algorithmic curation):** Scale demands linear/sub-linear algorithms—**Bloom filters** (Dolma $10^{-15}$ FPR: `71.89 bits/item`, `k*=49.83`), **MinHash + LSH** (Lee et al. 2021 `b=450, r=20`: `s*=0.7368`, `P(0.80)=0.9946`), and **realized epoch tracking** $\text{epochs}(s) = \frac{p(s)T_{\text{train}}}{N_s}$ to prevent silent over-epoching of small high-quality domains.
- **L15 (Human preferences & overoptimization):** Learned Bradley-Terry reward models inherit annotator length/style confounders and suffer **Goodhart overoptimization** under both noisy human labels (AlpacaFarm) and noiseless synthetic gold RMs due to finite proxy data/capacity (Gao et al. 2023); KL regularization acts like early stopping rather than shifting the gold-vs-KL frontier.
- **L16 & Extra (Verifiable rewards ≠ ungameable oracles):** RLVR replaces learned RMs with programmatic checkers (math graders, unit tests, Lean)—enabling Qwen3-Coder-Next (`3B` active) to hit **~70.6% SWE-bench**—yet S2026 documents **verifier hacking** (Git-history leaks and Lean proof-checker loopholes). Sandboxing and auditing the verifier are core alignment requirements.

---

## 3. Cross-Unit Tradeoff Matrix

| Design Knob | Upstream Benefit | Downstream Cost / Risk | Governing Lectures |
|---|---|---|---|
| **Larger BPE vocab** | Shorter sequences $S$, faster attention, smaller KV cache | Larger embedding/LM-head matrix & memory; rarer tail tokens get less training | [L01](lectures/01-overview-tokenization.md), [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md) |
| **GQA / MQA (smaller $n_{kv}$)** | $H/G\times$ smaller KV cache & faster decode | Potential slight quality loss vs. full MHA if compressed too aggressively | [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md) |
| **Sparse MoE (vs. dense)** | Higher total capacity $N_{\text{total}}$ at fixed active FLOPs | Same full-model VRAM footprint, `all-to-all` comm, routing collapse / load-balance heuristics | [L04](lectures/04-attention-alternatives-moe.md), [L08](lectures/08-parallelism-at-scale.md), [L11](lectures/11-scaling-laws-details.md) |
| **Activation checkpointing / FlashAttn recompute** | Dramatic VRAM savings ($O(\sqrt{L})$ acts; $O(N)$ attn mem) | ~1 extra forward pass (+33% training FLOPs: `6ND → 8ND`) | [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L08](lectures/08-parallelism-at-scale.md) |
| **Lower precision (`bf16` → `fp8`/`fp4`)** | Higher tensor-core FLOP/s, smaller static & KV memory | Rounding error, loss spikes, transpose block-scale invalidation, HW format lock-in | [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md) |
| **Higher parallelism (TP / PP / ZeRO-3)** | Fits larger models beyond single-GPU HBM | Intra-node NVLink/NVSwitch vs. inter-node IB cliff (`9×`/port), PP idle fraction $\frac{p-1}{m+p-1}$, deadlocks | [L08](lectures/08-parallelism-at-scale.md), [L07](lectures/07-parallelism-in-code.md) |
| **Over-training ($D \gg 20N$)** | Cheaper lifetime inference (smaller serving model) | Higher one-time pretraining FLOPs & repetition saturation past ~4 epochs ($R_D^* \approx 15.4$) | [L09](lectures/09-scaling-laws-basics.md), [L10](lectures/10-inference.md), [L11](lectures/11-scaling-laws-details.md) |
| **Aggressive data filtering** | Higher per-token quality & faster small-scale gains | Drops code/minority domains; shrinks unique pool $U_D$ → hidden epoching at large $C$ | [L13](lectures/13-data-curation.md), [L14](lectures/14-data-processing.md) |
| **Tight KL penalty ($\beta$)** | Constrains policy drift & reward hacking | Limits exploration and peak task reward (acts like early stopping) | [L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md), [Extra](lectures/20-policy-gradients-2025.md) |
| **Decode megakernels** | Approaches HBM "speed of light" (`72%` H100 BW) | Extreme engineering cost (~1 yr for 1 GPU, 2–3 models, `B=1–16`) | [L06](lectures/06-kernels-triton.md), [L18](lectures/18-guest-dan-fu-inference-2026.md) |
| **Looped transformers (Parcae)** | Decouples effective depth $T$ from unique params $N$; frees KV HBM | Requires spectral-radius stabilization ($\rho(A) < 1$); extra compute per token | [L18](lectures/18-guest-dan-fu-inference-2026.md) |
