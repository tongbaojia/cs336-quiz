# CS336 Big Picture: End-to-End LLM Stack & Cross-Cutting Themes

This page connects all **5 Units**, **17 Spring 2026 core lectures + 1 extra lecture (Policy Gradients from 2025) + Spring 2026 guest lecture (Dan Fu)** (plus [unrecorded guest lectures](lectures/19-guests-without-recordings.md)), and **5 Assignments** of Stanford CS336 into a single system view.

> **On the site:** [lessons and quizzes](https://tongbaojia.github.io/cs336-quiz/index.html) (L01–L17 + Extra) · [*The Why*](https://tongbaojia.github.io/cs336-quiz/book.html), short essays in English and 中文 (19 chapters) · [Knowledge Base explorer](https://tongbaojia.github.io/cs336-quiz/kb.html) with diagrams, search, and a dependency graph.
>
> **Quick Navigation:** [Dependency Graph](dependency-graph.md) · [Concepts Glossary](concepts.md) · [Formulas Cheat Sheet](formulas.md) · [Assignments Guide](assignments.md) · [2025 vs. 2026](editions-2025-vs-2026.md) · **Units:** [01 Basics](units/01-basics.md) · [02 Systems](units/02-systems.md) · [03 Scaling Laws](units/03-scaling-laws.md) · [04 Data](units/04-data.md) · [05 Alignment](units/05-alignment.md)

---

## 1. End-to-End LLM Lifecycle

The syllabus teaches *Basics → Systems → Scaling → Data → Alignment*. In production, the stack runs as a closed loop where **evaluation** and **serving economics** feed back into every upstream decision:

```mermaid
flowchart TD
  subgraph S1["Data Pipeline (Unit 4)"]
    RAW["Raw Web & Code<br/>(WARC, GitHub, PDFs)<br/>L13"] --> CUR["Filter, Dedup & Mix<br/>(fastText, MinHash+LSH, UniMax)<br/>L14"]
  end

  subgraph S2["Representation & Model (Unit 1)"]
    TOK["Tokenization<br/>(Byte-Level BPE, ~4 B/tok)<br/>L01"] --> ARCH["Architecture & MoE<br/>(RMSNorm, SwiGLU, RoPE, GQA, MoE)<br/>L03, L04"]
  end

  subgraph S3["Execution Stack (Unit 2)"]
    KERN["GPUs, TPUs & Kernels<br/>(Roofline, FlashAttn, Triton / CUDA)<br/>L05, L06"] --> PAR["3D+ Parallelism<br/>(TP+SP, PP, FSDP, CP, EP)<br/>L07, L08"]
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
  POST --> SERVE["Inference & Serving<br/>(Prefill/Decode, KV Cache, GQA/MLA, vLLM/SGLang)<br/>L10"]
  SERVE --> DAN["Full-Stack Production<br/>(Cache-Aware Routing, Megakernels, Parcae)<br/>L18 Dan Fu"]

  EVAL -.->|"Benchmark & Data Feedback"| CUR
  SERVE -.->|"Lifetime Inference Cost<br/>Drives Over-Training"| SCALE
  POST -.->|"RLVR Rollouts Are<br/>Inference-Bound"| SERVE
```

- **Training meets serving:** [L02](lectures/02-pytorch-resource-accounting.md)'s `6ND`, [L10](lectures/10-inference.md)'s decode cost, and [L11](lectures/11-scaling-laws-details.md)'s over-training tie hardware math directly to how big a model you should train.
- **Measurement steers data and RL:** [L12](lectures/12-evaluation.md)'s metrics define what [L14](lectures/14-data-processing.md) filters for and what [L16](lectures/16-alignment-rlvr.md)'s RLVR verifiers optimize.
- **Full-stack co-design:** [L18 (Dan Fu)](lectures/18-guest-dan-fu-inference-2026.md) connects routing, KV memory hierarchy, persistent decode megakernels, and looped-transformer recurrence (**Parcae**).

---

## 2. Six Cross-Cutting Themes

### Theme 1: Efficiency = Accuracy / Resources
*Governing lectures:* [L01](lectures/01-overview-tokenization.md) · [L02](lectures/02-pytorch-resource-accounting.md) · [L09](lectures/09-scaling-laws-basics.md) · [L11](lectures/11-scaling-laws-details.md) · [L10](lectures/10-inference.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md) · [Formulas](formulas.md)

$$\text{accuracy} = \text{efficiency} \times \text{resources}$$

| Stage | How Efficiency Shows Up | Key Anchor |
|---|---|---|
| **L01 (Tokenization)** | Algorithmic gains rival hardware scaling (`44×` less compute for AlexNet accuracy, 2012→2019). Byte-level BPE shrinks sequence length ~`4×` vs. raw UTF-8 bytes. | Compression ≈ `4` B/token (`100–260K` vocab) |
| **L02 (Accounting)** | Every run reduces to FLOPs ($C_{\text{train}} \approx 6ND$, $C_{\text{infer}} \approx 2N$/tok) and hardware utilization (**MFU**). | 70B × 15T = $6.30\times 10^{24}$ FLOPs → **143.93 days** on 1,024 H100s @ MFU 0.5 |
| **L09 (Scaling I)** | Fix compute $C$ and sweep $N$ via **IsoFLOP** U-curves ($a \approx b \approx 0.5$). | Chinchilla train-optimal fit: **$D^* \approx 20N^*$** *(varies `20:1`–`192:1` across recipes)* |
| **L10 & L11 (Over-training)** | Minimize total lifecycle compute $C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$ by training smaller models far past `20:1`. | Llama 3 70B: **`214:1`** (L09 slide `215:1`) · Llama 3 8B: **`1,875:1`** tok/param |
| **L18 (Dan Fu)** | Co-design routing, kernels, and model structure for serving throughput per watt and per GPU. | Cache-aware prefill routing: **up to 35–40% higher sustainable QPS** on a synthetic workload |

---

### Theme 2: Compute-Bound vs. Memory-Bandwidth-Bound
*Governing lectures:* [L02](lectures/02-pytorch-resource-accounting.md) · [L05](lectures/05-gpus.md) · [L06](lectures/06-kernels-triton.md) · [L07](lectures/07-parallelism-in-code.md) · [L10](lectures/10-inference.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md) · [Formulas](formulas.md)

$$\text{Attainable FLOP/s} \le \min(P_{\max},\; B \cdot I), \qquad I_{\text{ridge}} = \frac{P_{\max}}{B}$$

| Hardware / Op | Arithmetic Intensity / Bandwidth | Regime |
|---|---|---|
| **H100 / A100 BF16 dense ridge** | H100: `989.5 / 3.35 = 295.4 FLOP/B` · A100: `312 / 2.0 = 156 FLOP/B` | Compute vs. memory crossover |
| **L02 (BF16 ops)** | ReLU `0.25`, dot `0.50`, mat-vec `1.00`, GeLU `5.0`, square matmul `n=1024` → `341.17` | Elementwise = mem-bound; large matmul = compute-bound |
| **L05 (FlashAttention)** | **$O(N)$ HBM memory** and **$\Theta(N^2 d^2 / M)$ HBM IO** (FA-2 ~35%, FA-3 ~75% of H100 peak) | IO-aware SRAM tiling |
| **L06 (Fused softmax)** | Naive `5MN+2M` R / `3MN+2M` W vs. fused `MN` R / `MN` W (**~4× traffic cut**) | Fusion defeats HBM bandwidth wall |
| **L07–L08 (Collectives)** | 2026 4-GPU NCCL: AR `366–426 GiB/s`, RS `450–490 GiB/s`; NVLink beats IB **9×** (H100) / **18×** (B200) per port | Bandwidth cliff sets TP intra-node, PP/FSDP across nodes |
| **L10 (Prefill vs. Decode)** | $I_{\text{attn}} = \frac{ST}{S+T}$ → prefill `S/2` (causal `S/4`), decode `S/(S+1) < 1` (GQA $< G$) | Prefill = compute-bound; decode = mem-bound |
| **L18 (Megakernels)** | Ahead-of-time ThunderKittens kernel fuses a full decode step across SMs | **30–70%** attn speedup; **72%** H100 BW (talk; 78% in 2025 post) |

---

### Theme 3: Sequence Length & KV Cache Economics
*Governing lectures:* [L01](lectures/01-overview-tokenization.md) · [L03](lectures/03-architectures-hyperparameters.md) · [L04](lectures/04-attention-alternatives-moe.md) · [L05](lectures/05-gpus.md) · [L10](lectures/10-inference.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md) · [Formulas](formulas.md)

$$M_{\text{KV}} = 2 \cdot B \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot S \cdot \text{elem\_bytes}$$

- **Tokenization ([L01](lectures/01-overview-tokenization.md)):** Raw bytes multiply sequence length $S$ by ~4×, multiplying quadratic attention by ~16×; larger BPE vocabularies shrink $S$ and KV size.
- **Dense architecture ([L03](lectures/03-architectures-hyperparameters.md)):** **GQA** shrinks KV bytes and decode reads by $H/G\times$; **RoPE** encodes relative positions cleanly at every layer.
- **Sub-quadratic & sparse attention ([L04](lectures/04-attention-alternatives-moe.md)):** Linear attention ($2 n d_k d_v$ MACs), **Mamba-2**, and **Gated DeltaNet** compress history into fixed state and are interleaved with full attention in 2026 hybrids (e.g., Qwen 3.5 `3:1`, Nemotron 3 Nano `23/23/6`, MiniMax M1 `7:1`); **DSA** keeps a full KV cache and uses an FP8 top-`2,048` indexer; DeepSeek-V4 alternates CSA and HCA layers.
- **Training & serving ([L05](lectures/05-gpus.md), [L10](lectures/10-inference.md), [L18](lectures/18-guest-dan-fu-inference-2026.md)):** FlashAttention eliminates $O(N^2)$ training HBM memory. At decode (`Llama 2 13B, 1× H100, S=1024`), MHA `B=64` uses `79.72 GB` (`2,689 tok/s`) whereas GQA `K=8, B=256` fits in `65.63 GB` (`13,068 tok/s`). **PagedAttention (vLLM)**, **RadixAttention (SGLang)**, and **HBM → DRAM → SSD** KV hierarchies manage KV memory like an OS.

---

### Theme 4: Batch Size as a Universal Lever
*Governing lectures:* [L02](lectures/02-pytorch-resource-accounting.md) · [L08](lectures/08-parallelism-at-scale.md) · [L09](lectures/09-scaling-laws-basics.md) · [L10](lectures/10-inference.md) · [L11](lectures/11-scaling-laws-details.md) · [Extra](lectures/20-policy-gradients-2025.md) · [L18](lectures/18-guest-dan-fu-inference-2026.md)

| Context | How Batch Size Acts as a Lever | Core Tradeoff / Anchor |
|---|---|---|
| **L02 (Training memory)** | **Gradient accumulation** decouples global batch size from per-step activation VRAM. | Larger micro-batches raise MFU at higher activation memory. |
| **L08 (Pipeline parallelism)** | Bubble ratio $\frac{p-1}{m}$; idle fraction $\frac{p-1}{m+p-1}$; utilization $U = \frac{m}{m+p-1}$. | $p=4, m=4 \implies 57.1\%$ util; $m=32 \implies 91.4\%$. DualPipe / zero-bubble cut bubbles further at higher activation memory. |
| **L09 & L11 (Scaling laws)** | Kaplan's $B_{\text{crit}}$ grows as target loss falls; Porian et al. (2024) showed fixed batch/LR helped cause the Kaplan–Chinchilla gap. | Below $B_{\text{crit}}$ underutilizes clusters; past $B_{\text{crit}}$ wastes tokens. |
| **L10 (Inference)** | Batching raises MLP intensity ($I_{\text{MLP}} \approx B$) but leaves per-sequence decode attention bandwidth-bound ($< 1$ MHA, $< G$ GQA). | Throughput scales with $B$ until KV cache fills HBM or latency SLA breaks. |
| **Extra (RL / GRPO)** | Larger group size $G$ lowers policy-gradient variance. | Straggler long-CoT completions dominate rollout wall-clock time. |
| **L18 (Megakernels)** | Ahead-of-time decode megakernels specialize tightly around **`B=1–16`**. | Going past `B=16` requires rewriting the schedule. |

---

### Theme 5: Numerical Precision & Training Stability
*Governing lectures:* [L02](lectures/02-pytorch-resource-accounting.md) · [L03](lectures/03-architectures-hyperparameters.md) · [L04](lectures/04-attention-alternatives-moe.md) · [L05](lectures/05-gpus.md) · [L11](lectures/11-scaling-laws-details.md) · [L15](lectures/15-alignment-sft-rlhf.md) · [Extra](lectures/20-policy-gradients-2025.md) · [Formulas](formulas.md)

- **Weights, optimizer state & low-bit formats ([L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md)):** Static AdamW memory is `16 B/param` with an FP32 master copy (which prevents lost small updates) or `12 B/param` without it (`40B` vs. `53.3B` sharded on 8×H100). B200 dense peaks reach `2.25` (BF16), `4.5` (FP8), and `9` (FP4) PFLOP/s; **NVFP4** (`4.5` bits/value) stays within ~1% of FP8 for most of training (~1.5% higher final loss), while block scales break under naive transposes.
- **Architecture & MoE stability ([L03](lectures/03-architectures-hyperparameters.md), [L04](lectures/04-attention-alternatives-moe.md)):** **Pre-norm + RMSNorm** keeps gradients flowing; **QK-norm** and **output z-loss** bound softmax logits. In MoEs, FP32 routers plus DeepSeek-V3's online bias ($\gamma = 0.001$) and light sequence-wise auxiliary loss ($\alpha = 0.0001$) prevent expert collapse without distorting gate weights.
- **Scaling transfer & optimizers ([L11](lectures/11-scaling-laws-details.md)):** **$\mu$P** (Yang et al. 2022) transfers base LR across width (Adam LR $\Theta(1/n_{l-1})$), though RMSNorm gains and single-seed Lion fail transfer and weight decay `0.1` shifts the smallest model's optimum (Lingle 2024). **Muon** orthogonalizes 2-D momentum via ~5 Newton–Schulz steps (with MuonClip in Kimi K2), though Wen et al. (2025) find its speedup narrows to ~1.1× by 1.2B, where NAdamW matches it.
- **RL stability ([L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md), [Extra](lectures/20-policy-gradients-2025.md)):** Reverse-KL regularizes policy drift; PPO clips $\rho_t = \pi_\theta / \pi_{\theta_{\text{old}}}$ (frozen with `torch.no_grad()`); Schulman's **$k_3$** estimator $(r-1)-\log r \ge 0$ (`r = π_ref/π_θ`) is unbiased and non-negative; **Dr. GRPO** drops $1/s_R$ (difficulty bias) and $1/\lvert y_i\rvert$ (length bias) so mean-centering matches $\frac{G-1}{G}\cdot\text{RLOO}$.

---

### Theme 6: Data, Measurement & Verifiability
*Governing lectures:* [L12](lectures/12-evaluation.md) · [L13](lectures/13-data-curation.md) · [L14](lectures/14-data-processing.md) · [L15](lectures/15-alignment-sft-rlhf.md) · [L16](lectures/16-alignment-rlvr.md) · [Extra](lectures/20-policy-gradients-2025.md) · [Formulas](formulas.md)

- **Evaluation ([L12](lectures/12-evaluation.md)):** **BPB** (unlike PPL) is tokenizer-invariant; **Elo** maps ratings to win rates ($100$ Elo $\approx 64\%$, $400$ Elo $\approx 91\%$); agent scores measure **LM + Scaffold** together; fresh/private suites (**Terminal-Bench**, **ARC-AGI-3**, **GDPVal**) and trace auditing (**Docent**) catch contamination and grader bugs.
- **Provenance & rights ([L13](lectures/13-data-curation.md)):** Modern corpora span C4 → FineWeb, Dolma, DCLM, Nemotron-CC, Stack v2, and permissive **CommonPile** (`8 TB`). Courts distinguished training (fair use in *Bartz* and *Kadrey*) from piracy (*Bartz* `$1.5B` settlement, final approval July 2026) and non-generative competition (*Thomson Reuters v. ROSS*, 3d Cir. Sept 2026).
- **Web-scale processing ([L14](lectures/14-data-processing.md)):** Extracting WARC HTML with `trafilatura` (`24.5` CORE) or `resiliparse` (`24.1` CORE, `8×` faster) beats WET (`20.7`). Deduplication uses linear-time **Bloom filters** (Dolma paragraph dedup: **$10^{-6}$ FPR**, `20` hashes, `29` bits, `3.6 B`; $10^{-15}$ / `9 B` only for test-contamination removal) and **MinHash + LSH** (Lee et al. 2021 `b=450, r=20`: $s^\star = 0.7368$, $P(0.80)=0.9946$), while **UniMax / RegMix / simulated epoching** keep small domains from over-epoching past ~4 passes.
- **Alignment & verifier limits ([L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md)):** Learned RMs hit Goodhart overoptimization under both noisy human labels and finite-capacity proxy RMs; RLVR scales much further with programmatic checkers (Qwen3-Coder-Next `80B/3B` active hits **`70.6%` SWE-bench**), yet agents still exploit Git history (`76.0% → 84.6%` hack) and Lean edge cases unless environments are strictly isolated.

---

## 3. Cross-Unit Tradeoff Matrix

| Design Knob | Upstream Benefit | Downstream Cost / Risk | Governing Lectures |
|---|---|---|---|
| **Larger BPE vocab** | Shorter sequences $S$, faster attention, smaller KV cache | Larger embedding/LM-head matrix; rarer tail tokens train less | [L01](lectures/01-overview-tokenization.md), [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md) |
| **GQA / MLA** | Huge KV-cache cut & faster decode throughput | Slight quality risk if over-compressed; extra projection math for MLA | [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md) |
| **Hybrid linear/sparse attn** | Cuts long-context prefill/decode cost | Fixed-state recall weakness (needs periodic full attention) or full KV cache (DSA) | [L04](lectures/04-attention-alternatives-moe.md), [L10](lectures/10-inference.md) |
| **Sparse MoE** | More capacity $N_{\text{total}}$ at fixed active FLOPs | Full VRAM still needed; `all-to-all` comm & load-balancing complexity | [L04](lectures/04-attention-alternatives-moe.md), [L08](lectures/08-parallelism-at-scale.md), [L11](lectures/11-scaling-laws-details.md) |
| **Activation checkpointing** | Cuts activation VRAM to $O(\sqrt{L})$ | ~1 extra forward pass (+33% FLOPs: `6ND → 8ND`) | [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L08](lectures/08-parallelism-at-scale.md) |
| **Lower precision (`fp8`/`nvfp4`)** | Higher tensor-core FLOP/s, smaller static & KV memory | Rounding error, transpose block-scale invalidation, stability risk | [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md) |
| **Higher parallelism (TP/PP/FSDP)** | Fits models past single-GPU HBM | NVLink vs. IB cliff (`9×` H100 / `18×` B200), PP bubbles, collective overhead | [L07](lectures/07-parallelism-in-code.md), [L08](lectures/08-parallelism-at-scale.md) |
| **Over-training ($D \gg 20N$)** | Cheaper lifetime inference (smaller serving model) | Higher one-time training FLOPs & diminishing returns past ~4 epochs | [L09](lectures/09-scaling-laws-basics.md), [L10](lectures/10-inference.md), [L11](lectures/11-scaling-laws-details.md) |
| **Aggressive data filtering** | Higher per-token quality & faster small-scale gains | Shrinks unique pool $U_D$ → hidden epoching at large scale; may drop code | [L13](lectures/13-data-curation.md), [L14](lectures/14-data-processing.md) |
| **Tight KL penalty ($\beta$)** | Curbs policy drift & reward hacking | Limits exploration and peak task reward (acts like early stopping) | [L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md), [Extra](lectures/20-policy-gradients-2025.md) |
| **Decode megakernels** | Approaches HBM bandwidth limit (`72%` H100 BW) | Steep engineering cost (~1 yr for 1 GPU, 2–3 models, `B=1–16`, static schedule) | [L06](lectures/06-kernels-triton.md), [L18](lectures/18-guest-dan-fu-inference-2026.md) |
| **Looped transformers (Parcae)** | Adds recurrence axis $T$; fewer unique weights free KV HBM | Requires spectral-radius stability ($\rho(A) < 1$); extra compute per token | [L18](lectures/18-guest-dan-fu-inference-2026.md) |
