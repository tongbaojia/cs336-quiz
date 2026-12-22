# CS336 Prerequisite & Dependency Graph (L01–L18 + A1–A5)

This map tracks what each CS336 lecture **requires** and what **downstream lectures, assignments, and concepts** depend on it. For the conceptual synthesis and cross-cutting themes, see [big-picture.md](big-picture.md).

---

## 1. Visual DAG Grouped by Unit

```mermaid
flowchart TD
  subgraph U1["Unit 1: Basics"]
    L01["L01: Overview & BPE"] --> L02["L02: PyTorch & Accounting"]
    L02 --> L03["L03: Architectures & HPs"]
    L03 --> L04["L04: MoE & Attn Alts"]
  end

  subgraph U2["Unit 2: Systems"]
    L05["L05: GPUs, TPUs & FlashAttn"] --> L06["L06: Kernels, Triton & XLA"]
    L06 --> L07["L07: Parallelism I"]
    L07 --> L08["L08: Parallelism II"]
    L05 --> L10["L10: Inference"]
    L06 --> L10
  end

  subgraph U3["Unit 3: Scaling Laws"]
    L09["L09: Scaling Laws I"] --> L11["L11: Scaling Laws II"]
  end

  subgraph U4["Unit 4: Evaluation & Data"]
    L12["L12: Evaluation"] --> L13["L13: Data I (Curation)"]
    L13 --> L14["L14: Data II (Processing)"]
  end

  subgraph U5["Unit 5: Alignment"]
    L15["L15: SFT & RLHF"] --> L16["L16: RLVR & GRPO"]
    L16 --> L17["L17: Policy Gradients"]
  end

  L18["L18: Guest — Dan Fu<br/>(Full-Stack Inference)"]

  %% Cross-unit edges
  L02 --> L05
  L03 --> L05
  L04 --> L07
  L02 --> L09
  L04 --> L11
  L09 --> L10
  L10 --> L11
  L03 --> L10
  L01 --> L12
  L11 --> L14
  L12 --> L15
  L14 --> L15
  L10 --> L16
  L10 --> L18
  L06 --> L18
  L04 --> L18
```

> **Note:** [L19 (Guest: Qwen & Llama Status)](lectures/19-guest-qwen-llama-status.md) is a status-only placeholder page with no public files or videos gathered, so it is omitted from the technical DAG.

---

## 2. Unit-Level Handoff Summary

| Unit | Core Question | Hands Off to Next Unit |
|---|---|---|
| **[Unit 1: Basics](units/01-basics.md)** (L01–L04) | *What is an LM mathematically, and what tensors/FLOPs does it create?* | Tokenized sequences ($S$), `6ND` FLOPs, `16`/`12 B/param` AdamW memory, KV-cache formula, and MoE all-to-all pattern → **Unit 2 (Systems)** & **Unit 3 (Scaling)**. |
| **[Unit 2: Systems](units/02-systems.md)** (L05–L08, L10) | *How do we execute those ops fast on GPUs, clusters, and live serving?* | Roofline limits, FlashAttention, 3D parallelism/FSDP, and memory-bound decode economics (`I_attn < 1`) → **Unit 3 (over-training)**, **Unit 5 (RLVR rollouts)**, and **L18 (full-stack inference)**. |
| **[Unit 3: Scaling Laws](units/03-scaling-laws.md)** (L09, L11) | *Given compute $C$ and serving cost, how should we size $N$, $D$, and HPs?* | Optimal $(N^*, D^*)$, WSD schedules, $\mu$P transfer, repetition saturation ($D'$), and over-training ratios → **Unit 4 (data quantity/epoching)**. |
| **[Unit 4: Evaluation & Data](units/04-data.md)** (L12–L14) | *How do we measure quality and build clean, legal, deduplicated corpora?* | Tokenizer-invariant metrics (BPB), verifiable/preference benchmarks (Elo), filtered & deduped pretraining tokens, and synthetic post-training traces → **Unit 5 (Alignment)**. |
| **[Unit 5: Alignment](units/05-alignment.md)** (L15–L17) | *How do we steer a pretrained LM into a helpful, safe, reasoning assistant?* | SFT/mid-training recipes, Bradley-Terry/DPO, RLVR/GRPO, k3 KL, and verifier-audit awareness → **Production Serving (L10/L18)**. |

---

## 3. Complete Lecture-by-Lecture Dependency Table

| Lecture | Prerequisites | Feeds Into | Assignment(s) | Key Handoff Concept / Equation |
|---|---|---|---|---|
| **[L01](lectures/01-overview-tokenization.md)** Overview & Tokenization | None (entry point) | L02, L03, L12, L14 | [A1](assignments.md#assignment-1-basics) | $\text{accuracy} = \text{efficiency} \times \text{resources}$; BPE compression ratio $\approx 4$ B/tok |
| **[L02](lectures/02-pytorch-resource-accounting.md)** PyTorch & Resource Accounting | L01 | L03, L05, L07, L09 | [A1](assignments.md#assignment-1-basics), [A3](assignments.md#assignment-3-scaling) | $C_{\text{train}} \approx 6ND$; `16 B` (S2025) / `12 B` (S2026) AdamW static memory; ridge $\approx 295$ FLOP/B |
| **[L03](lectures/03-architectures-hyperparameters.md)** Architectures & HPs | L01, L02 | L04, L05, L10, L11 | [A1](assignments.md#assignment-1-basics) | Pre-norm + RMSNorm + SwiGLU ($d_{ff}=\frac{8}{3}d$) + RoPE + GQA KV-cache bytes |
| **[L04](lectures/04-mixture-of-experts.md)** MoE *(+ Attn Alts S2026)* | L03 | L07, L11, L18 | — | $\mathcal{L}_{\text{aux}}=\alpha N\sum f_i P_i$; decoupled total vs. active params |
| **[L05](lectures/05-gpus.md)** GPUs *(+ TPUs S2026)* | L02, L03 | L06, L07, L10 | [A2](assignments.md#assignment-2-systems) | Roofline $\min(P_{\max}, B\cdot I)$; FlashAttention $O(N)$ mem & $O(N^2 d^2/M)$ HBM IO |
| **[L06](lectures/06-kernels-triton.md)** Kernels & Triton *(+ XLA S2026)* | L05 | L07, L10, L18 | [A2](assignments.md#assignment-2-systems) | Fused softmax (~4× HBM cut); sync/warmup timing; occupancy |
| **[L07](lectures/07-parallelism-basics.md)** Parallelism I *(S2025 slides / S2026 `.py`)* | L02, L04, L05, L06 | L08 | [A2](assignments.md#assignment-2-systems) | ZeRO 1–3 memory formulas; PP bubble $(p-1)/m$; TP+SP activations $sbh(34/t)$ |
| **[L08](lectures/08-parallelism-implementation.md)** Parallelism II *(S2025 `.py` / S2026 slides)* | L07 | Pretraining at scale | [A2](assignments.md#assignment-2-systems) | $\mathrm{AR}=\mathrm{AG}(\mathrm{RS})$; NCCL effective BW measurement |
| **[L09](lectures/09-scaling-laws-basics.md)** Scaling Laws I | L02, L03 | L10, L11 | [A3](assignments.md#assignment-3-scaling) | $L(X)=L_\infty+(X_0/X)^\alpha$; IsoFLOP U-curves; Chinchilla $D^* \approx 20N^*$ |
| **[L10](lectures/10-inference.md)** Inference | L03, L05, L06, L09 | L11, L16, L18 | — | $I_{\text{attn}} = ST/(S+T)$; $M(B)=2P+B\cdot 4SKHL$; continuous batching & PagedAttention |
| **[L11](lectures/11-scaling-laws-details.md)** Scaling Laws II | L04, L09, L10 | L14 | [A3](assignments.md#assignment-3-scaling) | $C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$; $\mu$P; WSD; data-constrained $D' \le U_D(1+R_D^*)$ |
| **[L12](lectures/12-evaluation.md)** Evaluation | L01 | L13, L14, L15, L16 | — | BPB (tokenizer-invariant); Elo $1/(1+10^{(R_B-R_A)/400})$; construct validity |
| **[L13](lectures/13-data-curation.md)** Data I: Curation | L12 | L14 | [A4](assignments.md#assignment-4-data) | WARC/dumps, corpus lineage (C4→DCLM/Nemotron-CC/Stack v2), copyright & consent |
| **[L14](lectures/14-data-processing.md)** Data II: Processing | L11, L12, L13 | L15 | [A4](assignments.md#assignment-4-data) | Bloom FPR; MinHash/LSH $1-(1-s^r)^b$; realized epochs $p(s)T_{\text{train}}/N_s$ |
| **[L15](lectures/15-alignment-sft-rlhf.md)** Alignment: SFT & RLHF | L12, L14 | L16, L17 | [A5](assignments.md) | Bradley-Terry RM; DPO loss ($\ln 2$ init check); KL leash & Goodhart |
| **[L16](lectures/16-alignment-rlvr.md)** Alignment: RLVR | L10, L12, L15 | L17 | [A5](assignments.md) | GRPO / Dr. GRPO advantages; verifiable rewards & verifier-exploit audits |
| **[L17](lectures/17-alignment-policy-gradients.md)** Alignment: Policy Gradients *(S2026: Multimodal)* | L15, L16 | Production RL | [A5](assignments.md) | REINFORCE + baseline; PPO clip $\rho_t$; k3 KL $r - \log r - 1$; `no_grad` freezing |
| **[L18](lectures/18-guest-dan-fu-inference-2026.md)** Guest: Dan Fu (Full-Stack Inference) | L04, L06, L10 | Industry frontier | — | Cache-aware prefill routing (`~40%`); ThunderKittens megakernels (`72%` H100 BW); Parcae ($\rho(A)<1$) |

---

## 4. Assignment Dependency Path

| Assignment | Depends On | Delivers |
|---|---|---|
| **[A1: Basics](assignments.md#assignment-1-basics)** | L01 → L02 → L03 | BPE tokenizer + Transformer (`RoPE`, `SwiGLU`, `RMSNorm`) + AdamW + training loop |
| **[A2: Systems](assignments.md#assignment-2-systems)** | A1 + L05 → L06 → L07 → L08 | Profiler + Triton FlashAttention-2 fwd/bwd + multi-GPU FSDP |
| **[A3: Scaling](assignments.md#assignment-3-scaling)** | L02 + L09 → L11 | IsoFLOP experiment runner + power-law fitter & predictor |
| **[A4: Data](assignments.md#assignment-4-data)** | L12 → L13 → L14 | Streaming WARC extractor + fastText/heuristic filter + MinHash/LSH dedup |
| **[A5: Alignment](assignments.md)** | A1 + L12 + L14 + L15 → L16 → L17 | SFT + DPO (Opt. Part 2) and reasoning RL / GRPO |
