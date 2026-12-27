# CS336 Prerequisite & Dependency Graph (L01–L18 + A1–A5)

This map tracks what each CS336 lecture **requires** and what **downstream lectures, assignments, and concepts** depend on it. For the conceptual synthesis and cross-cutting themes, see [big-picture.md](big-picture.md).

---

## 1. Visual DAG Grouped by Unit

*(Primary direct backbone edges; see Section 3 for the complete symmetric dependency table.)*

```mermaid
flowchart TD
  subgraph U1["Unit 1: Basics"]
    L01["L01: Overview & BPE"] --> L02["L02: PyTorch & Accounting"]
    L02 --> L03["L03: Architectures & HPs"]
    L03 --> L04["L04: MoE & Attn Alts"]
  end

  subgraph U2["Unit 2: Systems"]
    L05["L05: GPUs, TPUs & FlashAttn"] --> L06["L06: Kernels & Triton"]
    L06 --> L07["L07: Parallelism in Code"]
    L07 --> L08["L08: Parallelism at Scale"]
    L05 --> L10["L10: Inference"]
    L06 --> L10
    L07 --> L10
    L08 --> L10
  end

  subgraph U3["Unit 3: Scaling Laws"]
    L09["L09: Scaling Laws I"] --> L11["L11: Scaling Laws II"]
  end

  subgraph U4["Unit 4: Evaluation & Data"]
    L12["L12: Evaluation"] --> L13["L13: Data I (Sources)"]
    L13 --> L14["L14: Data II (Filtering & Mixing)"]
  end

  subgraph U5["Unit 5: Alignment & Multimodality"]
    L15["L15: SFT & RLHF"] --> L16["L16: RLVR & GRPO"]
    L16 --> EXTRA["Extra: Policy Gradients (2025)"]
    L15 --> L17["L17: Multimodal Models"]
  end

  L18["L18: Guest — Dan Fu<br/>(Full-Stack Inference)"]

  %% Cross-unit edges
  L02 --> L05
  L03 --> L05
  L04 --> L08
  L02 --> L09
  L03 --> L09
  L04 --> L11
  L09 --> L10
  L10 --> L11
  L03 --> L10
  L01 --> L12
  L11 --> L14
  L12 --> L15
  L14 --> L15
  L10 --> L16
  L03 --> L17
  L14 --> L17
  L04 --> L18
  L06 --> L18
  L10 --> L18
  L11 --> L18
```

> **Note:** [L19 (Guests Without Recordings)](lectures/19-guests-without-recordings.md) is a schedule-metadata stub with no public recordings, slides, or code, so it is omitted from the technical DAG.

---

## 2. Unit-Level Handoff Summary

| Unit | Core Question | Hands Off to Next Unit |
|---|---|---|
| **[Unit 1: Basics](units/01-basics.md)** (L01–L04) | *What is an LM mathematically, and what tensors/FLOPs does it create?* | Tokenized sequences ($S$), $6ND$ FLOPs, 16 B/param (S2025) / 12 B/param (S2026) AdamW static memory, GQA KV-cache bytes, and MoE `all-to-all` routing → **Unit 2 (Systems)** & **Unit 3 (Scaling)**. |
| **[Unit 2: Systems](units/02-systems.md)** (L05–L08, L10) | *How do we execute those ops fast on GPUs, clusters, and live serving?* | Roofline limits ($I_{\text{ridge}} \approx 295$ FLOP/B on H100), FlashAttention, 3D parallelism/ZeRO/FSDP, and memory-bound decode economics ($I_{\text{attn}} < 1$ for MHA) → **Unit 3 (over-training)**, **Unit 5 (RLVR rollouts)**, and **L18 (full-stack inference)**. |
| **[Unit 3: Scaling Laws](units/03-scaling-laws.md)** (L09, L11) | *Given compute $C$ and serving cost, how should we size $N$, $D$, and HPs?* | Compute-optimal $(N^*, D^*)$, inference-aware over-training, WSD schedules, $\mu$P transfer, Muon/Step Law (S2026), and data-constrained saturation ($D'$) → **Unit 4 (data quantity/epoching)** & **L18 (3D $(N,D,T)$ scaling)**. |
| **[Unit 4: Evaluation & Data](units/04-data.md)** (L12–L14) | *How do we measure quality and build clean, legal, deduplicated corpora?* | Tokenizer-invariant metrics (BPB), verifiable/preference benchmarks (Elo), filtered & deduped pretraining tokens, and synthetic reasoning/SWE trajectories → **Unit 5 (Alignment)**. |
| **[Unit 5: Alignment & Multimodality](units/05-alignment.md)** (L15–L17 + Extra) | *How do we steer a pretrained LM into a helpful, reasoning, multimodal assistant?* | Mid-training decay, SFT, Bradley-Terry/DPO, RLVR/GRPO, $k_3$ KL, verifier-audit discipline, and vision-language models (CLIP/SigLIP, LLaVA, Qwen-VL, Chameleon) → **Production Serving (L10/L18)**. |

---

## 3. Complete Lecture-by-Lecture Dependency Table

| Lecture | Prerequisites | Feeds Into | Assignment(s) | Key Handoff Concept / Equation |
|---|---|---|---|---|
| **[L01](lectures/01-overview-tokenization.md)** Overview & Tokenization | None (entry point) | L02, L03, L12, L14 | [A1](assignments.md#assignment-1-basics) | $\text{accuracy} = \text{efficiency} \times \text{resources}$; BPE compression $\approx 4$ B/tok; $C = 6ND$ preview |
| **[L02](lectures/02-pytorch-resource-accounting.md)** PyTorch & Resource Accounting | L01 | L03, L05, L07, L09 | [A1](assignments.md#assignment-1-basics), [A3](assignments.md#assignment-3-scaling) | $C_{\text{train}} \approx 6ND$; 16 B/param (S2025) / 12 B/param (S2026) AdamW static state; H100 ridge $\approx 295$ FLOP/B |
| **[L03](lectures/03-architectures-hyperparameters.md)** Architectures & HPs | L01, L02 | L04, L05, L09, L10, L11 | [A1](assignments.md#assignment-1-basics) | Pre-norm + RMSNorm + SwiGLU ($d_{ff} \approx \frac{8}{3}d_{\text{model}}$) + RoPE + QK-norm + GQA KV-cache savings ($H/G\times$) |
| **[L04](lectures/04-attention-alternatives-moe.md)** MoE *(+ Attn Alts S2026)* | L03 | L07, L11, L18 | — | $\mathcal{L}_{\text{bal}} = \alpha N\sum f_i P_i$ & aux-loss-free bias; active vs. total params; S2026 Mamba-2 / Gated DeltaNet / DSA |
| **[L05](lectures/05-gpus.md)** GPUs *(+ TPUs S2026)* | L02, L03 | L06, L07, L10, L18 | [A2](assignments.md#assignment-2-systems) | Roofline $\min(P_{\max}, B \cdot I)$; FlashAttention $O(N)$ HBM mem & $\Theta(N^2 d^2/M)$ HBM IO; S2026 TPU MXUs & FP8/MXFP |
| **[L06](lectures/06-kernels-triton.md)** Kernels & Triton *(+ XLA S2026)* | L05 | L07, L08, L10, L18 | [A2](assignments.md#assignment-2-systems) | Fused softmax (~4× HBM cut); sync/warmup & CUDA Events; occupancy; S2026 B200 (`sm_100a`) & tiled matmul |
| **[L07](lectures/07-parallelism-in-code.md)** Parallelism in Code | L02, L05, L06 | L08, L10 | [A2](assignments.md#assignment-2-systems) | $\mathrm{AR}=\mathrm{AG}(\mathrm{RS})$; NCCL collectives & effective BW (Modal: 366–426 GB/s AR, 450–490 GB/s RS); minimal DDP/TP/PP |
| **[L08](lectures/08-parallelism-at-scale.md)** Parallelism at Scale | L04, L05, L07 | L10, L16, L18 | [A2](assignments.md#assignment-2-systems) | ZeRO 1–3 memory formulas; PP bubble fraction $(p-1)/(m+p-1)$ (ratio $(p-1)/m$); TP+SP+recompute $34\,sbh/t$ B; EP & CP; GPU fat-tree vs. TPU torus |
| **[L09](lectures/09-scaling-laws-basics.md)** Scaling Laws I | L02, L03 | L10, L11 | [A3](assignments.md#assignment-3-scaling) | $L(X)=L_\infty+(X_0/X)^\alpha$; IsoFLOP U-curves; Chinchilla $D^* \approx 20N^*$; S2026 Porian et al. & DataDecide |
| **[L10](lectures/10-inference.md)** Inference | L03, L05, L06, L07, L08, L09 | L11, L16, L17, L18 | — | $I_{\text{attn}} = ST/(S+T)$ (unmasked MHA; decode $< 1$); $M(B)=2P+B \cdot 4SKHL$; continuous batching, PagedAttention & speculative sampling |
| **[L11](lectures/11-scaling-laws-details.md)** Scaling Laws II | L03, L04, L09, L10 | L14, L18 | [A3](assignments.md#assignment-3-scaling) | $C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$; $\mu$P; WSD; data-constrained $D' \le U_D(1+R_D^*)$; S2026 Muon & Step Law |
| **[L12](lectures/12-evaluation.md)** Evaluation | L01 | L13, L14, L15, L16 | — | BPB (tokenizer-invariant); Elo $1/(1+10^{(R_B-R_A)/400})$; construct validity, contamination & fresh/private evals |
| **[L13](lectures/13-data-curation.md)** Data I: Curation | L12 | L14 | [A4](assignments.md#assignment-4-data) | WARC/dumps, corpus lineage (C4→DCLM/Nemotron-CC/CommonPile/Stack v2), copyright & decline of consent |
| **[L14](lectures/14-data-processing.md)** Data II: Processing | L01, L11, L12, L13 | L15, L16 | [A4](assignments.md#assignment-4-data) | Bloom FPR; MinHash/LSH $1-(1-s^r)^b$, $s^\star \approx (1/b)^{1/r}$; realized epochs $p(s)T_{\text{train}}/N_s$; S2026 synthetic trajectories |
| **[L15](lectures/15-alignment-sft-rlhf.md)** Mid- & Post-Training: SFT & RLHF | L12, L14 | L16, L17, Extra | [A5](assignments.md#assignment-5-alignment-reasoning-rl) | Mid-training decay; Bradley-Terry RM; DPO loss ($\ln 2$ init check); KL leash & Goodhart |
| **[L16](lectures/16-alignment-rlvr.md)** RL with Verifiable Rewards | L10, L12, L14, L15 | Extra | [A5](assignments.md#assignment-5-alignment-reasoning-rl) | GRPO / Dr. GRPO advantages; verifiable rewards, Qwen3-Coder-Next & verifier-exploit audits |
| **[L17](lectures/17-multimodal.md)** Multimodal Models | L01, L03, L14, L15 | Omni models | — | ViT patch tokens, CLIP vs. SigLIP, LLaVA / AnyRes, Qwen-VL native resolution & M-RoPE, Chameleon & Transfusion |
| **[Extra](lectures/20-policy-gradients-2025.md)** Policy Gradients from Scratch (2025) | L10, L15, L16 | Production RL | [A5](assignments.md#assignment-5-alignment-reasoning-rl) | REINFORCE + baseline; PPO clip $\rho_t$; $k_3$ KL $(r - 1) - \log r$; `no_grad` freezing |
| **[L18](lectures/18-guest-dan-fu-inference-2026.md)** Guest: Dan Fu (Full-Stack Inference) | L04, L05, L06, L08, L10, L11 | Industry frontier | — | Cache-aware prefill routing (up to 40% QPS); ThunderKittens megakernels (72% H100 BW); Parcae ($\rho(A)<1$, 3D $(N,D,T)$ scaling) |

---

## 4. Assignment Dependency Path

| Assignment | Depends On | Delivers |
|---|---|---|
| **[A1: Basics](assignments.md#assignment-1-basics)** | L01 → L02 → L03 | BPE tokenizer + pre-norm Transformer (`RoPE`, `SwiGLU`, `RMSNorm`) + AdamW + training harness & FLOP/memory accounting |
| **[A2: Systems](assignments.md#assignment-2-systems)** | A1 + L05 → L06 → L07 → L08 | Profiler/benchmarks + Triton FlashAttention-2 fwd/bwd + `torch.distributed` DDP, gradient bucketing & ZeRO-1 optimizer sharding |
| **[A3: Scaling](assignments.md#assignment-3-scaling)** | L02 + L09 → L11 | Budgeted IsoFLOP experiment runner + parabola/power-law fitter & large-scale $(N^*, D^*)$ predictor |
| **[A4: Data](assignments.md#assignment-4-data)** | L12 → L13 → L14 | Streaming WARC extractor + `fastText`/heuristic/quality filters + exact & MinHash/LSH deduplicator |
| **[A5: Alignment](assignments.md#assignment-5-alignment-reasoning-rl)** | A1 + L10 + L12 + L14 + L15 → L16 (+ Extra) | Reasoning SFT + GRPO / RLVR (main); SFT + DPO (Optional Part 2) |

---

## Related Maps
- [Big Picture](big-picture.md) · [Assignments Guide](assignments.md) · [Editions 2025 vs. 2026](editions-2025-vs-2026.md) · [Formulas & Constants](formulas.md) · [Concepts A–Z](concepts.md)
