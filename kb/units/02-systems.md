# Unit 2: Systems — Synthesis (Lectures 05–08 & 10)

Unit 2 translates abstract Transformer math into **hardware-aware execution across one GPU, multi-GPU clusters, and live inference serving**. It spans **Lectures 05–08** and **Lecture 10** (chronologically between L09 and L11 in the syllabus because lifetime serving cost motivates over-training in [Unit 3: Scaling Laws](03-scaling-laws.md)), paired with **[Assignment 2: Systems](../assignments.md)** and Spring 2026 guest lecture **[L18: Dan Fu — Full-Stack Inference Innovation](../lectures/18-guest-dan-fu-inference-2026.md)**.

## Lectures in This Unit

| # | Lecture | Instructor (2026) | Format | Core Contribution |
|---:|---|---|---|---|
| 5 | [GPUs & TPUs](../lectures/05-gpus.md) | Tatsunori Hashimoto | Slides | Roofline model, SIMT/memory hierarchy, 6 hardware levers, wave quantization, FlashAttention, TPU MXUs & FP8/MXFP |
| 6 | [Kernels & Triton](../lectures/06-kernels-triton.md) | Percy Liang | Exec (`.py`) | Profiling/benchmarking discipline, CUDA Events, Triton, PTX inspection, register occupancy, SRAM bank conflicts, fused softmax & tiled matmul |
| 7 | [Parallelism in Code](../lectures/07-parallelism-in-code.md) | Percy Liang | Exec (`.py`) | NCCL & `torch.distributed`, `all_reduce = reduce_scatter + all_gather`, `all-to-all`, RDMA, Modal BW benchmarks, minimal DDP/TP/PP |
| 8 | [Parallelism at Scale](../lectures/08-parallelism-at-scale.md) | Tatsunori Hashimoto | Slides | Collectives ($\alpha$–$\beta$ ring), ZeRO 1–3 / FSDP, PP bubble & zero-bubble, TP+SP activation scaling, CP/EP, GPU fat-tree vs. TPU torus, 3D parallelism |
| 10 | [Inference](../lectures/10-inference.md) | Percy Liang | Exec (`.py`) | Prefill vs. decode intensity, KV cache, GQA/MLA/CLA, quantization (PTQ/GPTQ/AWQ), lossless speculative sampling, continuous batching, PagedAttention |

> **S2025 → S2026 L07/L08 Swap Note ([Editions 2025 vs 2026](../editions-2025-vs-2026.md)):** In Spring 2025, **L07** was slides/theory and **L08** was the executable `torch.distributed` walkthrough (`lecture_08.py`). In Spring 2026, the two **swapped**: **L07** (*Parallelism I*) is executable ([`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py), adding `all-to-all`, RDMA, GB200/GB300 NVL72, and fixed `reduce_scatter` BW) and **L08** (*Parallelism II*) is slides (`lecture_08.pdf`).

---

## The Unifying Systems Arc: Data Movement Dominates Everything

Every lecture in Unit 2 instantiates one constraint—**ALUs are cheap; moving bytes across memory and network tiers is the bottleneck** (over 20 years, HW FLOPs grew ~60,000× vs. DRAM BW ~100× and interconnect BW ~30×):

```text
  [L05: Inside 1 GPU/TPU]        [L06: Kernels & Compilers]       [L07–L08: Across GPUs]          [L10: Serving Traffic]
  Compute outpaces HBM BW        Measure (warmup + sync/Events)   Collectives: AR = RS + AG       Prefill (T=S): compute-bound
  (Roofline: P_max / B)          Fuse / tile in Triton/CUDA       ZeRO 1–3 shards static state    Decode (T=1): memory-bound
  FlashAttention: O(N) mem       Inspect PTX; SRAM bank conflicts TP+SP shards acts (0 extra comm) Shrink bytes (GQA/MLA/quant)
  & Theta(N^2 d^2/M) HBM IO      vs. uncoalesced HBM bursts       Keep TP <= 8 (NVLink)           Verify parallel (spec. sample)
                                                                  PP/ZeRO-3 across nodes; CP/EP   Page KV cache (vLLM / Orca)
            └───────────────────────────┬───────────────────────────────────────────────────────────┘
                                        ▼
               [L18 Guest: Dan Fu (S2026) — Full-Stack Inference]
               Cache-aware prefill routing (up to 40% faster), decode megakernels (72% H100 BW), Parcae (rho(A) < 1)
```

1. **Single-GPU hierarchy ([L05](../lectures/05-gpus.md)):** Registers (~1 cyc) → SRAM / shared memory (~20–33 cyc) → L2 (~150–250 cyc) → HBM (~290 cyc slide / ~400–800 cyc H100 practice). Dense matmuls cross the roofline ridge; elementwise ops and attention scores are memory-bound. FlashAttention cuts attention's HBM **memory** from $O(N^2)$ to $O(N)$ via SRAM tiling, fusion, online softmax, and backward recomputation (HBM IO remains $\Theta(N^2 d^2/M)$, smaller by $\sim M/d^2$). TPUs converge on the same blueprint (systolic MXUs, VMEM SRAM, HBM), dropping the warp abstraction.
2. **Kernel execution & measurement ([L06](../lectures/06-kernels-triton.md)):** Always warmup and call `torch.cuda.synchronize()` (or record CUDA Events). Triton automates HBM coalescing, SRAM management, and intra-SM scheduling while you control the grid, `BLOCK_SIZE`, and masks (always pass `other=float("-inf")` in masked softmax so padded lanes cannot shift the row max or inflate the denominator). Separate **SRAM bank conflicts** (32 banks × 4 B; fixed by swizzling) from **uncoalesced HBM loads** (wasted 128-B cache lines).
3. **Multi-GPU scaling ([L08](../lectures/08-parallelism-at-scale.md), [L07](../lectures/07-parallelism-in-code.md)):** The bandwidth cliff between intra-node NVLink (`450 GB/s` unidirectional / `900 GB/s` bidirectional on H100; `1.8 TB/s` bidirectional on B200) and inter-node NDR InfiniBand (`50 GB/s` unidirectional per 400 Gb/s port — `9×` per port) dictates 3D parallelism: **TP+SP intra-node** ($\le 8$ GPUs; SP adds zero communication volume because $\mathrm{AllGather} + \mathrm{ReduceScatter} = \mathrm{AllReduce}$), **PP or ZeRO-3 across nodes**, **DP/ZeRO-1** across remaining replicas, plus **CP** (long context) and **EP** (MoE `all-to-all`). **ZeRO-3 / FSDP shards static state only — never activations.**
4. **Inference economics ([L10](../lectures/10-inference.md)):** Prefill processes $T=S$ prompt tokens in parallel (compute-bound); decode runs at $T=1$ and streams full weights + every request's KV cache from HBM each step. Batching raises MLP arithmetic intensity ($I_{\text{MLP}} \approx B$), but leaves decode attention memory-bound ($I_{\text{attn}} = S/(S+1) < 1$ for MHA, $< G$ for GQA) because each sequence owns a separate KV cache. Lossy compression (GQA, DeepSeek MLA, PTQ/GPTQ/AWQ), lossless speculative sampling ($P[\text{emit } x] = q(x)$), continuous/selective batching (Orca), and PagedAttention (vLLM) attack this ceiling.

---

## Quick Equations & Numbers Table

| Quantity / Rule | Formula or Value | Lecture |
|---|---|---|
| Roofline & ridge point | $\text{Attainable} \le \min(P_{\max}, B \cdot I)$, $I_{\text{ridge}} = P_{\max}/B$ | [L05](../lectures/05-gpus.md), [L10](../lectures/10-inference.md) |
| H100 SXM / A100 BF16 dense ridge | H100: **`~295 FLOP/B`** (`989.5 TFLOP/s ÷ 3.35 TB/s`); A100: **`~156 FLOP/B`** (`312 TFLOP/s ÷ 2.0 TB/s`) | [L02](../lectures/02-pytorch-resource-accounting.md), [L05](../lectures/05-gpus.md), [L10](../lectures/10-inference.md) |
| B200 hardware specs (S2026) | `148` SMs, `192 GB` HBM, `8 TB/s` HBM BW, NVLink 5.0 `~1.8 TB/s` bidir | [L06](../lectures/06-kernels-triton.md), [L07](../lectures/07-parallelism-in-code.md) |
| Wave quantization (108-SM A100) | $256\times 128$ tile: $N=1792 \to 98$ tiles (1 wave); $N=1793 \to 120$ tiles (2 waves) | [L05](../lectures/05-gpus.md) |
| FlashAttention complexity | **$O(N)$ HBM memory**, **$\Theta(N^2 d^2 / M)$ HBM IO** (not $O(N)$ IO) | [L05](../lectures/05-gpus.md) |
| Fused softmax & tiled matmul IO | Softmax: naive `5MN+2M` R / `3MN+2M` W vs. fused `MN`/`MN` (**~4× cut**); tiled matmul reads: $MKN(1/\text{BLOCK\_N} + 1/\text{BLOCK\_M})$ | [L06](../lectures/06-kernels-triton.md) |
| Register-limited occupancy (S2026) | 128 threads × 160 regs → 3 blocks × 4 warps = `12/64 = 18.75%` | [L06](../lectures/06-kernels-triton.md) |
| Collective identity & ring cost | $\mathrm{AllReduce} = \mathrm{AllGather}(\mathrm{ReduceScatter})$; $T_{\text{AR}} \approx 2(N-1)\alpha + 2\frac{N-1}{N}\frac{P}{\beta}$ | [L08](../lectures/08-parallelism-at-scale.md), [L07](../lectures/07-parallelism-in-code.md) |
| 8×80 GB ZeRO static ceiling | At `12 B/param` (BF16 moments): DDP `6.67B` · Z1 `16.00B` · Z2 `24.62B` · Z3/FSDP `53.33B` *(at `16 B/param` FP32 moments: DDP `5B` · Z3 `40B`)* | [L02](../lectures/02-pytorch-resource-accounting.md), [L08](../lectures/08-parallelism-at-scale.md) |
| Pipeline bubble & utilization | Ratio $T_{\text{bubble}}/T_{\text{useful}} = \frac{p-1}{m}$; idle fraction $= \frac{p-1}{m+p-1}$; util $U = \frac{m}{m+p-1}$ ($p=4, m=32 \implies 91.4\%$) | [L08](../lectures/08-parallelism-at-scale.md) |
| Activation memory / layer (bytes) | $sbh(34 + 5as/h) \xrightarrow{\text{TP}} sbh(10 + 24/t + 5as/ht) \xrightarrow{\text{TP+SP+FA}} 34\,sbh/t$ (BF16 + 1B dropout) | [L08](../lectures/08-parallelism-at-scale.md) |
| Measured NCCL BW (4 GPUs, GiB/s) | S2025 AR `272–278`, RS true `289–299`; S2026 AR `366–426`, RS `450–490` | [L07](../lectures/07-parallelism-in-code.md) |
| FlashAttention arithmetic intensity | Unmasked MHA $I_{\text{attn}} = ST/(S+T)$ → prefill $S/2$ (causal $S/4$), decode $S/(S+1) < 1$ (GQA: $< G$) | [L10](../lectures/10-inference.md) |
| MLA KV-cache compression | DeepSeek-V2: `512` latent + `64` decoupled RoPE = `576` vals/tok/layer vs. `2 × 16,384` MHA (**~57× smaller**) | [L10](../lectures/10-inference.md) |
| Llama 2 13B decode (1× H100, S=1024) | MHA `B=64` (13.02B): `79.72 GB`, `23.80 ms`, `2,689.48 tok/s`; GQA `K=8, B=256` (11.34B): `65.63 GB`, `19.59 ms`, `13,068.16 tok/s` | [L10](../lectures/10-inference.md) |

---

## Errata in the Official Materials

- **S2025 `lecture_08_stdout.txt:76–83`:** Logs `reduce_scatter` bandwidth as `72–75 GB/s`, a 4× undercount from a missing `world_size` factor (logged durations `3.92–4.06 ms` give **`289–299 GB/s`** in the script's GiB/s units; fixed S2026 run measures `450–490 GB/s`). Also `lecture_08.py:102` cites `3.9 TB/s` HBM (H100 NVL, vs. `3.35 TB/s` on H100 SXM5).
- **S2025 `lecture_06.py:697–718`:** Naive softmax comments state `5MN+M` reads, omitting the `+M` reads of the denominator (`5MN+2M` total reads).
- **S2025/S2026 `lecture_10.py`:** Lists FP8 E4M3 range as `±240` (H100 E4M3 reaches `±448`), describes AWQ as keeping salient channels in FP16 with `int3` (the paper uses per-channel activation-aware scaling $(W\cdot s)(s^{-1}X)$ keeping uniform low-bit weights; its ~4× memory cut and 3.2–3.3× speedup are for `int4`), and line `394` comments GQA as "Worse latency" despite lower KV reads.
- **S2026 `lecture_06.py`:** Lines `100`, `141`, `451`, `553` contain minor timing/accounting remarks documented in [L06 §Errata](../lectures/06-kernels-triton.md).

---

## Assignments & Companion Lectures

- **Previous Unit:** [Unit 1: Basics](01-basics.md) — supplies FLOP/memory accounting ([L02](../lectures/02-pytorch-resource-accounting.md)), RMSNorm/SwiGLU/GQA KV-cache specs ([L03](../lectures/03-architectures-hyperparameters.md)), and MoE all-to-all/EP requirements ([L04](../lectures/04-attention-alternatives-moe.md)).
- **[Assignment 2: Systems](../assignments.md):** Transformer benchmarking/profiling, custom Triton FlashAttention-2 forward & backward, and multi-GPU DDP/bucketing/optimizer-state sharding.
- **[L18 Guest Lecture: Dan Fu — Full-Stack Inference Innovation (S2026)](../lectures/18-guest-dan-fu-inference-2026.md):** Connects kernels, routing, and recurrent architectures to production serving — cache-aware prefill routing (`up to 40%` faster), ThunderKittens decode megakernels (`30–70%` attention speedups, `72%` H100 BW), and *Parcae* looped transformers ($\rho(A) < 1$).
- **Next Units:** [Unit 3: Scaling Laws](03-scaling-laws.md) ([L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md) — uses L10's inference economics to justify over-training) and [Unit 5: Alignment](05-alignment.md) ([L16](../lectures/16-alignment-rlvr.md)–[Extra](../lectures/20-policy-gradients-2025.md) — RLVR rollout generation is decode-bound and distributed).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts Glossary](../concepts.md) · [Formulas Cheat Sheet](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
