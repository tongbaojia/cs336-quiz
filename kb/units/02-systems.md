# Unit 2: Systems — Synthesis (Lectures 05–08 & 10)

Unit 2 turns Transformer math into fast execution on one accelerator, across a training cluster, and in live inference serving. It spans **Lectures 05–08** and **Lecture 10** (taught between L09 and L11 because serving cost drives over-training in [Unit 3: Scaling Laws](03-scaling-laws.md)), paired with **[Assignment 2: Systems](../assignments.md)** and Spring 2026 guest lecture **[L18: Dan Fu — Full-Stack Inference Innovation](../lectures/18-guest-dan-fu-inference-2026.md)**.

## Lectures in This Unit

| # | Lecture | Instructor (2026) | Format | Core Contribution |
|---:|---|---|---|---|
| 5 | [GPUs & TPUs](../lectures/05-gpus.md) | Tatsunori Hashimoto | Slides | Roofline model, memory hierarchy, FlashAttention, wave quantization, TPU MXUs, FP8/NVFP4 |
| 6 | [Kernels & Triton](../lectures/06-kernels-triton.md) | Percy Liang | Exec (`.py`) | Benchmarking discipline, CUDA Events, Triton, PTX, occupancy, bank conflicts, fused softmax, tiled matmul |
| 7 | [Parallelism in Code](../lectures/07-parallelism-in-code.md) | Percy Liang | Exec (`.py`) | NCCL & `torch.distributed`, `all_reduce = reduce_scatter + all_gather`, `all-to-all`, RDMA, Modal BW benchmarks |
| 8 | [Parallelism at Scale](../lectures/08-parallelism-at-scale.md) | Tatsunori Hashimoto | Slides | $\alpha$–$\beta$ ring model, ZeRO 1–3 / FSDP, PP & zero-bubble, TP+SP, CP/EP, fat-tree vs. TPU torus, 3D parallelism |
| 10 | [Inference](../lectures/10-inference.md) | Percy Liang | Exec (`.py`) | Prefill vs. decode roofline, KV cache, GQA/MLA/CLA, PTQ/GPTQ/AWQ, speculative sampling, continuous batching, PagedAttention |

> **2025 → 2026 Swap ([Editions 2025 vs 2026](../editions-2025-vs-2026.md)):** Spring 2026 swapped L07 and L08 so `torch.distributed` code ([L07](../lectures/07-parallelism-in-code.md)) now comes before cluster topology and 3D parallelism theory ([L08](../lectures/08-parallelism-at-scale.md)).

---

## The Unifying Systems Arc: Data Movement Is the Bottleneck

Compute hardware scaled far faster than memory and network bandwidth (roughly 60,000× more FLOP/s over 20 years vs. ~100× DRAM bandwidth and ~30× interconnect bandwidth). Almost every technique in Unit 2 exists to move fewer bytes or hide communication behind math.

```text
  [L05: One GPU / TPU]          [L06: Kernels & Triton]         [L07–L08: Cluster]              [L10: Serving]
  Compute outruns HBM BW        Warmup + sync / CUDA Events     AR = RS + AG                    Prefill (T=S): compute-bound
  Roofline: P_max / B           Fuse & tile in Triton/CUDA      ZeRO-1/2/3 shards static state  Decode (T=1): bandwidth-bound
  FlashAttention: O(N) mem,     Check PTX; SRAM bank conflicts  TP+SP intra-node (<= 8 GPUs)    Shrink bytes (GQA/MLA/quant)
  Theta(N^2 d^2 / M) HBM IO     vs. uncoalesced HBM loads       PP/FSDP/CP/EP across nodes      Verify parallel (spec. sample)
                                                                                                Page KV cache (vLLM / SGLang)
            └───────────────────────────┬───────────────────────────────────────────────────────────┘
                                        ▼
               [L18 Guest: Dan Fu (2026) — Full-Stack Inference]
               Cache-aware prefill routing, persistent decode megakernels, Parcae looped transformers
```

### What works in 2026 — and why older approaches gave way

1. **Inside one chip ([L05](../lectures/05-gpus.md)):** Data climbs a steep latency ladder from registers (~1 cycle) to SRAM (~19–33 cycles), L2 (~200 cycles), and HBM (~290 cycles in the slides). Naive PyTorch attention materialized the full $N \times N$ score matrix in HBM, blowing up memory and stalling on bandwidth. **FlashAttention** tiles $Q, K, V$ into SRAM, fuses softmax online, and recomputes intermediates in backward—cutting HBM memory to $O(N)$ and HBM IO to $\Theta(N^2 d^2/M)$ (FlashAttention-2 reaches ~35% of H100 peak; FlashAttention-3 reaches ~75% via asynchronous overlap and FP8). On the low-precision side, FP8 is now standard for throughput, while block-scaled **NVFP4** (~4.5 bits/value) tracks FP8 within ~1% for most of training (~1.5% higher final loss). TPUs use the same roofline math with systolic MXUs (`128×128` up to v5), on-core VMEM, and neighbor-only torus links.
2. **Writing and profiling kernels ([L06](../lectures/06-kernels-triton.md)):** Hand-writing raw CUDA for every layer does not scale, while eager PyTorch launches dozens of HBM round-trips. Today's default stack starts with **`torch.compile`** (Inductor), drops to **Triton** when custom tiling or fusion matters, and reserves hand-tuned CUDA/PTX/ThunderKittens for hot spots like FlashAttention or decode megakernels. Always warm up and call `torch.cuda.synchronize()` (or CUDA Events). In Triton, pass `other=float("-inf")` on masked softmax lanes, and distinguish **SRAM bank conflicts** (32 banks × 4 B, fixed by swizzling) from **uncoalesced HBM reads** (wasted 128-B cache lines).
3. **Scaling across GPUs ([L07](../lectures/07-parallelism-in-code.md), [L08](../lectures/08-parallelism-at-scale.md)):** Intra-node NVLink outruns inter-node InfiniBand by **9× per port on H100** and **18× per port on B200**. That bandwidth cliff drives 3D+ parallelism:
   - **DDP** replicates all model state (`2×` param traffic) and quickly hits the single-GPU memory wall. **ZeRO-1/2** shard optimizer states and gradients (`2×` traffic); **ZeRO-3 / FSDP** also shards parameters (`3×` traffic), shrinking 7.5B static memory across 64 GPUs from `120 GB` → `31.4 GB` → `1.9 GB`, while **never sharding activations**.
   - **Tensor + Sequence Parallelism (TP+SP)** stays intra-node ($\le 8$ GPUs on NVLink) and shards activations at zero extra communication volume (`AllGather + ReduceScatter = AllReduce`).
   - **Pipeline Parallelism (PP)** moves ~35× less traffic than TP (for $t=8$, 10-layer stages) across nodes. Older **1F1B** schedules leave pipeline bubbles; modern frontier runs use **DualPipe** (DeepSeek-V3) or **zero-bubble** schedules (up to 23% faster than 1F1B, at ~2× activation memory if nearly all bubble is removed).
   - **Context Parallelism (CP)** shards long sequences across attention, and **Expert Parallelism (EP)** routes MoE tokens via `all-to-all`. Frontier runs compose all axes (e.g., Llama 3 405B: $8 \times 16 \times 128 = 16,384$ GPUs).
4. **Serving in production ([L10](../lectures/10-inference.md), [L18](../lectures/18-guest-dan-fu-inference-2026.md)):** Static batching wasted compute on padding and stalled fast requests behind long ones; single-pool serving let long prefills block interactive decode. Today's serving stack combines **prefill/decode disaggregation**, **continuous/selective batching (Orca)**, **PagedAttention (vLLM)**, and **RadixAttention prefix caching (SGLang, Stanford + Berkeley)**. To fight bandwidth-bound decode ($I_{\text{attn}} < 1$ for MHA, $< G$ for GQA), models pair **GQA** or **MLA** (and DeepSeek-V4's alternating CSA/HCA layers, with DSA inside CSA) with quantization (**FP8**, **GPTQ**, **AWQ** protecting 0.1–1% salient weights; `LLM.int8()` proved the outlier mechanism but is rarely deployed today) and lossless **speculative sampling**. At the frontier ([L18](../lectures/18-guest-dan-fu-inference-2026.md)), **cache-aware prefill routing** lifts sustainable QPS up to 35–40% on synthetic workloads, ahead-of-time **decode megakernels** reach 72% of H100 bandwidth (78% in the 2025 post) for small batches (`B=1–16`), and **Parcae** looped transformers trade depth $T$ for smaller weight footprints.

---

## Quick Equations & Numbers Table

| Quantity / Rule | Formula or Value | Lecture |
|---|---|---|
| Roofline & ridge point | $\text{Attainable} \le \min(P_{\max}, B \cdot I)$, $I_{\text{ridge}} = P_{\max}/B$ | [L05](../lectures/05-gpus.md), [L10](../lectures/10-inference.md) |
| H100 / A100 BF16 dense ridge | H100: **`~295 FLOP/B`** (`989.5 TFLOP/s ÷ 3.35 TB/s`; L2 BW `5.5 TB/s` scaling book / `12 TB/s` L06); A100: **`156 FLOP/B`** | [L02](../lectures/02-pytorch-resource-accounting.md), [L05](../lectures/05-gpus.md), [L10](../lectures/10-inference.md) |
| B200 specs (2026) | `148` SMs, `8 TB/s` HBM BW, NVLink 5.0 `~1.8 TB/s` bidir; HBM `192 GB` in lectures (DGX B200 ships `180 GB`, GB200 NVL72 `186 GB`/GPU) | [L06](../lectures/06-kernels-triton.md), [L07](../lectures/07-parallelism-in-code.md) |
| Wave quantization (108-SM A100) | `256×128` tile: $N=1792 \to 98$ tiles (1 wave); $N=1793 \to 120$ tiles (2 waves) | [L05](../lectures/05-gpus.md) |
| FlashAttention complexity | **$O(N)$ HBM memory**, **$\Theta(N^2 d^2 / M)$ HBM IO** (FA-2 ~35% / FA-3 ~75% of H100 peak) | [L05](../lectures/05-gpus.md) |
| Fused softmax & tiled matmul IO | Softmax: naive `5MN+2M` R / `3MN+2M` W vs. fused `MN`/`MN` (**~4× cut**); tiled matmul reads: $MKN(1/\text{BLOCK\_N} + 1/\text{BLOCK\_M})$ | [L06](../lectures/06-kernels-triton.md) |
| Register-limited occupancy | `128` threads × `160` regs → 3 blocks × 4 warps = `12/64 = 18.75%` | [L06](../lectures/06-kernels-triton.md) |
| Collective identity & ring cost | $\mathrm{AllReduce} = \mathrm{AllGather}(\mathrm{ReduceScatter})$; $T_{\text{AR}} \approx 2(N-1)\alpha + 2\frac{N-1}{N}\frac{P}{\beta}$ | [L08](../lectures/08-parallelism-at-scale.md), [L07](../lectures/07-parallelism-in-code.md) |
| 8×80 GB ZeRO static ceiling | At `12 B/param` (bf16 params, no fp32 master): DDP `6.67B` · Z1 `16.00B` · Z2 `24.62B` · Z3 `53.33B` *(at `16 B/param` w/ fp32 master: DDP `5B` · Z3 `40B`)* | [L02](../lectures/02-pytorch-resource-accounting.md), [L08](../lectures/08-parallelism-at-scale.md) |
| Pipeline bubble & utilization | Ratio $\frac{p-1}{m}$; idle fraction $\frac{p-1}{m+p-1}$; util $U = \frac{m}{m+p-1}$ ($p=4, m=32 \implies 91.4\%$) | [L08](../lectures/08-parallelism-at-scale.md) |
| Activation memory / layer | $sbh(34 + 5as/h) \xrightarrow{\text{TP}} sbh(10 + 24/t + 5as/ht) \xrightarrow{\text{TP+SP+FA}} 34\,sbh/t$ bytes | [L08](../lectures/08-parallelism-at-scale.md) |
| Measured NCCL BW (4 GPUs, GiB/s) | 2025 AR `272–278`, RS true `289–299`; 2026 AR `366–426`, RS `450–490` *(script prints `GB/s` but divides by $1024^3$)* | [L07](../lectures/07-parallelism-in-code.md) |
| FlashAttention intensity | Unmasked MHA $I_{\text{attn}} = ST/(S+T)$ → prefill $S/2$ (causal $S/4$), decode $S/(S+1) < 1$ (GQA $< G$) | [L10](../lectures/10-inference.md) |
| MLA KV-cache compression | DeepSeek-V2: `512` latent + `64` decoupled RoPE = `576` vals/tok/layer vs. `2 × 16,384` MHA (**~57× smaller**) | [L10](../lectures/10-inference.md) |
| Llama 2 13B decode (1× H100, S=1024) | MHA `B=64` (13.02B): `79.72 GB`, `23.80 ms`, `2,689.48 tok/s`; GQA `K=8, B=256` (11.34B): `65.63 GB`, `19.59 ms`, `13,068.16 tok/s` | [L10](../lectures/10-inference.md) |

---

## Errata in the Official Materials

- **2025 `lecture_08_stdout.txt:76–83`:** Logs `reduce_scatter` bandwidth as `72–75 GB/s`, a 4× undercount from a missing `world_size` factor (durations `3.92–4.06 ms` give **`289–299 GiB/s`**; fixed 2026 run measures `450–490 GiB/s`). Also `lecture_08.py:102` cites `3.9 TB/s` HBM (H100 NVL, vs. `3.35 TB/s` H100 SXM5).
- **2025 `lecture_06.py:697–718`:** Naive softmax comments state `5MN+M` reads, omitting the `+M` denominator reads (`5MN+2M` total).
- **`lecture_10.py`:** Lists FP8 E4M3 range as `±240` (H100 E4M3 reaches `±448`), describes AWQ as keeping salient channels in FP16 with `int3` (AWQ rescales channels $(W \cdot s)(s^{-1}X)$ to keep uniform low-bit weights; its ~4× cut and 3.2–3.3× speedup are for `int4`), and line `394` comments GQA as "Worse latency" despite lower KV reads.
- **2026 `lecture_06.py`:** Lines `100`, `141`, `451`, `553` contain minor timing/accounting remarks documented in [L06 §Errata](../lectures/06-kernels-triton.md).

---

## Assignments & Companion Lectures

- **Previous Unit:** [Unit 1: Basics](01-basics.md) — supplies FLOP/memory accounting ([L02](../lectures/02-pytorch-resource-accounting.md)), GQA KV-cache specs ([L03](../lectures/03-architectures-hyperparameters.md)), and MoE `all-to-all` requirements ([L04](../lectures/04-attention-alternatives-moe.md)).
- **[Assignment 2: Systems](../assignments.md):** Transformer benchmarking/profiling, custom Triton FlashAttention-2 forward & backward, and (in 2026) **activation checkpointing + FSDP** instead of 2025's gradient bucketing.
- **[L18 Guest Lecture: Dan Fu — Full-Stack Inference Innovation (2026)](../lectures/18-guest-dan-fu-inference-2026.md):** Cache-aware prefill routing (up to 35–40% higher sustainable QPS on a synthetic workload), ThunderKittens decode megakernels (30–70% attention speedups, 72% H100 BW), and *Parcae* looped transformers ($\rho(A) < 1$).
- **Next Units:** [Unit 3: Scaling Laws](03-scaling-laws.md) ([L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md) — uses L10's inference math to motivate over-training) and [Unit 5: Alignment](05-alignment.md) ([L16](../lectures/16-alignment-rlvr.md)–[Extra](../lectures/20-policy-gradients-2025.md) — RLVR rollouts are decode-bound).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts Glossary](../concepts.md) · [Formulas Cheat Sheet](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
