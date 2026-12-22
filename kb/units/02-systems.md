# Unit 2: Systems — Synthesis (Lectures 05–08 & 10)

Unit 2 moves from abstract Transformer math to **hardware-aware execution across a single GPU, multiple GPUs, and live inference serving**. It covers **Lectures 05–08** and **Lecture 10** (which sits chronologically between L09 and L11 in the syllabus, because serving economics motivate over-training in [Unit 3: Scaling Laws](03-scaling-laws.md)), paired with **[Assignment 2: Systems](../assignments.md)** and the Spring 2026 guest lecture **[L18: Dan Fu — Full-Stack Inference Innovation](../lectures/18-guest-dan-fu-inference-2026.md)**.

## Lectures in This Unit

| # | Lecture | Instructor (S2025) | S2025 Format | S2026 Format | Core Contribution |
|---:|---|---|---|---|---|
| 5 | [GPUs](../lectures/05-gpus.md) *(S2026: GPUs, TPUs)* | Tatsunori Hashimoto | Slides | Slides | Roofline model, SIMT/memory hierarchy, 6 hardware levers, wave quantization, FlashAttention |
| 6 | [Kernels, Triton](../lectures/06-kernels-triton.md) *(S2026: + XLA)* | Tatsunori Hashimoto | Exec (`.py` + `gelu.cu`) | Exec (`.py`) | Profiling/benchmarking discipline, CUDA vs. Triton, PTX inspection, fused softmax & tiled matmul |
| 7 | [Parallelism (Basics)](../lectures/07-parallelism-basics.md) *(S2026: Parallelism I)* | Tatsunori Hashimoto | **Slides** | **Exec (`.py`)** | Collectives, ZeRO 1–3 / FSDP, PP bubble, TP/SP activation scaling, 3D parallelism |
| 8 | [Parallelism (Implementation)](../lectures/08-parallelism-implementation.md) *(S2026: Parallelism II)* | Percy Liang | **Exec (`.py`)** | **Slides** | NCCL & `torch.distributed`, `all_reduce = reduce_scatter + all_gather`, BW benchmarks, minimal DDP/TP/PP |
| 10 | [Inference](../lectures/10-inference.md) | Percy Liang | Exec (`.py`) | Exec (`.py`) | Prefill vs. decode intensity, KV cache, GQA/MLA, quantization, speculative sampling, continuous batching, PagedAttention |

> **S2025 → S2026 L07/L08 Swap Note ([Editions 2025 vs 2026](../editions-2025-vs-2026.md)):** In Spring 2025, **L07** was slides/theory and **L08** was the executable `torch.distributed` walkthrough (`lecture_08.py`). In Spring 2026, the two **swapped**: **L07** (*Parallelism I*) is executable ([`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py), adding `all-to-all`, RDMA, GB200 NVL72, and fixed `reduce_scatter` BW) and **L08** (*Parallelism II*) is slides (`lecture_08.pdf`).

---

## The Unifying Systems Arc: Data Movement Dominates Everything

Every lecture in Unit 2 is an instance of one principle—**arithmetic logic units are cheap; moving bytes is expensive**:

```text
  [L05: Inside 1 GPU]            [L06: Kernels & Compilers]       [L07–L08: Across GPUs]          [L10: Serving Traffic]
  Compute scales faster          Measure (sync + warmup)          Collectives: AR = RS + AG       Prefill (T=S): compute-bound
  than DRAM bandwidth            Fuse / tile in Triton/CUDA       ZeRO 1–3 shards static state    Decode (T=1): memory-bound
  (Roofline: P_max / B)          Inspect PTX, avoid bank          TP+SP shards activations        Shrink bytes (GQA/MLA/quant)
  FlashAttention: O(N) mem       conflicts & uncoalesced          Keep TP <= 8 (NVLink)           Verify parallel (spec. decode)
  & O(N^2 d^2/M) HBM IO          HBM accesses                     PP/ZeRO-3 across nodes          Page KV cache (vLLM / Orca)
            └───────────────────────────┬───────────────────────────────────────────────────────────┘
                                        ▼
               [L18 Guest: Dan Fu (S2026) — Full-Stack Inference]
               Cache-aware routing (up to 40% faster), Parcae, megakernels (72% H100 BW)
```

1. **Single-GPU hierarchy ([L05](../lectures/05-gpus.md)):** Registers → SRAM / shared memory (~20–33 cyc) → L2 (~200 cyc) → HBM (~290 cyc slide / ~400–800 cyc H100 practice). Dense matmuls are compute-bound above the roofline ridge; elementwise ops and attention scores are memory-bound. FlashAttention fixes attention's $O(N^2)$ **memory** footprint via SRAM tiling, online softmax, and recomputation.
2. **Kernel execution & measurement ([L06](../lectures/06-kernels-triton.md)):** Always warmup and call `torch.cuda.synchronize()` (or use CUDA Events). Triton automates coalescing, SRAM management, and intra-SM scheduling while you control the grid, `BLOCK_SIZE`, and masks (never forget `other=float("-inf")` in masked softmax).
3. **Multi-GPU scaling ([L07](../lectures/07-parallelism-basics.md), [L08](../lectures/08-parallelism-implementation.md)):** The sharp bandwidth cliff between intra-node links (NVLink 4.0 ~900 GB/s; NVLink 5.0 ~1.8 TB/s) and inter-node links (IB/RoCE/Ethernet) dictates 3D parallelism: **TP+SP intra-node** ($\le 8$ GPUs), **PP or ZeRO-3 across nodes**, and **DP/ZeRO-1** across remaining replicas.
4. **Inference economics ([L10](../lectures/10-inference.md)):** Training sees $T=S$ tokens in parallel; decoding runs at $T=1$ and loads weights + every sequence's KV cache on every token. Batching raises MLP arithmetic intensity ($I_{\text{MLP}} \approx B$), but leaves decode attention stuck at $I_{\text{attn}} = S/(S+1) < 1$ because each request owns a separate KV cache.

---

## Quick Equations & Numbers Table

| Quantity / Rule | Formula or Value | Lecture |
|---|---|---|
| Roofline & ridge point | $\text{Attainable} \le \min(P_{\max}, B \cdot I)$, $I_{\text{ridge}} = P_{\max}/B$ | [L05](../lectures/05-gpus.md), [L10](../lectures/10-inference.md) |
| H100 SXM BF16 dense ridge | `~295 FLOP/B` (`989e12/3.35e12 = 295.22`; `989.5e12/3.35e12 = 295.37`) | [L02](../lectures/02-pytorch-resource-accounting.md), [L05](../lectures/05-gpus.md), [L10](../lectures/10-inference.md) |
| A100 BF16 dense ridge | `~156 FLOP/B` (`312 TFLOP/s / 2.0 TB/s`) | [L05](../lectures/05-gpus.md) |
| B200 hardware specs (S2026) | `148` SMs, `192 GB` HBM, `8 TB/s` HBM BW, NVLink 5.0 `~1.8 TB/s` | [L06](../lectures/06-kernels-triton.md), [L08](../lectures/08-parallelism-implementation.md) |
| Wave quantization (108-SM A100) | $256\times 128$ tile: $N=1792 \to 98$ tiles (1 wave); $N=1793 \to 120$ tiles (2 waves) | [L05](../lectures/05-gpus.md) |
| FlashAttention complexity | **$O(N)$ memory**, **$O(N^2 d^2 / M)$ HBM IO** (not $O(N)$ IO!) | [L05](../lectures/05-gpus.md) |
| Fused softmax HBM traffic | Naive `5MN+M` reads / `3MN+2M` writes vs. fused `MN`/`MN` (**~4× cut**) | [L06](../lectures/06-kernels-triton.md) |
| Register-limited occupancy (S2026) | 128 threads × 160 regs → 3 blocks × 4 warps = `12/64 = 18.75%` | [L06](../lectures/06-kernels-triton.md) |
| Collective identity | $\mathrm{AllReduce}(x) = \mathrm{AllGather}(\mathrm{ReduceScatter}(x))$ | [L07](../lectures/07-parallelism-basics.md), [L08](../lectures/08-parallelism-implementation.md) |
| 8×A100 ZeRO max model (12 B/param) | DDP `6.67B` · Z1 `16.00B` · Z2 `24.62B` · Z3/FSDP `53.33B` (static only) | [L07](../lectures/07-parallelism-basics.md) |
| Pipeline bubble fraction | $(n_{\text{stages}} - 1) / n_{\text{micro}}$ ($p=4, m=32 \implies 91\%$ util) | [L07](../lectures/07-parallelism-basics.md) |
| Activation memory / layer | $sbh(34 + 5as/h) \xrightarrow{\text{TP+SP+FA}} sbh(34/t)$ | [L07](../lectures/07-parallelism-basics.md) |
| Measured NCCL BW (4 GPUs) | S2025 AR `272–278 GB/s`; S2026 AR `366–426 GB/s`, RS `450–490 GB/s` | [L08](../lectures/08-parallelism-implementation.md) |
| FlashAttention arithmetic intensity | $I_{\text{attn}} = ST/(S+T)$ → prefill $S/2$, decode $S/(S+1) < 1$ | [L10](../lectures/10-inference.md) |
| Llama 2 13B decode (1× H100, S=1024) | MHA `B=64`: `79.72 GB`, `23.80 ms`, `2,689.48 tok/s`; GQA `K=8, B=256`: `65.63 GB`, `19.59 ms`, `13,068.16 tok/s` | [L10](../lectures/10-inference.md) |

---

## Errata in the Official Materials

- **S2025 `lecture_08_stdout.txt:76–83`** reports `reduce_scatter` bandwidth as `72–75 GB/s`, a 4× undercount from a missing `world_size` factor (true ≈ `306 GB/s`; the fixed S2026 run shows `450–490 GB/s`).

---

## Assignments & Companion Lectures

- **Previous Unit:** [Unit 1: Basics](01-basics.md) — supplies FLOP/memory accounting ([L02](../lectures/02-pytorch-resource-accounting.md)), RMSNorm/SwiGLU/GQA KV-cache specs ([L03](../lectures/03-architectures-hyperparameters.md)), and MoE all-to-all/EP requirements ([L04](../lectures/04-mixture-of-experts.md)).
- **[Assignment 2: Systems](../assignments.md):** Transformer benchmarking/profiling, custom Triton FlashAttention-2 forward & backward, and multi-GPU FSDP/DDP training.
- **[L18 Guest Lecture: Dan Fu — Full-Stack Inference Innovation (S2026)](../lectures/18-guest-dan-fu-inference-2026.md):** Connects kernels, routing, and hardware to production serving — cache-aware prefill routing (`up to 40%` faster), *Parcae*, attention kernel speedups (`30–70%`), and megakernels (`72%` H100 BW).
- **Next Units:** [Unit 3: Scaling Laws](03-scaling-laws.md) ([L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md) — uses L10's inference cost to justify over-training) and [Unit 5: Alignment](05-alignment.md) ([L17](../lectures/17-alignment-policy-gradients.md) — RLVR rollout generation is inference-bound and distributed).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts Glossary](../concepts.md) · [Formulas Cheat Sheet](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
