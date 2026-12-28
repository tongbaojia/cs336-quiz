# Lecture 5: GPUs and TPUs

| Field | Value |
| --- | --- |
| **Lecture #** | 5 |
| **Title** | GPUs, TPUs |
| **Unit** | Systems ([Unit 2 Overview](../units/02-systems.md)) |
| **Instructor** | Tatsunori Hashimoto |
| **Type** | Slides |
| **Video (Spring 2026)** | https://www.youtube.com/watch?v=izZba4UA7iY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=5 (1:18:39) |
| **Slides (Spring 2026)** | [`lecture_05.pdf`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf) |
| **Assignment** | Assignment 2: Systems ([overview](../assignments.md)) |

---

## Core Thesis & Big Picture

> "There is no LLM scaling without GPU scaling." — [`lecture_05.pdf`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf)

Compute buys predictable loss drops (Kaplan et al.: $L = 2.57\,C^{-0.048}$, so $10\times$ compute multiplies loss by $\approx 0.9$). After single-thread **Dennard scaling** ended in the 2000s, hardware progress shifted to **parallel scaling**, yielding >1,000× growth in single-chip inference throughput over ~10 years (Bill Dally's HotChips breakdown: K20X at 3.94 TOPS to H100 at 4,000 INT8 TOPS from ~16× number representation × ~12.5× complex matmul instructions × ~2.5× process shrink × ~2× sparsity).

Because **compute (especially matrix multiplication) scaled far faster than memory bandwidth** (~60,000× server FLOP/s vs. ~100× DRAM bandwidth over 20 years), fast kernels are mostly about **moving less data**. The lecture covers:
1. GPU execution model, memory hierarchy, tensor cores, and how **TPUs** fit the same blueprint.
2. The **roofline model** and six levers (control divergence, low/microscaled precision, operator fusion, recomputation, memory coalescing, and tiling).
3. **FlashAttention** as a concrete synthesis of tiling, fusion, online softmax, and recomputation.

---

## Key Concepts & Mechanics

### 1. CPU vs. GPU Design Philosophy
| Dimension | CPU | GPU |
| --- | --- | --- |
| Optimization target | **Latency** (finish a few threads quickly) | **Throughput** (maximize total work per second) |
| Silicon allocation | Few large cores, branch prediction, deep caches | Thousands of small ALUs (SPs) + tensor cores, minimal control |
| Latency hiding | Caches & speculation | Fast switching among lightweight resident warps |
| Ideal workload | Branchy serial code | Same operation over large, regular arrays (dense matmuls) |

### 2. GPU Execution Model (SIMT)
- **Streaming Multiprocessor (SM):** Independent compute unit (108 on A100, 132 on H100 SXM, 148 on B200). Each SM contains streaming processors (SPs / "CUDA cores"), tensor cores, registers, and on-chip shared memory.
- **Software → hardware hierarchy:**
  1. **Thread:** Runs on one streaming processor (CUDA core) with its own private registers under **SIMT** (Single Instruction, Multiple Threads).
  2. **Warp (32 consecutive threads):** Issued as one instruction on an SM; threads exchange register values via warp shuffles.
  3. **Block (group of warps):** Pinned to one SM from start to finish, sharing that SM's shared memory with cheap synchronization (e.g., 256 threads = 8 warps across 4 warp schedulers). Cross-block communication goes through global memory (HBM).
  4. **Grid:** All blocks spread across all SMs.
- **Latency hiding & occupancy:** Resident warps keep their registers on-chip, so switching to another warp when one stalls on memory costs zero cycles. An H100 SM holds 65,536 32-bit registers and up to 64 warps (2,048 threads): full occupancy requires $\le 32$ registers/thread, whereas 256 registers/thread caps residency at 8 warps. **High occupancy is not an objective by itself**; matmul and FlashAttention often peak at lower occupancy because larger tiles and register reuse avoid waiting on HBM altogether.
- **Lever 1 — Control divergence (the only non-memory lever):** If threads within one warp take different `if/else` paths, the SM executes both branches sequentially with non-matching lanes masked off. (In the slide's 8-thread example, 3 instructions per thread across 5 or 6 warp issues gives 60% or 50% lane utilization; since Volta, per-thread program counters allow interleaving.) Branches that diverge *between* warps cost nothing extra.

### 3. GPU Memory Hierarchy & Coalescing
SRAM is roughly 8× faster than DRAM and 100× more expensive per byte (slide summary). Sizes and bandwidths below are for the H100; the latencies come from a table on the slides that doesn't name its GPU:

| Level | Scope | Size | Whole-Chip Bandwidth | Approximate Latency (Slides) |
| --- | --- | --- | --- | --- |
| **Registers** | One thread | 256 KB / SM | ~400 TB/s (est.) | ~1 cycle |
| **Shared Memory / L1 (SRAM)** | One block / SM | 256 KB / SM | ~33 TB/s (est.) | ~19–33 cycles |
| **L2 Cache (SRAM)** | Whole GPU | 50 MB | ~5.5 TB/s measured (up to ~12 TB/s) | ~200 cycles |
| **Global Memory (HBM / DRAM)** | Whole GPU | 80 GB | 3.35 TB/s | ~290 cycles |

- **Factory vs. warehouse (Horace He):** On-chip compute + SRAM is a fast factory with a tiny floor; HBM is a huge warehouse down a narrow road. Bring data in once, reuse it heavily, and ship results back once.
- **Lever 5 — Memory coalescing:** DRAM reads return contiguous **bursts** ($\ge 128$ bytes in practice = 32 fp32 values) because copying a DRAM row to sense amplifiers is the slow step. A warp's accesses are **coalesced** when **consecutive threads access consecutive addresses** in the same burst. For a row-major fp32 matrix with 4,096 columns: thread $i$ reading column $i$ of one row fits in 1 burst (coalesced); thread $i$ reading row $i$ of one column strides by 16 KB and triggers 32 bursts.

### 4. Tensor Cores, TPUs, and the Memory Wall
- **Tensor Cores** (since Volta): specialized matmul circuits making matrix multiplies **>10× faster** than standard FP32 cores (~990 dense bf16 TFLOP/s vs. 67 fp32 TFLOP/s on H100).
- **TPUs (same core, fewer and larger units):** Light control, big matmul unit (**MXU**, a weight-stationary **systolic array** of $128\times 128$ multiply-add cells up to v5, $256\times 256$ from v6e on), and fast on-chip memory (**VMEM**).
  - **Terminology trap:** NVIDIA "tensor core" = one matmul circuit inside an SM; Google "TensorCore" = the entire processor core.
  - **Architecture comparison:**
    | GPU | TPU | H100 | TPU v5p |
    | --- | --- | ---: | ---: |
    | SM | TensorCore | 132 | 2 |
    | Warp scheduler | VPU slot | 528 | 8 |
    | Tensor core | MXU (matrix unit) | 528 | 8 |
    | Shared memory | VMEM | ~33 MB (`256 KB × 132`) | 128 MB |
    | Registers | Vector registers | ~33 MB (`256 KB × 132`) | 256 KB |
    | Peak bf16 | — | 990 TFLOP/s | 459 TFLOP/s |
    | HBM bandwidth | — | 3.35 TB/s | 2.8 TB/s |
  - Dividing peak by matmul units gives ~1.9 TFLOP/s per H100 tensor core vs. ~57 TFLOP/s per TPU MXU (30× larger per unit). TPUs have **no warps, only blocks**: the chip is simpler, and the compiler has to plan every load ahead of time. GPUs run most programs without such a plan, but their speed is harder to predict. Non-multiples of the systolic array width require padding (e.g., $128\times 130$ takes two loads on a $128\times 128$ MXU). Multi-chip networking differences are covered in [Lecture 8](08-parallelism-at-scale.md).
- **Memory wall (Gholami et al. 2024):** Over 20 years, server peak FLOP/s grew **60,000×** (3.0× / 2 yr), DRAM bandwidth **100×** (1.6× / 2 yr), and interconnect bandwidth **30×** (1.4× / 2 yr).

### 5. Low Precision & Blackwell Microscaling (Lever 2)
Halving bit width halves memory traffic and roughly doubles tensor-core throughput. Mixed precision keeps matmul inputs low-precision while accumulating sums in **FP32** (precision-sensitive ops: sums, softmax, norms, weight updates; range-sensitive ops: `exp`, `log`, `pow`, losses stay in FP32 or BF16 since FP16 overflows at 65,504).
- **FP8 flavors:** **E4M3** (finer precision, max 448) vs. **E5M2** (wider range, max 57,344).
- **Microscaling formats (Blackwell tensor cores):** Assign one scale factor per short block of elements so a single outlier only hurts its neighbors. With one scale per tensor, in 4 bits everything below 1/24 of the largest value would become zero:
  | Format | Element | Scale factor | Bits / value |
  | --- | --- | --- | ---: |
  | **MXFP8** | E4M3 | 1 power-of-two (E8M0) per 32 values | 8.25 |
  | **MXFP4** | E2M1 | 1 power-of-two (E8M0) per 32 values | 4.25 |
  | **NVFP4** | E2M1 | 1 E4M3 scale per 16 values | 4.50 |
  4-bit E2M1 represents 16 values: $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$.
- **Transpose complication:** Because block scales group 32 neighbors along one axis, transposing breaks the grouping. NVIDIA's MXFP8 recipe therefore quantizes each BF16 tensor twice (along rows for forward, along columns for backward).
- **End-to-end speedup & quality:** Only large linear-layer matmuls (Q/K/V/O projections, MLP) run in FP8 while attention matmuls, norms, softmax, and activations stay in BF16, so FP8 typically yields **~20–30%** faster training steps rather than 2×. MXFP8 matched BF16 within 0.5% validation PPL on an 8B / 15T-token run (Mishra et al. 2025); NVFP4 stayed within 1% of FP8 loss for most of a 12B hybrid Mamba-Transformer run on 10T tokens and ended about 1.5% higher, keeping the first 2 and last 8 blocks in BF16.

### 6. Fusion, Recomputation, Tiling, and Wave Quantization (Levers 3, 4, 6)
- **Operator fusion (Lever 3):** Combines sequential kernels so intermediates never return to HBM. Example: $\sin^2 x + \cos^2 x$ launches **5 eager kernels** (11 full-array transfers) vs. **1 fused kernel** (2 transfers: 1 read, 1 write), automated by `torch.compile`.
- **Recomputation (Lever 4):** Trades cheap extra FLOPs for scarce HBM bandwidth (not just capacity as in [Lecture 2](02-pytorch-resource-accounting.md)). Three stacked sigmoids take **8** array transfers storing activations (forward: 1R+3W, backward: 3R+1W) vs. **5** transfers recomputing (forward: 1R+1W, backward: 2R+1W).
- **Tiling (Lever 6):** Splits matrices into $T\times T$ tiles loaded into shared memory. Reduces HBM reads per element from $N$ to $N/T$ (**$T\times$ less global traffic**), raising matmul intensity from $0.5$ to $\approx T/2$, while making loads coalesced.
- **Why matmul throughput curves are jagged:**
  - **Partial tiles:** Edge tiles that barely fill a tile still cost nearly as much as full tiles.
  - **Misaligned bursts:** Row lengths not divisible by burst width force tile rows to straddle extra bursts.
  - **Wave quantization:** SMs execute tiles in waves. On a 108-SM A100 with $256\times 128$ tiles, $N = 1792$ yields $7 \times 14 = 98$ tiles (1 wave), while $N = 1793$ yields $8 \times 15 = 120$ tiles (2 waves, 96 SMs idle on the second wave; Horace He measured >60 dropping to 43 TFLOP/s).
  - **Padding rule of thumb:** Align matrix dimensions to multiples of 64 or 128 (Karpathy padded nanoGPT's vocab from `50,257` to `50,304` for a **~25%** speedup).

### 7. FlashAttention (Putting It Together)
Standard attention materializes $N\times N$ matrices $S = QK^\top/\sqrt{d}$ and $P = \mathrm{softmax}(S)$ in HBM. **FlashAttention** (Dao et al. 2022) computes **exact** attention by combining **tiling** ($Q, K, V$ blocks in SRAM), **fusion** (matmuls + softmax in one kernel), **online softmax** (Milakov & Gimelshein 2018), and **backward recomputation**.

| GPT-2 Medium on A100 | Standard | FlashAttention | Change |
| --- | ---: | ---: | --- |
| GFLOPs | 66.6 | 75.2 | **+13% more** |
| HBM reads & writes | 40.3 GB | 4.4 GB | **9× less** |
| Runtime | 41.7 ms | 7.3 ms | **5.7× faster** |

---

## Equations & Back-of-the-Envelope Rules

### Roofline Model
$$\text{Attainable FLOP/s} \;\le\; \min\big(P_{\max},\; B \cdot I\big), \qquad I_{\text{ridge}} = \frac{P_{\max}}{B}$$
| Chip (dense BF16) | Peak $P_{\max}$ | HBM Bandwidth $B$ | Ridge $I_{\text{ridge}}$ (FLOP/byte) |
| --- | ---: | ---: | ---: |
| A100 | 312 TFLOP/s | 2.0 TB/s | ~156 |
| TPU v5p | 459 TFLOP/s | 2.8 TB/s | ~164 |
| TPU v5e | 197 TFLOP/s | 0.82 TB/s | ~240 |
| H100 SXM | 990 TFLOP/s | 3.35 TB/s | ~295 |

### Arithmetic Intensity Examples
- **Elementwise ReLU:** 1 read + 1 write, 1 FLOP $\implies$ FP32: $8\text{ B/FLOP}$ ($I = 0.125$), FP16/BF16: $4\text{ B/FLOP}$ ($I = 0.25$) — over 1,000× below H100's ridge (strictly memory-bound; FP16 halves runtime).
- **Square bf16 matmul (ideal reuse, each element crosses HBM once):**
  $$I_{\text{matmul}}(n) = \frac{2n^3}{2\,(3n^2)} = \frac{n}{3}\ \text{FLOP/byte}$$
  Crosses H100's ridge at $n \approx 900$. Without reuse, $I = 0.5$ at any size; with tiles of side $T$, $I \approx T/2$.
- **Batch of $b$ tokens × large bf16 weight matrix ($D\times F$):** $2bDF$ FLOPs / $2DF$ bytes $\implies I \approx b$. Needs $b \approx 300$ on H100 (~240 on TPU v5e) to become compute-bound; $b = 1$ decoding runs at ~0.3% of peak ([Lecture 10](10-inference.md)).

### Online Softmax Recurrence (Milakov & Gimelshein 2018)
For running max $m$, normalizer $\ell$, and unnormalized output $o$, when tile $(S_{\text{blk}}, V_{\text{blk}})$ arrives:
$$m_{\text{new}} = \max\!\big(m,\, \max_j S_{\text{blk},j}\big), \qquad \ell_{\text{new}} = e^{m - m_{\text{new}}}\ell + \sum_j e^{S_{\text{blk},j} - m_{\text{new}}}$$
$$o_{\text{new}} = e^{m - m_{\text{new}}} o + \exp(S_{\text{blk}} - m_{\text{new}})\,V_{\text{blk}}, \qquad O = o / \ell$$
*Check on $(0, 1 \mid 3, 2)$:* tile 1 gives $m=1, \ell = e^{-1}+1 = 1.368$; tile 2 updates $m=3, \ell = 1.368\,e^{-2} + 1 + e^{-1} = 1.553 = e^{-3}+e^{-2}+1+e^{-1}$.

### FlashAttention Complexity
- **Extra HBM memory:** $O(N^2) \to O(N)$.
- **HBM IO traffic:** $\Theta(Nd + N^2) \to \Theta(N^2 d^2 / M)$ for SRAM capacity $M$ (still quadratic in $N$, smaller by roughly $M/d^2$).

---

## Code & Implementation Patterns

Lecture 5 is slides-only. Illustrative snippets matching the lecture:

```python
import torch

# Automatic pointwise fusion via torch.compile
def f(x):
    return torch.sin(x) ** 2 + torch.cos(x) ** 2

y = f(x)                 # eager: 5 kernels, 11 array transfers
fast = torch.compile(f)  # fused: 1 kernel, 2 array transfers
y = fast(x)

# Online softmax loop (FlashAttention forward)
m, l, acc = -inf, 0.0, 0.0
for S_blk, V_blk in tiles_of_the_row:
    m_new = max(m, S_blk.max())
    scale = exp(m - m_new)
    p     = exp(S_blk - m_new)
    l     = l * scale + p.sum()
    acc   = acc * scale + p @ V_blk
    m     = m_new
out = acc / l
```

---

## Common Pitfalls, Gotchas & Subtle Facts

- **Dense vs. sparse headline peaks:** NVIDIA's 1,979 bf16 TFLOP/s headline for H100 assumes 2:4 structured sparsity; dense bf16 is ~990 TFLOP/s.
- **GPU "tensor core" vs. TPU "TensorCore":** One is a matmul circuit inside an SM; the other is an entire TPU processor core.
- **Row vs. column coalescing wording:** The slide caption says "threads moving along rows are not coalesced," meaning thread $i$ walks along its *own* row $i$ (so at any step, the 32 threads sit in 32 different rows). Safe rule: **consecutive threads should touch consecutive addresses**.
- **FlashAttention IO is still quadratic in $N$:** Extra HBM *memory* drops to $O(N)$, while HBM *IO* is $\Theta(N^2 d^2 / M)$ — doubling $N$ still quadruples traffic.
- **MXFP8 transpose trap & Amdahl's law:** Transposing breaks 32-element block-scale groupings, requiring separate row and column quantization from BF16; keeping non-matmul ops in BF16 limits total training speedup to ~20–30%.

---

## Errata in the Official Materials

- Slides, MXFP4 slide: describes 4-bit elements with one E4M3 scale factor per 16 values. That matches NVIDIA's **NVFP4**; OCP **MXFP4** uses one E8M0 power-of-two scale per 32 values.
- Slides, coalescing diagram caption: "threads that move along rows are not coalesced" describes each thread striding across its own row; across a warp at one instruction, consecutive threads access different rows (strided/uncoalesced).

---

## Cross-Lecture Connections & Assignments

- **Prev:** [Lecture 2 — PyTorch, Resource Accounting](02-pytorch-resource-accounting.md) (FLOP/memory accounting, activation checkpointing) and [Lecture 3 — Architectures and Hyperparameters](03-architectures-hyperparameters.md) (memory-bound norms and KV-cache reads).
- **Next:** [Lecture 6 — Kernels, Triton](06-kernels-triton.md) implements profiling, CUDA/Triton kernels, and `torch.compile` directly from these principles.
- **Parallelism & Serving:** [Lecture 7 — Parallelism in Code](07-parallelism-in-code.md), [Lecture 8 — Parallelism at Scale](08-parallelism-at-scale.md) (extending the hierarchy to NVLink, InfiniBand, and TPU toroidal meshes), [Lecture 10 — Inference](10-inference.md) ($b=1$ decode under the roofline), and [Lecture 18 — Guest: Dan Fu](18-guest-dan-fu-inference-2026.md) (production megakernels and FlashAttention tiling).
- **Unit Overview:** [Unit 2 — Systems](../units/02-systems.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 2: Systems](../assignments.md) (benchmarking, profiling, Triton FlashAttention-2).

---

## Sources & References

- **Lecture slides:** [`lecture_05.pdf`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf)
- **Community notes:** [narain1 (Spring 2026)](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-05.md), [Qihong Ruan (Spring 2025)](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec05.md)
- **Companion lesson and quiz:** [Lecture 5](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=5)
- References: [How to Scale Your Model: TPUs / GPUs](https://jax-ml.github.io/scaling-book/gpus/), [Horace He — Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html), [What Shapes Do Matrix Multiplications Like?](https://www.thonking.ai/p/what-shapes-do-matrix-multiplications), [Gholami et al. 2024](https://arxiv.org/abs/2403.14123), [Mishra et al. 2025 (MXFP8)](https://arxiv.org/abs/2506.08027), [NVIDIA 2025 (NVFP4)](https://arxiv.org/abs/2509.25149), [Dao et al. 2022 (FlashAttention)](https://arxiv.org/abs/2205.14135), [Milakov & Gimelshein 2018 (Online Softmax)](https://arxiv.org/abs/1805.02867).

---

## What Changed from 2025

Spring 2026 retitled the lecture from *GPUs* to *GPUs, TPUs*, adding TPU systolic-array MXU comparisons (including the GPU "tensor core" vs. TPU "TensorCore" naming distinction and block-only execution without warps), Blackwell microscaling low-precision formats (**FP8 E4M3/E5M2**, **MXFP8**, and **NVFP4/MXFP4** with transpose double-quantization and ~20–30% end-to-end training speedups), and B200 SM counts alongside the core GPU hierarchy, roofline, tiling, and FlashAttention material.
