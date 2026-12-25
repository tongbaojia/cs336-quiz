# Lecture 5: GPUs (Spring 2026: GPUs, TPUs)

| Field | Value |
| --- | --- |
| **Lecture #** | 5 (`s2025-L05`) |
| **Title** | GPUs (Spring 2025) / GPUs, TPUs (Spring 2026) |
| **Unit** | Systems ([Unit 2 Overview](../units/02-systems.md)) |
| **Instructor** | Tatsunori Hashimoto |
| **Editions** | Spring 2025 (2025-04-15, slides) · Spring 2026 (slides + video) |
| **Video (Spring 2025)** | https://www.youtube.com/watch?v=6OBtO9niT00 (playlist: `PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_`) |
| **Video (Spring 2026)** | https://www.youtube.com/watch?v=izZba4UA7iY&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=5 (1:18:39) |

---

## Core Thesis & Big Picture

> "There is no LLM scaling without GPU scaling." — [Lecture 5 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf)

Compute buys predictable capability gains for language models (Kaplan et al. scaling laws). After single-thread **Dennard scaling** tapered off in the 2000s, hardware progress shifted to **parallel scaling**, driving >1000× growth in single-chip inference throughput over ~10 years (Bill Dally's HotChips figure, part of it from lower-precision number formats).

However, **compute (especially matrix multiplication) has scaled dramatically faster than memory bandwidth**. Making GPUs fast is therefore less about shaving nominal FLOPs and far more about **respecting the memory hierarchy and minimizing expensive data movement**. The lecture builds this from first principles in three parts:
1. GPU anatomy, execution model, and memory hierarchy (plus a comparison with TPUs).
2. Six hardware-aware performance levers (control divergence, low/mixed precision, operator fusion, recomputation, memory coalescing, and tiling) unified by the **roofline model**.
3. **FlashAttention** as the canonical synthesis of tiling, fusion, online softmax, and recomputation.

---

## Key Concepts & Mechanics

### 1. CPU vs. GPU Design Philosophy
| Dimension | CPU | GPU |
| --- | --- | --- |
| Optimization target | **Latency** (finish a few threads quickly) | **Throughput** (maximize total work per second) |
| Silicon allocation | Complex control logic, branch prediction, deep caches | Many small ALUs (SPs) + specialized Tensor Cores, minimal control |
| Latency hiding | Caches & speculation | Fast switching among many lightweight resident warps |
| Ideal workload | Branchy serial code | Regular, massively data-parallel math (especially dense matmuls) |

### 2. GPU Execution Model (SIMT)
- **Streaming Multiprocessor (SM):** Independent compute unit on the GPU (e.g., GA100 full die: 128 SMs; A100 SXM used in wave-quantization example: 108 SMs; H100 SXM: 132 SMs). Each SM executes thread blocks independently.
- **Streaming Processor (SP):** Individual execution lane inside an SM that executes threads in parallel.
- **Three core abstractions:**
  1. **Thread:** Performs one logical unit of work under **SIMT** (Single Instruction, Multiple Threads).
  2. **Warp:** 32 consecutively numbered threads scheduled and executed in lockstep on an SM.
  3. **Block:** Group of threads pinned to a single SM, sharing that SM's fast shared memory and capable of cheap synchronization. Cross-block communication must go through slow global memory (HBM).
- **Occupancy:** Resident warps divided by an SM's maximum warps (capped by registers/thread, shared memory/block, and block size). Higher occupancy hides memory latency, though compute- or reuse-bound kernels often run faster at lower occupancy because larger tiles and more registers beat latency hiding.

### 3. GPU Memory Hierarchy
Closer to the SM means smaller, dramatically faster, and far more expensive per byte (SRAM is ~100× more expensive per byte than DRAM, yet ~8× faster in the slide summary).

| Level | Scope | Location | H100 Size & Bandwidth | Approximate Latency (Slide / Notes) |
| --- | --- | --- | --- | --- |
| **Registers** | Per-thread | Inside SM | 256 KB / SM · ~401 TB/s agg. | ~1 cycle |
| **Shared Memory / L1 (SRAM)** | Per-block / SM | Inside SM | Up to 228 KB shared / SM (256 KB L1+SMEM) · ~33 TB/s agg. | ~20–33 cycles ([Qihong Ruan's notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec05.md)) |
| **L2 Cache** | Whole GPU | On-die | ~50 MB · ~12 TB/s | ~150–250 cycles (~200 in [Qihong Ruan's notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec05.md)) |
| **Global Memory (HBM / DRAM)** | Whole GPU | Off-chip next to die | 80 GB · 3.35 TB/s | ~290 cycles in slide diagram; ~400–800 cycles on H100 in practice |
| **Host Memory** | CPU | System RAM | Hundreds of GB–TB · PCIe / NVLink | Orders of magnitude slower than HBM |

- **Factory vs. Warehouse analogy** (Horace He): DRAM/HBM is the warehouse; SRAM is the factory floor. Fast kernels minimize round-trips to the warehouse by staging data into SRAM, doing all intermediate work on-chip, and writing back once.
- **Hardware scaling gap** ([Qihong Ruan's notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec05.md), Gholami et al. *AI and Memory Wall*): over 20 years, HW FLOPs scaled ~60,000× (~3.0× / 2 yr), DRAM bandwidth ~100× (~1.6× / 2 yr), and interconnect bandwidth ~30× (~1.4× / 2 yr).

### 4. Tensor Cores & TPUs
- **Tensor Cores** (introduced in NVIDIA Volta/Turing): specialized matrix-multiply-accumulate circuits that make matmuls **>10× faster** than ordinary floating-point ops ([Lecture 5 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf)).
- **TPUs (convergent evolution):** Share the same core blueprint—lightweight control (Scalar Unit), vector unit (VPU), huge fast matmul unit (**MXU**, systolic array), fast on-core SRAM (VMEM/SMEM), and off-core HBM.
  - **Key differences:** TPUs have fewer but larger matrix units than GPUs have SMs, drop the warp abstraction (block/tile granularity), and differ markedly in multi-chip networking (covered in [Lecture 7](07-parallelism-basics.md)).
  - **Terminology trap:** On NVIDIA GPUs, "tensor core" is a matrix-multiply circuit; on TPUs, "TensorCore" refers to a processor-level unit ([narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-05.md)).

### 5. The Six Performance Levers
1. **Control divergence** (not a memory issue): If threads in the same warp take different `if/else` branches, the SM executes both paths sequentially with inactive lanes masked off. Keep branches warp-aligned or use masked arithmetic.
2. **Low / mixed precision:** Fewer bits mean fewer bytes moved (higher effective bandwidth) and faster Tensor Core throughput. Mixed precision keeps low-precision operands with higher-precision accumulators (e.g., FP32) and sensitive ops (softmax/exponentials/reductions).
3. **Operator fusion:** Combine sequential pointwise kernels into one kernel so intermediates stay in registers/SRAM. Example: $\sin^2 x + \cos^2 x$ launches **5 CUDA kernels** naively vs. **1 fused kernel** (automated by `torch.compile` / XLA).
4. **Recomputation:** Trade cheap FLOPs for scarce memory bandwidth and capacity. Example: 3 stacked sigmoids require **8** global memory read/writes naively, vs. **5** (**5/8** traffic) when discarding intermediates and recomputing during backward ([Lecture 5 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf)).
5. **Memory coalescing:** DRAM serves contiguous **bursts** (e.g., 128 bytes) because copying a row to sense amplifiers is the slow step. Uncoalesced fp32 loads use 4 bytes of each 32-byte sector fetched, about 8× wasted bandwidth. A warp's accesses are coalesced when consecutive threads access consecutive addresses within the same burst.
6. **Tiling (the big one):** Partition matrices into tiles loaded into shared memory, compute partial results locally, and reuse each loaded value $T$ times before moving on. Reduces global memory reads by factor $T$ and enables coalesced loads.

### 6. Matrix Multiply Mystery & Wave Quantization
Matrix multiply throughput curves show non-monotonic "sawtooth" dips caused by:
- **Tile alignment & memory bursts:** Dimensions divisible by 16/32/64 align cleanly with bursts and tensor-core tile shapes. Karpathy's nanoGPT example padded vocab size from `50257` to `50304` (nearest multiple of 64) for a ~25% speedup ([Qihong Ruan's notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec05.md), [narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-05.md)).
- **Tile quantization:** Matrix dimensions not divisible by tile size produce skinny, underutilized edge tiles.
- **Wave quantization:** Discrete SM scheduling waves cause sudden throughput drops when tile count crosses a multiple of the SM count (see worked example below).

### 7. FlashAttention (Putting It All Together)
Attention computes $S = QK^\top / \sqrt{d}$, $P = \mathrm{softmax}(S)$, $O = PV$. Naive implementations materialize the $N \times N$ matrices $S$ and $P$ in HBM.
FlashAttention (Dao et al. 2022/2023) computes **exact** attention by composing:
- **Tiling** of $Q, K, V$ blocks in SRAM,
- **Fusion** of $QK^\top$, scaling, masking, exponential, and $PV$ into a single kernel,
- **Online softmax** (Milakov & Gimelshein 2018) so row-wise softmax can stream tile-by-tile without seeing the full row,
- **Backward recomputation** of score/probability tiles to avoid saving $O(N^2)$ attention matrices.

---

## Equations & Back-of-the-Envelope Rules

### Roofline Model
$$\text{Attainable FLOP/s} \;\le\; \min\big(P_{\max},\; B \cdot I\big), \qquad I_{\text{ridge}} = \frac{P_{\max}}{B}$$
- $I = \frac{\text{FLOPs}}{\text{bytes moved}}$ (note: the slides sometimes use the inverse convention, **bytes/FLOP**, for elementwise ReLU).
- **H100 SXM (dense BF16):** $P_{\max} \approx 990\text{ TFLOP/s}$, $B = 3.35\text{ TB/s} \implies I_{\text{ridge}} \approx 295\text{ FLOP/byte}$.
- **A100 (dense BF16):** $P_{\max} \approx 312\text{ TFLOP/s}$, $B \approx 2.0\text{ TB/s} \implies I_{\text{ridge}} \approx 156\text{ FLOP/byte}$.

### Elementwise ReLU Intensity
- 1 read ($x$), 1 write ($x$ if $x<0$), 1 comparison / 1 FLOP:
  - **FP32:** $8\text{ bytes/FLOP} \iff I = 0.125\text{ FLOP/byte}$
  - **FP16/BF16:** $4\text{ bytes/FLOP} \iff I = 0.25\text{ FLOP/byte}$
  - These are ~2,400× and ~1,200× below the H100 ridge point $\implies$ strictly memory-bound.

### Square Matmul Intensity (Ideal On-Chip Reuse, FP16/BF16)
$$I_{\text{matmul}}(n) = \frac{2n^3}{2\cdot(3n^2)} = \frac{n}{3}\ \text{FLOP/byte}$$
This assumes each element crosses HBM once. It crosses the H100 ridge ($\approx 295$) around $n \gtrsim 900$. With no reuse, both operands are fetched per multiply-add and $I \approx 0.5$ at any $n$; with tiles of side $T$, $I \approx T/2$ for large $n$.

### Tiling Global Read Reduction
- Non-tiled $N \times N$ matmul: each input read $N$ times from global memory.
- Tiled with tile width $T$: each input read $N/T$ times from global memory, reused $T$ times in SRAM $\implies$ **$T\times$ reduction** in global memory traffic.

### Wave Quantization Worked Example
Using tile size $256 \times 128$ on an A100 with **108 SMs**:
- $N = 1792$: $\frac{1792}{256} \times \frac{1792}{128} = 7 \times 14 = 98\text{ tiles} \le 108$ (fits in **1 wave**).
- $N = 1793$: $\lceil \frac{1793}{256} \rceil \times \lceil \frac{1793}{128} \rceil = 8 \times 15 = 120\text{ tiles} > 108$ (spills into **2 waves**; only 12 tiles run in wave 2 while 96 SMs sit idle). A 0.06% longer side can cost up to ~2× the time.

### Online Softmax Recurrence (Milakov & Gimelshein 2018)
Given running max $m$, running normalizer $\ell$, and unnormalized output accumulator $o$, when a new score tile $s$ and value tile $V_t$ arrive:
$$m' = \max\!\big(m,\, \max_j s_j\big)$$
$$\ell' = e^{m - m'}\ell + \sum_j e^{s_j - m'}$$
$$o' = e^{m - m'}o + \sum_j e^{s_j - m'} V_{t,j}$$
After all tiles: $O = o / \ell$.

### Note on FlashAttention Complexity
- **HBM Memory:** $O(N^2) \to O(N)$ (avoids storing $S$ and $P$).
- **HBM IO Traffic:** $\Theta(Nd + N^2) \to \Theta(N^2 d^2 / M)$ where $M$ is SRAM capacity. Still quadratic in $N$ for fixed $d, M$, but smaller by a factor of about $M/d^2$ when $N \gg d$.

---

## Code & Implementation Patterns

Lecture 5 is a slides-only lecture in both Spring 2025 and Spring 2026 (no official executable script). Illustrative patterns from the [companion lesson](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=5):

**Automatic pointwise fusion via `torch.compile`:**
```python
import torch

def f(x):
    return torch.sin(x) ** 2 + torch.cos(x) ** 2

y = f(x)                 # eager: 5 pointwise kernels, 5 HBM round-trips
fast = torch.compile(f)  # fused: 1 kernel, read x once, write y once
y = fast(x)
```

**Online softmax accumulator loop (conceptual FlashAttention forward):**
```python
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

## Spring 2025 → Spring 2026 Delta

- **Retitled:** *GPUs* (Spring 2025) → *GPUs, TPUs* (Spring 2026).
- **Expanded TPU coverage:** Explicitly covers systolic-array MXUs, TPU batch-size constraint example (sweep stopping at 64), and the GPU "tensor core" vs. TPU "TensorCore" terminology pitfall.
- **Added FP8 & Microscaling Formats:** Covers **E4M3** (precision) vs. **E5M2** (range), **MXFP8** (E4M3 data + E8M0 power-of-two scale per block of 32 elements, noting that **transpose changes block scale groupings** so both layouts may be retained), and **MXFP4** (E4M3 scale per 16 elements in the slide; that matches NVIDIA's NVFP4, while OCP MXFP4 uses 32-element blocks with an E8M0 scale). Estimates ~20–30% training savings for FP8 in relevant regimes rather than a full 2× due to quantization/scaling overhead.
- **Added explicit roofline equations** and clarified the coalescing rule ("consecutive lanes → consecutive memory addresses") to avoid row/column wording confusion.

---

## Common Pitfalls, Gotchas & Subtle Facts

- **Sparse vs. Dense headline peaks:** NVIDIA's headline **1,979 BF16 TFLOP/s** on H100 is with **2:4 structured sparsity**; dense BF16 is **~990 TFLOP/s**. Always check dense vs. sparse and accumulator dtype.
- **Row vs. column coalescing wording:** Spring 2025 slide caption ([Lecture 5 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf)) loosely writes "threads that move along rows are not coalesced." For a row-major matrix, consecutive threads moving *across columns within the same row* hit contiguous addresses (**coalesced**); consecutive threads moving *down rows within the same column* stride by the row width (**uncoalesced**).
- **FlashAttention IO vs. Memory:** FlashAttention lowers **memory** from $O(N^2)$ to $O(N)$, NOT HBM traffic to $O(N)$ (HBM traffic is $O(N^2 d^2 / M)$).
- **Occupancy is not an objective:** Higher occupancy helps hide latency, but register- and shared-memory-hungry kernels (GEMMs, FlashAttention) frequently peak at lower occupancy due to better data reuse.
- **MXFP8 transpose trap:** Because block scales group 32 contiguous elements along one axis, transposing invalidates the scale groupings.

---

## Cross-Lecture Connections & Assignments

- **Previous / Foundations:** [Lecture 2 — PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) (FLOP/memory accounting) and [Lecture 3 — Architectures, Hyperparameters](03-architectures-hyperparameters.md) (why RMSNorm/SwiGLU/GQA matter under the roofline).
- **Next:** [Lecture 6 — Kernels, Triton](06-kernels-triton.md) implements profiling, CUDA (`gelu.cu`), Triton, and `torch.compile` directly using L05's principles.
- **Parallelism:** [Lecture 7 — Parallelism (Basics)](07-parallelism-basics.md) extends the memory/bandwidth hierarchy from on-chip/HBM to multi-GPU interconnects (NVLink, InfiniBand, TPU ICI).
- **Inference & Serving:** [Lecture 10 — Inference](10-inference.md) (decode is memory-bound GEMV) and [Lecture 18 — Guest: Dan Fu (S2026)](18-guest-dan-fu-inference-2026.md) (megakernels, attention tiling & 72% H100 BW in production).
- **Unit Overview:** [Unit 2 — Systems](../units/02-systems.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 2: Systems](../assignments.md) (benchmarking, profiling, Triton FlashAttention-2).

---

## Sources & References

- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%205%20-%20GPUs.pdf)
- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec05.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-05.md)
- **Companion lesson and quiz:** [Lecture 5](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=5)
- Cited papers & blogs: [FlashAttention (arXiv:2205.14135)](https://arxiv.org/abs/2205.14135), [FlashAttention-2 (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691), [Online Softmax (arXiv:1805.02867)](https://arxiv.org/abs/1805.02867), [AI and Memory Wall (arXiv:2403.14123)](https://arxiv.org/abs/2403.14123), [Horace He — Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html), [What Shapes Do Matrix Multiplications Like?](https://www.thonking.ai/p/what-shapes-do-matrix-multiplications).
