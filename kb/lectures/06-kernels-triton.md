# Lecture 06: Kernels & Triton

| Field | Value |
| --- | --- |
| **Lecture #** | 6 |
| **Title** | Kernels, Triton *(video title adds "XLA", though the lecture code does not cover XLA)* |
| **Unit** | [Unit 2: Systems](../units/02-systems.md) |
| **Instructor** | Percy Liang |
| **Edition** | Spring 2026 |
| **Type** | Executable lecture ([`lecture_06.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py)) |
| **Video** | https://www.youtube.com/watch?v=xnDHaNUvHBg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=6 (1:26:41) |
| **Spring 2025 version** | Tatsunori Hashimoto, [`lecture_06.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_06.py), [video](https://www.youtube.com/watch?v=E8Mju53VB00) (2025-04-17) |
| **Assignment** | [Assignment 2: Systems](../assignments.md) ([GitHub](https://github.com/stanford-cs336/assignment2-systems)) |

Line numbers below refer to the Spring 2026 `lecture_06.py` unless marked S2025.

---

## Core Thesis & Big Picture

The programming model (PyTorch, Triton, PTX) specifies *what* to compute and guarantees **correctness**. Finite GPU hardware (SMs, warps, registers, shared-memory banks, HBM cache lines) decides **performance**, and small choices hidden by the abstraction can cost an order of magnitude.

Optimization follows an evidence-first loop: **benchmark & profile → change → benchmark & profile again**. The lecture builds from hardware realities and measurement discipline to four progressively richer **Triton** kernels:
1. **GeLU** (elementwise, 1D grid, PTX inspection for thread coarsening).
2. **Softmax** (row-wise reduction fitting in one block, 4× HBM traffic cut).
3. **Row sum** ("baby tiling" when a row exceeds `BLOCK_SIZE`).
4. **Tiled matmul + fused ReLU** (2D output tiling with inner-$K$ loop and fused activation before storing).

Combined with [Lecture 5](05-gpus.md)'s online softmax, fusion and tiling yield **FlashAttention** in Assignment 2.

---

## Key Concepts & Mechanics

### 1. Hardware Specs & Programming Model
Representative specs from `lecture_06.py:39–57` (on-chip bandwidths are rough whole-chip estimates; the 192 GB is the lecture's, while NVIDIA's specs give 180 GB per GPU for the DGX B200 and 186 GB for the GB200 NVL72):

| Resource | A100 | H100 | B200 |
| --- | ---: | ---: | ---: |
| Streaming multiprocessors (SMs) | 108 | 132 | 148 |
| Registers / SM | 256 KB (~116 TB/s) | 256 KB (~401 TB/s) | 256 KB (~447 TB/s) |
| L1 + Shared Memory / SM | 192 KB (~19 TB/s) | 256 KB (~33 TB/s) | 256 KB (~40 TB/s) |
| L2 Cache | 40 MB (~5–8 TB/s) | 50 MB (~12 TB/s) | 96–126 MB (~17 TB/s) |
| HBM | 80 GB (2 TB/s) | 80 GB (3.35 TB/s) | 192 GB (8 TB/s) |

- **Additional Blackwell/Hopper hardware:** B200 adds tensor memory (**TMEM**) between registers and shared memory for tensor cores, which Triton doesn't show to the programmer; H100 and B200 add **thread block clusters** with distributed shared memory (`lecture_06.py:57, 65`).
- **Programming hierarchy (`lecture_06.py:59–74`):**
  - **Thread:** executes code on a small piece of data using its private **registers**.
  - **Thread block / CTA:** group of threads sharing one SM's **shared memory**; always scheduled on a single SM. Exists because non-elementwise ops (softmax, matmul) need threads to cooperate without round-tripping through HBM.
  - **Grid:** all thread blocks in a launch; blocks communicate only through **HBM**.
- **Why bytes dominate:** On a B200 (~75 TFLOP/s fp32, 8 TB/s HBM), compute saturation needs ~9.4 FLOP/byte. GeLU does ~9 ops per element on 8 bytes (4 in, 4 out) = 1.1 FLOP/byte (~12% of fp32 peak) — solidly **memory-bound**. In a BERT-large training profile (Ivanov et al. 2020), non-matmul ops are 0.2% of FLOPs but 39% of runtime.

### 2. Hardware Effects Behind Slow Kernels
None of these change a kernel's output; all of them change runtime (`lecture_06.py:76–139`).

- **Warps & control divergence:** Threads execute in groups of **32** (warps) in lockstep. If a branch splits a warp (e.g., 9 threads take `if`, 23 take `else`), the SM runs both paths sequentially with inactive lanes masked off. To hide HBM latency, an SM keeps up to **64 warps** resident and switches between them with zero cost.
- **Register pressure & warp occupancy:** Each thread can use 0–255 32-bit registers out of an SM's **65,536 registers** (256 KB). More registers/thread reduces resident blocks and warps (**occupancy**). Low occupancy is not automatically bad: **thread coarsening** gives each thread multiple elements (more registers, fewer warps, more useful work per instruction).
- **Shared-memory bank conflicts (SRAM):** Shared memory has **32 banks × 4 bytes wide**. Each bank serves one address per cycle (broadcasts to the exact same address are free). If a warp's 32 threads hit 32 distinct addresses in the same bank (e.g., a column of a 32-column row-major tile), accesses serialize into a **32-way bank conflict**. Fix: **swizzling** (e.g., mapping element `(r, c)` to bank `r ^ c`) so both rows and columns spread across banks.
- **Memory coalescing (HBM):** Warp HBM loads combine into **128-byte cache lines**. 32 threads reading adjacent fp32 values = $32 \times 4 = 128$ bytes = **1 transaction**. Strided 128-byte column reads fetch 32 cache lines (4,096 bytes moved for 128 bytes used).
  - *Contrast:* Bank conflicts happen in **SRAM** (fix: *spread* accesses across banks). Coalescing happens in **HBM** (fix: *keep* accesses contiguous).
- **Block occupancy & wave quantization:** Blocks are indivisible units scheduled onto SMs in waves. Launching 160 blocks on a 148-SM B200 runs 148 in wave 1 and 12 in wave 2, leaving 136 SMs idle. Aim for a **multiple** of the SM count (or enough blocks that one uneven tail wave is negligible).

### 3. Benchmarking & Profiling
- **Benchmarking** measures end-to-end wall-clock time and scaling (`lecture_06.py:157–204`):
  1. **Warm up** past JIT compilation and cold caches.
  2. **Use CUDA Events** (`torch.cuda.Event(enable_timing=True)`) to record GPU-side timestamps and exclude Python/CPU overhead.
  3. **Synchronize** (`torch.cuda.synchronize()`) because CUDA launches are asynchronous; without it, CPU timers measure launch queueing (~microseconds).
  4. **Average multiple trials** to smooth variance.
- **Square fp32 matmul scaling (B200 trace):**

| Side $N$ | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean time | 0.62 ms | 0.59 ms | 0.59 ms | 0.70 ms | 2.56 ms | 17.6 ms |

  From 256 to 1024, work grows 64× while time stays flat on a fixed overhead floor. From 4096 to 8192 it grows 6.9× (approaching $2^3 = 8\times$), reaching $2 \cdot 8192^3 / 17.6\,\text{ms} \approx 62$ TFLOP/s.
- **Profiling (`torch.profiler`, `lecture_06.py:207–260`):** Reveals which CUDA kernels ran and for how long (`matmul(2048)` kernel = 0.33 ms vs. 0.70 ms benchmark; `matmul(128)` kernel = 0.0045 ms). Reading kernel names exposes implementation details:
  - `cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1_...`
  - `cutlass`: NVIDIA linear algebra library · `sm100`: Blackwell (B200) · `simt`: standard fp32 units (vs. `tensorop` for tensor cores) · `f32`: fp32 · `64x64x16`: tile shape (changes to `32x32x16` at $N=128$).
  - Assignment 2 uses **Nsight Systems** to put CPU and GPU timelines side by side.

### 4. GeLU Case Study & Kernel Fusion
Comparing three equivalent fp32 GeLU implementations on `16384 × 16384` (268M elements = 1.07 GB; `lecture_06.py:263–303` and trace):

| Implementation | Kernels | Kernel time | Benchmark time | HBM traffic |
| --- | ---: | ---: | ---: | ---: |
| `naive_gelu` (eager PyTorch) | 9 | 3.39 ms | 3.76 ms | 22 tensors (23.6 GB) |
| `torch.compile(naive_gelu)` (Triton) | 1 | 0.34 ms | 0.94 ms | 2 tensors (2.15 GB) |
| `F.gelu(x, approximate="tanh")` (built-in) | 1 | 0.31 ms | 0.67 ms | 2 tensors (2.15 GB) |

- Five naive kernels read 1 tensor and write 1 (scalar muls, `1 +`, `tanh`); four read 2 and write 1: $5\times 2 + 4\times 3 = 22$ tensors vs. 2 fused tensors (**11× traffic cut**, matching the **11× kernel speedup**).
- At 8 TB/s, moving 2.15 GB takes **0.27 ms**, so the built-in kernel (0.31 ms) is near the hardware floor. The ~0.4–0.6 ms gap between kernel time and benchmark time is fixed overhead outside the kernels.
- `torch.compile` generates a fused Triton kernel (`triton_poi_fused_add_mul_tanh_0`). Use a built-in when there is one, `torch.compile` for chains of elementwise ops, Triton for a new tiled algorithm, and CUDA only when control over single warps is worth the work: FlashAttention-2 reached 35% of an H100's peak, and [FlashAttention-3](https://arxiv.org/abs/2407.08608) reached up to 75%.

### 5. CUDA vs. Triton & Reading PTX
| Task | CUDA (thread-level) | Triton (block-level) |
| --- | --- | --- |
| Splitting block work across threads | Manual | Compiler |
| HBM memory coalescing | Manual | Compiler |
| Shared-memory placement & sync | Manual | Compiler |
| Grid dimensions, tile sizes, masks | Manual | Manual |

- **Reading generated PTX (`lecture_06.py:318–335`):** Inspecting `kernel.asm["ptx"]` for `triton_gelu` (`BLOCK_SIZE = 1024`) targeting `sm_100a` shows:
  - `.reqntid 128`: the compiler uses 128 physical threads per block (`BLOCK_SIZE` counts *elements*, not threads).
  - Two `ld.global.v4.b32` vector loads per thread: $128 \times 8 = 1{,}024$ elements (**thread coarsening**).
  - `%ctaid.x` (block ID), `%tid.x` (thread ID), `%f*`/`%r*` (virtual FP/int registers), predicated `ld.global.*`/`st.global.*` for masks, and no shared memory (elements are independent).

### 6. Four Triton Kernels + FlashAttention
1. **GeLU (elementwise, `lecture_06.py:338–390`):** 1D grid `triton.cdiv(num_elements, BLOCK_SIZE)` with `BLOCK_SIZE = 1024` (8,192 elements → 8 blocks). Uses mask `offsets < num_elements` and $\tanh(a) = (e^{2a}-1)/(e^{2a}+1)$ since `tl.tanh` is absent.
2. **Fused Row-wise Softmax (`lecture_06.py:393–485`):** 1 block per row (`grid = (M,)`), `BLOCK_SIZE = triton.next_power_of_2(N)`. Pad masked positions with `other=float("-inf")` so they affect neither `tl.max` nor `tl.sum` ($e^{-\infty} = 0$). Cuts HBM transfers from $\approx 8MN$ to $2MN$ (**4×**).
3. **Tiled Row Sum ("baby tiling", `lecture_06.py:488–536`):** When a row exceeds `BLOCK_SIZE` (e.g., 4,096 cols, `BLOCK_SIZE = 1024`), keep 1 block per row, loop over column tiles into a per-lane accumulator (`other=0.0`), and call `tl.sum(acc, axis=0)` once at the end. Worked trace: `[3, 1, 4, 1, 5, 9, 2, 6, 5, 3]` with tile size 4 accumulates `[3,1,4,1] → [8,10,6,7] → [13,13,6,7] → 39`.
4. **Tiled Matmul + Fused ReLU (`lecture_06.py:539–675`):** 2D grid `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))` with `BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32`. Loops over $K$ in chunks of `BLOCK_K`, loads $A$ and $B$ tiles via **stride arithmetic** (`offset = r * stride_r + c * stride_c`), accumulates `tl.dot(a, b)` in fp32, applies fused `tl.maximum(acc, 0.0)` on chip, and stores $C$ once.
   - **1024×1024 fp32 reads:** No reuse = $2MKN \approx 2.1\text{B}$ values (8.6 GB, $O(1)$ intensity); 64×64 tiles = $MKN(1/\text{BLOCK\_N} + 1/\text{BLOCK\_M}) \approx 34\text{M}$ values (134 MB, **64× fewer reads**, 32 KB on-chip tiles across 256 blocks); idealized all-on-chip = $MK + KN \approx 2.1\text{M}$ values (8.4 MB).
5. **FlashAttention (connecting to [Lecture 5](05-gpus.md) & Assignment 2):** One block per query tile, looping over $K, V$ tiles with **online softmax** accumulators $(m, \ell, O)$ rescaled by $e^{m - m'}$ whenever the running max rises, and recomputing score tiles in backward. Keeps extra HBM memory at $O(N)$ instead of $O(N^2)$ with exact output.

---

## Equations & Back-of-the-Envelope Rules

### Register-Limited Occupancy (`lecture_06.py:100–113`)
With $T = 128$ threads/block, $R = 160$ registers/thread, $R_{\text{SM}} = 65{,}536$ registers/SM, warp size 32, max 64 warps/SM:
$$R_{\text{block}} = 128 \times 160 = 20{,}480, \qquad B_{\text{resident}} = \left\lfloor \frac{65{,}536}{20{,}480} \right\rfloor = 3\text{ blocks}$$
$$W_{\text{resident}} = 3 \times \frac{128}{32} = 12\text{ warps} \implies \text{occupancy} = \frac{12}{64} = 18.75\%$$

### Coalesced Warp Transaction
$$32\text{ threads} \times 4\text{ bytes (fp32)} = 128\text{ bytes (1 cache line)}$$

### Softmax HBM Traffic ($M \times N$ matrix)
| Step | Reads | Writes |
| --- | --- | --- |
| Row max | $MN$ | $M$ |
| Subtract max | $MN + M$ | $MN$ |
| `exp` | $MN$ | $MN$ |
| Row sum | $MN$ | $M$ |
| Divide | $MN + M$ | $MN$ |
| **Naive total** | $5MN + 2M$ | $3MN + 2M$ |
| **Fused kernel** | $MN$ | $MN$ |

Total transfers drop from $8MN + 4M \approx 8MN$ to $2MN$ (**~4×**).

### Tiled Matmul HBM Reads ($A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$)
$$\text{reads} = MKN\left(\frac{1}{\texttt{BLOCK\_N}} + \frac{1}{\texttt{BLOCK\_M}}\right)$$
Notice `BLOCK_K` drops out of total HBM reads; it controls on-chip input tile memory, while `BLOCK_M × BLOCK_N` sets the accumulator footprint (16 KB at 64×64 vs. 256 KB at 256×256 in fp32).

### Online Softmax Update (FlashAttention)
$$m' = \max(m, \max S_j), \qquad \ell' = e^{m - m'}\ell + \sum e^{S_j - m'}, \qquad O' = e^{m - m'} O + e^{S_j - m'} V_j$$

---

## Code & Implementation Patterns

Code excerpts from the Spring 2026 course repo are © 2026 Stanford University, used under the MIT License.

### 1. GPU Benchmarking with CUDA Events (`lecture_06.py:180–204`)
```python
def benchmark(run: Callable, num_warmups: int = 1, num_trials: int = 3) -> float:
    for _ in range(num_warmups):
        run()
    torch.cuda.synchronize()
    times = []
    for _ in range(num_trials):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        run()
        end_event.record()
        torch.cuda.synchronize()
        times.append(start_event.elapsed_time(end_event))
    return sum(times) / len(times)
```

### 2. Triton GeLU (`lecture_06.py:362–390`)
```python
@triton.jit
def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    exp = tl.exp(2 * a)
    tanh = (exp - 1) / (exp + 1)
    y = 0.5 * x * (1 + tanh)
    tl.store(y_ptr + offsets, y, mask=mask)
```

### 3. Triton Fused Softmax (`lecture_06.py:463–485`)
```python
@triton.jit
def triton_softmax_kernel(x_ptr, y_ptr, x_row_stride, y_row_stride, num_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    x_ptrs = x_ptr + row_idx * x_row_stride + col_offsets
    x_row = tl.load(x_ptrs, mask=col_offsets < num_cols, other=float("-inf"))
    x_row = x_row - tl.max(x_row, axis=0)
    numerator = tl.exp(x_row)
    y_row = numerator / tl.sum(numerator, axis=0)
    tl.store(y_ptr + row_idx * y_row_stride + col_offsets, y_row, mask=col_offsets < num_cols)
```

### 4. Triton Tiled Row Sum (`lecture_06.py:518–536`)
```python
@triton.jit
def row_sum_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_ptr + row * N + cols, mask=cols < N, other=0.0)
        acc += x
    tl.store(out_ptr + row, tl.sum(acc, axis=0))
```

### 5. Triton Tiled Matmul + Fused ReLU (`lecture_06.py:636–675`)
```python
@triton.jit
def matmul_relu_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rows[:, None] * stride_am + ks[None, :] * stride_ak
    b_ptrs = b_ptr + ks[:, None] * stride_bk + cols[None, :] * stride_bn
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(rows[:, None] < M) & (ks[None, :] + k < K), other=0.0)
        b = tl.load(b_ptrs, mask=(ks[:, None] + k < K) & (cols[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    acc = tl.maximum(acc, 0.0)
    c_ptrs = c_ptr + rows[:, None] * stride_cm + cols[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(rows[:, None] < M) & (cols[None, :] < N))
```

---

## Common Pitfalls, Gotchas & Subtle Facts

- **Timing without `torch.cuda.synchronize()`:** Measures CPU launch queueing rather than GPU execution.
- **Wave vs. warp:** A **warp** is 32 lockstep threads inside one SM; a **wave** is a batch of thread blocks resident across all SMs.
- **Bank conflicts vs. coalescing:** Bank conflicts serialize **SRAM** accesses (fix: spread across banks via swizzling); uncoalesced loads waste **HBM** cache lines (fix: pack consecutive addresses).
- **Wrong padding value (`other`) in masked loads:** Use `0.0` for sums and matmuls, and `float("-inf")` for softmax. Loading `0.0` in softmax adds $e^0 = 1$ per padded lane to the denominator, shrinking all real probabilities when logits are negative.
- **Chasing 100% occupancy:** Higher register use per thread (coarsening, larger tiles) lowers occupancy but often runs faster by increasing on-chip reuse.
- **Debugging flags left on:** `TRITON_INTERPRET=1` and `CUDA_LAUNCH_BLOCKING=1` help debug logic and locate async errors, but distort benchmarks and suppress PTX generation.

---

## Errata in the Official Materials

- [`lecture_06.py:98`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py#L98): The text says "64 threads", while the executed code on line 101 uses `num_threads_per_block = 128`, producing 20,480 registers/block, 3 blocks, 12 warps, and 18.75% occupancy.
- [`lecture_06.py:138`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py#L138): Says "make number of thread blocks divide # SMs"; it is the reverse — the block count should be a **multiple** of `# SMs`.
- [`lecture_06.py:436–439`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py#L436-L439): Naive softmax comments count `5MN + M` reads, omitting the `M` reads of `denominator` in the final division (true count: `5MN + 2M` reads, `3MN + 2M` writes).
- [`lecture_06.py:559`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py#L559): Naive matmul lists `M K N` reads rather than `2 M K N` (dropping the factor of 2 for reading both $A$ and $B$).

---

## Cross-Lecture Connections & Assignments

- **Previous:** [Lecture 5 — GPUs & TPUs](05-gpus.md) (roofline, memory hierarchy, online softmax, FlashAttention); builds on timing and arithmetic-intensity basics in [Lecture 2 — PyTorch & Resource Accounting](02-pytorch-resource-accounting.md).
- **Next:** [Lecture 7 — Parallelism in Code](07-parallelism-in-code.md) (extending synchronization and benchmarking discipline to multi-GPU NCCL collectives) and [Lecture 8 — Parallelism at Scale](08-parallelism-at-scale.md) (ZeRO, FSDP, 3D parallelism).
- **Inference & Serving:** [Lecture 10 — Inference](10-inference.md) (memory-bound decode kernels, KV cache) and [Lecture 18 — Guest: Dan Fu](18-guest-dan-fu-inference-2026.md) (ThunderKittens and persistent decode megakernels).
- **Unit Overview:** [Unit 2 — Systems](../units/02-systems.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 2: Systems](../assignments.md) (benchmarking, Nsight Systems profiling, Triton FlashAttention-2).

---

## Sources & References

- **Lecture:** [`lecture_06.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py) (Spring 2026). Community notes: [narain1](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-06.md). Transcript notes: [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture06).
- **Spring 2025:** [`lecture_06.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_06.py), `gelu.cu`, `lecture_06_mlp.py`. Community notes: [Qihong Ruan](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec06.md).
- **Companion lesson and quiz:** [Lecture 6](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=6)
- **Papers & Docs:** [Triton (Tillet et al. 2019)](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf), [Triton Tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html), [PTX ISA Docs](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), [FlashAttention (Dao et al. 2022)](https://arxiv.org/abs/2205.14135), [FlashAttention-2 (Dao 2023)](https://arxiv.org/abs/2307.08691), [Online Softmax (Milakov & Gimelshein 2018)](https://arxiv.org/abs/1805.02867), [Data Movement Is All You Need (Ivanov et al. 2020)](https://arxiv.org/abs/2007.00072), [Horace He](https://horace.io/brrr_intro.html).

---

## What Changed from 2025

- **Hardware & traces updated to Blackwell B200:** Added B200 specs (148 SMs, 192 GB HBM in the lecture — DGX B200 ships 180 GB, GB200 NVL72 186 GB per GPU — 8 TB/s, TMEM, `sm_100a` PTX, CUTLASS `sm100` kernels) alongside A100 and H100.
- **Expanded low-level mechanics:** Added explicit register-limited occupancy math (128 threads × 160 regs → 18.75%), shared-memory bank conflicts & XOR swizzling, CUDA Events benchmarking (replacing `time.time()`), tiled row sum ("baby tiling"), and a complete tiled matmul with fused ReLU (`64×64×32`).
- **Dropped from main flow:** Inline CUDA C++ compilation (`gelu.cu` via `load_inline`), the standalone `lecture_06_mlp.py` NVTX script, and the uninvoked 2025 L2-swizzled matmul stub (`triton_matmul_main`).
