# Lecture 6: Kernels, Triton

| Field | Value |
| --- | --- |
| **Lecture #** | 6 (`s2025-L06`) |
| **Title** | Kernels, Triton (both editions; the Spring 2026 video title adds "XLA", which the lecture code does not cover) |
| **Unit** | Systems ([Unit 2 Overview](../units/02-systems.md)) |
| **Instructor** | Tatsunori Hashimoto (Spring 2025), Percy Liang (Spring 2026), per the course sites |
| **Editions** | Spring 2025 (2025-04-17, executable `.py` + `gelu.cu`) · Spring 2026 (executable `.py` + video) |
| **Video (Spring 2025)** | https://www.youtube.com/watch?v=E8Mju53VB00 (playlist: `PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_`) |
| **Video (Spring 2026)** | https://www.youtube.com/watch?v=xnDHaNUvHBg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=6 (1:26:41) |

---

## Core Thesis & Big Picture

> "Gap between the programming model (PyTorch, Triton, PTX) and hardware => performance mysteries." — `lecture_06.py:38`

Correctness comes from understanding the **programming model**; performance comes from understanding how that model meets **finite GPU hardware**. Spec sheets are marketing—real performance depends on library versions, hardware, and shapes—so optimization follows an evidence-first loop: **benchmark & profile → change → benchmark & profile again**.

The lecture walks up and down the kernel abstraction stack using **GeLU** (elementwise), **Softmax** (row-wise reduction), and **Matmul** (2D tiled reduction + fusion):
1. Measure accurately (warmup, `torch.cuda.synchronize()`, CUDA events, PyTorch profiler, Nsight/NVTX).
2. Compare 5 ways to write a kernel: manual PyTorch, built-in PyTorch, `torch.compile`, raw CUDA C++ (`load_inline`), and **Triton**.
3. Inspect generated **PTX** assembly to verify thread coarsening, vector loads, and predicated memory ops.

---

## Key Concepts & Mechanics

### 1. Hardware Reference Specs
| Resource | A100 | H100 | B200 |
| --- | ---: | ---: | ---: |
| SMs | 108 | 132 | 148 |
| Registers / SM | 256 KB | 256 KB | 256 KB |
| L1 + Shared Memory / SM | 192 KB (≈164 KB shared) | 256 KB | 256 KB |
| L2 Cache | 40 MB | 50 MB | 96–126 MB |
| HBM Capacity | 80 GB | 80 GB | 192 GB |
| HBM Bandwidth | 2 TB/s | 3.35 TB/s | 8 TB/s |

*(Spring 2025 `lecture_06.py:62-66,81` cites A100: 108 SMs, 80 GB DRAM, 40 MB L2, 192 KB L1/SM, 164 KB shared memory/block.)*

### 2. Benchmarking vs. Profiling
- **Benchmarking** measures end-to-end wall-clock time and scaling (e.g., vs. `dim`, `num_layers`, `batch_size`, `num_steps`). It does **not** explain *where* time is spent.
  - **Warmup first:** skips lazy JIT compilation, autotuning, and cache initialization.
  - **Synchronize:** CUDA launches are asynchronous; without `torch.cuda.synchronize()` (or CUDA Events), you measure CPU dispatch overhead, not GPU execution.
  - **Multiple trials:** average across trials (or inspect percentiles) to absorb variance.
  - **CUDA Events** (Spring 2026): record start/end events on the GPU stream to exclude unrelated CPU overhead.
- **Profiling** (`torch.profiler` with `ProfilerActivity.CPU, ProfilerActivity.CUDA`, or Nsight with `torch.cuda.nvtx.range` as in `lecture_06_mlp.py`) reveals which CUDA kernels actually fire.
  - Reading kernel names reveals library, architecture, dtype, and tile size—e.g. `cutlass_80_simt_sgemm_256x128_8x4_nn_align1` (`lecture_06.py:294`) or Blackwell `cutlass...sm100...f32...64x64x16` ([narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-06.md)).

### 3. Five Ways to Write a Kernel
| Approach | Abstraction Level | You Control | Automated |
| --- | --- | --- | --- |
| **PyTorch eager** (manual) | Python tensor ops | Which ops you call | Op dispatch (one kernel per op) |
| **Built-in op** (`F.gelu`, `F.softmax`) | One library call | Nothing | A pre-written fused kernel |
| **`torch.compile`** | Python → Triton codegen | Graph capture | Fusion + codegen |
| **Triton** | Python, block-level JIT | Grid, `BLOCK_SIZE`, tiles, masks | Coalescing, shared mem, intra-SM scheduling |
| **CUDA / C++ (`load_inline`)** | Thread-level C++ | Threads, shared mem, `__syncthreads()`, everything | Almost nothing |
| *CUTLASS / ThunderKittens* (not among the lecture's five) | C++ templates / tile DSL | GEMM/tile primitives | Tensor-core MMA pipelines |

**CUDA vs. Triton responsibility split (`lecture_06.py:488-493`):**
- Memory coalescing (DRAM transfer): CUDA = **manual** · Triton = **automatic**
- Shared memory management: CUDA = **manual** · Triton = **automatic**
- Scheduling within SMs: CUDA = **manual** · Triton = **automatic**
- Scheduling across SMs (grid): CUDA = **manual** · Triton = **manual**

### 4. Kernel-Level Hardware Effects (Spring 2026 Deep Dive)
- **Register pressure & occupancy:** More registers/thread lowers the number of resident blocks and warps per SM. Low occupancy is not automatically bad (thread coarsening lets each thread handle multiple elements).
- **Shared-memory bank conflicts:** Shared memory has **32 banks × 4 bytes wide**. If distinct addresses requested by threads in a warp map to the same bank (e.g., column read of a row-major 32-column tile), accesses serialize (up to 32-way conflict). Fix: **swizzling** (e.g., XOR row/col mapping). Bank conflicts occur in **SRAM**, not HBM.
- **HBM memory coalescing:** 32 threads loading adjacent 4-byte floats = **128 bytes** = one full DRAM cache-line transaction. Poor coalescing wastes **HBM** transactions.
- **Wave quantization:** Blocks are indivisible scheduling units assigned to SMs in waves. Launching 160 blocks on a 148-SM B200 leaves 136 SMs idle in wave 2 ([narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-06.md)). Rule of thumb (`lecture_06.py:89`): `num_blocks >= 4 * num_SMs` to amortize tail effects.

### 5. Reading Generated PTX Assembly (`lecture_06.py:580-608`)
Triton compiles Python kernels to **PTX** (NVIDIA's intermediate virtual ISA). Inspecting `list(kernel.cache[0].values())[0].asm["ptx"]` reveals:
- `%ctaid.x` (block index), `%tid.x` (thread index), `%f*` (FP registers), `%r*` (int registers).
- Predicated `ld.global.*` / `st.global.*` for masked loads/stores.
- **Thread coarsening:** Even with `BLOCK_SIZE = 1024`, Triton chooses fewer physical threads (e.g., 128 threads × 8 elements/thread via two 4-float vector loads = 1024 elements/block in the Spring 2026 trace, [narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-06.md)).

### 6. Progression of Triton Kernels
1. **Elementwise GeLU:** Independent elements → 1D grid of `cdiv(N, BLOCK_SIZE)` blocks.
2. **Fused Row-wise Softmax:** Rows are independent, columns interact → 1 program per row (`grid = (M,)`), `BLOCK_SIZE = next_power_of_2(N)`. Pad masked lanes with `other=float("-inf")` because $e^{-\infty} = 0$ and $-\infty$ cannot shift the row max.
3. **Tiled Row Sum (Spring 2026 "baby tiling"):** When a row exceeds `BLOCK_SIZE`, keep 1 program per row and loop over column tiles accumulating partial sums in registers before a final `tl.sum`.
4. **Tiled Matmul (+ Fused ReLU in Spring 2026):** 2D grid `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))`, loop over `K` in chunks of `BLOCK_K`, compute `tl.dot(a, b)` into an FP32 accumulator, apply activation (ReLU) *before* the single HBM store.
   - **L2 cache ordering (`lecture_06.py:806-813`):** Grouped block ordering loads **54 blocks** where naive row-major sweep loads **90 blocks**.
   - **Next step (Assignment 2):** Combining 2D tiling with [Lecture 5](05-gpus.md)'s online softmax yields a fused Triton **FlashAttention-2** kernel ($O(N)$ extra memory, backward recomputation in SRAM).

---

## Equations & Back-of-the-Envelope Rules

### Register-Limited Occupancy Worked Example
Given $T = 128$ threads/block, $R = 160$ registers/thread, $R_{\text{SM}} = 65{,}536$ registers/SM, warp size 32, max 64 warps/SM:
$$R_{\text{block}} = 128 \times 160 = 20{,}480$$
$$B_{\text{resident}} = \left\lfloor \frac{65{,}536}{20{,}480} \right\rfloor = 3\text{ blocks}$$
$$W_{\text{resident}} = 3 \times \frac{128}{32} = 12\text{ warps} \implies \text{occupancy} = \frac{12}{64} = 18.75\%$$

### Coalesced Warp Transaction
$$32\text{ threads} \times 4\text{ bytes (FP32)} = 128\text{ bytes (1 cache line)}$$

### Softmax HBM Traffic Accounting (`lecture_06.py:697-718`)
For an $M \times N$ matrix:
- `x_max = x.max(dim=1)[0]`: $MN$ reads, $M$ writes
- `x = x - x_max[:, None]`: $MN + M$ reads, $MN$ writes
- `numerator = torch.exp(x)`: $MN$ reads, $MN$ writes
- `denominator = numerator.sum(dim=1)`: $MN$ reads, $M$ writes
- `y = numerator / denominator[:, None]`: $MN + M$ reads, $MN$ writes
- **Naive total:** $5MN + 2M$ reads, $3MN + 2M$ writes ($\approx 8MN$ total transfers). The lecture code's comments say $5MN + M$; they leave out the $M$ reads of the denominator in the last step.
- **Fused ideal:** $MN$ reads, $MN$ writes ($2MN$ total) $\implies$ **~4× traffic reduction**.

### GeLU Approximation Formula (`gelu.cu:11`, `lecture_06.py:571-574`)
$$\mathrm{GeLU}(x) \approx 0.5x \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right), \qquad \sqrt{\frac{2}{\pi}} \approx 0.79788456$$
Since `tl.tanh` was unavailable in the Triton version used, `lecture_06.py:570-574` computes $\tanh(a) = \frac{e^{2a} - 1}{e^{2a} + 1}$.

### Recorded Benchmarks (`16384 × 16384`)
Spring 2025 ([trace](https://cs336.stanford.edu/spring2025-lectures/?trace=var/traces/lecture_06.json), hardware not stated; GeLU runs vary by a few percent):
| Implementation | GeLU | Softmax |
| --- | ---: | ---: |
| Manual PyTorch | 8.1 ms | 3.7 ms |
| Built-in PyTorch | 1.1 ms | 1.5 ms |
| `torch.compile` | 1.5 ms | 1.4 ms |
| Inline CUDA | 1.8 ms | — |
| Triton (hand-written) | 1.8 ms | 1.9 ms |

The hand-written Triton kernels beat the manual versions by 2–4.5× but trail PyTorch's built-in kernels (note that `gelu.cu` also uses untyped `double` literals and `tanh` rather than `float` literals and `tanhf`, promoting scalar arithmetic to FP64 on the GPU).

Spring 2026 GeLU ([narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-06.md)):
| Implementation | Mean Time |
| --- | ---: |
| Naive PyTorch (`manual_gelu`) | 3.7583 ms |
| Built-in `F.gelu` (fused CUDA) | 0.6670 ms |
| `torch.compile(manual_gelu)` (Triton) | 0.9388 ms |

---

## Code & Implementation Patterns

Code excerpts from the Spring 2025 course repo are © 2025 Stanford University, used under the [MIT License](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/LICENSE).

### 1. CUDA GeLU Kernel (`gelu.cu:5-37`)
```cuda
__global__ void gelu_kernel(float* in, float* out, int num_elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_elements) {
        out[i] = 0.5 * in[i] * (1.0 + tanh(0.79788456 * (in[i] + 0.044715 * in[i] * in[i] * in[i])));
    }
}

torch::Tensor gelu(torch::Tensor x) {
    TORCH_CHECK(x.device().is_cuda());
    TORCH_CHECK(x.is_contiguous());
    torch::Tensor y = torch::empty_like(x);
    int num_elements = x.numel();
    int block_size = 1024;
    int num_blocks = cdiv(num_elements, block_size);
    gelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), y.data_ptr<float>(), num_elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
```

### 2. Triton GeLU Kernel (`lecture_06.py:551-577`)
```python
@triton.jit
def triton_gelu_kernel(x_ptr, y_ptr, num_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    a = 0.79788456 * (x + 0.044715 * x * x * x)
    exp = tl.exp(2 * a)
    tanh = (exp - 1) / (exp + 1)
    y = 0.5 * x * (1 + tanh)
    tl.store(y_ptr + offsets, y, mask=mask)
```

### 3. Triton Fused Softmax Kernel (`lecture_06.py:740-762`)
```python
@triton.jit
def triton_softmax_kernel(x_ptr, y_ptr, x_row_stride, y_row_stride, num_cols, BLOCK_SIZE: tl.constexpr):
    assert num_cols <= BLOCK_SIZE
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    x_ptrs = x_ptr + row_idx * x_row_stride + col_offsets
    x_row = tl.load(x_ptrs, mask=col_offsets < num_cols, other=float("-inf"))
    x_row = x_row - tl.max(x_row, axis=0)
    numerator = tl.exp(x_row)
    denominator = tl.sum(numerator, axis=0)
    y_row = numerator / denominator
    y_ptrs = y_ptr + row_idx * y_row_stride + col_offsets
    tl.store(y_ptrs, y_row, mask=col_offsets < num_cols)
```

### 4. Accurate GPU Benchmarking (`lecture_06.py:234-256`)
```python
def benchmark(description: str, run: Callable, num_warmups: int = 1, num_trials: int = 3):
    for _ in range(num_warmups):
        run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times: list[float] = []
    for trial in range(num_trials):
        start_time = time.time()
        run()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_time = time.time()
        times.append((end_time - start_time) * 1000)
    return mean(times)
```

### 5. NVTX-Annotated Profiling (`lecture_06_mlp.py:50-77`)
Uses `torch.cuda.cudart().cudaProfilerStart()` after 10 warmup steps, wrapping `forward`, `backward`, `optimizer_step`, and each layer in `nvtx.range(...)` for Nsight Systems inspection.

---

## Spring 2025 → Spring 2026 Delta

- **Title:** *Kernels, Triton* on both course sites; the Spring 2026 video title adds "XLA".
- **Hardware specs updated:** Added **B200** alongside A100 and H100 (148 SMs, 192 GB HBM, 8 TB/s HBM BW, `sm_100a` PTX target).
- **Expanded low-level mechanics:** Added explicit **register-pressure occupancy calculation** (18.75% worked example), **shared-memory bank conflicts & swizzling**, **CUDA Events** for timing, **tiled row sum** ("baby tiling"), and **tiled matmul with fused ReLU** (`BLOCK_M=64, BLOCK_N=64, BLOCK_K=32`).
- **Scope:** Spring 2025 executable includes inline `gelu.cu` via `load_inline` and PTX inspection; Spring 2026 shifts focus toward PyTorch and Triton and drops inline CUDA compilation from the main flow (note: `triton_matmul_main()` in Spring 2025 `lecture_06.py:765` is defined but not called from `main()`).

---

## Common Pitfalls, Gotchas & Subtle Facts

- **Wave vs. Warp confusion:** A **warp** is 32 threads executing in lockstep; a **wave** is a batch of thread blocks simultaneously resident across all SMs.
- **Bank conflicts vs. uncoalesced access:** Bank conflicts serialize **shared memory (SRAM)** accesses; uncoalesced accesses waste **HBM/DRAM** cache-line transactions.
- **Forgetting `other=-inf` in masked softmax load:** If padded lanes are loaded as `0.0` instead of `-inf`, each one acts like an extra logit of 0: it enlarges the denominator and can shift the max, so the real probabilities come out too small. Without `other`, masked lanes are undefined.
- **Forgetting `TRITON_INTERPRET=0`:** Triton's Python interpreter mode is great for step-debugging, but orders of magnitude slower for benchmarking and produces no PTX (`lecture_06.py:514,597`).
- **Setting `CUDA_LAUNCH_BLOCKING=1`:** Helpful for locating async CUDA errors (`lecture_06.py:446`), but never leave it on when benchmarking.
- **Note on `triton_matmul_main()`:** Defined in `lecture_06.py:765` in Spring 2025, but not invoked inside `main()` (`lecture_06.py:16-51`), and its `triton_matmul` reference isn't defined in that file.

---

## Cross-Lecture Connections & Assignments

- **Previous:** [Lecture 5 — GPUs](05-gpus.md) (roofline, memory hierarchy, online softmax, FlashAttention theory); builds on timing/arithmetic-intensity basics in [Lecture 2 — PyTorch, Resource Accounting](02-pytorch-resource-accounting.md).
- **Next:** [Lecture 7 — Parallelism (Basics)](07-parallelism-basics.md) (scaling beyond a single GPU) and [Lecture 8 — Parallelism (Implementation)](08-parallelism-implementation.md) (extending sync/benchmarking discipline to multi-GPU NCCL collectives).
- **Inference & Serving:** [Lecture 10 — Inference](10-inference.md) (decode kernel bottlenecks, KV cache) and [Lecture 18 — Guest: Dan Fu (S2026)](18-guest-dan-fu-inference-2026.md) (fused attention kernels & megakernels).
- **Unit Overview:** [Unit 2 — Systems](../units/02-systems.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 2: Systems](../assignments.md) (benchmarking, Nsight/PyTorch profiling, Triton FlashAttention-2).

---

## Sources & References

- **Spring 2025 lecture:** [`lecture_06.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_06.py), [`lecture_06_mlp.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_06_mlp.py), [`lecture_06_utils.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_06_utils.py), [`gelu.cu`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/gelu.cu)
- **Spring 2026 lecture:** [`lecture_06.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec06.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-06.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture06)
- **Companion lesson and quiz:** [Lecture 6](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=6)
- Cited references: [Triton paper (Tillet et al. 2019)](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf), [Triton Fused Softmax Tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html), [PTX ISA Docs](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), [Horace He](https://horace.io/brrr_intro.html).
