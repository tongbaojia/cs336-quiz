# Lecture 02: PyTorch, Resource Accounting

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 2 (`s2025-L02`) |
| **Title** | PyTorch, resource accounting (Spring 2026: *PyTorch, einops, Resource Accounting*) |
| **Unit** | Unit 1: Basics |
| **Instructor** | Percy Liang |
| **Date (Spring 2025)** | 2025-04-03 |
| **Type** | Executable lecture (`lecture_02.py`) |
| **Editions** | Spring 2025 (2nd offering), Spring 2026 (3rd offering) |
| **Spring 2025 Video** | https://www.youtube.com/watch?v=msHyYioAyNE |
| **Spring 2026 Video** | https://www.youtube.com/watch?v=kuYAsz7zspQ&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=2 (1:17:25) |
| **Spring 2025 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_ |
| **Spring 2026 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignment** | Assignment 1: Basics ([GitHub](https://github.com/stanford-cs336/assignment1-basics/tree/spring2025)) |

---

## 2. Core Thesis & Big Picture

Lecture 2 builds PyTorch's core training primitives — tensors, dtypes, storage views, `einops`, autograd, optimizers, training loops, checkpointing, and mixed precision — under one discipline: **resource accounting**.

Two hard budgets govern every downstream design choice:
1. **Memory (bytes / GB):** `numel × element_size` across parameters, gradients, optimizer states, and activations.
2. **Compute (FLOPs) & Wall-Clock Time (s):** dominated by matrix multiplications (`6ND`), converted to runtime via dense peak FLOP/s and **MFU**, and separated into compute-bound vs. memory-bound regimes via **roofline arithmetic intensity** (explicitly added in Spring 2026).

---

## 3. Key Concepts & Mechanics

### 3.1 Floating-Point Formats & Mixed Precision
| dtype | Exponent / Mantissa bits | Bytes | Range / Notes | Typical Role |
|---|---|---|---|---|
| **fp32** (`float32`) | 8 / 23 | 4 | $\sim 10^{\pm 38}$ | Default; master weights, optimizer states (`m`, `v`) |
| **fp16** (`float16`) | 5 / 10 | 2 | Min normal $\approx 6.1\times 10^{-5}$, min subnormal $\approx 6\times 10^{-8}$, max `65504` | Underflows (`torch.tensor([1e-8], dtype=torch.float16) == 0`) → instability |
| **bf16** (`bfloat16`) | 8 / 7 | 2 | Same range as fp32 ($\sim 10^{\pm 38}$), coarser precision | Training default (`1e-8` does **not** underflow) |
| **fp8 E4M3** | 4 / 3 | 1 | `[-448, 448]` | Weights / activations GEMMs (H100+ native) |
| **fp8 E5M2** | 5 / 2 | 1 | `[-57344, 57344]` | Gradients (wider dynamic range) |
| **nvfp4** *(S2026)* | 4 bits (E2M1) + FP8 block scale | 0.5 (+ scale) | Values `{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}` with per-16-element block scale | Next-gen low-precision training (e.g., Nemotron 3 Super) |

- **Mixed precision:** keep fast bf16 (or fp8) for forward/backward matmuls and activations, while keeping fp32 for optimizer states (and typically an fp32 master copy of parameters to prevent small updates from rounding away in bf16). Note: adding an fp32 master copy alongside bf16 params+grads+fp32 Adam moments gives `2 + 2 + 4 + (4 + 4) = 16 bytes/param`—the **same** steady-state footprint as naive fp32 Adam (`4 + 4 + 4 + 4 = 16 bytes/param`). Its benefit is **throughput** (bf16 peak FLOP/s is ~15× the fp32 peak on H100) and activations at half the fp32 size, *not* reduced weight+optimizer memory.

### 3.2 Tensor Storage, Strides, Views vs. Copies
- A PyTorch tensor is a pointer into a flat 1-D allocated buffer (`untyped_storage()`) plus metadata (`size`, `stride`).
- For a 2-D row-major matrix of width 4: `stride(0) == 4`, `stride(1) == 1`; element `(r, c)` sits at flat offset `r * stride(0) + c * stride(1)`.
- **Views are free** (slicing, `view`, `transpose`): they share the same underlying storage, so mutating `x` mutates `y`.
- `transpose` produces a **non-contiguous** view; calling `.view(...)` on it raises `RuntimeError` until `.contiguous()` is called—which **allocates and copies** data (costing both memory and compute/bandwidth).

### 3.3 `einops` and `jaxtyping`
- `jaxtyping` (`Float[torch.Tensor, "batch seq heads hidden"]`): documentation-only shape annotations in S2025 `lecture_02.py`.
- `einops`: replaces error-prone integer axis indices with named dimensions:
  - `einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")` (omitted output axes are summed)
  - `reduce(x, "... hidden -> ...", "sum")`
  - `rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)`

### 3.4 FLOPs, FLOP/s, MFU, and Roofline Analysis
- **FLOPs** = floating-point operations (total work). **FLOP/s** (sometimes written FLOPS) = operations per second (hardware rate).
- Anchor numbers cited in `lecture_02.py`: GPT-3 ≈ `3.14e23` FLOPs; GPT-4 speculated ≈ `2e25` FLOPs; (revoked) US executive order reporting threshold = `1e26` FLOPs.
- Peak specs in `lecture_02.py`:
  - **A100 (SXM):** `19.5e12` FLOP/s (fp32), `312e12` FLOP/s (bf16/fp16 **dense**; `624` TFLOP/s with 2:4 sparsity).
  - **H100 (SXM):** `67.5e12` FLOP/s (fp32, as written in `lecture_02.py:943`; NVIDIA's spec sheet says `67`), `1979e12 / 2 = 989.5e12` FLOP/s (bf16/fp16 **dense**; `1979` TFLOP/s is 2:4 **sparse**), HBM3 bandwidth `3.35e12` bytes/s (S2026 `lecture_02.py:351`).
- **Arithmetic intensity** $= \text{FLOPs} / \text{bytes transferred}$. Compare against **accelerator intensity** $= \text{peak FLOP/s} / \text{bandwidth}$ (`989.5e12 / 3.35e12 ≈ 295.4 FLOP/byte` for H100 bf16 dense):
  - **Memory-bound** if arithmetic intensity < accelerator intensity (ReLU, GeLU, dot product, matrix-vector product → decode!).
  - **Compute-bound** if arithmetic intensity > accelerator intensity (large matrix-matrix multiplications → training & prefill!).
- **MFU** $= \frac{\text{actual FLOP/s}}{\text{promised peak FLOP/s}}$ where “actual” counts only the model's FLOPs per second of wall-clock time. Communication and overhead add time but no model FLOPs, so they lower MFU. $\ge 0.5$ is considered very good.

### 3.5 Memory-Saving Techniques *(Explicitly added in Spring 2026)*
- **Gradient accumulation:** run multiple micro-batches of size `micro_batch_size`, accumulate `.grad`, step/zero only every `B / micro_batch_size` micro-batches. Preserves global-batch optimization semantics while shrinking peak activation memory proportionally.
- **Activation checkpointing (rematerialization):** store activations only at a subset of layers during forward and recompute missing ones during backward. Checkpointing every $\sqrt{L}$ layers yields $O(\sqrt{L})$ activation memory and $O(L)$ recomputation ($\approx 1$ extra forward pass, shifting training FLOPs from $6ND \to 8ND$; vs. $O(L)$ memory / no recompute when storing all, or $O(1)$ memory / $O(L^2)$ compute when storing none). Standard LLM block-level checkpointing saves each block's input and recomputes intra-block intermediates, also pushing compute toward $8ND$.

### 3.6 Training Loop, Data Loading, Optimizers & Checkpointing
- **Randomness:** seed `torch.manual_seed`, `np.random.seed`, and `random.seed`.
- **Data loading:** serialize token IDs as binary arrays, load lazily via `np.memmap` (essential since corpora like LLaMA are 2.8 TB). Use `x.pin_memory().to(device, non_blocking=True)` to overlap CPU→GPU transfers with GPU compute.
- **Optimizer hierarchy:**
  - `momentum` = SGD + EMA of gradient
  - `AdaGrad` = SGD + scaling by $\sqrt{\sum g_i^2}$ (`4 B/param` state in fp32)
  - `RMSProp` = AdaGrad + EMA of $g_i^2$
  - `Adam` = RMSProp + momentum (`8 B/param` state in fp32 for `m, v`); `AdamW` decouples weight decay from the adaptive gradient step with identical `8 B/param` state (typical LLM defaults in Assignment 1 / pretraining: $\beta_1 = 0.9, \beta_2 = 0.95, \epsilon = 10^{-8}, \lambda = 0.1$).
- Always call `optimizer.zero_grad(set_to_none=True)` to release gradient memory.
- **Checkpointing:** periodically `torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)` because long runs will crash.

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Tensor memory:**
   $$\text{bytes} = \text{numel} \times \text{element\_size}$$
   - Worked example (`lecture_02.py:123`): One GPT-3 FFN matrix `(4 * 12288, 12288)` in fp32 has `603,979,776` elements × `4` bytes = `2,415,919,104` bytes = **2304 MiB** (= 2.25 GiB, ~2.42 GB decimal).

2. **Matrix multiplication FLOPs:**
   $$\text{FLOPs}(A_{m \times k} B_{k \times n}) = 2 m n k$$
   (One multiply + one add per `(i, j, k)` triple. Elementwise ops are $O(mn)$ and negligible for large matrices.)

3. **The `6ND` training compute law:**
   - Forward pass: 1 matmul per weight → $2 N D$ FLOPs
   - Backward pass: 2 matmuls per weight ($\partial L/\partial W = h_{\text{in}}^\top \nabla h_{\text{out}}$ and $\partial L/\partial h_{\text{in}} = \nabla h_{\text{out}} W^\top$) → $4 N D$ FLOPs
   - Total training:
     $$C_{\text{train}} \approx 6 N D \quad \text{FLOPs}, \qquad C_{\text{infer}} \approx 2 N \text{ FLOPs/token}$$
   - *Worked example (`lecture_02.py:72–76`):* Training a **70B** model on **15T** tokens on **1024 H100s** at **MFU = 0.5**:
     - Total FLOPs = $6 \times 70\times 10^9 \times 15\times 10^{12} = 6.30 \times 10^{24}$
     - H100 bf16 dense = `989.5 TFLOP/s` (`1979e12 / 2`)
     - Cluster throughput = $1024 \times 989.5\times 10^{12} \times 0.5 = 5.066 \times 10^{17}$ FLOP/s = $4.3772 \times 10^{22}$ FLOP/day
     - Wall-clock time = $6.30 \times 10^{24} / 4.3772 \times 10^{22} = \mathbf{143.93\text{ days}}$ (~144 days).

4. **Training parameter/optimizer memory ceiling (no activations):**
   - Naive fp32 AdamW (or mixed precision with fp32 master copy): `16 bytes/param`
   - 8× H100 (80 GB each = 640 GB):
     $$640 \times 10^9 / 16 = \mathbf{40\text{B parameters}}$$
   - This assumes the state is sharded evenly across the 8 GPUs (ZeRO/FSDP). Plain data parallelism replicates it, so the limit is $80 \times 10^9 / 16 = 5\text{B}$.
   - *(S2026 napkin math omits fp32 master copy: `2 + 2 + 4 + 4 = 12 B/param` → `53.33B` upper bound.)*

5. **Concrete bf16 arithmetic intensities (`n = 1024`, H100 bf16 accel. intensity ≈ `295.37 FLOP/byte`):**
   - ReLU: $n / (4n) = \mathbf{0.25}$ FLOP/byte → memory-bound
   - GeLU (~20n FLOPs): $20n / (4n) = \mathbf{5.0}$ FLOP/byte → memory-bound
   - Dot product ($n = 1024^2$): $(2n-1)/(4n+2) \approx \mathbf{0.50}$ FLOP/byte → memory-bound
   - Matrix-vector ($n = 1024$): $n(2n-1)/(2n^2 + 4n) \approx \mathbf{1.00}$ FLOP/byte → memory-bound
   - Matrix-matrix ($n = 1024$): $n^2(2n-1)/(6n^2) \approx \mathbf{341.17}$ FLOP/byte → **compute-bound** (square bf16 matmul crosses the H100 ridge of `295.4` at $n \approx 3 \times 295.4 \approx 886$)

---

## 5. Code & Implementation Patterns

Code excerpts from the Spring 2025 course repo are © 2025 Stanford University, used under the [MIT License](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/LICENSE).

**Source:** [`lecture_02.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_02.py) (Spring 2025) & [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_02.py) (Spring 2026)

Non-contiguous view error & fix (`S2025 lines 261–272`):
```python
x = torch.tensor([[1., 2, 3], [4, 5, 6]])
y = x.transpose(1, 0)
assert not y.is_contiguous()
# y.view(2, 3) -> RuntimeError: view size is not compatible with input tensor's size and stride
y = x.transpose(1, 0).contiguous().view(2, 3)  # allocates & copies
```

Checking the backward FLOPs of one linear layer (our own example; the lecture's version is at S2026 `lecture_02.py:537–543`):
```python
import torch

B, D_in, D_out = 4, 8, 3
x = torch.randn(B, D_in, requires_grad=True)
w = torch.randn(D_in, D_out, requires_grad=True)
y = x @ w
g = torch.randn_like(y)  # pretend gradient arriving from the next layer
y.backward(g)

torch.testing.assert_close(w.grad, x.T @ g)  # 2 * B * D_in * D_out FLOPs
torch.testing.assert_close(x.grad, g @ w.T)  # 2 * B * D_in * D_out FLOPs
# backward = 2 matmuls, forward = 1, so backward costs twice the forward pass
```

GPU timing with explicit CUDA synchronization (`S2025 lines 955–974`):
```python
def time_matmul(a: torch.Tensor, b: torch.Tensor) -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    def run():
        a @ b
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    num_trials = 5
    return timeit.timeit(run, number=num_trials) / num_trials
```

Activation checkpointing (our own example; the lecture's version is at S2026 `lecture_02.py:776–787`):
```python
from torch.utils.checkpoint import checkpoint

def forward(blocks, x, remat=True):
    for block in blocks:
        # remat: drop the block's activations now, recompute them during backward
        x = checkpoint(block, x, use_reentrant=False) if remat else block(x)
    return x
```

---

## 6. Spring 2025 → Spring 2026 Delta

| Area | Spring 2025 (`lecture_02.py`) | Spring 2026 (`lecture_02.py`) |
|---|---|---|
| **Major new topics** | Storage/views/slicing, data loading (`memmap` + pinned memory), checkpointing, reproducibility seeds | **Roofline & arithmetic intensity** (ReLU, GeLU, dot, mat-vec, matmul), **gradient accumulation**, **activation checkpointing** ($O(\sqrt{L})$), **nvfp4** (4-bit floating point) |
| **8×H100 AdamW napkin math** | `4 + 4 + (4 + 4) = 16 B/param` → **40B params** (explicitly notes mixed precision still 16 B/param with fp32 master) | `2 + 2 + (4 + 4) = 12 B/param` → **53.3B params** (omits fp32 master copy in napkin calculation) |
| **Bug fix in 8 H100s × 2 weeks** | Line 415 omits `* 2`: `8 * (60*60*24*7) * h100` (computes **1 week**: `4.79e21` FLOPs) | Line 296 fixes it: `8 * 2 * (60*60*24*7) * h100` (**2 weeks**: `9.58e21` FLOPs) |
| **Autograd proof** | Manual prose index formulas | Verified with `einops.einsum` + `torch.allclose` assertions |
| **DeepSeek reference** | — | Links DeepSeek-V3.2 `model.safetensors.index.json` and Nemotron 3 Super (NVFP4) |
| **Removed from L02** | `tensor_storage`, `tensor_slicing`, `jaxtyping_basics`, `data_loading`, `note_about_randomness`, `checkpointing` | Streamlined to prioritize resource accounting and roofline concepts |

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **H100 sparse vs. dense peak FLOP/s:** NVIDIA headlines `1979 TFLOP/s` bf16, which is **2:4 structured sparsity**. Dense peak is half: **`989.5 TFLOP/s`**. Using the wrong denominator cuts your reported MFU in half.
2. **CUDA is asynchronous:** Timing GPU ops without `torch.cuda.synchronize()` before and after measures *kernel launch latency*, not execution time.
3. **`6ND` is a first-order estimate that usually runs low for Transformers:** It omits quadratic attention FLOPs ($QK^\top$, softmax·$V$), norms, and activation recomputation (full checkpointing pushes effective cost toward `8ND`). It is not a strict bound: $N$ includes the input embedding, which is a lookup and costs no matmul.
4. **Mixed precision doesn't shrink steady-state optimizer+weight memory:** With an fp32 master copy, it's still `16 B/param`. bf16 does halve activations. Sharding (ZeRO/FSDP) reduces the per-GPU state, and activation checkpointing reduces activations further.
5. **Bug in S2025 `train()` helper (`lecture_02.py:854–858`):** The function accepts `num_layers` and `lr`, then hardcodes `num_layers=0` and `lr=0.01`.
6. **ReLU isn't faster than GeLU in isolation:** Both are severely memory-bound (`0.25` vs `5.0` FLOP/byte on H100 bf16); bandwidth dominates, not FLOPs.

---

## 8. Cross-Lecture Connections & Assignments

- **Prev:** [Lecture 01: Overview, Tokenization](01-overview-tokenization.md).
- **Next:** [Lecture 03: Architectures, Hyperparameters](03-architectures-hyperparameters.md) applies the "FLOPs ≠ runtime" insight directly to RMSNorm, bias removal, and KV-cache-bound decoding (GQA/MQA).
- **Downstream Across Units:** [Lecture 05: GPUs](05-gpus.md) (hardware memory hierarchy & roofline), [Lecture 07: Parallelism (Basics)](07-parallelism-basics.md) (ZeRO/FSDP sharding the 16 B/param AdamW ceiling & activation checkpointing), [Lecture 09: Scaling Laws (Basics)](09-scaling-laws-basics.md) & [Lecture 11: Scaling Laws (Details)](11-scaling-laws-details.md) (allocating `6ND` budgets across $N, D$ and batch size), and [Lecture 10: Inference](10-inference.md) ($2N$/token & bf16 arithmetic intensity separating prefill from decode).
- **Unit Synthesis:** [Unit 1: Basics](../units/01-basics.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 1 (Basics)](../assignments.md) explicitly asks you to do Transformer FLOP and memory accounting.

---

## 9. Errata in the Official Materials

- S2025 [`lecture_02.py:415`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_02.py#L415): the "8 H100s for 2 weeks" total omits a `* 2`, so it computes one week (`4.79e21` FLOPs). The S2026 script has the correct `9.58e21`.
- S2025 [`lecture_02.py:123`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_02.py#L123): the comment says 2.3 GB, but `2304 * 1024 * 1024` bytes is 2.25 GiB, or 2.42 GB in decimal units.

---

## 10. Sources & References

- **Spring 2025 lecture:** [`lecture_02.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_02.py)
- **Spring 2026 lecture:** [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_02.py)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec02.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-02.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture02)
- **Companion lesson and quiz:** [Lecture 2](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=2)
- Key papers cited: Micikevicius et al. 2017 (`arxiv:1710.03740`), Micikevicius et al. 2022 (`arxiv:2209.05433`), Rajbhandari et al. 2019 (ZeRO, `arxiv:1910.02054`), Casson 2023 (*Transformer FLOPs*), Rees (*Transformer Memory*), *How to Scale Your Model* (JAX scaling book, Roofline chapter).
