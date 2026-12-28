# Lecture 02: PyTorch & Resource Accounting

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 2 |
| **Title** | PyTorch, einops, resource accounting |
| **Unit** | [Unit 1: Basics](../units/01-basics.md) |
| **Instructor** | Percy Liang |
| **Edition** | Spring 2026 |
| **Type** | Executable lecture ([`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_02.py), [trace viewer](https://cs336.stanford.edu/lectures/?trace=lecture_02)) |
| **Video** | https://www.youtube.com/watch?v=kuYAsz7zspQ&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=2 (1:17:25) |
| **Spring 2025 version** | [`lecture_02.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_02.py), [video](https://www.youtube.com/watch?v=msHyYioAyNE) (2025-04-03) |
| **Assignment** | [Assignment 1: Basics](../assignments.md) ([GitHub](https://github.com/stanford-cs336/assignment1-basics)) |

Line numbers below refer to the Spring 2026 `lecture_02.py` unless marked S2025.

---

## 2. Core Thesis & Big Picture

The course asks for the best model you can train with fixed resources. That takes knowing what a computation costs before you run it. Lecture 2 introduces the pieces of a training step (tensors, dtypes, einops, autograd, optimizer, training loop) and prices each one in two currencies:

1. **Memory (bytes):** `numel × element_size`, summed over parameters, gradients, optimizer state and activations.
2. **Compute (FLOPs) and time (s):** matmuls dominate, so a training step costs about $6 \times \text{data points} \times \text{parameters}$. Dividing by peak FLOP/s × **MFU** gives time. **Arithmetic intensity** (the roofline model) says whether a given operation can reach the peak at all.

It ends with two ways to trade compute or time for memory: **gradient accumulation** and **activation checkpointing**.

---

## 3. Key Concepts & Mechanics

### 3.1 Floating-Point Formats & Mixed Precision

| dtype | Exponent / mantissa bits | Bytes | Range and notes | Typical role |
|---|---|---|---|---|
| **fp32** | 8 / 23 | 4 | $\sim 10^{\pm 38}$ | Default; optimizer state; master weights if kept |
| **fp16** | 5 / 10 | 2 | Max 65504, min normal $\approx 6.1\times 10^{-5}$, min subnormal $\approx 6\times 10^{-8}$ | `1e-8` underflows to 0, which can destabilize training |
| **bf16** (Google Brain, 2018) | 8 / 7 | 2 | fp32's range, coarser steps | Parameters, activations, gradients |
| **fp8 E4M3** (2022) | 4 / 3 | 1 | $\pm 448$ | Weights and activations (H100 and later) |
| **fp8 E5M2** (2022) | 5 / 2 | 1 | $\pm 57344$ | Gradients, which need range more than precision |
| **NVFP4** (NVIDIA, 2025) | E2M1 plus scales | ~0.56 | $0, \pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6$, times a scale | Native on Blackwell; inference first, now also pre-training |

- **Mixed precision** in the lecture: bf16 for parameters, activations and gradients, fp32 for optimizer state (lines 154–161). The optimizer state is a running average over many steps, where rounding errors accumulate.
- **Master copy.** Many recipes also keep the parameters in fp32, because a small update can round away when added to a bf16 weight. The lecture's count leaves this out. It takes 12 B/param to 16 B/param (section 4).
- **AMP:** `torch.amp.autocast("cuda", dtype=torch.bfloat16)` casts operations to bf16 where that is safe (matmuls) and leaves others in fp32 (`exp`).
- **NVFP4 scales.** Each block of 16 values shares an fp8 (E4M3) scale, and each tensor has an fp32 scale, so storage is $4 + 8/16 = 4.5$ bits per value. Values in one block can't vary far from each other.
- **NVFP4 in training.** Nemotron 3 Super was pre-trained in NVFP4 on 25T tokens. Most linear layers used it. The last 15% of the network, the attention and latent projections and the embeddings stayed in bf16, and the Mamba output projection used MXFP8 (NVIDIA's technical report).

### 3.2 Tensors & Devices
- Data, parameters, gradients, optimizer state and activations are all tensors. In a Transformer many have rank 4: batch × sequence × heads × dimension per head.
- Tensors start in CPU memory. Move one with `x.to(device)`, or create it on the GPU inside `with torch.device(device):`.

### 3.3 `einops`
Named axes replace positions such as `-2` and `-1` (lines 202–276):
- `einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")`: axes missing from the output are summed. `...` stands for any number of leading axes.
- `reduce(x, "... hidden -> ...", "sum")`: collapse an axis of one tensor (`sum`, `mean`, `max`, `min`).
- `rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)`: split an axis, or merge two with the pattern reversed. No FLOPs.
- **Cost rule:** a two-tensor `einsum` that sums over an axis costs about $2 \times$ the product of the sizes of all distinct axes. The example above with `batch=2, seq1=seq2=3, hidden=4` costs $2 \cdot 2 \cdot 3 \cdot 3 \cdot 4 = 144$ FLOPs.

### 3.4 FLOPs, FLOP/s, MFU
- **FLOPs** are an amount of work. **FLOP/s** (also written FLOPS) is a speed.
- Anchors: GPT-3 took $3.14\times 10^{23}$ FLOPs, GPT-4 is speculated to have taken $2\times 10^{25}$. Eight H100s at peak for two weeks give $9.58\times 10^{21}$ (line 296).
- Dense peaks used in the lecture's code (lines 795–827):

| GPU | fp32 | bf16 / fp16 | Headline bf16 with 2:4 sparsity |
|---|---|---|---|
| A100 | 19.5 TFLOP/s | 312 TFLOP/s | 624 TFLOP/s |
| H100 SXM | 67 TFLOP/s | 989.5 TFLOP/s | 1979 TFLOP/s |
| B200 | 75 TFLOP/s | 2250 TFLOP/s | 4500 TFLOP/s |

- **MFU** $= \text{actual FLOP/s} \,/\, \text{promised FLOP/s}$. The numerator counts only the model's own FLOPs. Communication and overhead add time and no model FLOPs, so they lower it. $\ge 0.5$ is quite good.

### 3.5 Arithmetic Intensity & the Roofline
- Every operation reads inputs from memory, computes, and writes outputs back. If transfer and compute overlap perfectly, time $= \max(\text{bytes}/\text{bandwidth},\ \text{FLOPs}/\text{peak})$.
- **Arithmetic intensity** $= \text{FLOPs}/\text{bytes moved}$ belongs to the workload. **Accelerator intensity** $= \text{peak FLOP/s}/\text{bandwidth}$ belongs to the hardware: $989.5\times 10^{12} / 3.35\times 10^{12} \approx 295.4$ FLOP/byte for an H100 in bf16.
- Below the accelerator intensity an operation is **memory-bound** (elementwise ops, dot products, matrix-vector products, hence token-by-token decoding). Above it, **compute-bound** (large matmuls, hence training and prefill).
- **Roofline:** attainable FLOP/s against arithmetic intensity is a slope that turns flat at the accelerator intensity. This caps MFU:
  $$\text{MFU} \le \min\left(1,\ \frac{\text{arithmetic intensity}}{\text{accelerator intensity}}\right)$$
- Both intensities depend on the dtype. In fp32 the H100's is $67/3.35 = 20$ FLOP/byte.

### 3.6 Gradients & Optimizers
- `loss.backward()` fills `.grad`. For $\frac{1}{2}(x \cdot w - 5)^2$ with $x = (1,2,3)$ and $w = (1,1,1)$, the prediction is 6 and the gradient is $(6-5)\,x = (1,2,3)$.
- Optimizer family and fp32 state per parameter:

| Optimizer | Idea | State |
|---|---|---|
| Momentum | SGD + moving average of gradients | 4 B |
| AdaGrad | SGD, scaled by $1/\sqrt{\sum g^2}$ | 4 B |
| RMSProp | AdaGrad with a moving average of $g^2$ | 4 B |
| Adam / AdamW | RMSProp + momentum | 8 B |

- `optimizer.zero_grad(set_to_none=True)` frees the gradient memory instead of filling it with zeros.

### 3.7 Gradient Accumulation
- Activation memory grows with batch size. Split the batch into micro-batches, call `backward()` on each without zeroing `.grad`, and step once every `batch_size / micro_batch_size` micro-batches.
- The lecture's example ($B=64$, $D=1024$, $L=16$, bf16): $2BDL = 2$ MiB of activations, or 0.5 MiB with micro-batches of 16.
- FLOPs per step don't change, and neither does the update, as long as the losses are scaled right: if each micro-batch loss is a mean, divide it by the number of micro-batches.

### 3.8 Activation Checkpointing
Also called gradient checkpointing or rematerialization. Keep a subset of the activations in the forward pass and recompute the others in the backward pass from the nearest earlier checkpoint. This is unrelated to saving model checkpoints.

| Keep | Activation memory | Recomputation | $L=9$: peak held / layers rerun |
|---|---|---|---|
| Every layer | $O(L)$ | none | 9 / 0 |
| Every $\sqrt{L}$ layers | $O(\sqrt{L})$ | $O(L)$ | 5 / 6 |
| None | $O(1)$ | $O(L^2)$ | 2 / 36 |

- The $L=9$ column is our own count of layer outputs. Checkpointing every third layer keeps h3, h6 and h9 and reruns two layers per segment.
- Recomputation adds at most one forward pass in the $\sqrt{L}$ scheme, so training goes from $6ND$ toward $8ND$ FLOPs.
- **Per block** is the usual choice for Transformers and the lecture's code: keep each block's input, recompute what is inside. Memory is still $O(L)$, with a much smaller constant.

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Tensor memory:**
   $$\text{bytes} = \text{numel} \times \text{element\_size}$$
   One GPT-3 feedforward matrix, `(4 * 12288, 12288)` in fp32, has 603,979,776 values × 4 bytes = 2304 MiB = 2.25 GiB = 2.42 GB (line 132).

2. **Matmul FLOPs:**
   $$\text{FLOPs}(X_{B \times D}\, W_{D \times K}) = 2BDK$$
   One multiply and one add per $(i,j,k)$. With $B=16384$, $D=32768$, $K=8192$: $8.80\times 10^{12}$ FLOPs, at best 8.9 ms on an H100 in bf16 and 131 ms in fp32.

3. **Rule of six.** With $N$ parameters and $D$ data points (tokens):
   - Forward: 1 matmul per weight matrix → $2ND$.
   - Backward: 2 matmuls per weight matrix, $\partial \ell/\partial W = h_{\text{in}}^\top\, \partial \ell/\partial h_{\text{out}}$ and $\partial \ell/\partial h_{\text{in}} = \partial \ell/\partial h_{\text{out}}\, W^\top$ → $4ND$.
   $$C_{\text{train}} \approx 6ND, \qquad C_{\text{infer}} \approx 2N \text{ FLOPs per token}$$
   Derived for MLPs, and a good approximation for Transformers with short contexts.

4. **Training time.** 70B parameters, 15T tokens, 1024 H100s, MFU 0.5 (lines 72–77):
   $$\frac{6 \times 70\times 10^9 \times 15\times 10^{12}}{1024 \times 989.5\times 10^{12} \times 0.5 \times 86400} = \frac{6.3\times 10^{24}}{4.377\times 10^{22}\text{ per day}} \approx 143.9 \text{ days}$$

5. **Largest model, activations ignored** (lines 79–83, 8 × 80 GB):

| AdamW state | Bytes per parameter | Sharded over 8 GPUs | Replicated on each GPU |
|---|---|---|---|
| **bf16 weights and gradients, fp32 moments (the lecture's count)** | $2+2+(4+4) = 12$ | **53.3B** | 6.7B |
| The same plus an fp32 master copy | $2+2+4+(4+4) = 16$ | 40B | 5B |
| All fp32 | $4+4+(4+4) = 16$ | 40B | 5B |

   The lecture divides all 640 GB by 12, which assumes the state is sharded evenly (ZeRO or FSDP, [Lecture 08](08-parallelism-at-scale.md)). Plain data parallelism replicates it.

6. **Arithmetic intensity in bf16** (lines 363–462, against 295.4 FLOP/byte):

| Operation | FLOPs / bytes | FLOP/byte | MFU cap |
|---|---|---|---|
| ReLU, $n = 1024^2$ | $n/4n$ | 0.25 | 0.08% |
| Dot product, $n = 1024^2$ | $(2n-1)/(4n+2)$ | 0.50 | 0.17% |
| Matrix-vector, $n = 1024$ | $n(2n-1)/(2n^2+4n)$ | 1.00 | 0.34% |
| GELU, $n = 1024^2$ (~20 FLOPs each) | $20n/4n$ | 5.0 | 1.7% |
| Matmul, $n = 1024$ | $n^2(2n-1)/6n^2 \approx n/3$ | 341.2 | 100% |

   A square bf16 matmul becomes compute-bound at $n = 887$, and an fp32 one at about $n = 120$.

---

## 5. Code & Implementation Patterns

The first two examples are our own. The lecture's versions are at lines 502–543 and 776–787.

Checking that backward is two matmuls:
```python
import torch
from einops import einsum

B, D_in, D_out = 4, 8, 3
x = torch.randn(B, D_in, requires_grad=True)
w = torch.randn(D_in, D_out, requires_grad=True)
y = einsum(x, w, "batch in, in out -> batch out")
g = torch.randn_like(y)  # pretend gradient arriving from the next layer
y.backward(g)

w_grad = einsum(g, x, "batch out, batch in -> in out")  # 2 * B * D_in * D_out FLOPs
x_grad = einsum(g, w, "batch out, in out -> batch in")  # 2 * B * D_in * D_out FLOPs
torch.testing.assert_close(w.grad, w_grad)
torch.testing.assert_close(x.grad, x_grad)
```

A training step with gradient accumulation and per-block checkpointing:
```python
from torch.utils.checkpoint import checkpoint

def forward(blocks, x):
    for block in blocks:
        # drop the block's inner activations now, recompute them during backward
        x = checkpoint(block, x, use_reentrant=False)
    return x

def train_step(blocks, loss_fn, optimizer, x, y, micro_batch_size):
    xs, ys = x.split(micro_batch_size), y.split(micro_batch_size)
    for xb, yb in zip(xs, ys):  # assumes equal-sized micro-batches
        loss = loss_fn(forward(blocks, xb), yb) / len(xs)  # the mean over the whole batch
        loss.backward()                                    # adds into .grad
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
```

Timing a GPU operation (the lecture's `benchmark`, lines 830–848, condensed; © Stanford University):
```python
def benchmark(func, num_trials=5):
    torch.cuda.synchronize()      # wait for earlier work
    def run():
        func()
        torch.cuda.synchronize()  # wait for this work
    return timeit.timeit(run, number=num_trials) / num_trials
```

---

## 6. Worked Example: One Training Step

The lecture's toy network (lines 602–650): $L=3$ blocks, each a $D \times D$ weight and a ReLU, with $D=4$, $B=2$, trained with AdaGrad. It has $D^2 L = 48$ parameters.

| Item | Formula | Amount |
|---|---|---|
| Parameters (bf16) | $2 \times 48$ | 96 B |
| Gradients (bf16) | $2 \times 48$ | 96 B |
| Optimizer state (fp32) | $4 \times 48$ | 192 B |
| Activations (bf16) | $2 \times BDL = 2 \times 24$ | 48 B |
| **Total memory** | | **432 B** |
| **Compute** | $6 \times B \times 48$ | **576 FLOPs** |

With Adam the state is 384 B and the total 624 B. In a Transformer the same four items appear, but the activations grow with $B$ times sequence length and are often the largest one. Assignment 1 asks for that count.

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Sparse and dense peaks:** NVIDIA's 1979 TFLOP/s for the H100 assumes 2:4 sparsity. Dividing by it instead of 989.5 halves your reported MFU.
2. **CUDA is asynchronous:** without `torch.cuda.synchronize()` before and after, you time the launch of the kernel and not the work.
3. **$6ND$ is a first-order estimate.** For Transformers it leaves out the attention products that grow with context length ($QK^\top$ and softmax · $V$), norms and recomputation, so it usually runs low. It isn't a strict bound: $N$ also includes the input embedding, a lookup that needs no matmul.
4. **An fp32 master copy cancels the state savings.** $2+2+4+8$ is the same 16 B/param as all-fp32 Adam. What remains is faster matmuls (about 15× the fp32 peak on an H100) and half-size activations.
5. **ReLU isn't faster than GELU in isolation.** Both are memory-bound and move the same bytes, so they take the same time.
6. **The MFU formula is a ceiling.** The lecture writes MFU $= \min(1, \cdot)$. Real kernels, launch overhead and communication land below it.
7. **Unscaled accumulation:** summing mean losses over $k$ micro-batches without dividing by $k$ gives a gradient $k$ times too large.
8. **Accumulation doesn't shrink parameters, gradients or optimizer state.** It only shrinks activations. If the 12 B/param alone doesn't fit, you need sharding.

---

## 8. Cross-Lecture Connections & Assignments

- **Prev:** [Lecture 01: Overview, Tokenization](01-overview-tokenization.md).
- **Next:** [Lecture 03: Architectures, Hyperparameters](03-architectures-hyperparameters.md) uses "FLOPs aren't runtime" to explain RMSNorm, dropped biases and multi-query attention.
- **Systems:** [Lecture 05: GPUs and TPUs](05-gpus.md) (memory hierarchy, roofline), [Lecture 06: Kernels](06-kernels-triton.md) (fusing memory-bound operations), [Lecture 08: Parallelism at Scale](08-parallelism-at-scale.md) (ZeRO and FSDP shard the AdamW state), [Lecture 10: Inference](10-inference.md) (prefill is compute-bound, decoding is memory-bound).
- **Scaling laws:** [Lecture 09](09-scaling-laws-basics.md) and [Lecture 11](11-scaling-laws-details.md) decide how to split a $6ND$ budget between $N$ and $D$.
- **Unit synthesis:** [Unit 1: Basics](../units/01-basics.md).
- **Maps and references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 1 (Basics)](../assignments.md) asks for the FLOP and memory accounting of a Transformer.

---

## 9. Errata in the Official Materials

- [`lecture_02.py:132`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_02.py#L132): the comment says 2.3 GB, but `2304 * 1024 * 1024` bytes is 2.25 GiB, or 2.42 GB in decimal units. S2025 has the same comment.
- [`lecture_02.py:813`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_02.py#L813): the H100 fp32 peak is 67.5 TFLOP/s in the code and 67 on NVIDIA's data sheet.
- [`lecture_02.py:743–747`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_02.py#L743-L747): the formula counts 2 bytes per activation (bf16), but the demo creates its input and model in the default fp32, so each activation there takes 4 bytes.
- S2025 [`lecture_02.py:415`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_02.py#L415): the "8 H100s for 2 weeks" total leaves out a factor of 2 and gives one week, $4.79\times 10^{21}$ FLOPs. The Spring 2026 script has the correct $9.58\times 10^{21}$.

---

## 10. Sources & References

- **Lecture:** [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_02.py), Spring 2026. Transcript: [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture02). Community notes: [narain1](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-02.md).
- **Spring 2025:** [`lecture_02.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_02.py). Community notes: [Qihong Ruan](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec02.md).
- **Companion lesson and quiz:** [Lecture 2](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=2)
- **Precision:** Micikevicius et al. 2017, mixed precision ([arXiv:1710.03740](https://arxiv.org/abs/1710.03740)); Micikevicius et al. 2022, FP8 ([arXiv:2209.05433](https://arxiv.org/abs/2209.05433)); [NVIDIA on NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/); [Nemotron 3 Super technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf).
- **Compute and memory:** [einops tutorial](https://einops.rocks/1-einops-basics/); [How to Scale Your Model, roofline chapter](https://jax-ml.github.io/scaling-book/roofline/); Chen et al. 2016, sublinear memory cost ([arXiv:1604.06174](https://arxiv.org/abs/1604.06174)); Rajbhandari et al. 2019, ZeRO ([arXiv:1910.02054](https://arxiv.org/abs/1910.02054)); Duchi et al. 2011, [AdaGrad](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf); EleutherAI, [Transformer Math 101](https://blog.eleuther.ai/transformer-math/); Casson, [Transformer FLOPs](https://www.adamcasson.com/posts/transformer-flops).

---

## 11. What Changed from 2025

- **Added:** arithmetic intensity and the roofline, gradient accumulation, activation checkpointing down to $O(\sqrt{L})$, NVFP4, and a check of the backward pass with `einsum`.
- **Dropped:** tensor storage, strides and views, `jaxtyping`, data loading with `memmap` and pinned memory, random seeds, and saving model checkpoints.
- **AdamW estimate:** 16 B/param and 40B parameters became 12 B/param and 53.3B, because the fp32 master copy is no longer counted.
- **Fixed:** the two-week FLOP total (section 9).
