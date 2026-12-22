# Lecture 7: Parallelism (Basics) *(Spring 2026: Parallelism I — Executable)*

| Field | Value |
| --- | --- |
| **Lecture #** | 7 (`s2025-L07`) |
| **Title** | Parallelism (Basics) (Spring 2025) / Parallelism I (Spring 2026) |
| **Unit** | Systems ([Unit 2 Overview](../units/02-systems.md)) |
| **Instructor** | Tatsunori Hashimoto (Spring 2025 slides) · Percy Liang / Tatsu Hashimoto (Spring 2026 executable) |
| **Editions** | Spring 2025 (2025-04-22, slides) · Spring 2026 (executable `.py` + stdout + video) |
| **Video (Spring 2025)** | https://www.youtube.com/watch?v=l1RJcDjzK8M (playlist: `PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_`) |
| **Video (Spring 2026)** | https://www.youtube.com/watch?v=SzpOcwdIL0Y&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=7 (1:21:03) |

> **Important Edition Swap (Spring 2025 ↔ Spring 2026):**
> In **Spring 2025**, Lecture 7 was the **slides/theory** lecture (collectives, ZeRO 1–3/FSDP, PP/TP/SP, 3D parallelism, frontier configs) and Lecture 8 was the **executable** PyTorch distributed walkthrough (`lecture_08.py`).
> In **Spring 2026**, the order **swapped**: Lecture 7 (*Parallelism I*) is the **executable** walkthrough ([`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py)), and Lecture 8 (*Parallelism II*) is the **slides/theory** lecture (`lecture_08.pdf`). This page covers **Spring 2025 L07 (theory/basics)** while cross-referencing the **Spring 2026 executable swap** cleanly (see [Lecture 8](08-parallelism-implementation.md) for full executable code).

---

## Core Thesis & Big Picture

The useful unit of compute for frontier LLMs is no longer a single GPU—it is **the datacenter**. Single-GPU scaling hits both a **compute wall** and a **memory wall** (a single 80 GB H100 cannot hold the weights, gradients, and optimizer states of a 70B+ model).

What we want from multi-machine scaling:
1. **Linear memory scaling** (max model size grows linearly with # GPUs).
2. **Linear compute scaling** (aggregate FLOP/s grows linearly with # GPUs).
3. Expressible through a handful of **collective communication primitives**.

Every parallelism strategy is a different tradeoff among **memory, bandwidth, and batch size**—governed by the steep bandwidth cliff between intra-node links (**NVLink/NVSwitch**) and inter-node links (**InfiniBand/Ethernet**).

---

## Key Concepts & Mechanics

### 1. Networking & Topology
- **Intra-node:** High-speed GPU-to-GPU links bypassing the CPU (NVLink / NVSwitch; TPU v* toroidal mesh).
- **Inter-node:** Slower network links across machines (InfiniBand, RoCE, Ethernet).
- **TPU vs. GPU topology ([Lecture 7 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf), [narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-08.md)):**
  - **TPUs:** **Toroidal mesh** (fixed-degree nearest-neighbor grid wrapping around); economical and great for structured collectives/rings.
  - **GPUs:** **Switched all-to-all / fat-tree** (NVSwitch up to ~256 endpoints in Spring 2025 slides; GB200/GB300 NVL72 puts 72 GPUs in one NVLink domain in Spring 2026); sharp bandwidth cliff at node boundaries.

### 2. Collective Communication Primitives
- **World size ($N$ or $p$):** Total number of ranks/devices. **Rank:** Device ID ($0 \dots p-1$).
- **Foundations:** `Broadcast` (1 → all), `Scatter` (1 → split to all), `Gather` (all → 1), `Reduce` (associative op like sum/min/max → 1).
- **Training workhorses:** `All-gather` (every rank gets full concat), `Reduce-scatter` (reduce across ranks, each rank keeps 1 shard), `All-reduce` (reduce across ranks, every rank gets full result).
- **MoE routing:** `All-to-all` (each rank sends distinct data to every other rank; balanced splits resemble a distributed transpose).
- **Fundamental identity:**
  $$\mathrm{AllReduce}(x) = \mathrm{AllGather}\!\big(\mathrm{ReduceScatter}(x)\big)$$
  In the bandwidth-limited regime, this two-phase decomposition is **optimal**—it lets ZeRO/FSDP keep state sharded without increasing total bytes transferred.

### 3. Naive Data Parallelism & the 16 Bytes/Param Memory Tax
Each rank holds a full copy of the model, processes $B/M$ examples, and all-reduces gradients once per step.
- **Mixed-precision Adam memory ([Lecture 7 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf)):**
  - 2 bytes — BF16/FP16 parameters
  - 2 bytes — BF16/FP16 gradients
  - 4 bytes — FP32 master weights
  - 4 (or 2) bytes — Adam 1st moment ($m$)
  - 4 (or 2) bytes — Adam 2nd moment ($v$)
  - **Total: 16 bytes/param** (~5 copies of weights!)
- **Compute:** scales linearly if $B$ is large enough (but diminishing returns past critical batch size, and requires $\#\text{machines} \le B$).
- **Memory:** **zero scaling**—every GPU stores the full model, gradients, and optimizer state.

### 4. ZeRO Stages 1–3 (FSDP)
| Strategy | Sharded Across $D$ Ranks | Static Memory / Param | Comm Volume | Key Note |
| --- | --- | --- | --- | --- |
| **DDP** | Nothing | $4 + K$ (i.e. $P+G+O$) | $2\times$ #params | 1 `all_reduce` |
| **ZeRO-1** | Optimizer state ($O$) | $4 + K/D$ | $2\times$ #params | **Free** memory win (`RS` grads + `AG` params) |
| **ZeRO-2** | Optimizer state + grads ($O, G$) | $2 + (2+K)/D$ | $2\times$ #params | Incremental layerwise `RS` during backward + free |
| **ZeRO-3 / FSDP** | Everything ($P, G, O$) | $(4 + K)/D$ | $3\times$ #params | 2 `AG` (fwd + bwd) + 1 `RS` (grads); prefetched & overlapped |

*Important:* **ZeRO-3 / FSDP does NOT reduce activation memory** ([Lecture 7 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf)).

### 5. Model Parallelism (Communicate Activations)
- **Pipeline Parallelism (PP, depth):** Split contiguous layers across $p$ stages; pass activations point-to-point ($bsh$) between adjacent stages. Split the batch into $m$ microbatches to shrink the **pipeline bubble**. Good for slow inter-node links; needs large batch size.
  - **Zero-bubble pipelining:** Split backward into (1) activation gradients ($\partial L/\partial x, z$) and (2) weight gradients ($\partial L/\partial W$). Because $\partial L/\partial W$ has no serial dependency on earlier stages, schedule it into idle bubble slots ([Lecture 7 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf)).
- **Tensor Parallelism (TP, width, Megatron-LM):** Split matmuls by columns ($A_1, A_2$) and rows ($B_1, B_2$) across GPUs. Forward: $f = \text{identity}$, $g = \text{all-reduce}$; backward swaps them ($f = \text{all-reduce}$, $g = \text{identity}$).
  - **No bubble** and **no large-batch requirement**, but issues large all-reduces on the critical path every layer $\implies$ keep **intra-node ($\le 8$ GPUs over NVLink)**.

### 6. Activation Memory & Sequence Parallelism (SP)
From Korthikanti et al. 2022 ([Lecture 7 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf)):
- Under TP alone, matmul activations shrink by $1/t$, but **~10 $sbh$** of activations remain **replicated** across all TP ranks: LayerNorm ($4sbh$), Dropout ($2sbh$), and inputs to attention/MLP ($4sbh$).
- **Sequence Parallelism (SP)** splits these pointwise-along-sequence ops across the sequence axis:
  - Forward: $g =$ **all-gather**, $\bar g =$ **reduce-scatter**.
  - Backward: reversed.
  - Together with TP + FlashAttention/selective recomputation, activation memory finally scales **linearly** with device count $t$.

### 7. Summary Comparison Table
| Strategy | Sync Overhead | Memory Scaling | Bandwidth Cost | Batch Size Req. | Easy to Use? |
| --- | --- | --- | --- | --- | --- |
| **DDP / ZeRO-1** | Per-batch | No scaling (DDP) / opt-only (Z1) | $2\times$ #params | Linear | Very |
| **FSDP (ZeRO-3)** | 3× per FSDP block | Linear (static state) | $3\times$ #params | Linear | Very |
| **Pipeline (PP)** | Per-pipeline | Linear | Activations ($bsh$, p2p) | Linear | No |
| **Tensor + Seq (TP+SP)** | 2× per transformer block | Linear | $8 \times$ activations/layer (all-reduce) | No impact | No |

### 8. "3D Parallelism" Rules of Thumb (Narayanan et al. 2021)
1. **Until the model fits in memory:**
   - **Tensor parallel** up to GPUs per node (typically **TP ≤ 8**, staying on NVLink).
   - **Pipeline parallel** across nodes (or ZeRO-3 depending on bandwidth).
2. **Until you run out of GPUs:**
   - Scale remaining GPUs with **Data parallel**.
3. If batch size is small, use **gradient accumulation** to trade batch size for communication efficiency.
4. **Activation recomputation** can *pay for itself* by enabling larger batches (hiding pipeline bubbles / amortizing comm).

### 9. Production Frontier Configurations
- **Dolma / OLMo 7B:** FSDP (fits intra-node).
- **DeepSeek-V3:** ZeRO-1 + Pipeline (16) + Expert Parallel (64-way, 8 nodes) + TP/SP.
- **Yi:** ZeRO-1 + TP + PP; **Yi-Lightning (2025):** TP replaced by Expert Parallelism.
- **Llama 3 405B:** Staged training with TP, PP, DP (+ Context Parallel for long context). Hardware failures are routine at this scale (faulty GPU 30.1%, faulty HBM3 17.2%, software bug 12.9%, network/switch 8.4%, host maintenance 7.6% — [Qihong Ruan's notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec07.md)).
- **Gemma 2 (2B/9B/27B):** ZeRO-3 + Model Parallel (TP+SP) + DP.

---

## Equations & Back-of-the-Envelope Rules

### Ring All-Reduce Cost (Alpha-Beta Model)
For $N$ (or $p$) ranks and tensor size $P$ bytes:
$$T_{\text{all-reduce}} \approx 2(N-1)\alpha + 2\frac{N-1}{N}\frac{P}{\beta} \xrightarrow{\text{large } N} 2\frac{P}{\beta}$$
(Latency $\alpha$ per step; link bandwidth $\beta$.)

### ZeRO Memory Capacity Worked Example
Assuming 12 bytes/param (BF16 weights 2B + BF16 grads 2B + FP32 master 4B + BF16 moments 4B):
| Strategy | Bytes / Param Formula | Bytes / Param | Max Model Size (80 GB / GPU) |
| --- | --- | ---: | ---: |
| Baseline DDP | $12$ | $12.00$ | **6.67 B** |
| ZeRO-1 | $2 + 2 + 8/8$ | $5.00$ | **16.00 B** |
| ZeRO-2 | $2 + (2 + 8)/8$ | $3.25$ | **24.62 B** |
| ZeRO-3 / FSDP | $12 / 8$ | $1.50$ | **53.33 B** |

*(Static state only—excludes activations, fragmentation, and comm buffers!)*

### Pipeline Bubble Fraction
$$\frac{T_{\text{bubble}}}{T_{\text{useful}}} = \frac{n_{\text{stages}} - 1}{n_{\text{micro}}}$$
With $p = 4$ stages: $m = 4$ microbatches gives utilization $U \approx \frac{4}{4+3} = 57\%$; $m = 32$ gives $\frac{32}{35} = 91\%$.

### Communication Volume per Layer: PP vs. TP
- **Pipeline Parallel:** $bsh$ point-to-point per microbatch.
- **Tensor Parallel:** $8bsh \frac{n_{\text{devices}} - 1}{n_{\text{devices}}}$ per layer (all-reduce).

### Activation Memory per Transformer Layer (Korthikanti et al. 2022)
- Full (no TP, no recompute): $sbh \left(34 + \frac{5as}{h}\right)$ *(where $5as/h$ is quadratic attention + dropout; FlashAttention drops it via recomputation)*.
- Under TP ($t$ devices): $sbh \left(10 + \frac{24}{t} + \frac{5as}{ht}\right)$ *(the remaining $10sbh$ is LayerNorm $4$ + Dropout $2$ + attn/MLP inputs $4$)*.
- Under TP + SP + selective recomputation (FlashAttention): $sbh \left(\frac{34}{t}\right)$ *(linear scaling!)*.

---

## Code & Implementation Patterns

Spring 2025 Lecture 7 is slides-only. See **[Lecture 8](08-parallelism-implementation.md)** for the executable `torch.distributed` + NCCL walkthrough (`all_reduce`, `reduce_scatter`, `all_gather`, DDP, TP, PP).

In Spring 2026, this executable moved into Lecture 7 ([`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py)), adding an explicit **all-to-all** MoE routing demo, **RDMA** / **GB200 NVL72** discussion, and updated Modal/CUDA 13.2 benchmarks (`lecture_07_stdout.txt`).

---

## Spring 2025 → Spring 2026 Delta

- **L07/L08 Executable Swap:** Spring 2025 L07 (slides) moved to Spring 2026 **L08** (*Parallelism II*); Spring 2025 L08 (executable `lecture_08.py`) moved to Spring 2026 **L07** (*Parallelism I*, `lecture_07.py`).
- **Expanded networking in Spring 2026 L08:** Explicitly contrasts **TPU toroidal mesh** vs. **GPU fat-tree** (noting convergent evolution in TPU v8 and Huawei CloudMatrix 384), adds explicit $\alpha$-$\beta$ ring latency-bandwidth formula, and dedicates sections to **Expert Parallelism** and **Context Parallelism / Ring Attention**.
- **Spring 2026 L07 executable additions:** Adds `all-to-all` collective explanation, **RDMA** vs. CPU socket path distinction, **GB200/GB300 NVL72**, and runs on Modal (CUDA 13.2.0) measuring **366–426 GB/s** (`all_reduce`) and **450–490 GB/s** (`reduce_scatter`).

---

## Common Pitfalls, Gotchas & Subtle Facts

- **ZeRO-1/2 do NOT shard activations; neither does ZeRO-3!** Only TP+SP / context parallel / recomputation cut activation memory.
- **Pipeline batch-size requirement:** PP needs large batches (many microbatches) to hide the bubble; **TP** does *not* need large batches.
- **TP across nodes kills throughput:** Per-layer critical-path all-reduces starve on inter-node bandwidth (TP > 8 drops throughput sharply; e.g., -42.7% at TP=16, -65.6% at TP=32 cited in [Qihong Ruan's notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec07.md)).
- **TPU mesh vs. GPU fabric:** Don't blindly port a TPU sharding layout onto GPUs—different link topology yields very different constants.

---

## Cross-Lecture Connections & Assignments

- **Previous:** [Lecture 6 — Kernels, Triton](06-kernels-triton.md) (single-GPU locality & profiling); shards the AdamW memory footprint derived in [Lecture 2 — PyTorch, Resource Accounting](02-pytorch-resource-accounting.md).
- **Next:** [Lecture 8 — Parallelism (Implementation)](08-parallelism-implementation.md) (concrete `torch.distributed` + NCCL implementations and bandwidth benchmarks).
- **MoE:** [Lecture 4 — Mixture of Experts](04-mixture-of-experts.md) (all-to-all token routing & expert parallelism).
- **Downstream Across Units:** [Lecture 10 — Inference](10-inference.md) (TP/EP sharding for large-model serving & KV-cache parallelism), [Lecture 17 — Alignment: Policy Gradients](17-alignment-policy-gradients.md) (distributed RL rollout & gradient synchronization), and [Lecture 18 — Guest: Dan Fu (S2026)](18-guest-dan-fu-inference-2026.md) (cache-aware routing & multi-GPU serving topology).
- **Unit Overview:** [Unit 2 — Systems](../units/02-systems.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 2: Systems](../assignments.md) (naive DDP, gradient bucketing, optimizer state sharding).

---

## Sources & References

- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%207%20-%20Parallelism%20basics.pdf)
- **Spring 2026 lecture:** [`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py), [`lecture_07_stdout.txt`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/var/traces/lecture_07_stdout.txt)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec07.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-07.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture07)
- **Companion lesson and quiz:** [Lecture 7](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=7)
- Cited papers: [ZeRO (arXiv:1910.02054)](https://arxiv.org/abs/1910.02054), [Megatron-LM (arXiv:1909.08053)](https://arxiv.org/abs/1909.08053), [GPipe (arXiv:1811.06965)](https://arxiv.org/abs/1811.06965), [Narayanan et al. 2021 (arXiv:2104.04473)](https://arxiv.org/abs/2104.04473), [Korthikanti et al. 2022 (arXiv:2205.05198)](https://arxiv.org/abs/2205.05198), [PyTorch FSDP (arXiv:2304.11277)](https://arxiv.org/abs/2304.11277).
