# Lecture 8: Parallelism at Scale

| Field | Value |
| --- | --- |
| **Lecture #** | 8 |
| **Title** | Parallelism II (Parallelism at Scale) |
| **Unit** | Systems ([Unit 2 Overview](../units/02-systems.md)) |
| **Instructor** | Tatsunori Hashimoto |
| **Date** | 2026-04-22 |
| **Type** | Slides (`lecture_08.pdf`) |
| **Video** | [YouTube (`6-cXp-aOmdg`)](https://www.youtube.com/watch?v=6-cXp-aOmdg) |
| **Assignment** | [Assignment 2: Systems](../assignments.md) |

---

## Core Thesis & Big Picture

Single-GPU training hits two walls. **Compute:** a $10^{26}$-FLOP frontier run takes ~6,300 years on one device sustaining 500 TFLOP/s. **Memory:** a 70B model trained with mixed-precision Adam requires ~16 bytes/param (~1.12 TB) for static state alone, before activations, against 80 GB HBM on an H100.

The unit of compute is therefore the **datacenter**. Multi-GPU scaling targets three properties:
1. **Linear memory scaling:** maximum model size grows proportionally with GPU count.
2. **Linear compute scaling:** aggregate useful FLOP/s grows proportionally with GPU count.
3. **Simple composable primitives:** everything is expressed with a small set of collectives.

Three scarce resources govern every layout: **memory**, **bandwidth**, and **batch size**. Every parallelism axis saves one by spending another, shaped by the **bandwidth cliff** between intra-node links and inter-node networks.

---

## Key Concepts & Mechanics

### 1. Networking, Topology & Collectives
- **The bandwidth cliff:**
  - **Intra-node (8× H100):** NVLink 4.0 + NVSwitch at **450 GB/s unidirectional** (900 GB/s bidirectional) per GPU.
  - **Inter-node:** 400 Gb/s NDR InfiniBand at **50 GB/s unidirectional** per port (9× slower per port; 18× on a B200, the figure in [Lecture 7](07-parallelism-in-code.md)).
  - **Rack-scale NVLink domain:** GB200 NVL72 connects **72 GPUs** at **900 GB/s unidirectional** (1.8 TB/s bidirectional) per GPU, shifting the cliff from 8 GPUs to 72.
  - Rule of thumb: collectives that run inside every layer stay on the fast side of the cliff; infrequent or small messages can cross it.
- **Collective primitives** (built in code in [Lecture 7](07-parallelism-in-code.md)):
  - `Reduce-scatter` reduces a tensor across ranks and leaves each rank one slice; `All-gather` gives every rank all slices.
  - **Fundamental identity:** $\mathrm{AllReduce}(x) = \mathrm{AllGather}(\mathrm{ReduceScatter}(x))$. In the bandwidth-limited regime, a ring all-reduce is **bandwidth optimal** when GPUs do the reduction (moving $\approx 2\times$ message size regardless of $N$).
  - `All-to-all` sends distinct chunks from every rank to every other rank; required for MoE expert routing.
- **Torus vs. switched fabric:**

| Aspect | Torus (TPU) | Switched / fat-tree (GPU) |
| --- | --- | --- |
| **Wiring** | Nearest-neighbor grid, ends wrapped | Every chip to switches (1–2 hops to any pair) |
| **Strong at** | Rings (`all-reduce`, `all-gather`, TP) | Arbitrary patterns, including `all-to-all` |
| **Weak at** | `all-to-all` (traverses many hops) | Cost, optics, power, switch layers |
| **Scaling** | Cheap (constant degree per chip) | Larger domains require extra switch tiers |

- **Bisection & MoE-driven convergence:**
  - Extending NVLink across nodes in NVIDIA's 256-GPU H100 SuperPOD raised bisection bandwidth 9× (6,400 → 57,600 GB/s) while intra-node bandwidth grew 1.5×.
  - Dense models run rings well on tori, whereas MoE `all-to-all` routing rewards switched fabrics. Google's TPU 8t (training) keeps a 3D torus intra-pod and adds a switched inter-pod network (**Virgo**); TPU 8i (inference) replaces the torus with fully connected hierarchical groups (4 chips/board × 8 boards/group × 36 groups/pod = 1,152 chips).
  - Large switched domains are bought with optics and power: Huawei's **CloudMatrix 384** joins 384 chips into one domain at ~300 PFLOP/s (~1.7× an NVL72) while drawing ~600 kW vs. ~145 kW (~2.5× power per FLOP, SemiAnalysis estimates).

### 2. Data Parallelism & Its Two Limits
Split a batch of $B$ examples across $M$ GPUs, run forward/backward on $B/M$ each, all-reduce gradients ($2\times$ #params per step regardless of batch size), and step identically on every rank.
- **Limit 1 — Memory (zero scaling):** Mixed-precision Adam keeps five weight-sized tensors (**16 bytes/param**): BF16 weights (2 B), BF16 gradients (2 B), FP32 master weights (4 B), FP32 first moment $m$ (4 B), FP32 second moment $v$ (4 B). A 7.5B model consumes 120 GB per GPU on 1 GPU or 1,000, and 12 of the 16 bytes are optimizer state untouched by forward/backward.
- **Limit 2 — Batch size:** Cannot exceed 1 example per GPU, and scaling batch size hits diminishing returns past the **critical batch size** (McCandlish et al. 2018): below it, doubling batch size nearly halves steps; above it, gradients are already low-noise and extra examples save few steps.

### 3. ZeRO Stages 1–3 & FSDP
Write static memory per parameter as $4 + K$ bytes (2 B BF16 weights + 2 B BF16 gradients + $K$ B optimizer state, with $K = 12$ for FP32 master + FP32 Adam moments, or $K = 8$ with BF16 moments). Across $N$ data-parallel ranks:

| Stage | Sharded | Static Bytes / Param | Traffic ($\times$ #params) | 7.5B Model, $N = 64$ |
| --- | --- | --- | --- | ---: |
| **DDP** | Nothing | $4 + K$ | 2 (1 `all-reduce`) | 120.0 GB |
| **ZeRO-1** | Optimizer state | $4 + K/N$ | 2 (`RS` grads + `AG` weights) | 31.4 GB |
| **ZeRO-2** | + Gradients | $2 + (2+K)/N$ | 2 (layerwise `RS` + `AG`) | 16.6 GB |
| **ZeRO-3 / FSDP** | + Weights | $(4+K)/N$ | 3 (2 `AG` weights + 1 `RS` grads) | 1.9 GB |

- **ZeRO-1** exploits the gap inside `all-reduce`: after `reduce-scatter`, each rank owns the summed gradient for its shard, updates its shard, and `all-gather`s updated weights at the same $2\times$ #params cost, so the memory saving is free.
- **ZeRO-2** frees each layer's gradient immediately after reducing it to its owner during backward (same total volume, smaller messages).
- **ZeRO-3 / FSDP** shards weights as well and fetches them on demand, overlapping the next layer's `all-gather` with the current layer's matmul. Because it wraps blocks generically, it requires minimal model-code changes.
- **Two limits ZeRO does not solve:** (1) it leaves **activation memory** unsharded, and (2) it remains data parallelism, so it still spends batch size. With the global batch fixed at 1,536, Narayanan et al. (Table 2) measured ZeRO-3 on a 175B model at 144 → 88 → 44 TFLOP/s per GPU on 384 → 768 → 1,536 GPUs.

### 4. Model Parallelism: Pipeline (Depth) & Tensor (Width)
Model parallelism keeps weights stationary on their assigned GPUs and communicates **activations** instead.
- **Pipeline Parallelism (PP, by depth):** Assign contiguous layers across $p$ stages and split the batch into $m$ micro-batches so stages overlap.
  - **Bubble:** idle-to-useful ratio $\frac{p-1}{m}$ (idle share $\frac{p-1}{m+p-1}$). Small batches hurt sharply: going from 1 to 8 stages in Narayanan et al., batch 8 fell from ~165 to ~87 TFLOP/s per GPU, while batch 128 lost only ~10%.
  - **1F1B:** starts a micro-batch's backward as early as possible; same bubble as GPipe, but caps activation memory at $O(p)$ micro-batches instead of $O(m)$.
  - **Interleaved 1F1B:** gives each GPU $v$ non-contiguous chunks of layers, shrinking the bubble ratio to $\frac{p-1}{vm}$ at $v\times$ point-to-point transfers.
  - **Zero-bubble pipelining** (Qi et al. 2024): splits backward into activation gradients $B = \partial L/\partial x$ (critical path for the prior stage) and weight gradients $W = \partial L/\partial W$ (no cross-stage dependency), slotting $W$ into bubble gaps. Reported gain over 1F1B: up to 23% throughput at similar memory and up to 31% with more; the near-zero-bubble schedule needs about twice the activation memory.
  - **Role:** sends only $bsh$ point-to-point activations per stage boundary (35× less than TP at $t=8$ over a 10-layer stage), so it crosses slow inter-node links well at the cost of batch size and complex scheduling.
- **Tensor Parallelism (TP, by width, Megatron-LM):** Pairs a **column-parallel** linear layer with a **row-parallel** linear layer so each pair requires one all-reduce:
  - **Column-parallel:** $W_{Q,K,V}$ projections, MLP up-projection (identity forward, `all-reduce` backward).
  - **Row-parallel:** attention output $W_O$, MLP down-projection (`all-reduce` forward, identity backward).
  - **Replicated:** norms, MoE routers.
  - **Cost:** 2 blocking all-reduces forward + 2 backward = 4 per Transformer layer, moving $8\,b\,s\,h\frac{t-1}{t}$ values per GPU per layer. On a 3B model, scaling TP 2→4 and 4→8 cost 11% and 12% per-GPU throughput; crossing the node boundary at 8→16 cost 43% and 16→32 cost 66%. **Rule: keep TP inside the fast NVLink domain ($\text{TP} \le 8$ on 8-GPU nodes).**
  - **Upside:** zero bubble, no large-batch requirement, minimal architectural rewrite.

### 5. Activation Memory, Sequence Parallelism & Recomputation
During training, activations accumulate through forward and release in backward, peaking early in backward. From Korthikanti et al. 2022 (BF16 activations at 2 B + 1 B dropout masks; $a$ heads, sequence length $s$, micro-batch $b$, hidden width $h$, TP degree $t$):

| Setup | Activation Bytes per Layer |
| --- | --- |
| Single GPU | $sbh\,(34 + 5as/h)$ |
| Tensor parallel ($t$) | $sbh\,(10 + 24/t + 5as/(ht))$ |
| TP + Sequence parallel | $sbh\,(34 + 5as/h)/t$ |
| TP + SP + attention recomputation / FlashAttention | $34\,sbh/t$ |

- Under TP alone, **$10\,sbh$ bytes** per layer remain replicated on every rank: LayerNorm ($4sbh$), dropout masks ($2sbh$), and attention/MLP inputs ($4sbh$). At $t = 8$, that 10 outweighs the sharded $24/8 = 3$.
- **Sequence Parallelism (SP)** shards these pointwise-along-sequence ops across the sequence axis, replacing each TP `all-reduce` with an `all-gather` entering the TP block and a `reduce-scatter` leaving it (reversed in backward)—**zero additional communication volume**.
- **Selective recomputation / FlashAttention** drops the quadratic $5as/h$ attention-score term. Recomputation can pay for itself in throughput: freeing activation memory allows larger batches that shrink pipeline bubbles. In Narayanan et al. ($t=8, p=16$), without recomputation runs OOM'd past batch 8 (~4 seq/s); with recomputation, batch 256 reached ~8 seq/s.

### 6. Expert Parallelism & Context Parallelism
- **Expert Parallelism (EP):** Places whole MoE experts on distinct GPUs and routes tokens via two `all-to-all` collectives forward and two backward per MoE layer.
  - Compared to slicing experts with TP, EP preserves large matrix multiplies (crucial for fine-grained MoEs). In Megatron's Mixtral 8×7B test, EP=8 outperformed EP=4 × TP=2.
  - **Challenges:** load imbalance (slowest popular expert stalls the step) and DP coupling (exchanged tokens usually come from DP replicas).
  - **Grid folding (Megatron):** decouples attention and MoE grids over the same GPUs—e.g., $\text{TP} \times \text{CP} \times \text{DP}$ for attention vs. $\text{ETP} \times \text{EP} \times \text{EDP}$ for MoE—so CP=8 and EP=8 share 8 GPUs instead of needing 64.
- **Context Parallelism (CP / Ring Attention):** Shards long sequences (e.g., $\ge 8\text{K}$ up to 1M tokens) across a dedicated GPU axis so attention itself is distributed. Each GPU holds its local queries while KV blocks circulate around a ring; after $N$ steps every query has seen every key, holding at most two KV blocks at once. Because block attention compute scales quadratically with block length while KV transfer scales linearly, long contexts overlap transfer cleanly.

| Aspect | Sequence Parallelism (SP) | Context Parallelism (CP) |
| --- | --- | --- |
| **Splits** | Norms, dropout, block inputs | Attention itself and everything else |
| **GPU axis** | Shared with TP | Dedicated CP axis |
| **Extra traffic** | None | KV blocks around a ring every layer |
| **When used** | Nearly always with TP | Long sequences (Megatron suggests $\ge 8\text{K}$) |

### 7. Putting It Together: 3D/4D Parallelism & Real Configurations

| Method | Communication | Shrinks Weights | Shrinks Activations | Spends Batch Size |
| --- | --- | --- | --- | --- |
| **DDP / ZeRO-1** | Gradients, once/step ($2\times$ #params) | No | No | Yes |
| **FSDP (ZeRO-3)** | Weights + grads ($3\times$ #params, overlapped) | Yes | No | Yes |
| **Pipeline (PP)** | Activations ($bsh$) at stage boundaries | Yes | Depends on schedule | Yes (micro-batches) |
| **Tensor + Seq (TP+SP)** | Blocking activations every layer ($8bsh\frac{t-1}{t}$) | Yes | Yes | No |
| **Expert (EP)** | Token `all-to-all` every MoE layer | Experts only | No | No (needs tokens/expert) |
| **Context (CP)** | KV blocks around ring every layer | No | Yes | No |

- **Deciding quantity — global batch per chip (tokens):** The JAX scaling book works out thresholds for TPU v5p (3D torus): above ~850 tokens/chip, FSDP alone hides communication; down to ~100 tokens/chip, mix FSDP + TP; below ~100, every layout is network-bound.
- **Composition recipe:**
  1. **Fit inside the fast domain first:** TP+SP (or EP for MoE) up to the fast-interconnect boundary.
  2. **Fit across nodes:** PP (or ZeRO-3 if inter-node bandwidth supports it).
  3. **Use remaining GPUs for DP:** Megatron's guidance mirrors this—use as little model parallelism as memory allows.
  4. **Special regimes:** add CP for long sequences; use gradient accumulation when batches are small.
- **Narayanan et al. 2021 scaling (1.7B → 1T):** TP scales 1 → 4 → 8 and caps at 8; PP grows 1 → 2 → 8 → 35 → 64; DP fills the rest (32 → 6). Utilization rises from 137 TFLOP/s (44% peak, 32 GPUs) to 163 TFLOP/s (52% peak, 3,072 GPUs).
- **Production frontier configurations:**

| Model | Layout & Notes |
| --- | --- |
| **OLMo 7B** | FSDP alone (fits intra-node) |
| **DeepSeek LLM** | ZeRO-1 + TP + SP + 1F1B PP |
| **DeepSeek-V3** | ZeRO-1 + PP=16 + EP=64 (across 8 nodes), TP=1; the DualPipe schedule overlaps `all-to-all` with compute |
| **Yi / Yi-Lightning** | Yi: ZeRO-1 + TP + PP; Yi-Lightning replaces TP with EP |
| **Llama 3 405B (pretrain)** | 16,384 GPUs: TP=8, PP=16, DP=128; 400 TFLOP/s/GPU (41% peak) |
| **Llama 3 405B (131K ctx)** | 16,384 GPUs: TP=8, CP=16, PP=16, DP=8; 380 TFLOP/s/GPU (38% peak) |
| **Gemma 2 27B** | 6,144 TPUs: DP=768 × MP=8 (ZeRO-sharded optimizer state) |
| **Mixtral 8×22B (Megatron)** | 256 GPUs: TP=4, PP=4, EP=8, DP=2 |
| **Qwen3 235B-A22B (Megatron)** | 512 GPUs: TP=2, PP=8, EP=32 |
| **Nemotron 3 Super (1M ctx)** | GB200: TP=2, CP=64, EP=64; global batch 16 |

- **Patterns:** TP stays $\le 8$; MoEs trade TP for EP (even across nodes, with custom all-to-all kernels); long-context stages swap DP for CP.
- **Failures at scale:** Llama 3 recorded **419 unexpected interruptions in 54 days** (~8/day), ~78% from confirmed or suspected hardware faults (faulty GPU 148, HBM3 72, software bug 54, network 35, host maintenance 32). Fast checkpointing and restart are part of the parallelism stack.

---

## Equations & Back-of-the-Envelope Rules

### Ring All-Reduce Cost (Alpha-Beta Model)
For $N$ ranks, message size $P$ bytes, per-step latency $\alpha$, and link bandwidth $\beta$:
$$T_{\text{all-reduce}} \approx 2(N-1)\alpha + \frac{2(N-1)}{N}\frac{P}{\beta}$$
- **Worked example (4 GB over 8 H100s at 450 GB/s, $\alpha = 5\,\mu\text{s}$):** each GPU sends $2 \cdot \frac{7}{8} \cdot 4 = 7$ GB → 15.6 ms volume + $14 \times 5\,\mu\text{s} = 0.07$ ms delay. Latency equals volume at $P = N\alpha\beta = 18$ MB; below this crossover, libraries switch from rings to trees ($O(\log_2 N)$ steps).

### ZeRO Memory Capacity Worked Example (8× A100 80 GB, 12 B/param)
Assuming BF16 weights (2 B) + BF16 grads (2 B) + FP32 master (4 B) + BF16 moments (4 B), so $K = 8$:

| Strategy | Bytes / Param Formula | Bytes / Param | Max Model (80 GB / GPU, static) |
| --- | --- | ---: | ---: |
| DDP | $12$ | 12.00 | **6.67 B** |
| ZeRO-1 | $2 + 2 + 8/8$ | 5.00 | **16.00 B** |
| ZeRO-2 | $2 + (2+8)/8$ | 3.25 | **24.62 B** |
| ZeRO-3 / FSDP | $12/8$ | 1.50 | **53.33 B** |

### Pipeline Bubble & Utilization
$$\frac{T_{\text{bubble}}}{T_{\text{useful}}} = \frac{p-1}{m}, \qquad \text{idle share} = \frac{p-1}{m+p-1}, \qquad U = \frac{m}{m+p-1}$$
With $p = 4$ stages: $m = 4$ gives $U = 57\%$; $m = 32$ gives $U = 91\%$.

### Communication Volume: PP vs. TP
- **PP:** $bsh$ values point-to-point per direction per micro-batch ($2bsh$ fwd + bwd per stage boundary).
- **TP:** 4 all-reduces per Transformer layer = $8\,b\,s\,h\frac{t-1}{t}$ values per GPU per layer (at $t=8$ and 10-layer stages, $70\,bsh$ against $2\,bsh$: 35× PP).

---

## Common Pitfalls, Gotchas & Subtle Facts

- **ZeRO-1/2/3 never shrink activations:** only TP+SP, CP, and activation recomputation reduce per-GPU activation memory.
- **TP across node boundaries destroys throughput:** blocking per-layer all-reduces stall on inter-node links (another −43% going from TP=8 to 16, and −66% from 16 to 32, on 8-GPU nodes).
- **Pipeline requires large batches; TP does not:** PP and DP both spend the global batch budget; TP spends none.
- **Small tensors on large rings are latency-bound:** packing gradients into buckets avoids paying $2(N-1)\alpha$ per tensor.
- **Topology is not portable:** a TPU torus layout does not transfer naively to a switched GPU cluster (and vice versa).

---

## Cross-Lecture Connections & Assignments

- **Previous:** [Lecture 7 — Parallelism in Code](07-parallelism-in-code.md) implements these collectives, DDP, TP, and PP in `torch.distributed` + NCCL.
- **Next:** [Lecture 9 — Scaling Laws Basics](09-scaling-laws-basics.md) governs the compute/model-size targets that drive cluster sizing.
- **Foundations:** [Lecture 2 — PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) derives the AdamW static footprint (`12 B/param` without an FP32 master copy, `16 B/param` with one); [Lecture 4 — Attention Alternatives & MoE](04-attention-alternatives-moe.md) introduces the MoE routing that motivates EP; [Lecture 6 — Kernels & Triton](06-kernels-triton.md) covers single-GPU locality and FlashAttention.
- **Downstream:** [Lecture 10 — Inference](10-inference.md) (TP/EP serving & KV-cache parallelism), [Lecture 16 — RLVR](16-alignment-rlvr.md) (distributed rollout vs. training sync), [Lecture 18 — Guest: Dan Fu](18-guest-dan-fu-inference-2026.md) (multi-GPU serving topology).
- **Unit & Course Maps:** [Unit 2 — Systems](../units/02-systems.md) · [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 2: Systems](../assignments.md) (DDP, optimizer state sharding, FSDP, and parallelism calculations).

---

## Sources & References

- **Lecture slides:** [`lecture_08.pdf`](https://github.com/stanford-cs336/lectures/blob/8b59b50730766695c2ffedd1a79c50cd09b9eb91/lecture_08.pdf)
- **Companion lesson and quiz:** [Lecture 8](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=8)
- **Key papers & technical reports:** [ZeRO (arXiv:1910.02054)](https://arxiv.org/abs/1910.02054), [PyTorch FSDP (arXiv:2304.11277)](https://arxiv.org/abs/2304.11277), [GPipe (arXiv:1811.06965)](https://arxiv.org/abs/1811.06965), [Zero Bubble PP (arXiv:2401.10241)](https://arxiv.org/abs/2401.10241), [Megatron-LM (arXiv:1909.08053)](https://arxiv.org/abs/1909.08053), [Narayanan et al. 2021 (arXiv:2104.04473)](https://arxiv.org/abs/2104.04473), [Korthikanti et al. 2022 (arXiv:2205.05198)](https://arxiv.org/abs/2205.05198), [Ring Attention (arXiv:2310.01889)](https://arxiv.org/abs/2310.01889), [Critical Batch Size (arXiv:1812.06162)](https://arxiv.org/abs/1812.06162), [Llama 3 (arXiv:2407.21783)](https://arxiv.org/abs/2407.21783), [DeepSeek-V3 (arXiv:2412.19437)](https://arxiv.org/abs/2412.19437), [Megatron Core MoE Docs](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html), [JAX Scaling Book](https://jax-ml.github.io/scaling-book/training/), [TPU 8t/8i Deep Dive](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive), [CloudMatrix 384 vs NVL72 (SemiAnalysis)](https://newsletter.semianalysis.com/p/huawei-ai-cloudmatrix-384-chinas-answer-to-nvidia-gb200-nvl72).

---

## What Changed from 2025

- **Numbering swap:** In Spring 2025, this slides/theory lecture was **Lecture 7** (*Parallelism Basics*) and the executable `torch.distributed` walkthrough was **Lecture 8**. In Spring 2026, they swapped so code comes first (Lecture 7) and scaling theory comes second (Lecture 8).
- **Expanded networking & topology:** Added the explicit $\alpha$-$\beta$ ring cost model, GB200 NVL72 (72-GPU NVLink domain), TPU 8t (Virgo) / TPU 8i convergence toward switched networks for MoEs, and Huawei CloudMatrix 384 power/domain-size trade-offs.
- **Dedicated EP & CP coverage:** Added full sections on Expert Parallelism, Megatron attention/MoE grid folding, Context Parallelism / Ring Attention, and the JAX scaling book's global-batch-per-chip threshold.
- **Updated frontier configs:** Added DeepSeek-V3 (EP=64/PP=16/TP=1), Mixtral 8×22B, Qwen3 235B-A22B, and Nemotron 3 Super 120B-A12B (1M context).
