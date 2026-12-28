# Lecture 7: Parallelism in Code

| Field | Value |
| --- | --- |
| **Lecture #** | 7 |
| **Title** | Parallelism in Code (Parallelism I) |
| **Unit** | Systems ([Unit 2 Overview](../units/02-systems.md)) |
| **Instructor** | Percy Liang |
| **Type** | Executable Python ([`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py), [`lecture_07_stdout.txt`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/var/traces/lecture_07_stdout.txt)) |
| **Video (Spring 2026)** | https://www.youtube.com/watch?v=SzpOcwdIL0Y&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=7 (1:21:03) |
| **Assignment** | Assignment 2: Systems ([overview](../assignments.md)) |

---

## Core Thesis & Big Picture

> "In both cases, **compute** (arithmetic logic units) is far from inputs/outputs (**data**). Unifying theme: orchestrate computation to avoid data transfer bottlenecks." — `lecture_07.py`

Within one GPU ([Lectures 5–6](05-gpus.md)), fusion and tiling minimize HBM traffic. Across GPUs and nodes, **replication** (keeping a copy where needed) and **sharding** (splitting data or model state across devices) minimize interconnect traffic. Multi-GPU training is driven by two limits:
1. **Memory:** A 70B model trained with fp32 weights and AdamW needs 16 bytes/parameter = **1.12 TB** before activations, requiring at least 7 B200s (180 GB HBM each).
2. **Time:** The 70B run from [Lecture 2](02-pytorch-resource-accounting.md) takes ~144 days on 1,024 H100s (~400 years on 1).

This lecture introduces the SPMD programming model, the eight **collectives**, the physical interconnects they run on, `torch.distributed` calls, 4-GPU bandwidth benchmarks, and minimal ~10-line implementations of **data**, **tensor**, and **pipeline** parallelism on a 4-layer MLP. [Lecture 8](08-parallelism-at-scale.md) scales these primitives to full-size Transformers, ZeRO/FSDP, and cluster topologies.

---

## Key Concepts & Mechanics

### 1. SPMD & Eight Collective Operations
Every GPU runs one process executing the *same* program, distinguished only by its **rank** ($0, \dots, p-1$) out of **world size** $p$. Rather than managing point-to-point sends manually, distributed code calls named **collectives** across all ranks:

| Collective | Effect | Primary Use |
| --- | --- | --- |
| **Broadcast** | One rank's tensor $\to$ all ranks | Rank 0 loads a checkpoint and shares it |
| **Scatter / Gather / Reduce** | One rank $\leftrightarrow$ all ranks | Conceptual stepping stones for the workhorses below |
| **All-gather** | Concatenate every rank's shard onto every rank | Reassemble sharded parameters for a forward pass |
| **Reduce-scatter** | Reduce (e.g., sum) across ranks; leave each rank with 1 shard | Sum gradients and keep them sharded |
| **All-reduce** | Reduce across ranks; replicate full result on every rank | Average gradients in data parallelism |
| **All-to-all** | Every rank sends a distinct slice to every other rank | Route tokens to experts in MoEs ([Lecture 4](04-attention-alternatives-moe.md)) |

- **Naming key:** *Reduce* = associative/commutative combine (`sum`, `min`, `max`); *Scatter* = inverse of *Gather*; *All* = every rank gets the result.
- **Key identity:** **$\text{All-reduce} = \text{Reduce-scatter} + \text{All-gather}$**. Splitting them lets ZeRO and FSDP ([Lecture 8](08-parallelism-at-scale.md)) stop halfway or interleave compute.
- **All-to-all:** With equal slices, it transposes the $\text{rank} \times \text{slot}$ matrix. With unbalanced MoE routing, the rank owning the hottest expert becomes the straggler for everyone.

### 2. Interconnect Hierarchy, RDMA, NVL72, and NCCL
| Level / Link | Scope | Bandwidth | Notes |
| --- | --- | --- | --- |
| **HBM (B200)** | Single GPU | **8 TB/s** | Fast local floor |
| **NVLink 5.0 / NVSwitch (B200)** | Intra-node (8 GPUs) or NVL72 (72 GPUs) | **1.8 TB/s** bidirectional (**900 GB/s** each way) | 4.4× slower than HBM |
| **InfiniBand (400 Gb/s)** | Inter-node (256 nodes / pod) | **50 GB/s** each way per port | **18×** slower than B200 NVLink each way |
| **PCIe** | Classic intra-node bus | 242 GB/s cited (PCIe 7.0 x16); PCIe 5.0 x16 is ~64 GB/s each way | Also links each GPU to its NIC |
| **Ethernet** | Classic inter-node / multi-pod | ~200 MB/s cited for standard Ethernet | CPU copies into kernel socket buffers and builds TCP packets |

- **RDMA (Remote Direct Memory Access):** Lets the NIC read/write remote GPU memory directly without CPU copies. Supported natively by InfiniBand and by **RoCE** (RDMA over Converged Ethernet, cheaper than InfiniBand; used by Meta to train Llama 3 405B on 400 Gb/s RoCE).
- **GB200/GB300 NVL72:** Expands the fast NVLink domain from 8 GPUs to **72 GPUs**, pushing back the 18× inter-node cliff. Traffic that blocks every layer (TP, and MoE `all_to_all` where possible) stays inside; pipeline handoffs and overlapped gradients can cross.
- **NCCL:** Detects hardware topology (nodes, switches, NVLink/PCIe), selects optimal routes (ring/tree), and launches GPU kernels that move and reduce packets. Inspect local topology with `nvidia-smi topo -m`.

### 3. `torch.distributed` & Two Asynchronous Layers
- **Backends:** `nccl` (GPU) and `gloo` (CPU, useful for laptop prototyping). `MASTER_ADDR` and `MASTER_PORT` are only for rendezvous; tensor payloads travel through NCCL.
- **API details:**
  - `dist.all_reduce` modifies its tensor **in place** (clone first if you need the original). `reduce_scatter_tensor` and `all_gather_into_tensor` write to pre-allocated outputs.
  - `async_op=True` returns a handle immediately so compute can overlap with transfer until `.wait()`.
  - `ReduceOp.AVG` is supported on NCCL; on `gloo`, use `SUM` and divide by `world_size`.
  - **Collective deadlock rule:** Every rank in the group must invoke the same collectives in the same order, or the job hangs silently until timeout.
- **Two asynchronous layers when timing:**
  1. GPU kernels run asynchronously behind Python $\implies$ call `torch.cuda.synchronize()` (patched to a no-op on CPU).
  2. Rank processes run independently $\implies$ call `dist.barrier()` before and after timing (plus a warmup call so connection setup is excluded).

### 4. Three Cuts on a 4-Layer MLP (`batch_size=128`, `num_dim=1024`, 4 layers, GELU)
| Axis | Data Parallelism (DDP) | Tensor Parallelism (TP) | Pipeline Parallelism (PP) |
| --- | --- | --- | --- |
| **Each rank holds** | Full model, $1/p$ of batch (32 rows) | $1/p$ of every weight (`1024×256`), full batch | Subset of layers (2 ranks × 2 layers), full batch in microbatches |
| **What crosses wire** | Gradients, once per step | Activations, every layer | Activations, at stage boundaries only |
| **Collective / call** | `dist.all_reduce(..., AVG)` | `dist.all_gather` (fwd); `reduce_scatter` (bwd) | `dist.send` / `dist.recv` |
| **Traffic scales with** | Parameters (24 MiB/rank here; independent of batch) | $\text{batch} \times \text{width} \times \text{layers}$ (1.5 MiB fwd across 4 stops) | $\text{batch} \times \text{width}$ (512 KiB/boundary; independent of depth) |
| **Main bottleneck** | Memory (replicates weights, grads, Adam state: 16 B/param) | Blocking synchronization at every layer (needs NVLink) | Idle **pipeline bubbles** (shrunk by splitting into 4 microbatches of 32) |

- **DDP specifics:** Per-rank losses differ (`0.0115` to `0.0128` in `lecture_07_stdout.txt`), while parameters match after the step because every rank starts equal and applies the averaged gradient. Real PyTorch DDP **buckets** gradients (~25 MB) and launches async all-reduces during the backward pass so communication overlaps with earlier-layer backprop.
- **TP specifics:** Running `F.gelu` *before* `all_gather` is valid because each rank holds finished columns and GELU is elementwise (a row split would require summing partial products first). The backward pass of `all_gather` is a **`reduce_scatter`**: every rank has a gradient contribution to every column, and each rank needs the sum for its own 256 columns.
- **What the minimal code omits:** Communication/computation overlap, sharded data parallelism (FSDP/ZeRO in [Lecture 8](08-parallelism-at-scale.md)), attention/sequence/expert parallelism, and compiler-managed sharding (e.g., JAX / Levanter).
- **Three-way systems choice:** Whenever a value is needed again, you can **recompute** it, **keep** it in local memory, or store it in **another GPU's memory** and communicate.

---

## Equations & Back-of-the-Envelope Rules

### Collective Bytes Sent per Rank & Effective Bandwidth
For $p = \text{world\_size}$ ranks, duration $T$, all-reduce tensor size $S$, and reduce-scatter input size $D$ per rank:
$$\text{All-reduce sent/rank} = \underbrace{\frac{p-1}{p}S}_{\text{reduce-scatter}} + \underbrace{\frac{p-1}{p}S}_{\text{all-gather}} = \frac{2(p-1)}{p}S \approx 2S, \qquad B_{\text{eff}}^{\text{AR}} = \frac{2(p-1)}{p}\frac{S}{T}$$
$$\text{Reduce-scatter sent/rank} = \frac{p-1}{p}D, \qquad B_{\text{eff}}^{\text{RS}} = \frac{p-1}{p}\frac{D}{T}$$

### 4-GPU Benchmark Results (`lecture_07_stdout.txt`, Modal, CUDA 13.2.0)
| Operation | Input / Rank | Sent / Rank | Time (4 ranks) | Script Bandwidth (`÷ 1024³`) | Decimal GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `all_reduce` | 400 MiB (`100×1024²` fp32) | 600 MiB | 1.38–1.60 ms | **366–426 GiB/s** | 393–457 GB/s |
| `reduce_scatter` | 1,600 MiB (`4×100×1024²` fp32) | 1,200 MiB | 2.39–2.61 ms | **450–490 GiB/s** | 483–526 GB/s |

- `reduce_scatter` takes ~1.7× longer than `all_reduce` because its input is 4× larger (sending 1,200 vs. 600 MiB/rank), while achieving comparable or higher bandwidth.
- All four ranks exceed H100's 450 GB/s unidirectional NVLink 4.0 ceiling on `reduce_scatter`; on a B200 (900 GB/s each way), this achieves roughly half of link peak.

---

## Code & Implementation Patterns

Code excerpts from [`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py) (© Stanford University, MIT License):

### 1. Setup & All-Reduce = Reduce-Scatter + All-Gather
```python
def setup(rank: int, world_size: int):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "15623"
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend, rank=rank, world_size=world_size)

# All-reduce (in place): [0..3]+r -> [6., 10., 14., 18.] on all 4 ranks
data = torch.tensor([0., 1, 2, 3], device=device) + rank
dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)

# Reduce-scatter -> ranks 0..3 hold [6.], [10.], [14.], [18.]
inp = torch.arange(world_size, dtype=torch.float32, device=device) + rank
out = torch.empty(1, device=device)
dist.reduce_scatter_tensor(output=out, input=inp, op=dist.ReduceOp.SUM, async_op=False)

# All-gather -> [6., 10., 14., 18.] on all ranks (matches all-reduce)
full = torch.empty(world_size, device=device)
dist.all_gather_into_tensor(output_tensor=full, input_tensor=out, async_op=False)
```

### 2. Minimal DDP, Tensor Parallelism, and Pipeline Parallelism
```python
# DDP: add one loop over param.grad before optimizer.step()
for step in range(num_steps):
    optimizer.zero_grad()          # needed for num_steps > 1
    x = data                       # local slice: (batch_size // world_size, num_dim)
    for param in params:
        x = F.gelu(x @ param)
    x.square().mean().backward()
    for param in params:
        dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)
    optimizer.step()

# Tensor parallelism (column-sharded MLP forward)
x = data                           # (batch_size, num_dim) on every rank
for layer in range(num_layers):
    x = F.gelu(x @ params[layer])  # (batch_size, num_dim // world_size)
    acts = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(tensor_list=acts, tensor=x, async_op=False)
    x = torch.cat(acts, dim=1)     # (batch_size, num_dim)

# Pipeline parallelism (2 ranks, 4 microbatches)
for x in micro_batches:
    if rank > 0:
        dist.recv(tensor=x, src=rank - 1)
    for param in local_params:
        x = F.gelu(x @ param)
    if rank + 1 < world_size:
        dist.send(tensor=x, dst=rank + 1)
```

*Tracing helper:* `DisableDistributed` monkey-patches `torch.distributed` to no-ops when `sys.gettrace()` is active so `edtrace` can step through `lecture_07.py` without spawning subprocesses.

---

## Common Pitfalls, Gotchas & Subtle Facts

- **Collective deadlock:** Skipping a collective on one rank (e.g., `if rank == 0: dist.all_reduce(loss)`) hangs the job silently. Call collectives on *all* ranks; put only logging inside `if rank == 0:`.
- **`AVG` vs. `SUM` in DDP:** With per-rank mean losses, `SUM` scales gradients by `world_size` ($p\times$ effective LR in SGD; in AdamW it alters clipping and $\epsilon$). On `gloo`, use `SUM` then divide by `world_size`.
- **In-place mutation:** `dist.all_reduce(t)` overwrites `t` (and any alias to it); call `t.clone()` if you need pre-reduction values.
- **Diagnostic check:** Intra-node all-reduce bandwidth around ~40 GB/s usually indicates traffic falling back to PCIe instead of NVLink; check `nvidia-smi topo -m`.
- **Non-deterministic print order $\neq$ wrong math:** Ranks print out of order (`3, 1, 2, 0`) even with `dist.barrier()` between stages because nothing serializes stdout *within* a stage.

---

## Errata & Script Notes

- **`lecture_07.py` NVL72 tray count:** Notes describe GB200/GB300 NVL72 as 9 trays of 8 GPUs; NVIDIA's rack has **18 compute trays × 4 GPUs** (plus 9 NVLink switch trays).
- **`lecture_07.py` PCIe figure:** Lists PCIe 7.0 x16 (242 GB/s); current datacenter GPU hosts typically use PCIe 5.0 x16 (~64 GB/s each way).
- **`lecture_07.py` `all_reduce` comment:** Calls the factor of 2 "send + receive"; it actually counts the two halves (`reduce_scatter` + `all_gather`), each sending $\frac{p-1}{p}S$. Also divides by $1024^3$ while printing `GB/s` (true unit is GiB/s).
- **`lecture_07.py` TP initialization:** `get_init_params` resets `manual_seed(0)` on every call and scales by $1/\sqrt{\text{local\_num\_dim}}$, so all 4 ranks initialize identical columns with different variance than an unsharded layer. To verify numerical equivalence against single-GPU execution, slice a single initialized weight matrix across ranks.

---

## Cross-Lecture Connections & Assignments

- **Prev:** [Lecture 6 — Kernels, Triton](06-kernels-triton.md) (CUDA synchronization and benchmarking discipline extended here with `dist.barrier()`).
- **Next:** [Lecture 8 — Parallelism at Scale](08-parallelism-at-scale.md) (ZeRO 1–3/FSDP, 3D parallelism, pipeline bubble math, ring attention, TPU meshes, frontier configs).
- **Related:** [Lecture 4 — Attention Alternatives & MoE](04-attention-alternatives-moe.md) (`all_to_all` token routing for experts), [Lecture 10 — Inference](10-inference.md) (TP/EP collective ceilings during serving), and [Lecture 18 — Guest: Dan Fu](18-guest-dan-fu-inference-2026.md) (multi-GPU routing).
- **Unit Overview:** [Unit 2 — Systems](../units/02-systems.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 2: Systems](../assignments.md) (profiling, activation checkpointing, FlashAttention-2, DDP, optimizer state sharding, FSDP).

---

## Sources & References

- **Executable lecture & output:** [`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py), [`lecture_07_stdout.txt`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/var/traces/lecture_07_stdout.txt)
- **Community notes:** [narain1 (Spring 2026)](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-07.md), [Qihong Ruan (Spring 2025 L08)](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec08.md)
- **Companion lesson and quiz:** [Lecture 7](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=7)
- References: [PyTorch Distributed Docs](https://pytorch.org/docs/stable/distributed.html), [NCCL Performance Guide](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce), [stas00 all_reduce_bench.py](https://github.com/stas00/ml-engineering/blob/master/network/benchmarks/all_reduce_bench.py), [DGX B200 User Guide](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html), [Llama 3 Herd of Models (RoCE, §3.3)](https://arxiv.org/abs/2407.21783), [Li et al. 2020 (PyTorch DDP)](https://arxiv.org/abs/2006.15704), [Zhao et al. 2023 (PyTorch FSDP)](https://arxiv.org/abs/2304.11277), [Levanter](https://crfm.stanford.edu/2023/06/16/levanter-1_0-release.html).

---

## What Changed from 2025

In Spring 2025, this executable `torch.distributed` walkthrough was **Lecture 8** (`lecture_08.py`, run via SSH on an H100 cluster), while the slides/theory lecture was Lecture 7; Spring 2026 swapped their order so code comes first in Lecture 7. Spring 2026 also added `all-to-all` (for MoEs), explicit **RDMA / RoCE** and **GB200/GB300 NVL72** hardware coverage (updating node figures from H100 NVLink 4.0 to B200 NVLink 5.0), a CPU `torch.cuda.synchronize` fallback, and new Modal / CUDA 13.2.0 benchmarks (**366–426 GiB/s** `all_reduce`, **450–490 GiB/s** `reduce_scatter`), fixing Spring 2025's 4× `reduce_scatter` bandwidth undercount in captured stdout.
