# Lecture 8: Parallelism (Implementation) *(Spring 2026: Parallelism II — Slides)*

| Field | Value |
| --- | --- |
| **Lecture #** | 8 (`s2025-L08`) |
| **Title** | Parallelism (Implementation) (Spring 2025) / Parallelism II (Spring 2026) |
| **Unit** | Systems ([Unit 2 Overview](../units/02-systems.md)) |
| **Instructor** | Percy Liang (Spring 2025 executable) · Tatsunori Hashimoto (Spring 2026 slides) |
| **Editions** | Spring 2025 (2025-04-24, executable `.py` + stdout) · Spring 2026 (slides + video) |
| **Video (Spring 2025)** | https://www.youtube.com/watch?v=LHpr5ytssLo (playlist: `PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_`) |
| **Video (Spring 2026)** | https://www.youtube.com/watch?v=6-cXp-aOmdg&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=8 (1:20:11) |

> **Important Edition Swap (Spring 2025 ↔ Spring 2026):**
> In **Spring 2025**, Lecture 8 was the **executable** `torch.distributed` + NCCL walkthrough (`lecture_08.py`).
> In **Spring 2026**, this executable moved to **Lecture 7** (*Parallelism I*, [`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py)) while Lecture 8 (*Parallelism II*) became the **slides/theory** lecture (see [Lecture 7](07-parallelism-basics.md) for the theory side). This file documents the **executable distributed-training implementation** across both editions.

---

## Core Thesis & Big Picture

> "In both cases, **compute** (arithmetic logic units) is far from inputs/outputs (**data**). Unifying theme: orchestrate computation to avoid data transfer bottlenecks." — `lecture_08.py:18-19`

Last week reduced HBM accesses inside a single GPU via fusion and tiling; this week reduces communication across GPUs/nodes via **replication and sharding**. Concretely, this lecture turns Lecture 7's diagrams into minimal runnable PyTorch:
1. Initialize NCCL/Gloo process groups with `torch.multiprocessing.spawn`.
2. Execute `all_reduce`, `reduce_scatter_tensor`, and `all_gather_into_tensor`—verifying `all_reduce = reduce_scatter + all_gather`.
3. Benchmark **real achieved NCCL bandwidth** against hardware link ceilings.
4. Implement minimal **DDP**, **Tensor Parallelism**, and **Pipeline Parallelism** on deep MLPs (the compute bottleneck of Transformers).

---

## Key Concepts & Mechanics

### 1. Hardware Bandwidth Hierarchy (`lecture_08.py:90-108`)
| Link | Scope | Reference Bandwidth |
| --- | --- | --- |
| **HBM** | Single GPU DRAM | 3.35 TB/s on H100 SXM (`lecture_08.py:102` cites ~3.9 TB/s, which is the H100 NVL figure) |
| **NVLink 4.0** | Intra-node GPU↔GPU (18 links) | 900 GB/s bidirectional per GPU (450 GB/s each way; `lecture_08.py:101`) |
| **NVLink 5.0** | Intra-node (B200, Spring 2026) | 1.8 TB/s bidirectional per GPU vs. 8 TB/s HBM ([narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-07.md)) |
| **PCIe v7.0 x16** | Classic GPU↔CPU/GPU bus | 242 GB/s cited (`lecture_08.py:93`); an H100's PCIe 5.0 x16 slot gives ~64 GB/s each way |
| **InfiniBand (400 Gb/s)** | Inter-node | 50 GB/s each way per port (**9×** slower than H100 NVLink 4.0) |
| **Ethernet** | Classic inter-node | ~200 MB/s cited (`lecture_08.py:94`), ~2,250× slower each way than NVLink 4.0 |

Inspect actual topology with `nvidia-smi topo -m` (`lecture_08.py:106`). In `lecture_08_stdout.txt:1-19`, GPUs 0–7 are all connected by **`NV18`** (18 bonded NVLinks), with NICs (`mlx5_0`–`mlx5_9`) on `PIX`/`NODE`/`SYS` across two NUMA nodes (0–31 and 32–63).

### 2. NCCL & `torch.distributed`
- **NCCL:** Detects hardware topology (nodes, switches, NVLink/PCIe), selects ring/tree routes, and launches **CUDA kernels** that transfer packets between GPUs.
- **`torch.distributed`:** Unified Python API over `nccl` (GPU) and `gloo` (CPU).
  - `MASTER_ADDR` / `MASTER_PORT` are only for **rendezvous** coordination; actual tensor payloads flow over NCCL!
  - **All ranks execute the same function asynchronously** (`mp.spawn`). Every rank must call each collective, in the same order, or the program hangs.
  - `async_op=False` blocks; `async_op=True` returns a work handle (`.wait()`) to overlap communication with computation.
- **Note on `all_reduce`:** modifies the tensor **in place** (input and output share the same buffer).

### 3. Two Asynchronous Layers
1. **GPU kernels** execute asynchronously relative to the host CPU process (`torch.cuda.synchronize()` waits for them).
2. **Rank processes** execute asynchronously relative to each other (`dist.barrier()` waits for all ranks).
Both are required around timing boundaries when benchmarking collectives!

### 4. Minimal Distributed Training Patterns (4-layer MLP, `batch_size=128`, `num_dim=1024`)
- **Data Parallelism (DDP):** Each rank holds full model + optimizer state, processes `local_batch_size = 128 // 4 = 32` rows, computes a local loss (different per rank!), calls `dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)`, then steps AdamW. Because averaged gradients match, parameters stay identical across ranks (`lecture_08_stdout.txt:84-87` confirms `params = ['1024x1024[-0.0299...]', ...]`).
  - *Production DDP gap:* Naive loop all-reduces each parameter synchronously. Real DDP **buckets** gradients (~25 MB) and triggers async all-reduces via backward hooks. Backward runs last layer to first, so the last layers' gradients travel while earlier layers are still computing.
- **Tensor Parallelism (TP):** Shards weight width (`local_num_dim = num_dim // world_size`). Each rank runs `x @ params[i]` + `F.gelu(x)`, then calls `dist.all_gather` and concatenates along `dim=1`. (GELU before the gather is safe because it is elementwise. Megatron pairs a column-split and a row-split matrix so an MLP needs one all-reduce.) Output matches on every rank (`128x1024[0.5497...]` in `lecture_08_stdout.txt:88-91`). Backward pass left as homework.
- **Pipeline Parallelism (PP):** Shards layers (`local_num_layers = num_layers // world_size`) across `world_size=2`. Splits batch into `num_micro_batches=4` (`micro_batch_size=32`). Each rank receives from `rank - 1` (`dist.recv`), runs local layers, and sends to `rank + 1` (`dist.send`). Does **not** overlap send/recv with compute; backward pass left as homework.

### 5. What's Intentionally Omitted (`lecture_08.py:46-51`)
- General Transformer blocks (attention, norms, masking).
- Communication/computation overlap (requires complex bookkeeping).
- JAX/TPU compiler-managed sharding (e.g., **Levanter**): define model + sharding spec, let XLA emit collectives automatically.

---

## Equations & Back-of-the-Envelope Rules

### Effective Collective Bandwidth Formulas (`lecture_08.py:203-207,238-242`)
Let $p = \text{world\_size}$, $S = \text{tensor bytes per rank}$, $T = \text{duration}$:

- **All-reduce** (`world_size=4`, `num_elements=100 * 1024**2` FP32 = **400 MiB** per rank):
  $$\text{sent\_bytes} = 2(p - 1) S, \qquad B_{\text{eff}} = \frac{\text{sent\_bytes}}{p \cdot T} = \frac{2(p-1)}{p}\frac{S}{T}$$

- **Reduce-scatter** (input shape `(world_size, num_elements)` = $D = p \cdot S = 1{,}600$ MiB per rank, sending $1{,}200$ MiB/rank — $2\times$ the $600$ MiB/rank moved by `all_reduce` above, which explains its ~1.8× longer wall-clock time despite equal or higher achieved bandwidth):
  $$\text{sent\_bytes} = (p - 1) D, \qquad B_{\text{eff}} = \frac{(p - 1) D}{p \cdot T} = \frac{p-1}{p}\frac{D}{T}$$

### Recorded Multi-GPU Benchmark Results
| Run | Operation | Time (4 GPUs, 100×1024² FP32 elements) | Measured Bandwidth | Source |
| --- | --- | ---: | ---: | --- |
| **Spring 2025** | `all_reduce` | 2.11–2.16 ms | **272–278 GB/s** | `lecture_08_stdout.txt:68-75` |
| **Spring 2025** | `reduce_scatter` | 3.92–4.06 ms | **72–75 GB/s** *(4× undercount, true 289–299; see [errata](#errata-in-the-official-materials))* | `lecture_08_stdout.txt:76-83` |
| **Spring 2026** | `all_reduce` | 1.38–1.60 ms | **366–426 GB/s** | `lecture_07_stdout.txt:48-55` |
| **Spring 2026** | `reduce_scatter` | 2.39–2.61 ms | **450–490 GB/s** | `lecture_07_stdout.txt:56-63` |

The scripts divide by $1024^3$, so these "GB/s" are GiB/s.

---

## Code & Implementation Patterns

Code excerpts from the Spring 2025 course repo are © 2025 Stanford University, used under the [MIT License](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/LICENSE).

### 1. Process Group Setup & Cleanup (`lecture_08.py:403-415`)
```python
def setup(rank: int, world_size: int):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "15623"
    if torch.cuda.is_available():
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
    else:
        dist.init_process_group("gloo", rank=rank, world_size=world_size)

def cleanup():
    torch.distributed.destroy_process_group()
```

### 2. All-Reduce = Reduce-Scatter + All-Gather (`lecture_08.py:133-157`)
```python
# All-reduce (in place)
tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank
dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)
# All ranks -> tensor([6., 10., 14., 18.])

# Reduce-scatter
input = torch.arange(world_size, dtype=torch.float32, device=get_device(rank)) + rank
output = torch.empty(1, device=get_device(rank))
dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)
# Ranks 0..3 -> [6.], [10.], [14.], [18.]

# All-gather
input = output
output = torch.empty(world_size, device=get_device(rank))
dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)
# All ranks -> tensor([6., 10., 14., 18.])
```

### 3. Minimal DDP (`lecture_08.py:282-299`)
```python
for step in range(num_steps):
    x = data  # local slice of shape (batch_size // world_size, num_dim)
    for param in params:
        x = x @ param
        x = F.gelu(x)
    loss = x.square().mean()
    loss.backward()  # the script runs one step; add optimizer.zero_grad() for more
    for param in params:
        dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)
    optimizer.step()
```

### 4. Minimal Tensor Parallelism (`lecture_08.py:325-338`)
```python
x = data
for i in range(num_layers):
    x = x @ params[i]  # (batch_size, local_num_dim)
    x = F.gelu(x)
    activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank)) for _ in range(world_size)]
    dist.all_gather(tensor_list=activations, tensor=x, async_op=False)
    x = torch.cat(activations, dim=1)  # (batch_size, num_dim)
```

### 5. Minimal Pipeline Parallelism (`lecture_08.py:380-393`)
```python
for x in micro_batches:
    if rank - 1 >= 0:
        dist.recv(tensor=x, src=rank - 1)
    for param in local_params:
        x = x @ param
        x = F.gelu(x)
    if rank + 1 < world_size:
        dist.send(tensor=x, dst=rank + 1)
```

### 6. Disabling Distributed Calls for Tracing (`lecture_08_utils.py:11-35`)
`DisableDistributed` monkey-patches all functions in `torch.distributed` to no-ops when `sys.gettrace()` is active, because trace execution cannot step through `mp.spawn`.

---

## Spring 2025 → Spring 2026 Delta

- **Swapped lecture numbering:** Spring 2025 **L08** (`lecture_08.py`) moved to Spring 2026 **L07** ([`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py)); Spring 2025 **L07** slides moved to Spring 2026 **L08**.
- **Infrastructure:** Spring 2025 ran via SSH (`lecture_08_remote_execute.sh` → Together AI cluster); Spring 2026 runs on **Modal** with **CUDA 13.2.0** (`lecture_07_stdout.txt:1-13`).
- **Bandwidth benchmark fix and a new run:** Spring 2026 reports **366–426 GB/s** (`all_reduce`) and **450–490 GB/s** (`reduce_scatter`), fixing the stale 4× undercount present in Spring 2025's captured stdout!
- **Added concepts in Spring 2026 executable:** `all-to-all` collective explanation (MoEs), explicit **RDMA** distinction, **GB200/GB300 NVL72** coverage, and explicit `torch.cuda.synchronize = lambda: None` fallback for CPU runs.

---

## Common Pitfalls, Gotchas & Subtle Facts

- **Collective deadlock:** Every rank in the process group must invoke every collective in the same order, or the run hangs forever.
- **`ReduceOp.AVG` vs. `ReduceOp.SUM` in DDP:** With local microbatch loss means, `AVG` reconstructs the true global-batch gradient; `SUM` gives gradients `world_size` times larger. With SGD that multiplies the effective learning rate; AdamW normalizes by the gradient scale, so there it mostly disturbs gradient clipping and $\epsilon$. `AVG` exists only on the NCCL backend, so on gloo use `SUM` and divide.
- **Nondeterministic print ordering ≠ nondeterministic math:** Output lines in `lecture_08_stdout.txt:44-47` print ranks `3, 0, 1, 2`, yet after `all_reduce` every rank holds the exact same `[6., 10., 14., 18.]`.
- **`all_reduce` mutates in place:** Don't pass a tensor whose pre-reduction value you still need.
- **`find_unused_parameters` bucket stall (production DDP):** A parameter with no gradient leaves its bucket incomplete. PyTorch usually raises an error at the next forward pass; `find_unused_parameters=True` marks such parameters ready.

---

## Cross-Lecture Connections & Assignments

- **Previous:** [Lecture 7 — Parallelism (Basics)](07-parallelism-basics.md) (theory, ZeRO math, 3D parallelism, frontier configs) and [Lecture 6 — Kernels, Triton](06-kernels-triton.md) (GPU sync & timing discipline extended to `dist.barrier()`).
- **Related:** [Lecture 4 — Mixture of Experts](04-mixture-of-experts.md) (`all-to-all` collective for MoE token dispatch in S2026 L07 swap).
- **Downstream Across Units:** [Lecture 10 — Inference](10-inference.md) (collective BW ceilings during TP/EP serving), [Lecture 17 — Alignment: Policy Gradients](17-alignment-policy-gradients.md) (distributed policy/ref/rollout coordination), and [Lecture 18 — Guest: Dan Fu (S2026)](18-guest-dan-fu-inference-2026.md) (production multi-GPU routing & collective efficiency).
- **Unit Overview:** [Unit 2 — Systems](../units/02-systems.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 2: Systems](../assignments.md) (benchmarking collectives, naive DDP, gradient bucketing, optimizer state sharding).

---

## Errata in the Official Materials

- S2025 [`lecture_08_stdout.txt`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/var/traces/lecture_08_stdout.txt#L76-L83): the logged `reduce_scatter` bandwidth (72–75 GB/s) is 4× too low, because the log predates the `world_size` factor in the script. The logged durations (3.92–4.06 ms) give 289–299 GB/s in the script's units. The S2026 run reports 450–490 GB/s.
- S2025 [`lecture_08.py:102`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_08.py#L102): 3.9 TB/s of HBM bandwidth is the H100 NVL figure. The H100 SXM5 has 3.35 TB/s.

---

## Sources & References

- **Spring 2025 lecture:** [`lecture_08.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_08.py), [`lecture_08_utils.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_08_utils.py), [`lecture_08_remote_execute.sh`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_08_remote_execute.sh), [`lecture_08_stdout.txt`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/var/traces/lecture_08_stdout.txt)
- **Spring 2026 version of this code (Lecture 7):** [`lecture_07.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py), [`lecture_07_stdout.txt`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/var/traces/lecture_07_stdout.txt)
- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_08.pdf)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec08.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-08.md)
- **Companion lesson and quiz:** [Lecture 8](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=8)
- Cited docs: [PyTorch Distributed Docs](https://pytorch.org/docs/stable/distributed.html), [NCCL Performance Guide](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce), [PyTorch Distributed / DDP (arXiv:2006.15704)](https://arxiv.org/abs/2006.15704), [PyTorch FSDP (arXiv:2304.11277)](https://arxiv.org/abs/2304.11277).
