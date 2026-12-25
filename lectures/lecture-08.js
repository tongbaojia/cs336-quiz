/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 8,
  "estMinutes": 21,
  "topics": [
    "torch.distributed",
    "NCCL",
    "DDP",
    "tensor parallel",
    "FSDP"
  ],
  "overview": "Lecture 7 priced the parallelism strategies; this lecture <strong>implements them</strong>. We wire up <code>torch.distributed</code> collectives over NCCL, benchmark achieved intra-node bandwidth against the hardware ceiling, and implement DDP, tensor parallelism, and pipeline parallelism as ~10-line loops over deep MLPs &mdash; tying every collective call directly to the Lecture 7 cost model.",
  "sections": [
    {
      "id": "setup",
      "title": "Across-GPU: the hardware & the stack",
      "blocks": [
        {
          "p": "Last week was parallelism <em>within</em> a GPU (fusion, tiling to cut HBM traffic). This week is <em>across</em> GPUs, and the unifying theme is identical: <strong>compute is far from data</strong>, so orchestrate the work to avoid transfer bottlenecks &mdash; here by replication and sharding, where last week used fusion and tiling."
        },
        {
          "p": "The bandwidth hierarchy sets every design constraint. The lecture's numbers, with corrections where they do not match an 8-GPU H100 node:"
        },
        {
          "table": {
            "head": [
              "Link",
              "Scope",
              "Bandwidth"
            ],
            "rows": [
              [
                "HBM",
                "single GPU's own memory",
                "3.35 TB/s on H100 SXM (the lecture cites ~3.9 TB/s, the H100 NVL figure)"
              ],
              [
                "NVLink 4.0",
                "GPU&harr;GPU within a node (18 links)",
                "~900 GB/s per GPU, both directions summed (450 each way)"
              ],
              [
                "PCIe x16",
                "GPU&harr;GPU through the host, older nodes",
                "242 GB/s for PCIe 7.0 (lecture); an H100's PCIe 5.0 slot gives ~64 GB/s each way"
              ],
              [
                "InfiniBand (400 Gb/s)",
                "across nodes",
                "~50 GB/s each way per port"
              ],
              [
                "Ethernet",
                "across older nodes",
                "~200 MB/s"
              ]
            ]
          }
        },
        {
          "callout": "H100 NVLink 4.0 (~900 GB/s bidirectional; 450 GB/s each way) is ~3.7&times; slower than local HBM (3.35 TB/s), 400&nbsp;Gb/s NDR InfiniBand (~50 GB/s each way) is another <strong>9&times;</strong> slower per port than NVLink, and the lecture's old-node Ethernet (~200 MB/s) is ~2,250&times; slower each way. Minimizing and overlapping cross-GPU traffic is the sole reason the Lecture 7 layout rules exist.",
          "kind": "key"
        },
        {
          "h": "NCCL + torch.distributed"
        },
        {
          "p": "<strong>NCCL</strong> detects the hardware topology, picks optimal GPU-to-GPU paths, and launches CUDA kernels that turn collective ops into low-level packets. <code>torch.distributed</code> is the clean Python interface over it: pick a backend (<code>nccl</code> for GPU, <code>gloo</code> for CPU), then call collectives like <code>all_reduce</code> / <code>all_gather_into_tensor</code>."
        },
        {
          "code": "import os\nimport torch\nimport torch.distributed as dist\n\ndef setup(rank, world_size):\n    # rank 0 hosts the rendezvous; actual data still flows over NCCL\n    os.environ['MASTER_ADDR'] = 'localhost'\n    os.environ['MASTER_PORT'] = '15623'\n    backend = 'nccl' if torch.cuda.is_available() else 'gloo'\n    dist.init_process_group(backend, rank=rank, world_size=world_size)\n\ndef cleanup():\n    dist.destroy_process_group()",
          "lang": "python"
        },
        {
          "callout": "<strong>World size</strong> = number of devices; <strong>rank</strong> = this process's device id (\\(0 \\ldots n-1\\)). <em>Every</em> rank in the group must call each collective, in the same order. If one rank skips a call, the others wait for it and the job hangs.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "collectives-code",
      "title": "Collectives, in code",
      "blocks": [
        {
          "p": "Each rank runs the same function asynchronously. The three workhorses &mdash; all-reduce, reduce-scatter, all-gather &mdash; and the identity tying them together, demonstrated on tiny tensors:"
        },
        {
          "code": "def collective_operations_main(rank, world_size):\n    setup(rank, world_size)\n\n    # --- All-reduce: result lands on every rank, modifies tensor IN PLACE ---\n    tensor = torch.tensor([0., 1, 2, 3], device=get_device(rank)) + rank\n    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)\n\n    # --- Reduce-scatter: sum across ranks, keep only this rank's slice ---\n    input = torch.arange(world_size, dtype=torch.float32, device=get_device(rank)) + rank\n    output = torch.empty(1, device=get_device(rank))\n    dist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)\n\n    # --- All-gather: collect slices so every rank holds the whole tensor ---\n    input = output  # feed reduce-scatter's output back in\n    output = torch.empty(world_size, device=get_device(rank))\n    dist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)\n    # ==> reduce-scatter THEN all-gather reproduces all-reduce, exactly as in Lecture 7\n\n    cleanup()",
          "lang": "python"
        },
        {
          "list": [
            "<code>all_reduce</code> aliases input and output &mdash; the tensor is overwritten in place; there is no separate result buffer.",
            "<code>op=dist.ReduceOp.SUM</code> (also <code>MIN</code>, <code>MAX</code>, <code>AVG</code>) is the reduction applied across ranks. <code>AVG</code> exists only on the NCCL backend; on gloo, use <code>SUM</code> and divide by the world size.",
            "<code>reduce_scatter_tensor</code> takes a length-\\(n\\) input per rank and returns a length-1 slice of the sum.",
            "<code>async_op=False</code> blocks; <code>True</code> returns a handle you can <code>.wait()</code> on &mdash; the hook for overlapping communication with compute."
          ]
        },
        {
          "callout": "Running this prints the same final tensor on every rank from reduce-scatter + all-gather as from a single all-reduce &mdash; the Lecture-7 identity, executed. Reduce-scatter and all-gather are the atoms; all-reduce, DDP, and FSDP are all built from them.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "benchmarking",
      "title": "Benchmarking real bandwidth",
      "blocks": [
        {
          "p": "Theory says all-reduce moves ~\\(2\\times\\) the message; let's measure achieved bandwidth. Warm up once (NCCL initializes communicators lazily on first call), fence timing with <strong>both</strong> <code>torch.cuda.synchronize()</code> (GPU kernels run async to the host CPU) and <code>dist.barrier()</code> (rank processes run async to one another), then time a single call on \\(100 \\times 1024^2\\) FP32 elements (400&nbsp;MiB):"
        },
        {
          "code": "def all_reduce(rank, world_size, num_elements):\n    setup(rank, world_size)\n    tensor = torch.randn(num_elements, device=get_device(rank))\n\n    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)  # warmup\n    torch.cuda.synchronize(); dist.barrier()\n\n    start = time.time()\n    dist.all_reduce(tensor=tensor, op=dist.ReduceOp.SUM, async_op=False)\n    torch.cuda.synchronize(); dist.barrier()\n    duration = time.time() - start\n\n    # sent_bytes is the ring total over ALL ranks; dividing by world_size gives per-rank bandwidth\n    size_bytes = tensor.element_size() * tensor.numel()\n    sent_bytes = size_bytes * 2 * (world_size - 1)   # reduce-scatter leg + all-gather leg\n    bandwidth = sent_bytes / (world_size * duration)\n    cleanup()",
          "lang": "python"
        },
        {
          "p": "The accounting is the ring formula: all \\(n\\) ranks together send \\(2(n-1)\\) times the message, so each rank sends \\(2(n-1)/n\\) of it (600&nbsp;MiB/rank for 4 ranks on 400&nbsp;MiB), and dividing by <code>world_size * duration</code> yields per-rank bandwidth. A reduce-scatter omits the all-gather leg, dropping the factor of 2 (in the script, its input has shape <code>(4, 100M)</code> = 1,600&nbsp;MiB, so each rank sends \\(\\frac{3}{4} \\times 1600 = 1200\\)&nbsp;MiB &mdash; 2&times; the bytes of the all-reduce benchmark, explaining its ~1.8&times; longer wall-clock time):"
        },
        {
          "code": "# reduce-scatter: input has shape (world_size, num_elements); no all-gather leg\ndata_bytes = input.element_size() * input.numel()\nsent_bytes = data_bytes * (world_size - 1)   # no 2x here\nbandwidth = sent_bytes / (world_size * duration)",
          "lang": "python"
        },
        {
          "callout": "This is why Lecture 7 quotes all-reduce as &ldquo;\\(2\\times\\) #params&rdquo; but a lone reduce-scatter (or all-gather) as &ldquo;\\(1\\times\\)&rdquo;. FSDP's \\(3\\times\\) is literally two all-gathers + one reduce-scatter = \\(1+1+1\\).",
          "kind": "insight"
        },
        {
          "callout": "Measure intra-node first (<code>world_size=4</code> on one box). A &ldquo;slow all-reduce&rdquo; is often a topology problem &mdash; traffic crossing PCIe or Ethernet instead of NVLink. Always sanity-check achieved GB/s against the NVLink ceiling before blaming your model.",
          "kind": "pitfall"
        },
        {
          "callout": "<strong>Captured stdout gotcha:</strong> The Spring 2025 captured output (<code>lecture_08_stdout.txt</code>) prints <code>reduce_scatter</code> bandwidth as <strong>72–75 GB/s</strong> vs. 272–278 GB/s for <code>all_reduce</code> — a <strong>4&times; undercount bug</strong> (missing a <code>world_size</code> factor on the input size; the logged durations of 3.92&ndash;4.06 ms give 289&ndash;299 GB/s). Fixed in Spring 2026 (<code>lecture_07_stdout.txt</code>), which reports <strong>450–490 GB/s</strong> for <code>reduce_scatter</code> in a new run. The script divides by \\(1024^3\\), so all of these are GiB/s.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "data-parallel-impl",
      "title": "Data parallel: DDP from scratch",
      "blocks": [
        {
          "p": "Split the batch across ranks; each holds a <em>full</em> copy of the MLP. The forward/backward is ordinary single-GPU code &mdash; the <strong>only</strong> distributed line is a gradient all-reduce before the optimizer step:"
        },
        {
          "code": "def data_parallelism_main(rank, world_size, data, num_layers, num_steps):\n    setup(rank, world_size)\n\n    # Each rank takes its slice of the batch\n    local_batch_size = int_divide(data.size(0), world_size)\n    start = rank * local_batch_size\n    data = data[start:start + local_batch_size].to(get_device(rank))\n    num_dim = data.size(1)\n\n    params = [get_init_params(num_dim, num_dim, rank) for i in range(num_layers)]\n    optimizer = torch.optim.AdamW(params, lr=1e-3)   # each rank: own optimizer state\n\n    for step in range(num_steps):\n        optimizer.zero_grad()   # not in the lecture script, which runs a single step\n\n        # Forward\n        x = data\n        for param in params:\n            x = x @ param\n            x = F.gelu(x)\n        loss = x.square().mean()\n\n        loss.backward()\n\n        # The ONLY difference from single-GPU training:\n        for param in params:\n            dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)\n\n        optimizer.step()\n    cleanup()",
          "lang": "python"
        },
        {
          "list": [
            "Losses differ across ranks (computed on local data); <strong>gradients</strong> are all-reduced to match, so parameters stay identical across ranks every step.",
            "<code>ReduceOp.AVG</code>, not <code>SUM</code>: each rank's grad comes from a \\(1/N\\) batch shard, and averaging reconstructs the full-batch gradient.",
            "Optimizer state is replicated on every rank. In this FP32 toy that is 8 of the 16 bytes/param (two Adam moments), and it is the part ZeRO-1 shards."
          ]
        },
        {
          "callout": "This loop all-reduces each parameter <em>separately and synchronously</em> &mdash; correct but slow. Production DDP <strong>buckets</strong> gradients into ~25&nbsp;MB groups and fires each bucket's all-reduce from a backward hook the moment its grads are ready, so communication <em>overlaps</em> the rest of the backward pass. Backward runs from the last layer to the first, so the last layers' gradients travel while earlier layers are still computing. The math is unchanged; the wall-clock is far better.",
          "kind": "key"
        },
        {
          "callout": "Overlap depends on bucket ordering matching backward order. A parameter that gets no gradient in some step leaves its bucket incomplete, so reduction never finishes. PyTorch usually reports this as an error at the next forward pass; <code>find_unused_parameters=True</code> makes DDP mark such parameters ready, at the cost of an extra graph traversal. Comm/compute overlap is a scheduling problem, not just a collective call.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "tensor-parallel-impl",
      "title": "Tensor parallel: a sharded matmul",
      "blocks": [
        {
          "p": "Now cut the model along <em>width</em>. Each rank owns a \\(1/N\\) column-slice of every layer's weight, computes a partial activation, then <strong>all-gathers</strong> the slices and concatenates to reconstruct the full activation for the next layer:"
        },
        {
          "code": "def tensor_parallelism_main(rank, world_size, data, num_layers):\n    setup(rank, world_size)\n    data = data.to(get_device(rank))\n    batch_size, num_dim = data.size(0), data.size(1)\n    local_num_dim = int_divide(num_dim, world_size)   # shard the width\n\n    # Each rank gets 1/world_size of every layer's parameters\n    params = [get_init_params(num_dim, local_num_dim, rank) for i in range(num_layers)]\n\n    x = data\n    for i in range(num_layers):\n        x = x @ params[i]      # (batch_size x local_num_dim): a partial activation\n        x = F.gelu(x)\n\n        # Gather the column-shards from all ranks ...\n        activations = [torch.empty(batch_size, local_num_dim, device=get_device(rank))\n                       for _ in range(world_size)]\n        dist.all_gather(tensor_list=activations, tensor=x, async_op=False)\n        x = torch.cat(activations, dim=1)   # ... -> (batch_size x num_dim)\n    cleanup()",
          "lang": "python"
        },
        {
          "callout": "Contrast with data parallel: DP keeps the model whole and communicates <strong>gradients</strong> once per step; TP shards the model and communicates <strong>activations</strong> every layer. That per-layer, on-critical-path traffic is why Lecture 7 insists TP stays intra-node on NVLink.",
          "kind": "connection"
        },
        {
          "p": "The GELU runs on each rank's shard <em>before</em> the gather, which is safe because it acts elementwise. This toy gathers after every layer. Megatron instead pairs a column-split matrix with a row-split one, so an MLP block needs a single collective: \\(f\\)=identity at the input and \\(g\\)=all-reduce at the output on the forward pass, swapped on the backward. The lecture leaves the backward pass of this toy as an exercise."
        },
        {
          "callout": "Notice TP needs no large batch and has no bubble &mdash; the activation gather is the main cost. The lecture uses deep MLPs because MLP blocks are the compute bottleneck of a Transformer. Attention adds its own collectives, which this toy leaves out.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "pipeline-fsdp",
      "title": "Pipeline parallel & FSDP mechanics",
      "blocks": [
        {
          "p": "The third cut is <em>depth</em>: each rank owns a contiguous block of layers and passes activations downstream with point-to-point <code>send</code>/<code>recv</code>. Splitting the batch into microbatches keeps later stages from idling:"
        },
        {
          "code": "def pipeline_parallelism_main(rank, world_size, data, num_layers, num_micro_batches):\n    setup(rank, world_size)\n    data = data.to(get_device(rank))\n    num_dim = data.size(1)\n    local_num_layers = int_divide(num_layers, world_size)\n    local_params = [get_init_params(num_dim, num_dim, rank) for i in range(local_num_layers)]\n\n    # Microbatch to minimize the bubble (rank 0 splits the data; others allocate buffers)\n    micro_batch_size = int_divide(data.size(0), num_micro_batches)\n    if rank == 0:\n        micro_batches = data.chunk(chunks=num_micro_batches, dim=0)\n    else:\n        micro_batches = [torch.empty(micro_batch_size, num_dim, device=get_device(rank))\n                         for _ in range(num_micro_batches)]\n\n    for x in micro_batches:\n        if rank - 1 >= 0:\n            dist.recv(tensor=x, src=rank - 1)        # receive from previous stage\n        for param in local_params:\n            x = x @ param\n            x = F.gelu(x)\n        if rank + 1 < world_size:\n            dist.send(tensor=x, dst=rank + 1)        # send to next stage\n    cleanup()",
          "lang": "python"
        },
        {
          "callout": "<code>send</code>/<code>recv</code> are point-to-point, not collectives &mdash; the cheap, inter-node-friendly comm pattern from Lecture 7. More microbatches shrink the bubble (bubble time is \\((p-1)/n_{\\text{micro}}\\) of useful compute), but this toy doesn't overlap send/recv with compute, so it also waits on every transfer. Like the tensor-parallel example, it is forward only.",
          "kind": "connection"
        },
        {
          "h": "FSDP: the missing fourth strategy"
        },
        {
          "p": "The lecture code does not implement this one; it only mentions PyTorch's <code>FullyShardedDataParallel</code>. Data parallel above replicates the model; <strong>FSDP</strong> (ZeRO-3) shards it across the data-parallel ranks and reconstructs each layer just-in-time. The mechanics are pure reduce-scatter / all-gather:"
        },
        {
          "list": [
            "<strong>Forward</strong>: before a layer runs, <code>all_gather</code> its parameter shards into the full weight; run the layer; immediately free the gathered params.",
            "<strong>Backward</strong>: <code>all_gather</code> the params again for the grad computation, then <code>reduce_scatter</code> the gradients so each rank keeps only its shard.",
            "<strong>Overlap</strong>: prefetch the next layer's all-gather during the current layer's compute &mdash; this hides the comm and is what makes FSDP's \\(3\\times\\) traffic affordable."
          ]
        },
        {
          "code": "# FSDP layer step (conceptual): build from the same primitives\nfull_w = all_gather(local_w_shard)        # reconstruct params for this layer\ny = layer(x, full_w)\nfree(full_w)                              # drop the full copy right away\n# ... backward ...\nfull_w = all_gather(local_w_shard)        # gather again for grads\ngrad_shard = reduce_scatter(full_grad)    # keep only my slice of the gradient",
          "lang": "python"
        },
        {
          "callout": "Two all-gathers + one reduce-scatter = \\(3\\times\\) #params, exactly the Lecture-7 number. PyTorch ships this as <code>FullyShardedDataParallel</code>; on Jax/TPU you'd just declare the sharding and let the compiler emit these collectives. Building it from primitives is how you understand what those one-liners actually cost.",
          "kind": "key"
        },
        {
          "callout": "<strong>Spring 2026 evolution:</strong> Lectures 7 and 8 <strong>swapped order</strong> — this executable <code>torch.distributed</code> walkthrough moved to <strong>Lecture 7</strong> (<code>lecture_07.py</code>), while Lecture 8 became the theory slides. The 2026 script also covers <strong>GB200 NVL72</strong>, which puts 72 GPUs in one NVLink 5.0 domain at 1.8 TB/s per GPU.",
          "kind": "connection",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "Interconnect ceilings dictate placement: H100 HBM is 3.35&nbsp;TB/s, NVLink 4.0 is 450&nbsp;GB/s each way (900&nbsp;GB/s bidirectional), and 400&nbsp;Gb/s NDR InfiniBand is 50&nbsp;GB/s each way (~9&times; slower per port than NVLink).",
    "NCCL + torch.distributed: use <code>nccl</code> (GPU) or <code>gloo</code> (CPU; no <code>ReduceOp.AVG</code>); <code>all_reduce</code> mutates in place; every rank must invoke collectives in the exact same order or deadlock.",
    "Benchmarking collectives requires both <code>torch.cuda.synchronize()</code> (GPU-CPU sync) and <code>dist.barrier()</code> (inter-rank sync) after warmup. Ring traffic per rank is \\(2(n-1)/n\\) for all-reduce and \\((n-1)/n\\) for reduce-scatter.",
    "DDP adds one <code>ReduceOp.AVG</code> gradient all-reduce before <code>optimizer.step()</code>; production DDP buckets (~25&nbsp;MB) and fires async all-reduces from backward hooks to overlap comm with earlier layers' backward pass.",
    "TP shards weight width and gathers/all-reduces activations every layer (keep intra-node); PP shards depth and sends microbatch activations point-to-point with <code>send</code>/<code>recv</code> (inter-node friendly).",
    "FSDP/ZeRO-3 reconstructs weights just-in-time: all-gather in forward, all-gather + reduce-scatter in backward, prefetched to overlap matmuls &mdash; \\(3\\times\\) #params total."
  ],
  "references": [
    {
      "label": "CS336 Lecture 8 code — lecture_08.py (Percy Liang)",
      "url": "https://github.com/stanford-cs336/spring2025-lectures/blob/main/lecture_08.py"
    },
    {
      "label": "CS336 Lecture 8 interactive trace (Percy Liang)",
      "url": "https://stanford-cs336.github.io/spring2025-lectures/?trace=var/traces/lecture_08.json"
    },
    {
      "label": "PyTorch torch.distributed documentation",
      "url": "https://pytorch.org/docs/stable/distributed.html"
    },
    {
      "label": "Li et al. 2020 — PyTorch Distributed (DDP, gradient bucketing)",
      "url": "https://arxiv.org/abs/2006.15704"
    },
    {
      "label": "Zhao et al. 2023 — PyTorch FSDP",
      "url": "https://arxiv.org/abs/2304.11277"
    },
    {
      "label": "NCCL performance / how to reason about collectives",
      "url": "https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md"
    },
    {
      "label": "stas00 — all_reduce bandwidth benchmark",
      "url": "https://github.com/stas00/ml-engineering/blob/master/network/benchmarks/all_reduce_bench.py"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Setup",
      "q": "On a CPU-only machine, <code>setup()</code> succeeds but the lecture's DDP loop fails at its gradient all-reduce. Why?",
      "options": [
        "It fell back to gloo, which has no blocking collectives.",
        "It fell back to gloo, which has no in-place <code>all_reduce</code>.",
        "It fell back to gloo, which cannot reduce float tensors.",
        "It fell back to gloo, which has no <code>ReduceOp.AVG</code>."
      ],
      "answer": 3,
      "explain": "<code>AVG</code> is available only with NCCL. On gloo, all-reduce with <code>SUM</code> and divide by the world size."
    },
    {
      "id": 2,
      "section": "Setup",
      "q": "A job runs one process per GPU on two nodes with 8 GPUs each, in a single process group. What are the world size and the highest rank?",
      "options": [
        "16 and 15",
        "16 and 7",
        "8 and 7",
        "2 and 15"
      ],
      "answer": 0,
      "explain": "World size counts all processes in the group, and ranks run from 0 to \\(n-1\\). The 0&ndash;7 numbering that restarts on each node is the <em>local</em> rank."
    },
    {
      "id": 3,
      "section": "Collectives",
      "q": "Rank \\(r\\) of 4 holds <code>t = [0,1,2,3] + r</code>, runs <code>old = t</code>, then calls <code>dist.all_reduce(t, op=SUM)</code>. What is <code>old</code> on rank 2 afterwards?",
      "options": [
        "[2, 3, 4, 5]",
        "[3, 4, 5, 6]",
        "[6, 10, 14, 18]",
        "[8, 12, 16, 20]"
      ],
      "answer": 2,
      "explain": "<code>all_reduce</code> overwrites its input, and <code>old</code> is a second name for the same tensor, so it shows the sum. To keep [2, 3, 4, 5] you need <code>t.clone()</code>."
    },
    {
      "id": 4,
      "section": "Collectives",
      "q": "Rank \\(r\\) of 4 holds <code>[0,1,2,3] + r</code> and calls <code>reduce_scatter_tensor</code> with <code>SUM</code>. What does rank 1 receive?",
      "options": [
        "[2]",
        "[10]",
        "[6]",
        "[6, 10, 14, 18]"
      ],
      "answer": 1,
      "explain": "The elementwise sum is [6, 10, 14, 18] and rank 1 keeps slice 1. [2] is rank 1's own unreduced slice, and the full vector is what an all-reduce would return."
    },
    {
      "id": 5,
      "section": "Collectives",
      "q": "What does <code>async_op=True</code> let a rank do that <code>async_op=False</code> does not?",
      "options": [
        "Issue its collectives in a different order from the others",
        "Compute on other tensors while the transfer is in flight",
        "Use the reduced tensor before calling <code>.wait()</code> on it",
        "Leave out a collective when its own data is not ready yet"
      ],
      "answer": 1,
      "explain": "The call returns a handle at once, so communication and compute can overlap until <code>.wait()</code>. Every rank must still issue the same collectives in the same order, and the output is undefined until the wait."
    },
    {
      "id": 6,
      "section": "Benchmarking",
      "q": "Four ranks all-reduce a 400&nbsp;MB tensor in 2&nbsp;ms. What per-rank bandwidth does the lecture's formula report?",
      "options": [
        "150 GB/s",
        "200 GB/s",
        "1,200 GB/s",
        "300 GB/s"
      ],
      "answer": 3,
      "explain": "The ranks together send \\(2 \\cdot 3 \\cdot 400\\) MB = 2.4&nbsp;GB, and dividing by \\(4 \\times 2\\) ms gives 300&nbsp;GB/s. Leaving out the division by <code>world_size</code> gives 1,200, the aggregate over all ranks."
    },
    {
      "id": 7,
      "section": "Benchmarking",
      "q": "The bandwidth code counts \\(2(n-1)\\) messages for all-reduce but \\(n-1\\) for reduce-scatter. Where does the difference come from?",
      "options": [
        "The reduced slices are not sent on to the other ranks.",
        "Each rank starts with an input that is half as large.",
        "Each transfer is counted at the sender but not the receiver.",
        "The reduction runs on half of the ranks at a time."
      ],
      "answer": 0,
      "explain": "All-reduce is a reduce-scatter plus an all-gather, and each leg moves \\((n-1)/n\\) of the message per rank. Reduce-scatter stops after the first leg. Both formulas count sent bytes only, so receivers are not the reason."
    },
    {
      "id": 8,
      "section": "DDP",
      "q": "Which communication step turns a single-GPU training loop into the lecture's data-parallel loop?",
      "options": [
        "an all-reduce of the loss before <code>backward()</code>",
        "an all-gather of activations after each layer",
        "an all-reduce of the gradients before <code>step()</code>",
        "an all-reduce of the parameters after <code>step()</code>"
      ],
      "answer": 2,
      "explain": "Each rank computes its own loss and gradients on its slice; averaging the gradients makes every optimizer step identical. Averaging parameters after separate AdamW steps is a different algorithm, because each rank's moments would drift apart."
    },
    {
      "id": 9,
      "section": "DDP",
      "q": "An SGD run on 8 GPUs uses a mean loss on each rank. Someone changes the gradient all-reduce from <code>AVG</code> to <code>SUM</code>. What is the new run equivalent to?",
      "options": [
        "8&times; the batch size",
        "8&times; the learning rate",
        "1/8 of the learning rate",
        "\\(\\sqrt{8}\\)&times; the learning rate"
      ],
      "answer": 1,
      "explain": "The sum of eight per-rank means is 8 times the full-batch mean gradient. The batch itself has not changed. AdamW would hide most of this, because it divides by the gradient's own scale."
    },
    {
      "id": 10,
      "section": "DDP",
      "q": "In production DDP, which gradient bucket is sent first, and what compute does that transfer overlap?",
      "options": [
        "the last layers' bucket, during backward through earlier layers",
        "the first layers' bucket, during backward through later layers",
        "the last layers' bucket, during the next step's forward pass",
        "the first layers' bucket, during the optimizer's update step"
      ],
      "answer": 0,
      "explain": "Backward runs from the last layer to the first, so the last layers' gradients are ready first and travel while the rest of the backward pass continues. The first layers' gradients are ready last and have little left to overlap with."
    },
    {
      "id": 11,
      "section": "Tensor parallel",
      "q": "In the tensor-parallel MLP (batch 128, width 1024, 4 ranks), what is the shape of <code>x</code> after the local matmul, and after the gather and concatenation?",
      "options": [
        "32&times;1024, then 128&times;1024",
        "128&times;256, then 512&times;256",
        "128&times;1024, then 128&times;4096",
        "128&times;256, then 128&times;1024"
      ],
      "answer": 3,
      "explain": "Each rank owns a 1024&times;256 slice of the weight, so it produces 256 of the 1024 output features for the whole batch, and concatenating along <code>dim=1</code> restores the width. Splitting the batch into 32 rows is data parallelism."
    },
    {
      "id": 12,
      "section": "Tensor parallel",
      "q": "The tensor-parallel toy applies GELU to each rank's shard before gathering. Why does this match the unsharded layer?",
      "options": [
        "The gather sums the shards after GELU.",
        "GELU is close to linear on large inputs.",
        "GELU acts on each element separately.",
        "Each rank holds the same activations."
      ],
      "answer": 2,
      "explain": "Column-sharding gives each rank complete output features, so an elementwise function can run before or after the gather. It would fail on partial sums (row-sharding), where the all-reduce has to come first."
    },
    {
      "id": 13,
      "section": "Pipeline",
      "q": "A 4-stage pipeline runs one forward pass over 8 microbatches. How many <code>dist.send</code> calls happen across all ranks?",
      "options": [
        "8",
        "24",
        "32",
        "48"
      ],
      "answer": 1,
      "explain": "There are 3 stage boundaries and each microbatch crosses each one: \\(3 \\times 8 = 24\\). The last stage sends nothing, which rules out 32; 48 counts the matching <code>recv</code> calls too."
    },
    {
      "id": 14,
      "section": "Pipeline",
      "q": "A 4-stage pipeline goes from 4 to 16 microbatches. How does bubble time change relative to useful compute?",
      "options": [
        "It falls from 3/7 to 3/19.",
        "It falls from 1 to 1/4.",
        "It falls from 3/4 to 3/16.",
        "It rises from 3/4 to 3."
      ],
      "answer": 2,
      "explain": "The ratio is \\((p-1)/m\\), so 3/4 becomes 3/16. The values 3/7 and 3/19 are the idle share of <em>total</em> time, \\((p-1)/(m+p-1)\\)."
    },
    {
      "id": 15,
      "section": "FSDP",
      "q": "FSDP frees a layer's full weights right after its forward pass. What does that cost in the backward pass?",
      "options": [
        "a second all-gather of the layer's weights",
        "a second reduce-scatter of the layer's gradients",
        "a second run of the layer's forward computation",
        "a broadcast of the layer's weights from rank 0"
      ],
      "answer": 0,
      "explain": "The weights are needed again to compute gradients, so the shards are gathered twice; with one gradient reduce-scatter that makes \\(3\\times\\) #params. Re-running the forward pass is activation recomputation, a separate technique."
    },
    {
      "id": 16,
      "section": "Hardware",
      "q": "A tensor is sent over one 400&nbsp;Gb/s InfiniBand port instead of over NVLink at 450&nbsp;GB/s each way. Ignoring latency, how much longer does it take?",
      "options": [
        "about 1.1&times;",
        "about 3.6&times;",
        "about 72&times;",
        "about 9&times;"
      ],
      "answer": 3,
      "explain": "400 <em>gigabits</em> per second is 50 gigabytes per second, and \\(450/50 = 9\\). Comparing 450 with 400 directly mixes bytes and bits. This gap is why chatty schemes stay inside a node."
    }
  ]
});
