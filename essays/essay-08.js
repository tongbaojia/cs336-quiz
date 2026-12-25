/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(8, {
  "read": 3,
  "blocks": [
    {
      "p": "Theory prices parallelism; code reveals how thin the machinery really is. Stanford <strong>swapped Lectures 7 and 8 in Spring 2026</strong>, teaching this executable walkthrough <em>before</em> the 3D-parallelism slides. Once you spawn ranks, trigger a real collective deadlock, and watch <code>all_reduce = reduce_scatter + all_gather</code> pass a unit test in ten lines of PyTorch, every cost diagram clicks into concrete byte counts. Strip away the framework and distributed training is three NCCL collectives (<code>all_reduce</code>, <code>all_gather</code>, <code>reduce_scatter</code>, plus <code>all_to_all</code> for MoEs and point-to-point <code>send</code>/<code>recv</code> for pipelines) and one iron rule: every rank in a group must invoke the same collectives in the same order, or the job hangs until a timeout kills it."
    },
    {
      "p": "Benchmark those collectives and the <strong>bandwidth wall</strong> hits immediately. On an H100 node, HBM runs at ~3.35&nbsp;TB/s, intra-node <strong>NVLink 4.0</strong> drops to ~900&nbsp;GB/s with both directions summed (450 each way), the PCIe 5.0 slot gives ~64&nbsp;GB/s each way, and an inter-node 400&nbsp;Gb/s InfiniBand port ~50&nbsp;GB/s. NCCL achieves only part of the NVLink figure: the lecture's 4-GPU <code>all_reduce</code> measured ~275&nbsp;GB/s in 2025 (the 2026 rerun logged 366–426&nbsp;GB/s for <code>all_reduce</code> and 450–490&nbsp;GB/s for <code>reduce_scatter</code>, without naming its GPUs). Even measuring bandwidth has a trap: you face <strong>two asynchronous layers</strong> — GPU streams (<code>torch.cuda.synchronize()</code>) and independent rank processes (<code>dist.barrier()</code>). Skip the first and you time Python dispatch; skip the second and you time ranks waiting for each other, not the wire. With \\(p\\) ranks and wall-clock time \\(T\\), an all-reduce of \\(S\\) bytes and a reduce-scatter whose input is \\(D\\) bytes per rank give:"
    },
    {
      "math": "B_{\\text{eff}}^{\\text{all-reduce}} = \\frac{2(p-1)}{p}\\frac{S}{T}, \\qquad B_{\\text{eff}}^{\\text{reduce-scatter}} = \\frac{p-1}{p}\\frac{D}{T}"
    },
    {
      "p": "With the primitives verified, minimal <strong>DDP</strong> adds literally one line to single-GPU training: <code>dist.all_reduce(param.grad, op=ReduceOp.AVG)</code> before <code>optimizer.step()</code> — <code>AVG</code>, not <code>SUM</code>, because each rank averages a \\(1/p\\) batch shard (under SGD, <code>SUM</code> silently multiplies your learning rate by \\(p\\); AdamW normalizes most of that away, but gradient clipping still sees norms \\(p\\) times too large). Minimal TP shards weight width and all-gathers; minimal PP passes micro-batches with <code>send</code>/<code>recv</code>. Because each rank moves \\(\\frac{2(p-1)}{p}S \\approx 2S\\) bytes in an <code>all_reduce</code> and half that in a <code>reduce_scatter</code> of the same input, the entire cost model falls straight out of byte counts."
    },
    {
      "p": "But correct is not fast. A naive loop all-reduces each parameter synchronously after backward ends, leaving the network idle during compute and the tensor cores idle during communication. Production DDP <strong>buckets</strong> gradients (~25&nbsp;MB chunks) and fires <code>async_op=True</code> all-reduces from backward hooks the instant each bucket finishes, overlapping communication of the last layers, whose gradients are ready first, with backward matmuls of the earlier ones. The math is untouched; wall-clock time plunges. Overlap is a scheduling problem, not a different collective."
    },
    {
      "callout": "The walkthrough stops short of <strong>FSDP</strong>, but the primitives are the same, under one discipline: <strong>shard everything, gather just-in-time.</strong> All-gather a layer's parameters right before its matmul, free them right after, do it again in the backward pass, then reduce-scatter its gradients (2 all-gathers + 1 reduce-scatter = \\(3\\times\\) #params) — and prefetch the next layer's gather asynchronously under the current compute. <code>FullyShardedDataParallel</code> hides all of it; building it from NCCL primitives is how you learn what that one-liner actually costs.",
      "kind": "key"
    }
  ]
});
