/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(8, {
  "read": 3,
  "blocks": [
    {
      "p": "Theory prices parallelism; code reveals how thin the machinery really is — and why Stanford <strong>swapped Lectures 7 and 8 in Spring 2026</strong>, teaching this executable walkthrough <em>before</em> the 3D-parallelism slides. Once you spawn ranks, trigger a real collective deadlock, and watch <code>all_reduce = reduce_scatter + all_gather</code> pass a unit test in ten lines of PyTorch, every cost diagram clicks into concrete byte counts. Strip away the framework and distributed training is three NCCL collectives (<code>all_reduce</code>, <code>all_gather</code>, <code>reduce_scatter</code>, plus <code>all_to_all</code> for MoEs) and one iron rule: every rank must invoke every collective in the same order, or the job hangs forever."
    },
    {
      "p": "Benchmark those collectives and the <strong>bandwidth wall</strong> hits immediately. On an H100 node, HBM runs at ~3.35–3.9&nbsp;TB/s, intra-node <strong>NVLink 4.0</strong> drops to ~900&nbsp;GB/s (with real 4-GPU NCCL <code>all_reduce</code> and <code>reduce_scatter</code> sustaining ~275–490&nbsp;GB/s), PCIe drops far lower (~242&nbsp;GB/s even at PCIe 7.0), and inter-node InfiniBand or Ethernet falls off a cliff. Even measuring bandwidth has a trap: you face <strong>two asynchronous layers</strong> — GPU streams (<code>torch.cuda.synchronize()</code>) and independent rank processes (<code>dist.barrier()</code>). Skip either and you time Python dispatch, not the wire."
    },
    {
      "math": "B_{\\text{eff}}^{\\text{all-reduce}} = \\frac{2(p-1)}{p}\\frac{S}{T}, \\qquad B_{\\text{eff}}^{\\text{reduce-scatter}} = \\frac{p-1}{p}\\frac{D}{T}"
    },
    {
      "p": "With the primitives verified, minimal <strong>DDP</strong> adds literally one line to single-GPU training: <code>dist.all_reduce(param.grad, op=ReduceOp.AVG)</code> before <code>optimizer.step()</code> — <code>AVG</code>, not <code>SUM</code>, because each rank averages a \\(1/p\\) batch shard (using <code>SUM</code> silently multiplies your learning rate by \\(p\\)). Minimal TP shards weight width and all-gathers; minimal PP passes micro-batches with <code>send</code>/<code>recv</code>. Because each rank moves \\(\\frac{2(p-1)}{p}S \\approx 2S\\) bytes in an <code>all_reduce</code> and half that in a <code>reduce_scatter</code>, the entire cost model falls straight out of byte counts."
    },
    {
      "p": "But correct is not fast. A naive loop all-reduces each parameter synchronously after backward ends, leaving the network idle during compute and the tensor cores idle during communication. Production DDP <strong>buckets</strong> gradients (~25&nbsp;MB chunks) and fires <code>async_op=True</code> all-reduces from backward hooks the instant each bucket finishes, overlapping communication of early layers with backward matmuls of deeper ones. The math is untouched; wall-clock time plunges. Overlap is a scheduling problem, not a different collective."
    },
    {
      "callout": "<strong>FSDP in code</strong> is the whole lecture in one discipline: <strong>shard everything, gather just-in-time.</strong> All-gather a layer's parameters right before its matmul, free them right after, reduce-scatter its gradients (2 all-gathers + 1 reduce-scatter = \\(3\\times\\) #params) — and prefetch the next layer's gather asynchronously under the current compute. <code>FullyShardedDataParallel</code> hides all of it; building it from NCCL primitives is how you learn what that one-liner actually costs.",
      "kind": "key"
    }
  ]
});
