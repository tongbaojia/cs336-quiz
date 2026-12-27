/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(7, {
  "read": 3,
  "blocks": [
    {
      "p": "“Distributed training” sounds like a large system. This lecture shows how thin the machinery is: every GPU runs the same program, and the copies meet in a few <strong>collectives</strong>. Once you have watched <code>reduce_scatter</code> followed by <code>all_gather</code> print the same [6, 10, 14, 18] as a single <code>all_reduce</code>, cost diagrams turn into concrete byte counts. Three collectives do most of the work, <code>all_to_all</code> joins them for MoEs, and pipelines use plain <code>send</code>/<code>recv</code>. There is one iron rule: every rank in a group must make the same collective calls in the same order, or the job hangs until a timeout kills it."
    },
    {
      "p": "Why is communication worth a lecture? Because of the <strong>bandwidth wall</strong>. On a B200, HBM runs at 8&nbsp;TB/s. NVLink 5.0 to the other GPUs of the node gives 1.8&nbsp;TB/s with both directions summed (900&nbsp;GB/s each way), and a 400&nbsp;Gb/s InfiniBand port to the next node gives 50&nbsp;GB/s. That last step is a factor of 18, which is why NVIDIA builds racks like the <strong>NVL72</strong>, with 72 GPUs in one NVLink domain. A program gets only part of these figures: the lecture's 4-GPU run logged 366–426&nbsp;GB/s for <code>all_reduce</code> and 450–490&nbsp;GB/s for <code>reduce_scatter</code>, without naming its GPUs. Measuring has a trap of its own, <strong>two asynchronous layers</strong>: GPU streams (<code>torch.cuda.synchronize()</code>) and independent processes (<code>dist.barrier()</code>). Skip the first and you time Python; skip the second and each rank times a different stretch of work. With \\(p\\) ranks and time \\(T\\), an all-reduce of \\(S\\) bytes and a reduce-scatter with \\(D\\) bytes of input per rank give:"
    },
    {
      "math": "B^{\\text{all-reduce}} = \\frac{2(p-1)}{p}\\frac{S}{T}, \\qquad B^{\\text{reduce-scatter}} = \\frac{p-1}{p}\\frac{D}{T}"
    },
    {
      "p": "With the primitives in hand, a model can be cut three ways. Cut the <strong>batch</strong>, and data parallelism adds one thing to single-GPU training: <code>dist.all_reduce(param.grad, op=ReduceOp.AVG)</code> before <code>optimizer.step()</code>. (With <code>SUM</code>, SGD would silently train at \\(p\\) times the learning rate.) Cut the <strong>width</strong>, and every layer ends in an all-gather of activations. Cut the <strong>depth</strong>, and each rank passes microbatches to the next. On the lecture's 4-layer MLP with 4 ranks, the first sends 24&nbsp;MiB per rank and step but only once; the second sends 1.5&nbsp;MiB in the forward pass, in four stops where everyone waits; the third sends 0.5&nbsp;MiB and leaves ranks idle. Each cut has its own bottleneck, so large runs combine them."
    },
    {
      "p": "But correct is not fast. The lecture's loop all-reduces each gradient after the backward pass has ended, so the network idles during compute and the GPUs idle during communication. Real DDP <strong>buckets</strong> gradients (about 25&nbsp;MB) and starts sending a bucket the moment the backward pass has filled it. The last layers finish first, so their gradients travel while the earlier layers are still computing. The math is untouched and most of the waiting disappears. Overlap is a scheduling problem; the collective stays the same."
    },
    {
      "callout": "Behind all of this is one question: when a value is needed again, do you <strong>recompute</strong> it, <strong>keep</strong> it in memory, or keep it in <strong>another GPU's memory</strong> and fetch it? <strong>FSDP</strong>, the subject of Lecture 8, takes the third answer for the weights: all-gather a layer's parameters just before they are used, free them, and reduce-scatter the gradients. One wrapper hides all of it in PyTorch. Having written the primitives yourself, you know what that wrapper sends.",
      "kind": "key"
    }
  ]
});
