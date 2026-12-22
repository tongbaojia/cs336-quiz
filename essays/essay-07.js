/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(7, {
  "read": 3,
  "blocks": [
    {
      "p": "A 70B model under mixed-precision Adam needs <strong>~16 bytes/param</strong> — over a terabyte for weights, gradients, and optimizer state before a single activation. An H100 holds 80&nbsp;GB. The unit of compute stops being the GPU and becomes the <strong>datacenter</strong>. Every parallelism strategy speaks one language of collectives, anchored by a single optimal identity: <strong><code>all_reduce = reduce_scatter + all_gather</code></strong>, transferring \\(\\approx 2\\times\\) #params in the bandwidth-limited regime."
    },
    {
      "p": "Start with <strong>Data Parallelism (DDP)</strong> and <strong>ZeRO</strong>. DDP splits the batch and runs one gradient <code>all_reduce</code> (\\(2\\times\\) #params) — linear compute, <em>zero</em> memory savings. Because <code>all_reduce</code> factors into <code>reduce_scatter</code> plus <code>all_gather</code>, <strong>ZeRO-1</strong> shards optimizer state across \\(D\\) ranks (\\(4 + K/D\\) B/param) and <strong>ZeRO-2</strong> shards gradients too (\\(2 + (2+K)/D\\)) at the <em>exact same</em> \\(2\\times\\) #params bandwidth cost. <strong>ZeRO-3 / FSDP</strong> shards parameters as well (\\((4+K)/D\\)) for \\(3\\times\\) #params (two all-gathers and one reduce-scatter), prefetching the next layer behind the current matmul. Crucially, none of ZeRO 1–3 shrink <strong>activation memory</strong>."
    },
    {
      "p": "To split activations or survive slow links, cut the model itself — respecting the <strong>bandwidth cliff</strong> between intra-node NVLink and inter-node InfiniBand (or TPU toroidal meshes). <strong>Tensor Parallelism (TP)</strong> slices matmuls along width: zero bubble and no batch-size requirement, but two critical-path all-reduces per block pin it inside a node (\\(\\text{TP} \\le 8\\) over NVLink). <strong>Pipeline Parallelism (PP)</strong> splits layers across nodes with quiet point-to-point \\(bsh\\) transfers, at the cost of a <strong>pipeline bubble fraction \\((p-1)/m\\)</strong> over \\(p\\) stages and \\(m\\) microbatches — demanding large batches (or zero-bubble schedules that slot weight-gradient work into idle gaps)."
    },
    {
      "p": "Even TP leaves \\(10sbh\\) of pointwise activations (norms, dropout, block inputs) replicated on every rank. Pair TP with <strong>Sequence Parallelism (SP)</strong> — replacing those all-reduces with all-gather and reduce-scatter along the sequence axis — plus FlashAttention's selective recomputation, and per-layer activation memory finally scales linearly as <strong>\\(sbh(34/t)\\)</strong>."
    },
    {
      "math": "\\mathrm{AllReduce} = \\mathrm{AllGather}\\!\\circ\\!\\mathrm{ReduceScatter}, \\qquad \\frac{T_{\\text{bubble}}}{T_{\\text{useful}}} = \\frac{p-1}{m}, \\qquad \\text{Act}_{\\text{TP+SP}} = sbh\\left(\\frac{34}{t}\\right)"
    },
    {
      "p": "<strong>3D parallelism</strong> stacks the cuts in strict hierarchy: TP+SP inside a node until layers fit, PP across nodes until depth fits, and DP (plus Expert or Context Parallelism at the frontier) across the remaining GPUs — holding per-GPU utilization roughly flat across thousands of accelerators."
    },
    {
      "callout": "Notice the whole zoo is priced in one currency — <strong>&ldquo;\\(2\\times\\) #params,&rdquo;</strong> a single gradient all-reduce — and governed by one cliff (NVLink vs. InfiniBand). You are never really picking a parallelism scheme; you are picking which scarce resource (memory, bandwidth, or batch size) you can most afford to spend.",
      "kind": "insight"
    }
  ]
});
