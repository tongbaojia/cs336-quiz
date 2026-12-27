/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(8, {
  "read": 3,
  "blocks": [
    {
      "p": "A 70B model trained with mixed-precision Adam needs <strong>16 bytes per parameter</strong>, over 1.1&nbsp;TB before a single activation. An H100 holds 80&nbsp;GB. The unit of compute becomes the <strong>datacenter</strong>, and every parallelism scheme speaks one language of collectives anchored by <strong><code>all_reduce = reduce_scatter + all_gather</code></strong>. Over a ring of \\(N\\) GPUs, an all-reduce of \\(P\\) bytes costs \\(2(N-1)\\alpha + \\frac{2(N-1)}{N}P/\\beta\\): volume stays near \\(2P\\) at any scale, while latency grows with \\(N\\) and dominates small messages. Network wiring decides which patterns get full speed. Toroidal meshes (TPUs) run rings cheaply; switched fabrics (GPUs) pay more for optics and power so that any chip can reach any other, which MoE <code>all_to_all</code> routing now demands (even pushing TPU 8i/8t toward switched domains, while GB200 NVL72 moves the NVLink cliff from 8 GPUs to 72)."
    },
    {
      "p": "Start with <strong>Data Parallelism (DDP)</strong> and <strong>ZeRO</strong>. DDP splits the batch and runs one gradient <code>all_reduce</code> (\\(2\\times\\) #params): linear compute scaling up to the critical batch size, with <em>zero</em> memory savings. Splitting <code>all_reduce</code> into <code>reduce_scatter</code> plus <code>all_gather</code> lets <strong>ZeRO-1</strong> shard optimizer state across \\(N\\) ranks (\\(4 + K/N\\) B/param, with 4 for BF16 weights and gradients and \\(K = 12\\) for FP32 master weights plus Adam's two moments) and <strong>ZeRO-2</strong> shard gradients too (\\(2 + (2+K)/N\\)) at the <em>same</em> \\(2\\times\\) #params traffic. <strong>ZeRO-3 / FSDP</strong> shards weights as well (\\((4+K)/N\\)) for \\(3\\times\\) #params (two all-gathers and one reduce-scatter), overlapping the next layer's prefetch with the current matmul. Still, ZeRO 1–3 leave <strong>activation memory</strong> untouched and keep spending batch size."
    },
    {
      "p": "To shrink activations or cross the bandwidth cliff between NVLink (450&nbsp;GB/s each way on H100) and InfiniBand (50&nbsp;GB/s per 400&nbsp;Gb/s port), cut the model itself. <strong>Tensor Parallelism (TP)</strong> slices each layer by width: no bubble and no large-batch requirement, yet two blocking all-reduces forward and two backward (\\(8\\,b\\,s\\,h\\frac{t-1}{t}\\) values per layer) pin it inside the fast domain (\\(\\text{TP} \\le 8\\) on an 8-GPU node). <strong>Pipeline Parallelism (PP)</strong> splits layers across nodes with quiet point-to-point \\(bsh\\) transfers, paying a <strong>bubble of \\((p-1)/m\\)</strong> relative to useful work over \\(p\\) stages and \\(m\\) micro-batches (1F1B caps activation buffers at \\(O(p)\\), and zero-bubble schedules fill gaps with weight-gradient work)."
    },
    {
      "p": "TP alone leaves \\(10\\,sbh\\) bytes per layer of pointwise activations (norms, dropout masks, block inputs) replicated on every rank. Pairing TP with <strong>Sequence Parallelism (SP)</strong> splits those along the sequence axis by replacing each all-reduce with an all-gather and reduce-scatter at zero extra traffic; combined with FlashAttention or selective recomputation of the quadratic attention term, per-layer activation memory falls linearly to <strong>\\(34\\,sbh/t\\) bytes</strong>. Modern frontier runs add two more axes: <strong>Expert Parallelism (EP)</strong> keeps MoE expert matrices whole and routes tokens via <code>all_to_all</code> (with grid folding decoupling attention from experts), while <strong>Context Parallelism (CP / Ring Attention)</strong> circulates KV blocks around a ring so million-token sequences fit and quadratic attention compute hides linear transfer."
    },
    {
      "math": "\\mathrm{AllReduce} = \\mathrm{AllGather}\\!\\circ\\!\\mathrm{ReduceScatter}, \\qquad \\frac{T_{\\text{bubble}}}{T_{\\text{useful}}} = \\frac{p-1}{m}, \\qquad \\text{Act}_{\\text{TP+SP}} = \\frac{34\\,sbh}{t}\\;\\text{bytes}"
    },
    {
      "p": "<strong>3D and 4D parallelism</strong> follow a strict recipe governed by global batch per chip: TP+SP or EP inside the fast domain first, PP across nodes until the model fits, DP across the remaining GPUs, and CP in place of DP during long-context phases. That hierarchy holds per-GPU utilization roughly flat from 32 GPUs to tens of thousands, from Llama 3 405B to DeepSeek-V3 and Qwen3."
    },
    {
      "callout": "The whole zoo is priced in two currencies: <strong>#params</strong> for the data-parallel family (\\(2\\times\\) for DDP/ZeRO-1/2, \\(3\\times\\) for FSDP) and <strong>activations</strong> (\\(bsh\\)) for model, expert and context parallelism, all shaped by one bandwidth cliff. Choosing a layout means deciding which scarce resource (memory, bandwidth or batch size) you can most afford to spend.",
      "kind": "insight"
    }
  ]
});
