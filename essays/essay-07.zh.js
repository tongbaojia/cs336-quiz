/* "The Why" essay — 简体中文 (Lecture 7). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(7, {
  "read": 3,
  "blocks": [
    {
      "p": "在混合精度 Adam 下，一个 70B 模型 <strong>每个参数约需 16 bytes</strong>——光是权重、梯度与优化器状态加起来就超过 1 TB，而这还没算进任何一个 activation。一块 H100 才 80&nbsp;GB，算力的基本单位不再是单卡，而是整座<strong>数据中心</strong>。每一种并行方案都讲着同一套 collective 语言，核心只有一条最优恒等式：<strong><code>all_reduce = reduce_scatter + all_gather</code></strong>，在带宽受限区间的通信量约为 \\(2\\times\\) #params。"
    },
    {
      "p": "先看<strong>数据并行（DDP）</strong>与 <strong>ZeRO</strong>。DDP 切分 batch 并做一次梯度 <code>all_reduce</code>（\\(2\\times\\) #params）——算力线性扩展，显存节省却是<em>零</em>。正因为 <code>all_reduce</code> 可以拆成 <code>reduce_scatter</code> 加 <code>all_gather</code>，<strong>ZeRO-1</strong> 把优化器状态分片到 \\(D\\) 个 rank（\\(4 + K/D\\) B/param），<strong>ZeRO-2</strong> 连梯度也一并分片（\\(2 + (2+K)/D\\)），带宽开销却<em>分毫不增</em>，仍是 \\(2\\times\\) #params。<strong>ZeRO-3 / FSDP</strong> 把参数本身也分片（\\((4+K)/D\\)），通信升至 \\(3\\times\\) #params（两次 all-gather 加一次 reduce-scatter），并把下一层的拉取预取藏在当前 matmul 背后。但切记：ZeRO 1–3 一个都不减少 <strong>activation 显存</strong>。"
    },
    {
      "p": "要切分 activation 或跨过慢速网络，就得切模型本身——同时严守节点内 NVLink 与跨节点 InfiniBand（或 TPU 环形网格）之间的<strong>带宽悬崖</strong>。<strong>Tensor Parallelism (TP)</strong> 沿宽度切开 matmul：没有流水线气泡，也不挑 batch size，但每个 block 关键路径上两次 all-reduce 把它牢牢锁在单节点之内（NVLink 上 \\(\\text{TP} \\le 8\\)）。<strong>Pipeline Parallelism (PP)</strong> 沿深度把层跨节点切开，只传安静的点对点 \\(bsh\\) 激活，代价是 \\(p\\) 阶段、\\(m\\) 个 micro-batch 下的<strong>气泡占比 \\((p-1)/m\\)</strong>——逼着你放大 batch（或采用 zero-bubble 调度，把权重梯度塞进空闲缝隙）。"
    },
    {
      "p": "即便上了 TP，仍有 \\(10sbh\\) 的逐点激活（norm、dropout、block 输入）在每个 rank 上完整复制。给 TP 搭上 <strong>Sequence Parallelism (SP)</strong>——把那些 all-reduce 换成沿序列维度的 all-gather 与 reduce-scatter——再配合 FlashAttention 的选择性重算，每层激活显存才终于线性缩放到 <strong>\\(sbh(34/t)\\)</strong>。"
    },
    {
      "math": "\\mathrm{AllReduce} = \\mathrm{AllGather}\\!\\circ\\!\\mathrm{ReduceScatter}, \\qquad \\frac{T_{\\text{bubble}}}{T_{\\text{useful}}} = \\frac{p-1}{m}, \\qquad \\text{Act}_{\\text{TP+SP}} = sbh\\left(\\frac{34}{t}\\right)"
    },
    {
      "p": "<strong>3D parallelism</strong> 按严格层级把切法叠起来：节点内先用 TP+SP 直到单层塞得下，跨节点再用 PP 直到深度塞得下，其余 GPU 全交给 DP（前沿还会叠加 Expert Parallelism 或 Context Parallelism）——让单卡利用率在数千张卡上几乎纹丝不动。"
    },
    {
      "callout": "注意：这一整座并行方案的「动物园」，都用同一种货币标价——<strong>&ldquo;\\(2\\times\\) #params，&rdquo;</strong>即一次梯度 all-reduce——又受同一道悬崖（NVLink 与 InfiniBand）支配。你从来不是在挑选某种并行策略，而是在挑选：显存、带宽与 batch size 这三样稀缺资源里，哪一样你最花得起。",
      "kind": "insight"
    }
  ]
});
