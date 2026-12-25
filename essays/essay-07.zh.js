/* "The Why" essay — 简体中文 (Lecture 7). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(7, {
  "read": 3,
  "blocks": [
    {
      "p": "用混合精度 Adam 训练一个 70B 模型，<strong>每个参数约需 16 bytes</strong>：光是权重、梯度和优化器状态就超过 1 TB，还没算任何 activation。而一块 H100 只有 80&nbsp;GB。计算的基本单位不再是 GPU，而是整个<strong>数据中心</strong>。所有并行策略说的都是同一套 collective 语言，根基是一条恒等式：<strong><code>all_reduce = reduce_scatter + all_gather</code></strong>，通信量约为消息大小的 \\(2\\times\\)（对梯度而言即 \\(2\\times\\) #params），在带宽受限时已是最优。"
    },
    {
      "p": "先看<strong>数据并行（DDP）</strong>和 <strong>ZeRO</strong>。DDP 切分 batch，每步对梯度做一次 <code>all_reduce</code>（\\(2\\times\\) #params）：算力线性扩展，显存却<em>一点没省</em>。由于 <code>all_reduce</code> 可以拆成 <code>reduce_scatter</code> 加 <code>all_gather</code>，<strong>ZeRO-1</strong> 把优化器状态分片到 \\(D\\) 个 rank（\\(4 + K/D\\) B/param，其中 4 是 bf16 的权重加梯度，\\(K = 12\\) 是 fp32 主权重加 Adam 的一阶、二阶矩），<strong>ZeRO-2</strong> 再把梯度也分片（\\(2 + (2+K)/D\\)），带宽开销<em>完全不变</em>，仍是 \\(2\\times\\) #params。<strong>ZeRO-3 / FSDP</strong> 连参数也分片（\\((4+K)/D\\)），通信量升到 \\(3\\times\\) #params（两次 all-gather 加一次 reduce-scatter），并在当前层做 matmul 的同时预取下一层。要注意的是，ZeRO 1–3 都不能减少 <strong>activation 显存</strong>。"
    },
    {
      "p": "想切分 activation，或者想在慢速链路上也跑得动，就得切模型本身，而且要顺着<strong>带宽悬崖</strong>来切：节点内是 NVLink，节点间是 InfiniBand（TPU pod 则换成环面网格，只有相邻芯片之间才快）。<strong>Tensor Parallelism（TP）</strong>沿宽度切开 matmul：没有 bubble，对 batch size 也没有要求，但每个 Transformer 层在关键路径上前向有两次 all-reduce，反向还有两次，所以只能留在单节点内（8 卡服务器上走 NVLink，\\(\\text{TP} \\le 8\\)）。<strong>Pipeline Parallelism（PP）</strong>把不同的层放到不同节点上，只需点对点传输 \\(bsh\\) 大小的 activation，通信量很小，代价是 \\(p\\) 个 stage、\\(m\\) 个 micro-batch 时有 <strong>\\((p-1)/m\\) 的 pipeline bubble</strong>（空闲时间与有效计算时间之比）。要压低它，就得用大 batch，或者用 zero-bubble 调度，把计算权重梯度的工作塞进空闲时段。"
    },
    {
      "p": "即使用了 TP，仍有 \\(10sbh\\) bytes 的逐点 activation（norm、dropout、block 输入）在每个 rank 上各存一份。给 TP 配上 <strong>Sequence Parallelism（SP）</strong>，把那些 all-reduce 换成沿序列维度的 all-gather 和 reduce-scatter，再对随序列长度平方增长的 attention 项做选择性重算（FlashAttention 根本不存的正是这一项），每层的 activation 显存（按 BF16 activation 加 1-byte dropout mask 计）才终于随 rank 数 \\(t\\) 按 \\(1/t\\) 下降：<strong>\\(sbh(34/t)\\) bytes</strong>。"
    },
    {
      "math": "\\mathrm{AllReduce} = \\mathrm{AllGather}\\!\\circ\\!\\mathrm{ReduceScatter}, \\qquad \\frac{T_{\\text{bubble}}}{T_{\\text{useful}}} = \\frac{p-1}{m}, \\qquad \\text{Act}_{\\text{TP+SP}} = \\frac{34\\,sbh}{t}\\;\\text{bytes}"
    },
    {
      "p": "<strong>3D parallelism</strong> 按严格的层级把这些切法叠起来：TP+SP 用满一个节点内的 GPU，PP 跨节点切，直到整个模型放得下，剩下的 GPU 全部用来做 DP（前沿训练还会加上 Expert Parallelism 或 Context Parallelism）。这样扩展到几千张卡，单卡利用率仍能大致持平。"
    },
    {
      "callout": "注意，这一整套并行方案其实只用两种货币计价：数据并行一族按 <strong>#params</strong> 算（一次梯度 all-reduce 是 \\(2\\times\\)，FSDP 是 \\(3\\times\\)），TP 和 PP 按 <strong>activation</strong>（\\(bsh\\)）算；它们也受制于同一道带宽悬崖（NVLink 与 InfiniBand 之隔）。所以你选的从来不是并行方案，而是显存、带宽、batch size 这三样稀缺资源里，哪一样你最花得起。",
      "kind": "insight"
    }
  ]
});
