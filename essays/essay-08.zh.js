/* "The Why" essay — 简体中文 (Lecture 8). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(8, {
  "read": 3,
  "blocks": [
    {
      "p": "理论给并行策略标好了价，代码却揭示了这套机制究竟有多薄——也解释了为何斯坦福在 <strong>Spring 2026 把第 7 讲与第 8 讲互换</strong>，把这节可运行的代码实操摆在 3D 并行理论幻灯片<em>之前</em>。一旦你亲手拉起多个 rank、撞上一次真实的 collective 死锁、并在十行 PyTorch 里把 <code>all_reduce = reduce_scatter + all_gather</code> 跑成单元测试，所有代价图便瞬间落地为实打实的字节数。剥掉框架，分布式训练不过是三个 NCCL collective（<code>all_reduce</code>、<code>all_gather</code>、<code>reduce_scatter</code>，外加 MoE 用的 <code>all_to_all</code>）和一条铁律：每个 rank 必须按相同顺序调用每一个 collective，否则作业就会永远挂死。"
    },
    {
      "p": "一测这些 collective，<strong>带宽墙</strong>便迎面撞来。在 H100 节点上，HBM 跑到约 3.35–3.9&nbsp;TB/s，节点内 <strong>NVLink 4.0</strong> 掉到约 900&nbsp;GB/s（4 卡实测 NCCL <code>all_reduce</code> 与 <code>reduce_scatter</code> 稳定在约 275–490&nbsp;GB/s），PCIe 再跌一截（即便 PCIe 7.0 也仅约 242&nbsp;GB/s），跨节点的 InfiniBand 或以太网更是断崖式下跌。连测速本身都藏着坑：你同时面对<strong>两层异步</strong>——GPU 流（<code>torch.cuda.synchronize()</code>）与彼此独立的 rank 进程（<code>dist.barrier()</code>）。漏掉任意一个，你量到的都只是 Python 派发开销，而非网线速度。"
    },
    {
      "math": "B_{\\text{eff}}^{\\text{all-reduce}} = \\frac{2(p-1)}{p}\\frac{S}{T}, \\qquad B_{\\text{eff}}^{\\text{reduce-scatter}} = \\frac{p-1}{p}\\frac{D}{T}"
    },
    {
      "p": "原语验明正身后，极简 <strong>DDP</strong> 只需给单卡训练加上恰好一行：在 <code>optimizer.step()</code> 前调用 <code>dist.all_reduce(param.grad, op=ReduceOp.AVG)</code>——必须是 <code>AVG</code> 而非 <code>SUM</code>，因为每个 rank 只对 \\(1/p\\) 的 batch 分片取了均值（误用 <code>SUM</code> 会悄无声息地把学习率乘以 \\(p\\)）。极简 TP 切分权重宽度再 all-gather；极简 PP 用 <code>send</code>/<code>recv</code> 接力传 micro-batch。由于每个 rank 在 <code>all_reduce</code> 中搬运 \\(\\frac{2(p-1)}{p}S \\approx 2S\\) bytes、在 <code>reduce_scatter</code> 中只搬一半，整套代价模型直接从字节账里水落石出。"
    },
    {
      "p": "但正确并不等于快。朴素循环等整个 backward 跑完才逐个参数同步 all-reduce，计算时网络闲着、通信时 tensor cores 闲着。生产级 DDP 会把梯度<strong>分桶</strong>（约 25&nbsp;MB 一桶），某个桶一算完就从 backward hook 里立刻发出 <code>async_op=True</code> 的 all-reduce，让浅层的通信与深层的 backward matmul 重叠起来。数学丝毫未改，墙钟时间却大幅跳水。重叠本质上是调度问题，而非换一种 collective。"
    },
    {
      "callout": "<strong>代码里的 FSDP</strong> 把整堂课凝成一条纪律：<strong>一切皆分片，用时才即时 gather。</strong>某层 matmul 开始前一刻把参数 all-gather 进来，算完立刻释放，再把梯度 reduce-scatter 回去（2 次 all-gather + 1 次 reduce-scatter = \\(3\\times\\) #params）——同时在当前计算的掩护下异步预取下一层的 gather。<code>FullyShardedDataParallel</code> 把这一切藏进了一行 API；亲手用 NCCL 原语搭一遍，你才真正看清那一行到底要花多少代价。",
      "kind": "key"
    }
  ]
});
