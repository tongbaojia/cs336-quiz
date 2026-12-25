/* "The Why" essay — 简体中文 (Lecture 8). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(8, {
  "read": 3,
  "blocks": [
    {
      "p": "理论给并行标出价格，代码则让你看清底层机制其实有多精简。斯坦福在 <strong>Spring 2026 把第 7 讲和第 8 讲对调</strong>，先讲这节可执行的代码课，<em>再</em>讲 3D 并行的幻灯片。等你亲手拉起几个 rank，撞上一次真实的 collective 死锁，再用十行 PyTorch 验证 <code>all_reduce = reduce_scatter + all_gather</code>，那些成本示意图就都变成了具体的字节数。去掉框架，分布式训练只剩三个 NCCL collective（<code>all_reduce</code>、<code>all_gather</code>、<code>reduce_scatter</code>，另有 MoE 用的 <code>all_to_all</code>，以及 pipeline 用的点对点 <code>send</code>/<code>recv</code>）和一条铁律：同一个 group 里的每个 rank 必须以相同顺序调用相同的 collective，否则作业会一直卡住，直到超时终止。"
    },
    {
      "p": "给这些 collective 测一次速，马上就会撞上<strong>带宽墙</strong>。在 H100 节点上，HBM 约 3.35&nbsp;TB/s；节点内的 <strong>NVLink 4.0</strong> 降到约 900&nbsp;GB/s，这还是双向相加的数（单向 450）；PCIe 5.0 插槽单向约 64&nbsp;GB/s；跨节点的 400&nbsp;Gb/s InfiniBand 端口约 50&nbsp;GB/s。NCCL 实际只能跑到 NVLink 标称值的一部分：课上 4 卡 <code>all_reduce</code> 在 2025 年测得约 275&nbsp;GB/s（2026 年重跑测得 <code>all_reduce</code> 为 366–426&nbsp;GB/s、<code>reduce_scatter</code> 为 450–490&nbsp;GB/s，日志未写明 GPU 型号）。测带宽本身也有坑，因为你面对的是<strong>两层异步</strong>：GPU stream（<code>torch.cuda.synchronize()</code>）和各自独立的 rank 进程（<code>dist.barrier()</code>）。漏掉前者，测到的是 Python 派发的时间；漏掉后者，测到的是 rank 之间互相等待的时间，都不是链路速度。设有 \\(p\\) 个 rank，实际耗时为 \\(T\\)，all-reduce 的数据为 \\(S\\) bytes，reduce-scatter 每个 rank 的输入为 \\(D\\) bytes，则："
    },
    {
      "math": "B_{\\text{eff}}^{\\text{all-reduce}} = \\frac{2(p-1)}{p}\\frac{S}{T}, \\qquad B_{\\text{eff}}^{\\text{reduce-scatter}} = \\frac{p-1}{p}\\frac{D}{T}"
    },
    {
      "p": "原语验证无误之后，最简版 <strong>DDP</strong> 真的只比单卡训练多一行：在 <code>optimizer.step()</code> 之前加上 <code>dist.all_reduce(param.grad, op=ReduceOp.AVG)</code>。用 <code>AVG</code> 而不是 <code>SUM</code>，因为每个 rank 只对自己那 \\(1/p\\) 的 batch 求了平均（在 SGD 下，误用 <code>SUM</code> 等于悄悄把学习率乘以 \\(p\\)；AdamW 的归一化会抵消掉大部分，但 gradient clipping 看到的范数仍然大了 \\(p\\) 倍）。最简版 TP 按宽度切分权重，再做 all-gather；最简版 PP 用 <code>send</code>/<code>recv</code> 传递 micro-batch。每个 rank 在一次 <code>all_reduce</code> 里搬运 \\(\\frac{2(p-1)}{p}S \\approx 2S\\) bytes，同样大小的输入做 <code>reduce_scatter</code> 只需一半，所以整个成本模型数一数字节就能得出来。"
    },
    {
      "p": "但正确不等于快。最朴素的写法是等 backward 全部跑完，再逐个参数同步做 all-reduce：计算时网络闲着，通信时 tensor core 闲着。生产级 DDP 会把梯度<strong>分桶</strong>（每桶约 25&nbsp;MB），哪个桶的梯度算完了，backward hook 就立刻对它发起 <code>async_op=True</code> 的 all-reduce。靠后的层梯度最先算好，它们的通信就和靠前各层的 backward matmul 重叠进行。数学上什么都没变，实际耗时却大幅下降。重叠是调度问题，不是换一种 collective。"
    },
    {
      "callout": "这份代码没有讲到 <strong>FSDP</strong>，但用的是同一批原语，外加一条纪律：<strong>全部分片，用到时才 gather。</strong>某一层做 matmul 之前才把它的参数 all-gather 进来，用完立刻释放；backward 时再来一遍，然后对梯度做 reduce-scatter（2 次 all-gather + 1 次 reduce-scatter = \\(3\\times\\) #params）。同时，趁当前层还在计算，异步预取下一层的参数。<code>FullyShardedDataParallel</code> 把这些全藏了起来；亲手用 NCCL 原语搭一遍，才算真正明白那一行封装背后的真实开销。",
      "kind": "key"
    }
  ]
});
