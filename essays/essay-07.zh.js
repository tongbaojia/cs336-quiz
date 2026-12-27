/* "The Why" essay — 简体中文 (Lecture 7). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(7, {
  "read": 3,
  "blocks": [
    {
      "p": "“分布式训练”听上去是个庞大的系统，这一讲却让你看到底层机制有多精简：每张 GPU 跑的是同一个程序，彼此只在几个 <strong>collective</strong> 处碰头。亲眼看过 <code>reduce_scatter</code> 接 <code>all_gather</code> 打印出 [6, 10, 14, 18]，和一次 <code>all_reduce</code> 的结果分毫不差，那些成本示意图就都变成了具体的字节数。大部分工作由三个 collective 完成，MoE 再加一个 <code>all_to_all</code>，pipeline 则用普通的 <code>send</code>/<code>recv</code>。铁律只有一条：同一个 group 里的每个 rank 必须以相同顺序调用相同的 collective，否则作业会一直卡住，直到超时终止。"
    },
    {
      "p": "通信为什么值得专门讲一课？因为有<strong>带宽墙</strong>。在 B200 上，HBM 有 8&nbsp;TB/s；到同节点其他 GPU 的 NVLink 5.0，双向相加是 1.8&nbsp;TB/s（单向 900&nbsp;GB/s）；到下一个节点的 400&nbsp;Gb/s InfiniBand 端口，只剩 50&nbsp;GB/s。最后这一步差了 18 倍，所以 NVIDIA 才会造 <strong>NVL72</strong> 这样的机柜，把 72 张 GPU 放进同一个 NVLink 域。程序实际能拿到的只是标称值的一部分：课上 4 卡实测，<code>all_reduce</code> 为 366–426&nbsp;GB/s，<code>reduce_scatter</code> 为 450–490&nbsp;GB/s，日志没有写明 GPU 型号。测速本身也有坑，因为你面对的是<strong>两层异步</strong>：GPU stream（<code>torch.cuda.synchronize()</code>）和各自独立的进程（<code>dist.barrier()</code>）。漏掉前者，测到的是 Python 的耗时；漏掉后者，每个 rank 掐的就不是同一段时间。设有 \\(p\\) 个 rank，耗时为 \\(T\\)，all-reduce 的数据为 \\(S\\) bytes，reduce-scatter 每个 rank 的输入为 \\(D\\) bytes，则："
    },
    {
      "math": "B^{\\text{all-reduce}} = \\frac{2(p-1)}{p}\\frac{S}{T}, \\qquad B^{\\text{reduce-scatter}} = \\frac{p-1}{p}\\frac{D}{T}"
    },
    {
      "p": "有了这些原语，切模型的办法有三种。切 <strong>batch</strong>：data parallelism 只比单卡训练多一步，在 <code>optimizer.step()</code> 之前调用 <code>dist.all_reduce(param.grad, op=ReduceOp.AVG)</code>（误用 <code>SUM</code>，SGD 的学习率就悄悄变成了 \\(p\\) 倍）。切<strong>宽度</strong>：每一层算完都要对 activation 做一次 all-gather。切<strong>深度</strong>：每个 rank 把 microbatch 传给下一个。以课上的 4 层 MLP、4 个 rank 为例，第一种每步每个 rank 发送 24&nbsp;MiB，但只发一次；第二种 forward 只发 1.5&nbsp;MiB，却要停四次，每次所有人一起等；第三种只发 0.5&nbsp;MiB，代价是有 rank 闲着。每种切法各有各的瓶颈，所以大规模训练总是组合着用。"
    },
    {
      "p": "但正确不等于快。课上的写法是等 backward 全部跑完，再逐个参数做 all-reduce：计算时网络闲着，通信时 GPU 闲着。真正的 DDP 会把梯度<strong>分桶</strong>（每桶约 25&nbsp;MB），backward 填满一个桶，就立刻发出去。靠后的层最先算好，它们的梯度在路上时，靠前的层还在计算。数学上什么都没变，等待却大多消失了。重叠是调度问题，collective 还是那个 collective。"
    },
    {
      "callout": "这一切背后其实是同一个问题：一个值以后还要用，是<strong>重算</strong>一遍，<strong>留</strong>在显存里，还是放在<strong>别的 GPU 的显存</strong>里，用时再取？第 8 讲的 <strong>FSDP</strong> 对权重选了第三种：某一层要用时才把参数 all-gather 进来，用完立刻释放，梯度再做 reduce-scatter。PyTorch 用一个封装把这些全藏了起来；亲手写过这些原语，你就知道它到底在传什么。",
      "kind": "key"
    }
  ]
});
