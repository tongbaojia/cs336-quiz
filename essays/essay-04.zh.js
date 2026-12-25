/* "The Why" essay — 简体中文 (Lecture 4). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(4, {
  "read": 3,
  "blocks": [
    {
      "p": "在稠密 Transformer 里，每个参数都要每个 token 来买单。<strong>Mixture-of-Experts (MoE)</strong> 打破了这份契约：把单个 FFN 换成 \\(N\\) 个并行的 expert，再加一个很小的 router，每个 token 只激活其中 top \\(k\\) 个，总容量（\\(N\\)）和每 token 的 FLOPs（\\(k\\)）从此解耦。Mixtral（总参数 47B，激活 13B）掀起了开放权重 MoE 的浪潮；<strong>DeepSeek-V3</strong> 把这个比例推到极致，<strong>总参数 671B，激活的只有 37B</strong>（每 token 约 5.5%）。它的办法是把 FFN 拆成 <strong>256 个细粒度的 routed expert</strong>（取 top-8），外加 <strong>1 个常驻激活的 shared expert</strong> 负责通用知识，同样的 FLOPs 能换来多得多的路由组合。"
    },
    {
      "p": "这个赌注很简单：<strong>容量便宜，算力昂贵</strong>。参数占的是显存，而显存可以整机架地买；FLOPs 却压在每次 forward 的关键路径上。MoE 用便宜的资源去省昂贵的资源：知识放在那里，哪个 token 需要就去查，不必让每个 token 都把它算一遍。"
    },
    {
      "p": "天下没有免费的午餐。离散的 top-\\(k\\) 选择不可微；放任不管，router 会塌缩到少数几个偏爱的 expert 上，其余的全都饿死（RL 是原则上正确的解法，但梯度方差大、实现复杂，实践中很少用）。Switch Transformer 加了一个辅助的负载均衡 loss \\(\\mathcal{L}_{\\text{bal}} = \\alpha N \\sum_i f_i P_i\\)，把用得过多的 expert 压下去，代价是它会和语言建模的目标打架。DeepSeek-V3 的 <strong>aux-loss-free balancing</strong> 避开了大部分拉扯：给每个 expert 在线更新一个 bias \\(b_i\\)，只加在路由的<em>选择</em>分数上（不影响最终的门控权重），再辅以一个轻量级的序列级均衡项。（数值稳定性要另外处理：让这个很小的 router 用 fp32 计算。）"
    },
    {
      "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}(\\bar{c} - c_i)"
    },
    {
      "p": "在 expert parallelism 下，这些 expert 还分散在不同的 GPU 上。每个 MoE 层都要把 token 发到对应 expert 所在的设备，再把结果收回来：两次带宽受限的 <strong>all-to-all</strong> 通信，只要有 expert 过载就会卡住（还可能触发 token drop，丢哪些 token 取决于同 batch 里的其他内容）。显存也不会变小：全部 \\(N\\) 个 expert 都得常驻显存（一旦 offload，就会付出延迟代价），所以 671B 的 MoE 照样需要装得下 671B 参数的 HBM。省下的是 FLOPs，从来不是显存占用。"
    },
    {
      "p": "FFN 稀疏只是前沿的一半。CS336 2026 年春季版重点讲到，同样的解耦思路如今也用到了 attention 上，针对的是它 \\(O(n^2)\\) 的开销和不断变大的 KV cache：<strong>linear attention</strong> 去掉 softmax，利用结合律把 \\((QK^{\\top})V\\) 改写成 \\(Q(K^{\\top}V)\\)，把历史 KV 信息折叠进固定大小的递推状态；<strong>Mamba-2</strong>、<strong>Gated DeltaNet</strong> 这类门控递推模型加入了随输入变化的衰减，DeltaNet 还引入了写入/擦除门；<strong>DeepSeek Sparse Attention</strong> 则用廉价的低维 indexer 挑出 top-\\(k\\) 个历史 token，只对它们做 attention。纯靠固定大小状态的递推，在长上下文的精确检索上仍然吃亏，所以做到大规模的递推架构多半是<strong>混合架构（hybrid）</strong>：大部分用 linear/SSM 层，每隔几层插入一层完整的 softmax attention。"
    },
    {
      "callout": "MoE 是一顿免费的午餐，只是附了一张系统账单。它和 linear/SSM attention 的混合架构一起，标志着模型从整齐划一的稠密 block 转向按条件、按预算分配的计算。前沿实验室还是照付这笔系统税：最便宜的参数，就是永远不用去算的那个。",
      "kind": "insight"
    }
  ]
});
