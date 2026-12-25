/* "The Why" essay — 简体中文 (Lecture 11, scaling laws). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(11, {
  "read": 3,
  "blocks": [
    {
      "p": "Chinchilla 告诉你参数量和 token 数怎么分配最优，然后就在难题开始之前离场了：width 取多大，学习率取多大，batch 取多大，以及回答这些问题的 sweep 怎么才跑得起。它之后的公开配方（Cerebras-GPT、MiniCPM、DeepSeek）讲的正是这些：各家实验室真正在用的那一层工程。"
    },
    {
      "p": "第一，超参数会随规模漂移，而你没法在目标规模上调参。<strong>μP</strong> 重新设定初始化和各层学习率的缩放方式（对 Adam 来说，隐藏层学习率按 \\(\\Theta(1/n_{\\mathrm{in}})\\) 缩放），使 activation 以及更新一步之后的特征变化量，在任何 width 下都保持 \\(\\Theta(1)\\)，最优的基础学习率也就固定不动。在窄的 proxy 模型上调好，就能 zero-shot 迁移到宽得多的模型。不过它只管 width，不管 critical batch size；可学习的 RMSNorm gain，或者较强的 decoupled weight decay（0.1），也会让它失效。DeepSeek 干脆不用 μP，直接拟合 \\(\\eta^*(C)\\) 和 \\(B^*(C)\\) 随规模变化的经验规律。"
    },
    {
      "p": "第二，用 cosine schedule 跑 Chinchilla 网格贵得离谱：cosine 的整条曲线都绑定在预先设好的终点步数 \\(T\\) 上，每个 token 预算都得从头训一次，\\(O(n)\\) 的 sweep 就变成了 \\(O(n^2)\\)。解法是 <strong>WSD</strong>（warmup–stable–decay）：只训<em>一条</em>长长的恒定学习率主干，沿途保存 checkpoint，再在每个目标预算 \\(D_i\\) 处分出一小段便宜的 decay（约 10%）。这样 sweep 的成本降到接近 \\(O(n)\\)，decay 阶段还正好适合掺入最干净的数据做退火（annealing）。"
    },
    {
      "p": "第三，Chinchilla 假设新鲜 token 无穷无尽，而真实语料会用完。<strong>Data-constrained</strong> scaling law 表明，重复约 4 个 epoch 以内几乎没有损失，再往后收益就逐渐衰减，而且无论重复多少遍，价值都不会超过不重复 token 量的约 16.4 倍（\\(R_D^* \\approx 15.4\\)）。一旦超过一个 epoch，代入 scaling 公式的就必须是<em>有效</em>数据量 \\(D'\\)，否则外推出来的只是乐观的幻想。"
    },
    {
      "p": "第四，也是分量最重的一条：经济账。Chinchilla 最小化的是<em>训练</em>算力 \\(6ND\\)，但模型上线之后，一辈子的总账是 \\(C_{\\mathrm{total}} \\approx 6ND + 2ND_{\\mathrm{inf}}\\)。把推理量算进来，最优点就移向更小的 \\(N\\)、更多的 token：Llama 3 8B 训练了 15T token，即 <strong>1,875 tokens/param</strong>，约为 Chinchilla 20:1 的 94 倍。就连训练算力意义上的最优比例也不是常数，已发表的拟合结果从 20:1（Chinchilla）、39:1（Llama 3 IsoFLOP）、96:1（Hunyuan，按激活参数算）一直到 192:1（MiniCPM）。前沿还在往前走：Spring 2026 加入了 <strong>Muon</strong>（用约 5 步 Newton–Schulz 迭代把二维隐藏层权重的动量矩阵正交化，每一步都只是普通的 matmul；Kimi K2 就是用它训练的）。这也提醒我们，要公平地比较优化器，就得在算力 \\(C\\) 和 \\(D/N\\) <em>两个</em>维度上都重新调学习率和 weight decay。"
    },
    {
      "callout": "20:1 从来不是自然定律，它只是某一种数据配比、某一种架构、某一种优化器下，训练算力的最优解。在小模型上调参，用 μP 迁移；复用 WSD 主干；按有效 epoch 计数；为了推理的经济性，有意 over-train。偏离教科书版 Chinchilla 的做法里，有些是配方变了，最优点跟着移动；其余的，则是实验室在优化自己真正要付的那笔账。而且直到今天，也没有一个成熟的联合 scaling law，能把预训练、SFT 和 RLVR 统一起来。说一个模型「最优」之前，先说清楚目标是什么。",
      "kind": "insight"
    }
  ]
});
