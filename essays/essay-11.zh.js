/* "The Why" essay — 简体中文 (Lecture 11, scaling laws). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(11, {
  "read": 3,
  "blocks": [
    {
      "p": "Chinchilla 告诉你参数量和 token 数怎么分配最优，然后就在难题开始之前离场了：width 取多大，学习率、batch、优化器怎么选，以及回答这些问题的 sweep 怎么才跑得起。之后的公开配方（MiniCPM、DeepSeek、Qwen、StepFun、Kimi K2）讲的正是这些：各家实验室真正在跑的那一层工程。"
    },
    {
      "p": "第一，用 cosine schedule 跑 Chinchilla 网格贵得离谱：cosine 的整条曲线都绑死在预设终点 \\(T\\) 上，每个 token 预算都得从头训一次，\\(O(n)\\) 的 sweep 就变成了 \\(O(n^2)\\)。解法是 <strong>WSD</strong>（warmup–stable–decay）：只训<em>一条</em>长长的恒定学习率主干，沿途保存 checkpoint，再在每个目标预算 \\(D_i\\) 处分出一小段便宜的 decay（约 10%）。这样 sweep 成本降到接近 \\(O(n)\\)，终点 loss 持平 cosine，decay 阶段还正好用来掺入最干净的数据做退火（annealing）。"
    },
    {
      "p": "第二，超参数会随规模漂移，应对路线分两派。<strong>μP</strong> 重新设定初始化和各层学习率的缩放方式（对 Adam 来说，隐藏层学习率按 \\(\\Theta(1/n_{\\mathrm{in}})\\) 缩放），让 activation 和单步特征更新在任何 width 下都保持 \\(\\Theta(1)\\)，从而在窄 proxy 上调好基础学习率并 zero-shot 迁移到宽模型。它只管 width，不管 critical batch size；可学习的 RMSNorm gain、Lion 或较强的 decoupled weight decay（0.1）也会打破迁移。DeepSeek 和 StepFun 干脆不用 μP，直接拟合漂移规律：StepFun 的 <strong>Step Law</strong> 在平滑近凸的 loss 盆地上得到 \\(B^*(D) = 0.58\\,D^{0.571}\\) 和 \\(\\eta^*(N, D) = 1.79\\,N^{-0.713}D^{0.307}\\)——其中 \\(D\\) 的正指数来自 \\(B^*\\) 随 \\(D\\) 同步放大，换到 WSD 时并不稳健。"
    },
    {
      "p": "第三，优化器对比布满规模陷阱。<strong>Muon</strong> 属于矩阵预条件器，用约 5 步纯 matmul 的 Newton–Schulz 迭代把二维隐藏层权重的动量矩阵近似正交化，省去了 Shampoo 和 SOAP 的二阶缓存；它在小规模 speedrun 上惊艳，但受控实验（Wen 等）发现，它相对调优后的 AdamW 的加速比会随模型增大从 130M 的约 1.4&times; 收缩到 1.2B 的约 1.1&times;。Kimi K2 用 MuonClip 稳稳训完 1T MoE，证明了它在前沿规模可行，但没有同规模 AdamW 对照，仍无法下定论。Marin/Delphi 更是展示了小规模拟合极漂亮却在 \\(10^{23}\\) FLOPs 发散的教训：比较优化器必须各自独立调 LR 和 weight decay，并在算力 \\(C\\) 和 \\(D/N\\) 两个轴上同时检验。"
    },
    {
      "p": "第四，有限语料和真实推理账单改写了教科书版 Chinchilla。<strong>Data-constrained</strong> scaling law 表明，重复约 4 个 epoch 以内几乎接近新鲜数据（约 93% 效率），之后收益衰减，上限约是不重复 token 量的 16.4 倍（\\(R_D^* \\approx 15.4\\)）；超过 1 个 epoch 就必须把<em>有效</em>数据量 \\(D'\\) 代入公式。而模型上线后的总账是 \\(C_{\\mathrm{total}} \\approx 6ND + 2ND_{\\mathrm{inf}}\\)，高推理流量把最优点推向更小的 \\(N\\)、更多的 token：Llama 3 8B 训了 15T token，达 <strong>1,875 tokens/param</strong>，约为 Chinchilla 20:1 的 94 倍。哪怕只算训练算力，公开拟合结果也横跨 20:1（Chinchilla）、39:1（Llama 3）、96:1（Hunyuan 激活参数）到 96–192:1（MiniCPM）。"
    },
    {
      "callout": "20:1 从来不是自然定律，它只是某一种数据配比、某一种架构、某一种优化器下的训练算力最优解。复用 WSD 主干，用 μP 固定学习率或局部拟合漂移，在算力和 D/N 双轴上公平检验优化器，按有效 epoch 计数，再为推理经济性有意 over-train。也别忘了那个悬而未决的缺口：至今还没有成熟的联合 scaling law 把预训练、SFT 和 RLVR 统一起来。说一个模型「最优」之前，先说清楚目标是什么。",
      "kind": "insight"
    }
  ]
});
