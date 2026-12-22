/* "The Why" essay — 简体中文 (Lecture 11, scaling laws). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(11, {
  "read": 3,
  "blocks": [
    {
      "p": "Chinchilla 把最优的参数/token 配比递到你手上，随即在真正棘手的部分到来之前抽身离场：该用多宽的 width、多大的 learning rate、多大的 batch——以及如何负担得起那场回答这些问题的 sweep。它是最后一份完全公开的配方（2022）；自那以后的一切，都是各家实验室真正在跑的工程层。"
    },
    {
      "p": "其一，超参数会随规模漂移，而你无法在目标尺寸上直接调参。<strong>μP</strong> 重新缩放初始化与逐层学习率（对 Adam，隐藏层 LR 按 \\(\\Theta(1/n_{\\mathrm{in}})\\) 缩放），使 activations 及其单步更新后的特征变化在每个 width 下都维持 \\(\\Theta(1)\\)——把最优基础 LR 牢牢钉在原处。在狭窄的 proxy 上调好，再 zero-shot 迁移到宽得多的模型。但它只管 width、不管 critical batch size，且可学习的 RMSNorm gain 或过强的 decoupled weight decay（0.1）仍会击穿它——正因如此，DeepSeek 干脆绕开 μP，直接从小模型拟合 \\(\\eta^*(C)\\) 与 \\(B^*(C)\\) 的经验漂移律。"
    },
    {
      "p": "其二，用 cosine schedule 跑 Chinchilla 网格贵得离谱：cosine 把整条曲线锁死在预设的终点步数 \\(T\\) 上，每个 token 预算都得从零重跑，把 \\(O(n)\\) 的 sweep 拖成 \\(O(n^2)\\)。解法是 <strong>WSD</strong>（warmup–stable–decay）：只训<em>一根</em>长长的恒定 LR 主干，在平台期沿途存下 checkpoints，再在每个目标预算 \\(D_i\\) 处分叉出短促的 ~10% decay 尾巴。Sweep 成本一路压向 \\(O(n)\\)，顺带腾出了在退火期混入最干净数据的天然槽位。"
    },
    {
      "p": "其三，Chinchilla 假设新鲜 token 取之不尽；可真实语料终会枯竭。<strong>Data-constrained</strong> 定律告诉我们：重复在 ~4 epochs 以内几乎不费代价，此后回报陡降，到 ~16× 唯一 token 便趋于饱和（\\(R_D^* \\approx 15\\)）。一旦越过一个 epoch，就必须把<em>有效</em>数据 \\(D'\\) 喂进公式——否则，你的外推不过是盲目乐观的虚构。"
    },
    {
      "p": "其四，经济账上的致命一击。Chinchilla 最小化的是<em>训练</em>算力 \\(6ND\\)，但上线模型的终身账单是 \\(C_{\\mathrm{total}} \\approx 6ND + 2ND_{\\mathrm{inf}}\\)。加上 serving 量，最优点便滑向更小的 \\(N\\)、更多的 token：Llama 3 8B 吃了 15T token——<strong>1,875 tokens/param</strong>，约是 Chinchilla 20:1 的 94×。公开研究里的最优比早已横跨 20:1（Chinchilla）、39:1（Llama 3 IsoFLOP）、96:1（Hunyuan 激活参数）与 192:1（MiniCPM）。前沿仍在演进：2026 春季课新增了 <strong>Muon</strong>（在 tensor cores 上用 5 步 Newton–Schulz 迭代把动量矩阵正交化，已在 Kimi K2 上经受大规模检验），也提醒我们：公平比较优化器，必须在算力 \\(C\\) 与 \\(D/N\\) <em>两个</em>维度上各自重调 LR 与 weight decay。"
    },
    {
      "callout": "20:1 从来就不是自然定律——它只是训练算力的最优解，仅此而已。用 μP 小规模调参再迁移、复用 WSD 主干、按有效 epoch 记账、为了推理经济性刻意 over-train：每一次对教科书式 Chinchilla 的背离，都是实验室在优化它真正要付的账单——甚至时至今日，依然没有一套成熟的联合 scaling law 能把 pretraining、SFT 与 RLVR 串成一条曲线。把一个模型称作「最优」之前，先说清楚你的优化目标。",
      "kind": "insight"
    }
  ]
});
