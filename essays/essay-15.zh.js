/* "The Why" essay — 简体中文 (Lecture 15, SFT and RLHF). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(15, {
  "read": 3,
  "blocks": [
    {
      "p": "Base model 是一座没有图书管理员的巨型图书馆。Pretraining 让它<em>懂得</em>整个互联网，却<em>不做</em>你要求的任何事——它只会续写文档，不会听从指令。再看一套典型 7B 流水线的账本：base pretraining 要烧掉 <strong>$300k</strong> 算力，而 SFT、成对偏好建模和 RL 的算力各自只要约 <strong>$100</strong>。Post-training 账单的大头其实是人工：SFT 示范 <strong>$25k</strong>，成对排序 <strong>$4k</strong>。Post-training 是手艺活，数据才是护城河。"
    },
    {
      "p": "<strong>SFT</strong> 排在最前，朴素得几乎让人不好意思：就是 teacher-forced cross-entropy，loss 只算在 assistant token 上。LIMA 用 <strong>1,000</strong> 条精选样本就对齐了 65B 模型，约 500 条有针对性的安全样本就能大幅减少模型对有害请求的顺从。这就是<em>表层对齐假说</em>（superficial alignment hypothesis）：能力来自 pretraining，SFT 只是选定人设和格式。但这也是双刃剑：拿 base model 不知道的事实去微调（Gekhman et al.），它学会<em>格式</em>比学会<em>事实</em>更快，结果练出的是自信的幻觉。如今各家又在模糊两个阶段的边界：<strong>mid-training</strong> 把指令数据混进 LR decay 阶段，顺便充当快速试验数据配比的实验场；2026 年的 <strong>agentic SFT</strong> 轨迹（如 Nemotron）则直接监督结构化的工具调用、规划和状态转移。"
    },
    {
      "p": "模仿有两堵墙：上限就是示范者的水平；而且写出理想答案，远比认出理想答案难（<strong>generator–validator gap</strong>——在一项新闻摘要研究里，一位自由撰稿人甚至更喜欢 LM 写的摘要，而不是自己写的）。<strong>RLHF</strong> 把要求从「写出来」换成「这两个哪个更好？」。<strong>Bradley-Terry</strong> reward model 把成对比较转成标量分数：\\(P(y_w \\succ y_l \\mid x) = \\sigma(r_w - r_l)\\)。它的数据来源，如今已演变成两层的<strong>专家标注金字塔</strong>：一层是医学、法律、科学等领域的专家，有的时薪超过 $100；另一层是可规模化的众包和 RLAIF 裁判。"
    },
    {
      "p": "学出来的 reward 只在训练分布附近可信；优化得太狠，policy 就会找到得分很高的胡话——这就是 <strong>reward-model overoptimization</strong>（即 Goodhart 定律——诱因既有 RM 自身容量和数据量的限制，正如 Gao et al. 在无噪声标准标签下依然观察到的那样，也有偏好标注噪声，例如 AlpacaFarm 在人类偏好和带噪声 LM 偏好下都会出现，换成无噪声 LM 裁判则不出现）。所以要用 KL 惩罚把 policy 拴在 SFT 参考模型附近：\\(\\max\\,\\mathbb{E}[r] - \\beta\\,D_{\\mathrm{KL}}(\\pi\\,\\|\\,\\pi_{\\mathrm{ref}})\\)。调得好时，<strong>1.3B</strong> 的 InstructGPT（PPO-ptx）在人类偏好上胜过 <strong>175B</strong> 的 GPT-3；代价则不声不响：mode collapse、熵下降、概率校准变差。"
    },
    {
      "p": "<strong>DPO</strong> 问的是：到底需不需要 RL 循环？KL 正则化目标有闭式最优解 \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\)，于是可以反解出隐含的 reward，代入 Bradley-Terry，消去配分函数 \\(Z(x)\\)，最后只需在偏好对上优化一个简单的 logistic loss——没有 reward model，没有 rollout，初始 loss 为 \\(\\ln 2 \\approx 0.693\\)。它的梯度抬高 \\(y_w\\)、压低 \\(y_l\\)，幅度取决于隐含 reward 的误差。DPO 足够简洁，因此成了开放权重模型的主流做法；不过它默认是离线的（也可以在线迭代，而调好的 PPO 仍能与它打平，甚至更好）。"
    },
    {
      "callout": "Alignment 教的是品味，不是知识。有用的助手本来就潜伏在 base model 里：SFT 让它的语气和工具调用结构浮现出来，RLHF 或 DPO 再加以打磨，方法是在两个回答里选更好的那个，而不是规定一个标准答案。你不是在教模型该知道什么，而是在教它什么叫好，而账单的大头，是人的判断力。",
      "kind": "insight"
    }
  ]
});
