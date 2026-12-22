/* "The Why" essay — 简体中文 (Lecture 17, policy gradients). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(17, {
  "read": 3,
  "blocks": [
    {
      "p": "剥掉那些花哨缩写，这里的每一种 RL 方法底层都是同一个梯度：\\(\\nabla_\\theta \\mathbb{E}[R] = \\mathbb{E}[\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s, a)]\\)。从当前 policy 采样一条回答，再按它的 reward 成比例地把概率<em>推向</em>它——好答案加权抬升，坏答案往下压。这就是 <strong>REINFORCE</strong>：结构上与 SFT cross-entropy 别无二致，只不过数据来自 \\(\\pi_\\theta\\) 自己的 on-policy 采样，每条样本再乘上它的得分权重。"
    },
    {
      "p": "真正的敌人是 variance。面对二值可验证奖励，朴素 REINFORCE 只在稀少的成功样本上学到东西，梯度被噪声淹没。解药是 <strong>baseline</strong>：减去任意只依赖状态的 \\(b(s)\\)，期望在数学上严格无偏（因 \\(\\mathbb{E}_a[\\nabla \\log \\pi(a\\mid s)] = 0\\)），噪声却骤然坍缩。在 Percy 的双状态玩具里（<code>[11, 9, 0, 2]</code> 中心化为 <code>[1, -1, -1, 1]</code>），样本 <strong>std</strong> 从 <code>5.323</code> 降到 <code>1.155</code>——而真正的样本 <strong>variance</strong> 则从 <code>28.333</code> 暴跌至 <code>1.333</code>（一个经典细节：讲义脚本调的是 <code>torch.std</code>，打印标签却写成了「variance」）。减去 \\(V(s) = \\mathbb{E}[R\\mid s]\\)，剩下的就是 <em>advantage</em>。此后所有算法，都只是在换着花样估计这一个数字。"
    },
    {
      "p": "<strong>PPO</strong> 是在此之上严密的记账术，让你能把昂贵的 rollout 跨多个梯度步反复利用。它用 importance ratio \\(\\rho = \\pi_\\theta / \\pi_{\\theta_{\\mathrm{old}}}\\) 给更新加权——并且务必在 <code>torch.no_grad()</code> 下<em>冻结</em> \\(\\pi_{\\theta_{\\mathrm{old}}}\\)，否则分子分母同时求导，在 \\(\\pi_\\theta = \\pi_{\\theta_{\\mathrm{old}}}\\) 处梯度会精确抵消为零。PPO 随后将 \\(\\rho\\) <strong>clip</strong> 到 \\([1{-}\\epsilon, 1{+}\\epsilon]\\) 防止步子迈得过大，再配以非负、低方差的 <strong>k3 KL estimator</strong> \\(\\mathbb{E}_p[q/p - \\log(q/p) - 1]\\)。"
    },
    {
      "p": "<strong>GRPO</strong> 保留 PPO 的 clipping 与 k3 KL，干脆删掉吃显存的 critic：对每个 prompt 采样一组 \\(G\\) 条回答，直接拿组均值当 baseline。而正如 <strong>Dr. GRPO</strong> 证明的，清理掉原生 GRPO 的两处隐蔽偏差——去掉 \\(1/s_R\\) 的组标准差除法（避免过度放大极易/极难 prompt）与逐回复的 \\(1/|y_i|\\) 长度归一化（避免稀释长错误答案的惩罚）——就能还原出干净、无偏、类似 RLOO 的策略梯度。"
    },
    {
      "p": "<strong>DPO</strong> 抛出离经叛道的一问：对成对偏好数据，你到底需不需要这套 RL 循环？把闭式最优解 \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\) 反解出来，将隐式 reward 代入 Bradley-Terry，难以计算的配分函数 \\(Z(x)\\) 干干净净地相互抵消。剩下的，是偏好对上的一道监督分类损失——四次序列对数概率前向（通常拼成两次批处理前向），没有 reward model，没有 rollout。"
    },
    {
      "callout": "归根结底只是一个梯度：抬升好的，压低坏的。REINFORCE、PPO、GRPO 与 Dr. GRPO 争论的只是如何用更低方差、更小显存、零偏差去估计那个权重；DPO 则点破，对偏好对而言，最优 policy 本就是藏在目标函数里的闭式解。这座算法动物园，不过是同一个想法披着厚薄不一的记账外衣。",
      "kind": "insight"
    },
    {
      "callout": "<strong>2026 春季课程注记：</strong>虽然 policy gradient 仍是 Assignment 5 的核心骨架，但 2026 春季课将第 17 讲扩展为 <strong>Multimodal Models</strong>——从对比视觉编码器（CLIP、SigLIP）与连接器范式（LLaVA、支持动态分辨率与 MRoPE 的 Qwen2/3-VL），一路讲到 Chameleon 等原生早期融合离散视觉 tokenizer。",
      "kind": "note",
      "title": "Spring 2026 更新"
    }
  ]
});
