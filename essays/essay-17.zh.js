/* "The Why" essay — 简体中文 (Lecture 17, policy gradients). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(17, {
  "read": 3,
  "blocks": [
    {
      "p": "剥掉那些缩写，这里的每种 RL 方法都是同一个梯度：\\(\\nabla_\\theta \\mathbb{E}[R] = \\mathbb{E}[\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s, a)]\\)。从当前 policy 采样一个回答，再按 reward 的大小把概率<em>推向</em>它——好答案权重上升；减去 baseline 之后，坏答案才会被压下去。这就是 <strong>REINFORCE</strong>：结构上和 SFT 的 cross-entropy 完全一样，只不过数据是 \\(\\pi_\\theta\\) 自己 on-policy 采样来的，每条样本再按得分加权。"
    },
    {
      "p": "真正的敌人是方差。面对二值的可验证奖励，朴素 REINFORCE 从每个错误答案上得到的梯度都是零，只能从罕见的成功里学习，估计噪声很大。解药是 <strong>baseline</strong>：减去任何只依赖状态的 \\(b(s)\\)，梯度仍然无偏（因为 \\(\\mathbb{E}_a[\\nabla \\log \\pi(a\\mid s)] = 0\\)）；如果选得接近期望 reward，噪声就会大幅下降。在 Percy 的双状态小例子里（reward <code>[11, 9, 0, 2]</code> 中心化为 <code>[1, -1, -1, 1]</code>），样本<strong>标准差</strong>从 <code>5.323</code> 降到 <code>1.155</code>，真正的样本<strong>方差</strong>则从 <code>28.333</code> 降到 <code>1.333</code>（一个经典的小坑：讲义脚本调用的是 <code>torch.std</code>，打印出来的却是「variance」）。减去 \\(V(s) = \\mathbb{E}[R\\mid s]\\)，剩下的就是 <em>advantage</em>。后面的所有算法，不过是估计这一个数的不同配方。"
    },
    {
      "p": "<strong>PPO</strong> 在此之上加了一套严谨的记账，让昂贵的 rollout 可以在多个梯度步里重复使用。它用 importance ratio \\(\\rho = \\pi_\\theta / \\pi_{\\theta_{\\mathrm{old}}}\\) 给更新加权，关键是要在 <code>torch.no_grad()</code> 下把 \\(\\pi_{\\theta_{\\mathrm{old}}}\\) <em>detach</em> 掉：如果分子分母同时求导，在 \\(\\pi_\\theta = \\pi_{\\theta_{\\mathrm{old}}}\\) 处梯度会恰好抵消为零。随后 PPO 对 \\(\\rho\\) 在 \\([1{-}\\epsilon, 1{+}\\epsilon]\\) 上做单侧 <strong>clip</strong>：往有利方向越界时不再继续推动，但若偏往反方向仍保留完整惩罚。另一种常见的约束是 KL 惩罚；课程代码逐 token 用 Schulman 提出的无偏、非负、低方差 <strong>k3 estimator</strong> 来估计 \\(D_{\\mathrm{KL}}(\\pi_\\theta\\,\\|\\,\\pi_{\\mathrm{ref}})\\)：\\(\\mathbb{E}_{\\pi_\\theta}[\\pi_{\\mathrm{ref}}/\\pi_\\theta - \\log(\\pi_{\\mathrm{ref}}/\\pi_\\theta) - 1]\\)。"
    },
    {
      "p": "<strong>GRPO</strong> 保留 PPO 的 clipping，加上对参考 policy 的 KL 惩罚，并删掉吃显存的 critic：对每个 prompt 采样一组共 \\(G\\) 个回答，用组内均值当 baseline。<strong>Dr. GRPO</strong> 进一步指出，原版 GRPO 有两处不易察觉的偏差：除以组内标准差的 \\(1/s_R\\)（会让极易和极难的 prompt 权重过高），以及逐回答的 \\(1/|y_i|\\) 长度归一化（会稀释对长篇错误答案的惩罚，并把奖励集中在简短正确答案上）。去掉这两项，得到的就是干净、无偏的 policy gradient，与 RLOO 只差一个常数因子 \\((G-1)/G\\)。"
    },
    {
      "p": "<strong>DPO</strong> 问了一个离经叛道的问题：对成对偏好来说，到底需不需要 RL 循环？把闭式最优解 \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\) 反解，将隐含的 reward 代入 Bradley-Terry，难以计算的归一化项 \\(Z(x)\\) 就干干净净地消掉了。剩下的是偏好对上的一个有监督分类 loss：四次序列 log-prob 计算（通常合并成两次 batch 前向），没有 reward model，也没有 rollout。"
    },
    {
      "callout": "说到底只有一个梯度：好的加权，差的降权。REINFORCE、PPO、GRPO 和 Dr. GRPO 争的只是怎样用更小的方差、更少的显存、零偏差去估计这个权重；DPO 则发现，对偏好对来说，最优 policy 的闭式解一直就藏在目标函数里。算法种类虽多，其实是同一个想法，只是记账的繁简不同。",
      "kind": "insight"
    },
    {
      "callout": "<strong>2026 春季课程说明：</strong>policy gradient 仍是 Assignment 5 的主干，但 2026 春季把第 17 讲让给了 <strong>Multimodal Models</strong>，梳理视觉语言架构的演进：从对比学习 encoder（CLIP、SigLIP），到基于 connector 的 VLM（LLaVA，以及支持动态分辨率和 MRoPE 的 Qwen2/3-VL），再到 Chameleon 这类使用离散图像 token 的 early-fusion 模型。",
      "kind": "note",
      "title": "2026 春季更新"
    }
  ]
});
