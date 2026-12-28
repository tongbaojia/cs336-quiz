/* "The Why" essay — 简体中文 (Extra lecture, policy gradients). Technical terms kept in English;
   math \(..\), <code>/<strong>/<em> as in the English version. Pure ES5 data. */
registerEssayZh(20, {
  "read": 3,
  "blocks": [
    {
      "p": "假如你能用单元测试或精确匹配给模型的回答打分，怎么拿这个分数去训练模型？采样 token 和跑测试都没法求导。<strong>REINFORCE</strong> 靠对数导数恒等式 \\(\\nabla_\\theta \\pi = \\pi\\,\\nabla_\\theta \\log \\pi\\) 绕开了这件事："
    },
    {
      "math": "\\nabla_\\theta\\,\\mathbb{E}[R(s, a)] = \\mathbb{E}\\big[\\nabla_\\theta \\log \\pi_\\theta(a \\mid s)\\, R(s, a)\\big]"
    },
    {
      "p": "从当前 policy 采样回答、打分，再按得分大小提高它的 log-probability。形式上就像在模型自己的回答上做 SFT，只是每条样本按 reward 加权。"
    },
    {
      "p": "麻烦在于噪声太大。面对 0/1 校验器，每个错误回答的梯度都是零，训练只能靠少数碰巧答对的样本。哪怕是连续分数，原始 reward 也会把「状态好」和「动作好」混为一谈。举一个双状态的例子（\\(s_1\\) 中两个动作得分 11 和 9，\\(s_2\\) 中得分 0 和 2）：直接按原始分数更新，会让 \\(s_1\\) 里更差的动作得到 9 的权重，反而高于 \\(s_2\\) 里更好的动作的 2。减去任何只依赖状态的 <strong>baseline</strong> \\(b(s)\\)，梯度依然无偏，因为 \\(\\mathbb{E}_a[\\nabla_\\theta \\log \\pi(a \\mid s)] = 0\\)。把 \\(b(s)\\) 设成该状态的期望 reward \\(V(s)\\)，分数就成了 <em>advantage</em>（分别减去 10 和 1 得到 <code>[1, -1, -1, 1]</code>），样本标准差从 5.323 降到 1.155（方差从 28.333 降到 1.333）。"
    },
    {
      "p": "REINFORCE 每更新一步还要重新采样，白白浪费昂贵的生成算力。<strong>PPO</strong> 用概率比 \\(r_t = \\pi_\\theta / \\pi_{\\theta_{\\mathrm{old}}}\\) 给每个 token 加权，把同一批 rollout 复用好几步。分母必须在 <code>torch.no_grad()</code> 下冻结；如果两边一起求导，梯度在 \\(r_t = 1\\) 处会恰好抵消为零。即便如此，旧样本仍可能把 policy 拉得太远，所以 PPO 在 \\([1-\\epsilon, 1+\\epsilon]\\) 上做单侧 <strong>clipping</strong>：往有利方向走太远时不再给正激励，但往反方向偏离仍保留完整惩罚。"
    },
    {
      "p": "跨 batch 还要加一项对冻结参考模型的 KL 惩罚来防止缓慢漂移，逐 token 用 Schulman 的 <strong>k3</strong> 公式 \\(\\pi_{\\mathrm{ref}}/\\pi_\\theta - \\log(\\pi_{\\mathrm{ref}}/\\pi_\\theta) - 1\\) 来估计，它无偏、非负，在两个 policy 接近时方差也更小。"
    },
    {
      "p": "PPO 要靠一个和 policy 差不多大的 critic 网络去估 \\(V(s)\\)，既占显存，在只有句末 reward 时也难训。<strong>GRPO</strong> 去掉了 critic：对每个 prompt 采样一组共 \\(G\\) 个回答，拿组内均值当 baseline。只做均值中心化（不除以标准差）时，它正好等于无偏留一法（<strong>RLOO</strong>）advantage 的 \\((G-1)/G\\) 倍。原版 GRPO 还会除以组内标准差（带来难度偏差，让几乎全对或几乎全错的题权重偏高），并按回答长度除以 \\(|y_i|\\)（带来长度偏差，稀释对长篇错答的惩罚）；<strong>Dr. GRPO</strong> 把这两项都去掉了。省掉 critic 的代价是生成量变大，而且全组得分一样时什么也学不到。"
    },
    {
      "p": "手里只有成对偏好数据时，<strong>DPO</strong> 问的是：能不能根本不跑 RL？把带 KL 约束的最优解 \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\) 反解出来，用 policy 表示 reward，再代入 Bradley-Terry，算不出来的归一化项 \\(Z(x)\\) 就消掉了。剩下的只是偏好对上的有监督 loss，只要两个模型，也不用做 rollout。代价是数据会过时：固定样本对跟不上 policy 现在常犯的错，而且只推大 margin 的 loss 还可能把好答案和坏答案的概率一起往下压。"
    },
    {
      "callout": "这里的方法都建立在同一个想法上：把回答和 baseline 比较，再在不走太远的前提下更新。REINFORCE、PPO、GRPO 和 Dr. GRPO 是在方差、显存和生成开销之间做权衡；DPO 干脆省掉生成，换来的代价是退回 off-policy。",
      "kind": "insight"
    }
  ]
});
