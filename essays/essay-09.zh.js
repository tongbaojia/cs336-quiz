/* "The Why" essay — 简体中文 (Lecture 9). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(9, {
  "read": 3,
  "blocks": [
    {
      "p": "给你 10,000 张 GPU 用一个月，你没有本钱直接在最终模型上调参。好在 loss 随算力按<strong>幂律</strong>下降，在 log–log 坐标上是一条直线，而直线是可以<em>外推</em>的。用几次便宜的小规模训练，跨上几个数量级，把这条线拟合出来，就能在前沿模型烧掉第一个兆瓦时之前，预测出它的 loss。"
    },
    {
      "p": "严谨的写法必须保留一个不可约的下限：\\(L(X) = L_{\\infty} + (X_0/X)^{\\alpha}\\)，其中 \\(L_{\\infty}\\) 是数据本身的熵，任何模型都不可能更低；漏掉它，用小规模训练拟合出的直线外推时就会直接穿过这个下限。神经网络的指数 \\(\\alpha\\) 很小：Kaplan 的拟合不带下限项，约为 0.05 到 0.1；Chinchilla 的拟合带下限项，约为 0.3。无论哪一种，都比教科书上参数估计的 \\(1/n\\) 速率平缓得多，直观上很像在高本征维度下做非参数估计的 \\(n^{-1/d}\\)。"
    },
    {
      "p": "用 \\(C \\approx 6ND\\) 把算力同参数量、token 数联系起来，固定预算就逼你做取舍：训一个很大但训练不足的模型，还是训一个小一些、数据更多的模型？最可靠的测法是 <strong>IsoFLOP 曲线</strong>（Chinchilla 的方法二）：固定几档算力预算 \\(C_k\\)，在 \\(D = C_k/(6N)\\) 的约束下扫描模型大小 \\(N\\)，找到每条 U 形曲线的谷底 \\(N^{*}(C_k)\\)，再对这些最低点拟合幂律。联合参数拟合则很脆弱，Besiroglu 等人（2024）就在 Chinchilla 论文的方法三里发现了数值拟合上的问题；相比之下，IsoFLOP 没那么容易出错。"
    },
    {
      "math": "L(X) = L_{\\infty} + \\left(\\frac{X_0}{X}\\right)^{\\alpha}, \\qquad C \\approx 6ND, \\qquad N^{*}, D^{*} \\propto C^{0.5} \\;\\;(\\text{Chinchilla: } D^{*} \\approx 20\\,N^{*})"
    },
    {
      "p": "为什么 Kaplan（2020）主张把算力主要投到模型大小上（\\(N^{*} \\propto C^{0.73}\\)），而 Chinchilla（2022）却发现两者应当同步增长（\\(N^{*}, D^{*} \\propto C^{0.5}\\)，得到与规模无关的 <strong>\\(D^{*} \\approx 20\\,N^{*}\\)</strong>）？因为有<strong>混杂因素（confounders）</strong>。Chinchilla 的作者归咎于 Kaplan 的学习率 schedule 没有按每次训练的长度来设，2025 年的课上也这么讲。Porian 等人（2024）把两条定律都复现了出来，发现衰减 schedule 影响不大（2026 年的幻灯片改用了这个解释），真正让斜率偏向大模型的是另外三件事：计算 \\(C\\) 时漏掉了输出层的 FLOPs，固定长度的 warmup 对小模型来说太长，以及没有在每个规模上重新调 batch size、学习率和 Adam 的 \\(\\beta_2\\)。此外，数据重复超过约 4 个 epoch（边际收益从这里开始衰减），或者把平滑的 perplexity 和噪声很大的下游准确率混为一谈，这样马虎的拟合同样会把你带偏。"
    },
    {
      "p": "定律刚摸清，生产环境马上就会打破它，而且是故意的。Chinchilla 最小化的是<strong>训练</strong> FLOPs，不管<strong>推理</strong>。一个用量很大的模型，回答用户花掉的算力远超训练，所以各家实验室会有意<strong>过度训练（over-train）</strong>更小的模型，让推理便宜下来：从 GPT-3（约 2 tokens/param）和 Chinchilla（20），到 Llama 2 70B（29）、Mistral 7B（110，这是课上给的数，Mistral 从未公布训练 token 总量），再到 <strong>Llama 3 70B 的约 215 tokens/param</strong>。"
    },
    {
      "callout": "Scaling law 是经验规律，不是自然定律，而它最根本的价值在于经济账。它不会让那次大规模训练变便宜，但能把一次不可撤回、只有一次机会的押注，变成一个风险已经降下来的回归问题。前提是实验控制得足够严谨，并且永远不要把这条直线盲目外推到未经检验的机制变化（regime shift）之外。",
      "kind": "insight"
    }
  ]
});
