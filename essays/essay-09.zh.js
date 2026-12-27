/* "The Why" essay — 简体中文 (Lecture 9). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(9, {
  "read": 3,
  "blocks": [
    {
      "p": "给你 10,000 张 B200 用一个月，你没有本钱直接在最终模型上调参。好在 loss 随算力按<strong>幂律</strong>下降，在 log–log 坐标上是一条直线，而直线是可以<em>外推</em>的。用几次便宜的小规模训练，跨上几个数量级把这条线拟合出来，就能在前沿模型烧掉第一个兆瓦时之前，预测出它的 loss。"
    },
    {
      "p": "严谨的写法必须保留一个不可约的下限：\\(L(X) = L_{\\infty} + (X_0/X)^{\\alpha}\\)，其中 \\(L_{\\infty}\\) 是数据本身的熵，任何模型都不可能更低；漏掉它，小规模拟合出的直线外推时就会直接穿破下限。神经网络的指数 \\(\\alpha\\) 很小：Kaplan 不带下限的拟合约为 0.05 到 0.1；Chinchilla 带下限的重拟合约为 0.35。无论哪种，都比教科书上参数估计的 \\(1/n\\) 速率平缓得多，直观上很像高本征维度下非参数估计的 \\(n^{-1/d}\\)。"
    },
    {
      "p": "用 \\(C \\approx 6ND\\) 把算力同参数量、token 数绑在一起，固定预算就逼你做取舍：训一个很大却没喂饱的模型，还是训一个小些、吃进更多数据的模型？最稳妥的测法是 <strong>IsoFLOP 曲线</strong>（Chinchilla 方法二）：固定几档算力预算 \\(C_k\\)，在 \\(D = C_k/(6N)\\) 的约束下扫描模型规模 \\(N\\)，找出每条 U 形曲线的谷底 \\(N^{*}(C_k)\\)，再对这些最优点拟合幂律。相比之下，联合参数拟合很脆弱——Besiroglu 等人（2024）就在 Chinchilla 原论文的方法三里抓出了优化提前终止导致的偏差；而 IsoFLOP 不容易踩坑，也已经顺利推广到了 diffusion 模型和 MoE 上。"
    },
    {
      "math": "L(X) = L_{\\infty} + \\left(\\frac{X_0}{X}\\right)^{\\alpha}, \\qquad C \\approx 6ND, \\qquad N^{*}, D^{*} \\propto C^{0.5} \\;\\;(\\text{Chinchilla: } D^{*} \\approx 20\\,N^{*})"
    },
    {
      "p": "为什么 Kaplan（2020）主张把算力大头押给模型规模（\\(N^{*} \\propto C^{0.73}\\)），Chinchilla（2022）却得出两者应当同步增长（\\(N^{*}, D^{*} \\propto C^{0.5}\\)，给出与规模无关的 <strong>\\(D^{*} \\approx 20\\,N^{*}\\)</strong>）？根源在于<strong>小规模实验里的混杂因素</strong>。Hoffmann 等人曾归咎于 Kaplan 没有按训练长度匹配 cosine decay，但 Porian 等人（2024）复现两条定律后发现，单加 cosine decay 只把指数从 0.60 拉到 0.57。真正把斜率偏向大模型的是另外三件事：算力 \\(C\\) 漏算了输出层的 FLOPs、固定 warmup 对小预算来说太长，以及没有按规模重调 batch size、learning rate 和 Adam 的 \\(\\beta_2\\)（把这几项调好，即使不做衰减也能回到 0.50）。Pearce &amp; Song（2024）还补充了另一层原因：同样一张 Chinchilla loss 曲面，按非 embedding 参数去算，在小模型区间就会局部弯成 0.78。除此之外，数据重复超过约 4 个 epoch、算力涨了却还死守严苛过滤，或者把平滑的 perplexity 当成噪声很大的下游准确率，马虎的拟合一样会把你带偏。"
    },
    {
      "p": "定律刚摸准，生产环境马上就会打破它，而且是故意的。Chinchilla 最小化的是<strong>训练</strong> FLOPs，不管<strong>推理</strong>。一个高频调用的模型，回答用户花掉的算力远超训练，所以各家实验室会有意<strong>过度训练（over-train）</strong>更小的模型，把推理成本压下来：从 GPT-3（约 2 tokens/param）和 Chinchilla（20），到 Llama 2 70B（29）、Mistral 7B（110，按课上口径；Mistral 从未公布训练 token 总量），再到 <strong>Llama 3 70B 的约 215 tokens/param</strong>。"
    },
    {
      "callout": "Scaling law 是经验规律，不是自然定律，它最核心的价值在于经济账。它不会让那次大规模训练变便宜，却能把一次不可撤回的单次豪赌，变成一个风险受控的回归问题——前提是实验控制足够严谨，而且永远不要把直线盲目外推到未经检验的机制变化之外。",
      "kind": "insight"
    }
  ]
});
