/* "The Why" essay — 简体中文 (Lecture 9). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(9, {
  "read": 3,
  "blocks": [
    {
      "p": "给你 10,000 张 GPU 用一个月，你根本烧不起在最终大模型上直接调参的钱。Loss 随算力呈<strong>幂律</strong>下降——在 log–log 坐标轴上是一条直线——而直线意味着你可以<em>外推</em>。只需在跨越几个数量级的少数廉价小 run 上拟合它，你就能在烧掉哪怕一度电之前，提前预言前沿模型的 loss。"
    },
    {
      "p": "诚实的公式必须保留不可约下限：\\(L(X) = L_{\\infty} + (X_0/X)^{\\alpha}\\)，其中 \\(L_{\\infty}\\) 是任何模型都击穿不了的数据熵；若把它省去，你就会从高资源尾部读出一个过于乐观的斜率。神经网络的指数 \\(\\alpha\\) 极小（约 0.05 到 0.1），远比教科书里参数估计量 \\(1/n\\) 的速率平缓——直观上呼应着高内在维度下的非参数 \\(n^{-1/d}\\) 估计。"
    },
    {
      "p": "用 \\(C \\approx 6ND\\) 把算力、参数量与 token 数绑在一起，固定预算立刻变成一道分配题：要一个训练不足的巨无霸，还是一个喂饱更多数据的小模型？最稳健的测法是 <strong>IsoFLOP 曲线</strong>（Chinchilla 方法二）：固定若干档算力预算 \\(C_k\\)，按 \\(D = C_k/(6N)\\) 扫描模型规模 \\(N\\)，找出每条 U 形谷底的最优点 \\(N^{*}(C_k)\\)，再对谷底拟合幂律。相比脆弱的联合参数拟合——Besiroglu 等人（2024）就抓出了 Chinchilla 原论文方法三的数值拟合偏差——IsoFLOP 极难被骗。"
    },
    {
      "math": "L(X) = L_{\\infty} + \\left(\\frac{X_0}{X}\\right)^{\\alpha}, \\qquad C \\approx 6ND \\implies D^{*} \\approx 20\\,N^{*}"
    },
    {
      "p": "为何 Kaplan（2020）主张把算力砸向模型尺寸（\\(N^{*} \\propto C^{0.73}\\)），Chinchilla（2022）却证明两者必须齐头并进（\\(N^{*}, D^{*} \\propto C^{0.5}\\)，得到尺度不变的 <strong>\\(D^{*} \\approx 20\\,N^{*}\\)</strong>）？答案是<strong>混杂因素（confounders）</strong>。Kaplan 在固定的余弦学习率周期上截断训练，悄悄惩罚了还没来得及衰减的短 run；Porian 等人（2024）进一步指出，不计入 embedding 参数、跨尺度固定 batch size 以及失配的 warmup 比例，全都把斜率拉向了更大的模型。若数据重复超过约 4 个 epoch（边际收益迅速衰减），或把平滑的 perplexity 混同于噪点丛生的下游准确率，草率的拟合照样会误导你。"
    },
    {
      "p": "而一旦你把定律摸准，生产环境立刻会故意打破它。Chinchilla 最小化的是<strong>训练</strong> FLOPs，却对<strong>推理</strong>视而不见。一个上线服务的模型，回答用户花掉的算力远超当初训练本身，因此实验室纷纷刻意<strong>过度训练（over-train）</strong>更小的模型来换取廉价推理：从 GPT-3（约 2 tokens/param）与 Chinchilla（20），一路涨到 Llama 2 70B（29）、Mistral 7B（110），直至 <strong>Llama 3 70B 的约 215 tokens/param</strong>。"
    },
    {
      "callout": "Scaling laws 是经验规律，而非自然法则——它最深的一步棋是经济学。它无法让大 run 变便宜，却把一场不可逆的一锤子豪赌，转化为一场去风险的回归实验；前提是你的实验卫生滴水不漏，且绝不轻信测量区间之外的那段延长线。",
      "kind": "insight"
    }
  ]
});
