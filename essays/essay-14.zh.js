/* "The Why" essay — 简体中文 (Lecture 14, data processing). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(14, {
  "read": 3,
  "blocks": [
    {
      "p": "估计、打分、保留。数万亿网页 token 不可能逐条读完，所以你从不直接评判质量，而是用一个廉价 proxy，在庞大的<strong>原始</strong>池 \\(R\\) 上<em>估计</em>每条文本与一小份<strong>目标</strong>集 \\(T\\) 有多接近。语言识别、质量过滤、toxicity 过滤，套的都是同一个模板，主力工具有三种：生成式 \\(n\\)-gram 模型 <strong>KenLM</strong>，打分为 \\(p_T(x)\\)（有个经典 bug：<code>kenlm.score()</code> 返回的是 \\(\\log_{10} p\\)，不是 \\(\\ln p\\)）；判别式线性分类器 <strong>fastText</strong>，用平均词向量和 hashed \\(n\\)-gram 算 \\(p(T\\mid x)\\)；以及 <strong>DSIR</strong>，按 \\(p_T(x)/p_R(x)\\) 做重要性重采样。换来质量的是吞吐量，不是参数量。"
    },
    {
      "p": "「质量」这个词很会骗人。质量分类器根本不知道什么是质量，它只会把原始文本往<em>你选的参照集</em> \\(T\\) 上靠，参照集的盲点也就悄悄变成了你的筛选政策。阈值拧得太紧就会过滤过头：Nemotron-CC 指出，FineWeb-Edu 和 DCLM 会丢掉约 <strong>90%</strong> 的数据，长时间训练因此缺粮；就连语言识别这一步，也可能不声不响地滤掉一些英语方言。更麻烦的是，合适的阈值<em>取决于训练规模</em>：短训练要极严的质量，长训练要的是量，哪怕质量低一些。Nemotron-CC 靠多个分类器集成和合成改写把 token 找回来；GPT-3 更早就软化了阈值本身，用 Pareto 分布随机决定去留，让一部分低分文档也能留下。"
    },
    {
      "p": "接着是 <strong>deduplication</strong>。Lee et al. 的结果表明，这几乎是白赚：用更少的训练步数达到同样甚至更好的准确率，逐字记忆更少，train/test 泄漏也更少——C4 里有一段婚庆商品文案，竟重复了 <strong>61,036 次</strong>。两两比对的开销是平方级，所以关键全在用哈希把它降到线性。精确去重可以按哈希分组，也可以用 <strong>Bloom filter</strong> 记录见过的条目（只有单侧误差；Dolma 取 \\(f = 10^{-15}\\)，哈希个数取最优时，每段只需约 9 字节）。对付近似重复，<strong>MinHash</strong> 让哈希碰撞概率恰好等于 Jaccard 相似度 \\(J(A,B)\\)，<strong>LSH</strong> 再把 \\(n = b\\cdot r\\) 个哈希分成 \\(b\\) 个 band、每个 band \\(r\\) 行，把它锐化成 S 形曲线 \\(1 - (1 - s^r)^b\\)，阈值约在 \\(s^\\star \\approx (1/b)^{1/r}\\)。"
    },
    {
      "p": "过滤和去重之后是 <strong>domain mixing</strong>，这里藏着一个不起眼的陷阱：隐性的重复 epoch。在 1T token 的训练里，给只有 10B 的稀缺高质量数据分 50% 的权重，等于不知不觉把它训了 <strong>50 个 epoch</strong>，过拟合会很严重。好在已有办法把配比从凭感觉变成靠测量：<strong>UniMax</strong> 给每个来源设 epoch 上限；<strong>RegMix</strong> 在小规模代理配比上拟合回归模型，预测 eval loss；<strong>simulated epoching</strong> 把所有数据池按同一比例缩小，让小规模代理实验承受和最终训练一样的重复压力。"
    },
    {
      "p": "到了 post-training，人写的文本不够用了，流水线就从采集转向<strong>合成</strong>。2026 春季课重点讲了怎样借助环境和强 teacher 批量制造轨迹：<strong>OpenThoughts</strong>（1.2M 条推理样本，当 teacher 时 QwQ-32B 胜过 DeepSeek-R1——更强的模型未必是更好的老师）；<strong>SWE-smith</strong>（往 128 个 GitHub 仓库里注入 bug，造出 50K 个编程任务）；以及 <strong>SWE-Zero</strong>（300K 条 agent 轨迹，不需要为每个仓库搭执行环境），这一思路后来在 <strong>SWE-rebench-v2</strong> 的任务上扩展到了 12M 条轨迹。"
    },
    {
      "callout": "这些活儿没有一样光鲜，而这正是重点。DCLM 的 fastText 过滤器胜过手工调的启发式规则，去重稳赚不赔，调配比不花钱就重新分配了算力，合成轨迹如今正推动着推理（reasoning）前沿。估计、打分、保留；网页不够用了，就合成。你最终交付的模型，大半取决于你选择搭建的数据流水线。",
      "kind": "insight"
    }
  ]
});
