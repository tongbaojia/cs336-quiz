/* "The Why" essay — 简体中文 (Lecture 14, data processing). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(14, {
  "read": 3,
  "blocks": [
    {
      "p": "估计、打分、保留。你不可能通读数万亿网页 token，所以你从不直接判定好坏——而是用廉价 proxy，在庞大的<strong>原始</strong>池 \\(R\\) 里<em>估计</em>每条文本有多像一个小小的<strong>目标</strong>集 \\(T\\)。Filtering 把 language ID、质量与 toxicity 统一成同一模板，麾下三员干将：生成式 \\(n\\)-gram 模型 <strong>KenLM</strong> 计算 \\(p_T(x)\\)（谨防经典坑：<code>kenlm.score()</code> 返回的是 \\(\\log_{10} p\\)，不是 \\(\\ln p\\)）；判别式线性分类器 <strong>fastText</strong> 靠 hashed embeddings 给出 \\(p(T\\mid x)\\)；以及按 \\(p_T(x)/p_R(x)\\) 做重要性重采样的 <strong>DSIR</strong>。你拿来换质量的是 throughput，而不是参数。"
    },
    {
      "p": "而「质量」是个危险的词。Quality classifier 压根不懂何为质量——它只是把原始文本往<em>你挑的参照集</em> \\(T\\) 上靠，顺带把那个参照集的盲点当作政策一并进口。把阈值拧死就会过度过滤：Nemotron-CC 发现，FineWeb-Edu 与 DCLM 丢掉了约 <strong>90%</strong> 的网页 token，抹平整片方言，还让长程训练断粮。更微妙的是，最优阈值还<em>依赖规模</em>：短 run 偏爱宁缺毋滥，万亿级长 run 则需要体量——所以 GPT-3 借 Pareto 采样随机保留文档，Nemotron-CC 则靠分类器集成与合成改写把 token 抢救回来。"
    },
    {
      "p": "接着是 <strong>deduplication</strong>——Lee et al. 早已证明它只赚不赔：训练更快、逐字记忆更少、train/test 泄漏更低——C4 里某条婚庆商品文案竟重复了 <strong>61,036 次</strong>。两两比对是平方级开销，整盘棋的要义就是用 hash 把复杂度压到线性。精确去重靠 hash 分组，或用 <strong>Bloom filter</strong> 记录已见条目（单侧误差；Dolma 在每段仅约 9 字节里做到 \\(f = 10^{-15}\\)）。面对近似重复，<strong>MinHash</strong> 让碰撞概率严格等于 Jaccard 相似度 \\(J(A,B)\\)，再由 <strong>LSH</strong> 把 \\(n = b\\cdot r\\) 个哈希分成 \\(b\\) 条各含 \\(r\\) 行的 band，锐化成围绕阈值 \\(s^\\star \\approx (1/b)^{1/r}\\) 的 S 曲线 \\(1 - (1 - s^r)^b\\)。"
    },
    {
      "p": "过滤与去重之后是 <strong>domain mixing</strong>——藏着一个悄无声息的陷阱：隐性 epoching。在 1T-token 训练里，给稀缺的 10B 高质语料分去 50% 权重，你便在不知不觉中把它刷了 <strong>50 个 epochs</strong>，严重过拟合。解法把配比从玄学变成测量：<strong>UniMax</strong> 为每个来源设下硬性 epoch 上限；<strong>RegMix</strong> 在小规模代理配比上拟合回归器来预测 eval loss；<strong>simulated epoching</strong> 则按比例缩减所有语料池，让小代理实验承受与最终大 run 完全相同的重复压力。"
    },
    {
      "p": "等到 post-training 阶段人类轨迹捉襟见肘，流水线便从采集转向<strong>合成</strong>。2026 春季课点明了前沿实验室如何用环境与强 teacher 批量制造轨迹：<strong>OpenThoughts</strong>（1.2M 推理样本，令人意外的是 QwQ-32B 当 teacher 竟胜过 DeepSeek-R1——更强的模型未必是更好的老师）、<strong>SWE-smith</strong>（向 128 个 GitHub 仓库注入 bug 产出 50K 编程任务），以及把 agentic 编码轨迹推向千万级的 <strong>SWE-Zero</strong> 与 <strong>SWE-rebench</strong>。"
    },
    {
      "callout": "这些事没有一件光鲜亮丽，而这恰恰是要点。DCLM 的 fastText 击败了手工启发式规则，dedup 稳赚不赔，mixing 不花一分钱就重新分配了算力，合成轨迹如今更撑起了推理前沿。估计、打分、保留——等互联网不够用时，就自己造。你最终交付的那个模型，大半就是你亲手搭起来的数据流水线。",
      "kind": "insight"
    }
  ]
});
