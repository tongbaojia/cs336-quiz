/* "The Why" essay — 简体中文 (Lecture 12, evaluation). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(12, {
  "read": 3,
  "blocks": [
    {
      "p": "没有哪一种评估是唯一正确的。每个 benchmark 都想把一个模糊的概念（智能、有用性、安全性）变成一个具体的数字，而每个 proxy 都有漏洞。改动一些和模型毫无关系的东西，分数也会变。你要做的不是膜拜排行榜，而是弄清楚每个指标到底是怎么骗人的。"
    },
    {
      "p": "先看 <strong>perplexity</strong>，教科书里的内在（intrinsic）指标：对平均每个 token 的负对数似然取 \\(\\exp\\)。它足够平滑，撑得起 scaling law（条件 perplexity \\(p(\\text{response}\\mid\\text{prompt})^{-1/|\\text{response}|}\\) 还能和下游任务衔接），但<em>换了 tokenizer 就不能比较</em>。切得更细的 tokenizer 把同一段文本切成更多、更好猜的片段，悄悄压低每个 token 的 perplexity；更粗的词表让每个 token 携带更多 bit，又会把它抬高。应该改报 <strong>bits-per-byte（BPB）</strong>。还要记住，perplexity 对每个 token 一视同仁，会把大量模型容量花在预测下游任务根本不在乎的填充词上。"
    },
    {
      "p": "考试题看起来更可靠，核对答案就行，直到 benchmark 饱和，各个 harness 又各算各的。按选项字母打分（<code>p('A')</code>），测的是脆弱的 symbol binding；按完整的答案字符串打分，就得做长度归一化或 PMI 归一化。这些选择对<em>同一个</em>模型的影响很大：2023 年，LLaMA-65B 的 MMLU 得分在 HELM 下是 63.7%，在 EleutherAI 的 harness 下是 48.8%。与此同时，前沿模型很快就把静态题库做穿了。<strong>MMLU-Pro</strong> 去掉有噪声的题和太简单的题，把选项从 4 个扩到最多 10 个，模型得分随之掉了 16–33 个百分点。题库还得继续加难，于是有了博士级的 <strong>GPQA</strong> 和 <strong>Humanity's Last Exam</strong>。<strong>ARC-AGI</strong> 则走了另一条路，测的是几乎不需要知识的推理。"
    },
    {
      "p": "真实的工作很少长得像标准化考试。Percy 区分了两种情形：<em>quizzing</em>（你已经知道答案）和 <em>asking</em>（你是真的需要帮助，比如 <strong>MedHELM</strong> 里的临床任务、<strong>GDPval</strong> 里的真实职业任务）；到了后者，真实性就会和隐私正面冲突。而一旦模型开始在终端和代码库里动手（<strong>SWE-bench</strong>、<strong>Terminal-Bench</strong>），你评的就不只是权重了：\\(\\text{Agent} = \\text{LM} + \\text{Scaffold}\\)。换掉规划循环或文件记忆，一个参数都不动，分数也可能变。"
    },
    {
      "p": "没有标准答案怎么办？那就用 <strong>LM-as-judge</strong>，同时也接下它的毛病：位置偏差、冗长偏差、偏爱自己的输出。AlpacaEval 2.0 算的是对 GPT-4 Turbo 的胜率，而且<em>裁判也是 GPT-4 Turbo</em>；它一直在悄悄奖励长回答，直到 2024 年默认启用基于回归的长度校正。就连由真人两两投票的 <strong>Arena Elo</strong>（\\(P(A\\succ B) = 1/(1 + 10^{(R_B - R_A)/400})\\)）也附带 bootstrap 置信区间——排名相近的一对模型需要对分数<em>差值</em>做 bootstrap 检验，而不能把点估计或粗略的区间重叠当定论——而且真实用户对文风和奉承的偏爱，不亚于对准确性的看重。"
    },
    {
      "callout": "这一切的底层是<strong>数据污染（contamination）</strong>。前沿模型的训练语料是网络规模的，来源又不公开，公开的 benchmark 就会漏进预训练数据，分数里有一部分衡量的是记忆，不是能力。GSM1k 是一套仿照 GSM8K 重新出的题，有些模型系列在上面最多掉了 8%（不少前沿模型则几乎没掉）。新出的题（LiveCodeBench）、私有测试集、置换检验、披露规范都有帮助，但没有一个是万无一失的。买模型、衡量研究能力、做安全审计、指导下一个 checkpoint，是四件不同的事，所以任何单一指标都不够用。评估是对抗性的测量，不是记分牌。",
      "kind": "insight"
    }
  ]
});
