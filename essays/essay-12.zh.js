/* "The Why" essay — 简体中文 (Lecture 12, evaluation). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(12, {
  "read": 3,
  "blocks": [
    {
      "p": "并不存在唯一为真的评测。每一套 benchmark 都是在把一个模糊的构念——智能、有用性、安全性——硬折算成一个具体数字，而每个 proxy 都会漏。你改动某个与模型毫不相干的细节，分数就跟着飘了。你的任务不是顶礼膜拜排行榜，而是精确地搞清楚：每个指标究竟在怎样撒谎。"
    },
    {
      "p": "先看教科书里的内生指标 <strong>perplexity</strong>：对每 token 平均负对数似然取 \\(\\exp\\)。它足够平滑，能稳稳托住 scaling laws（conditional perplexity \\(p(\\text{response}\\mid\\text{prompt})^{-1/|\\text{response}|}\\) 更能衔接下游任务），但它<em>在不同 tokenizer 之间根本不可比</em>。更细的 tokenizer 把同一段话切成更多、更好猜的碎片，悄悄压低 per-token perplexity；更粗的词表把更多信息塞进每个 token，反倒把它抬高。请改报 <strong>bits-per-byte（BPB）</strong>——况且，perplexity 仍会把概率质量花在下游毫不关心的虚词预测上。"
    },
    {
      "p": "考试题看似更稳妥——对答案不就完了？——直到 benchmark 迅速饱和、harness 各说各话。给选项字母算 <code>p('A')</code>，测的是脆弱的 symbol-binding；给完整答案串打分，又得做长度或 PMI 归一化，<em>同一个</em>模型在 MMLU 上光换 harness 和 shot 数就能晃出好几分。与此同时，前沿模型很快把静态题库刷穿：<strong>MMLU-Pro</strong> 把 4 选 1 扩成 10 选 1，准确率立刻跌去 16–33%，逼得学界一路狂奔向博士级的 <strong>GPQA</strong>、<strong>Humanity's Last Exam</strong> 与 <strong>ARC-AGI</strong>。"
    },
    {
      "p": "真实工作极少长得像标准考卷。Percy 划出一条分界：<em>quizzing</em>（考它——你早知道答案）与 <em>asking</em>（问它——你真需要帮助，如临床任务 <strong>MedHELM</strong>、真实职业任务 <strong>GDPVal</strong>），而追求真实性必然与隐私正面相撞。更进一步，一旦模型走进终端与代码库（<strong>SWE-Bench</strong>、<strong>TerminalBench</strong>），你评测的早已不只是权重：\\(\\text{Agent} = \\text{LM} + \\text{Scaffold}\\)。换掉规划循环或文件记忆，哪怕一个参数没动，分数照样蹿升。"
    },
    {
      "p": "没有参考答案？那就请出 <strong>LM-as-judge</strong>——并一并继承它的偏见：position bias、verbosity bias、self-preference。早期的 AlpacaEval 拿<em>由 GPT-4 评判</em>的相对 GPT-4 胜率当招牌，暗地里给啰嗦派发高分，直到 AlpacaEval 2.0 引入基于回归的长度去偏。即便是人类盲测投票的 <strong>Arena Elo</strong>（\\(P(A\\succ B) = 1/(1 + 10^{(R_B - R_A)/400})\\)），也必须附上 bootstrap 置信区间——区间重叠便是平局，更何况大众对画风与迎合的奖赏，毫不亚于对真相的奖赏。"
    },
    {
      "callout": "这一切的底层盘踞着 <strong>contamination</strong>（数据污染）。前沿模型吞下来源不公开的网络级语料，公开 benchmark 悄悄渗入 pretraining，分数衡量的便成了背题而非本事——一个全新构建的 GSM8K 克隆就暴露出高达 ~13% 的跌幅。新鲜题库（LiveCodeBench）、私有测试集、置换检验与披露规范各有用武之地，却无一滴水不漏。选型采购、科研能力度量、安全审计、指导下一版 checkpoint，本就是四件不同的事——所以没有任何单一指标能包打天下。评测是一场对抗性的测量，而不是一块记分牌。",
      "kind": "insight"
    }
  ]
});
