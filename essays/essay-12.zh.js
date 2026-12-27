/* "The Why" essay — 简体中文 (Lecture 12, evaluation). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(12, {
  "read": 3,
  "blocks": [
    {
      "p": "没有哪一种评估是唯一正确的。每个 benchmark 都在把一个抽象概念（智能、有用性、推理、安全性）翻译成具体指标，而每个代理指标都会漏水。综合榜单、性价比前沿、人类偏好投票和 OpenRouter 上的真实付费流量，给同一批模型排出的座次各不相同。你要做的不是膜拜某一张榜单，而是看清每个指标在优化压力下会在哪儿失灵。"
    },
    {
      "p": "先看 <strong>perplexity</strong>，概率模型最直接的内在指标：平均每个 token 负对数似然的 \\(\\exp\\)。它足够平滑，能撑起 scaling laws；条件 perplexity \\(p(\\text{response}\\mid\\text{prompt})^{-1/|\\text{response}|}\\) 还能把注意力收束到真正要紧的回复 token 上。但它<em>跨 tokenizer 不可比</em>：切得更细的词表把同一段话拆成更好猜的碎片，悄悄拉低每 token 的 perplexity。跨词表比较应当改报 <strong>bits-per-byte（BPB）</strong>——还要记住，办 perplexity 榜单必须信任提交的模型输出了合法的归一化概率。"
    },
    {
      "p": "考试题表面上省心，核对标准答案就行，直到模型把题库刷穿、各家 harness 又各算各的。按选项字母打分（<code>p('A')</code>）测的是脆弱的符号绑定；按完整选项文本打分，又离不开长度或 PMI 归一化。2023 年，同一套 LLaMA-65B 权重在 MMLU 上跑出 63.7%（HELM）与 48.8%（EleutherAI harness）的巨大落差。旧题饱和后，<strong>MMLU-Pro</strong> 把选项从 4 个扩到 10 个，让模型骤降 16–33 个百分点；<strong>GPQA</strong> 请博士出「搜不到答案」的题；<strong>Humanity's Last Exam</strong> 攒起 2,500 道多模态难题。<strong>ARC-AGI</strong> 则另辟蹊径——从网格谜题演进到 ARC-AGI-3 的交互环境——试图剥离世界知识，单测纯推理。"
    },
    {
      "p": "真实工作很少长得像选择题。追求生态效度（ecological validity）就得贴近真实场景——<strong>GDPVal</strong> 覆盖 44 个职业，<strong>MedHELM</strong> 收集 121 项临床任务，<strong>Clio</strong> 汇总真实对话模式——可越贴近真实，越容易与隐私正面相撞。安全评估（<strong>HarmBench</strong>、<strong>AIR-Bench</strong> 以及能从开源模型迁移到闭源 API 的 <strong>GCG</strong> 越狱攻击）则要面对不同语境的规范与军民两用（dual-use）能力。一旦模型进入代码库和终端动手干活（<strong>SWE-bench</strong>、<strong>Terminal-Bench</strong>、<strong>CyBench</strong>、<strong>MLE-bench</strong>），你评的就不再只是权重：\\(\\text{Agent} = \\text{LM} + \\text{Scaffold}\\)。换掉任务清单、子 agent 委派或文件记忆，哪怕一个参数不动，分数也会跟着跳。"
    },
    {
      "p": "遇到没有标准答案的开放式对话，只能在人类投票和 <strong>LM-as-judge</strong> 之间取舍。<strong>Arena AI</strong> 用真实两两投票拟合 Bradley–Terry Elo（\\(P(A\\succ B) = 1/(1 + 10^{(R_B - R_A)/400})\\)），相近模型必须对分数<em>差值</em>做 bootstrap 检验，而且人类偏好难免把文风、奉承和正确性混为一谈。用模型当裁判便宜可扩展，却带着位置偏差、冗长偏差和自我偏爱：<strong>AlpacaEval 2.0</strong> 用回归剥离长度影响，把与 Arena 的 Spearman 相关性从 0.94 提到 0.98；<strong>WildBench</strong> 则引入逐题 checklist 提升稳定性。"
    },
    {
      "callout": "所有榜单底下都压着<strong>有效性（validity）</strong>问题。网络规模预训练难免混入公开测试题（在仿照 GSM8K 新写的 GSM1k 上，部分模型家族最多掉了 8%）；置换检验、重叠披露、新鲜题库（LiveCodeBench）和私有测试集各有补救，却无一万无一失。即便没有数据污染，残缺的单元测试和环境漏洞照样会让分数失真，这正是 <strong>Docent</strong> 等轨迹审计工具盯住的地方。买模型、探能力、审安全、指导下一轮训练是四件不同的事——先说清你评的是 method、model 还是 agent，再把游戏规则摊在桌面上。",
      "kind": "insight"
    }
  ]
});
