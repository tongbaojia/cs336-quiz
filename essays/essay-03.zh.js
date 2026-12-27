/* "The Why" essay — 简体中文 (Lecture 3). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(3, {
  "read": 3,
  "blocks": [
    {
      "p": "把近几年的稠密模型 card 摆在一起看，规律很醒目：几十支团队各自在不同的技术栈上训练，最后却收敛到了<em>同一种</em> LLaMA 式的 decoder。Pre-norm、RMSNorm、去掉 bias、SwiGLU、RoPE、GQA 把 2017 年的 Transformer 逐件翻新，而最近又多出两条清晰趋势：<strong>QK-norm</strong> 和<strong>混合 attention</strong>。"
    },
    {
      "p": "先看归一化，核心道理是 <strong>FLOPs &ne; runtime</strong>。<strong>Pre-norm</strong> 把 norm 放进子层分支，让残差主干保持为未归一化的恒等通路，梯度回传到浅层时不会衰减，也容得下更大的学习率。哪怕是较新的变体，比如 Grok 和 Gemma 2 的 double norm（\\(x + \\mathrm{Norm}(F(\\mathrm{Norm}(x)))\\)），以及 OLMo 2 和 OLMo 3 的子层后置 norm（\\(x + \\mathrm{Norm}(F(x))\\)），都把残差主干留得干干净净。<strong>RMSNorm</strong> 省掉了减均值和加性 bias。在 Ivanov et al. (2020) 的 BERT-large 训练 profile 中，归一化类算子（LayerNorm 与 softmax 合计）只占 <strong>0.17% 的 FLOPs</strong>，却因受限于显存带宽花掉了 <strong>25.5% 的运行时间</strong>。少搬数据，比省算术更见效。"
    },
    {
      "p": "后面三项改动分别回应容量、位置与推理显存。<strong>SwiGLU</strong> 和 <strong>GeGLU</strong> 给 FFN 增加第三个门控矩阵，在等参数量下把隐藏层宽度从 \\(4d_{\\text{model}}\\) 缩到 <strong>\\(\\frac{8}{3}d_{\\text{model}}\\)</strong>，换来小而稳定的增益。<strong>RoPE</strong> 在<em>每一层</em> attention 中将 \\(Q\\) 和 \\(K\\) 的坐标两两旋转，让内积只取决于相对距离 \\(i - j\\)，不带加性交叉项；新模型在全局层里还会只旋转高频维（Gemma 4 的 p-RoPE）或干脆不加位置编码（Command A 的 NoPE）。<strong>GQA</strong> 让 \\(H\\) 个 query head 共享 \\(G\\) 个 KV head，把 decode 阶段的 KV cache 压低 \\(H/G\\) 倍（LLaMA-2 70B 在 bf16 下每条 4K 序列从 10.7&nbsp;GB 降到 1.34&nbsp;GB，省 8 倍）。把局部滑动窗口或线性层与定期全 attention 交替排布（OLMo 3、Command A、Gemma 4、Qwen 3.5）能再砍一截：OLMo 3 在 65,536 token 上下文中把平均 KV cache 又压低了 3.4 倍。"
    },
    {
      "math": "d_{\\text{ff}} = \\frac{8}{3} d_{\\text{model}}, \\qquad (R_i q)^{\\top}(R_j k) = q^{\\top} R_{j-i} k"
    },
    {
      "p": "规模放大后，另一类常见故障浮出水面：<strong>softmax 爆炸</strong>。输出端的 softmax 用 <strong>z-loss</strong>（惩罚 \\(\\alpha\\log^2 Z\\)）防止平移不变的 logit 整体漂移，attention 内部则用 <strong>QK-norm</strong> 约束分数。Rybakov et al. (2024) 的对比实验显示，QK-norm 与 logit soft-capping 都能撑住更高的学习率，但只有 QK-norm 同时压低了困惑度（从 11.19 降到 10.84）；Gemma 3 因此用 QK-norm 替换了 Gemma 2 的 attention 软截断。至于正则化，数万亿 token 的单轮预训练通常把 dropout 归零，却保留约 0.1 的 weight decay，原因在于它与余弦学习率衰减配合能拿到更低的训练 loss（Andriushchenko et al., 2023）。"
    },
    {
      "p": "这些演进几乎没有哪条出自严格推导。谈到门控 FFN <em>为何</em>有效，Shazeer 的论文直言「没有解释」（no explanation），把功劳记在「神的恩典」（divine benevolence）头上。读架构表时要把真正承重的部分分出来：干净的残差主干、GQA 与混合层实打实的 KV cache 收益、QK-norm 与 z-loss；至于精确的 \\(d_{\\text{ff}}\\) 倍数（1 倍到 10 倍）或宽深比（100 到 200），它们落在宽而平的盆地里，大家沿用默认值更多是顺应系统约束与稳妥惯例。"
    },
    {
      "callout": "独立团队不约而同是有力的经验证据，却依然算不上定理。小规模下攒出的直觉，放到重跑不起的大预算里常常失灵。所谓标准 decoder，是一部把幸存者留在台面上的 ablation 档案。",
      "kind": "insight"
    }
  ]
});
