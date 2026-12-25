/* "The Why" essay — 简体中文 (Lecture 3). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(3, {
  "read": 3,
  "blocks": [
    {
      "p": "把近几年的 model card 摆在一起看，会发现一件怪事：几十支团队各自关起门来训练，最后却收敛到了<em>同一种</em> LLaMA 式的 decoder。Pre-norm、RMSNorm、去掉 bias、SwiGLU、RoPE、GQA。2017 年的 Transformer 被悄悄地逐个零件换了一遍，而大家换出来的答案几乎一样。"
    },
    {
      "p": "先看归一化，这里的道理是 <strong>FLOPs ≠ runtime</strong>。<strong>Pre-norm</strong> 把 norm 挪进每个子层内部，让残差主干保持为不加归一化的恒等映射，梯度回传时不会衰减，于是可以用更大的学习率，深层网络的训练也更稳（就连 Gemma 2 和 Grok 的「double norm」，也没有放在残差主干上）。<strong>RMSNorm</strong> 去掉了减均值和加性 bias。在一份 BERT-large 的训练 profile 里（Ivanov et al., 2020），归一化类算子（LayerNorm 与 softmax 合计）只占 <strong>FLOPs 的约 0.17%</strong>，却因为受限于显存带宽，花掉了<strong>约 25.5% 的运行时间</strong>。砍掉看似廉价的数据搬运，比省 FLOPs 更管用。"
    },
    {
      "p": "另外三处改动，分别针对容量、位置和推理时的硬件瓶颈。<strong>SwiGLU</strong> 给 FFN 加了第三个矩阵作门控，同时把隐藏层宽度从 \\(4d_{\\text{model}}\\) 缩到 <strong>\\(\\frac{8}{3}d_{\\text{model}}\\)</strong>，参数量不变，换来小而稳定的提升。<strong>RoPE</strong> 在<em>每一层</em> attention 里把 \\(Q\\) 和 \\(K\\) 的坐标两两配对做旋转，使内积只取决于相对偏移 \\(i-j\\)，不产生加性的交叉项。<strong>GQA</strong>（MQA 的推广）让 \\(H\\) 个 query head 共享 \\(G\\) 个 KV head，把 decode 阶段受限于带宽的 KV cache 缩小 \\(H/G\\) 倍：在 LLaMA-2 70B 上是 8 倍（bf16 下，每条 4K token 的序列从约 10.7&nbsp;GB 降到约 1.34&nbsp;GB），质量损失可以忽略。"
    },
    {
      "math": "d_{\\text{ff}} = \\frac{8}{3} d_{\\text{model}}, \\qquad (R_i q)^{\\top}(R_j k) = q^{\\top} R_{j-i} k"
    },
    {
      "p": "规模还会引出一个更隐蔽的杀手：<strong>softmax 爆炸</strong>。现代训练用这几招来压制 logit 暴涨：<strong>QK-norm</strong>（在 attention softmax 之前先归一化 \\(Q\\) 和 \\(K\\)）、<strong>output z-loss</strong>（惩罚 \\((\\log Z)^2\\)，防止 logit 漂移），或者 logit soft-capping。另一方面，在数万亿 token 上做 single-epoch 预训练，通常会把 dropout 设为 0，却保留 weight decay（约 0.1）。这不是为了对抗过拟合，而是为了配合余弦学习率衰减来调节优化过程。"
    },
    {
      "p": "注意，这些选择几乎都没有理论支撑。SwiGLU 和它的 GLU 同类<em>为什么</em>有效？Shazeer 的论文说「不作解释」（no explanation），把功劳归于「神的恩典」（divine benevolence）。真正承重的是 pre-norm 的稳定性、GQA 实打实省下的 KV cache，以及 QK-norm 和 z-loss。它们要和那些又宽又平的盆地区分开，比如 \\(d_{\\text{ff}}\\) 的精确取值、宽深比（aspect ratio，100–200）：在这些地方，大家趋同一半是因为验证过，一半是因为照抄最保险。"
    },
    {
      "callout": "独立团队不约而同，是很强的证据，但不是推导。你对什么<em>应该</em>有效的直觉，放到你重跑不起的预算上，未必还靠得住。前沿架构不是定理，而是一片 ablation 的墓地，站着的是幸存者。",
      "kind": "insight"
    }
  ]
});
