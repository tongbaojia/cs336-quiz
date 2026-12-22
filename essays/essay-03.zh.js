/* "The Why" essay — 简体中文 (Lecture 3). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(3, {
  "read": 3,
  "blocks": [
    {
      "p": "把近几年的 model card 一字排开，一桩怪事便赫然浮现：数十支团队，各自闭门训练，最终却收敛到了<em>同一套</em> LLaMA 风格的 decoder 架构。Pre-norm、RMSNorm、去掉 bias、SwiGLU、RoPE、GQA。2017 年的那个 Transformer，被悄悄地逐个零件重造了一遍——而所有人，几乎落到了同一个答案上。"
    },
    {
      "p": "先看归一化，这里藏着 <strong>FLOPs ≠ runtime</strong> 的硬道理。<strong>Pre-norm</strong> 把 norm 挪进每个子层内部，让残差主干道保持为未经归一化的 identity——梯度无衰减地流过，于是可以放大 LR、稳住深层训练（即便 Gemma 2 与 Grok 的「double norm」，也依然待在残差通路之外）。<strong>RMSNorm</strong> 省去均值中心化与加法 bias；norm 只占总 <strong>FLOPs 的约 0.17%</strong>，却因为受限于显存带宽，在小模型剖析里吃掉了高达 <strong>约 25% 的运行时间</strong>。砍掉看似廉价的显存搬运，比抠 FLOPs 管用得多。"
    },
    {
      "p": "另外三处改动，分别回应容量、位置与推理物理。<strong>SwiGLU</strong> 给 FFN 添了第三个门控矩阵，把隐藏层宽度从 \\(4d_{\\text{model}}\\) 缩到 <strong>\\(\\frac{8}{3}d_{\\text{model}}\\)</strong> 以保持参数量不变，换来小而稳定的增益。<strong>RoPE</strong> 在<em>每一层</em> attention 里旋转 \\(Q\\) 和 \\(K\\) 的二维坐标对，使内积只依赖相对偏移 \\(i-j\\)，绝无加法式交叉项。而 <strong>GQA</strong>（泛化自 MQA）让 \\(H\\) 个 query heads 共享 \\(G\\) 组 KV heads，把受限于带宽的解码 KV cache 砍掉 \\(H/G\\times\\)——在 Llama-2 70B 上直降 8×（4K 上下文、bf16 下从约 10.7&nbsp;GB 压到约 1.34&nbsp;GB），质量损失却微乎其微。"
    },
    {
      "math": "d_{\\text{ff}} = \\frac{8}{3} d_{\\text{model}}, \\qquad (R_i q)^{\\top}(R_j k) = q^{\\top} R_{j-i} k"
    },
    {
      "p": "规模还会引出一个更隐蔽的杀手：<strong>softmax 爆炸</strong>。现代训练靠 <strong>QK-norm</strong>（在 attention softmax 之前先对 \\(Q\\) 与 \\(K\\) 做归一化）、<strong>output z-loss</strong>（惩罚 \\((\\log Z)^2\\) 防止 logits 漂移）或 logit soft-capping 来驯服尖峰。与此同时，数万亿 token 的单 epoch 预训练把 dropout 归零，却保留约 0.1 的 weight decay——不是为了防过拟合，而是为了配合余弦学习率衰减、调控优化动力学。"
    },
    {
      "p": "请注意，这一切几乎没有任何理论背书。有人问 SwiGLU 为<em>何</em>有效，Shazeer 答道：「divine benevolence（神之恩典）」。要把真正承重的选择——pre-norm 的稳定性、GQA 实打实的 KV-cache 胜利、QK-norm/z-loss——同那些宽阔平缓的盆地（精确的 \\(d_{\\text{ff}}\\) 比例或 100–200 的宽高比）区分开来：后者的趋同，一半是验证，一半是稳妥的模仿。"
    },
    {
      "callout": "独立团队之间的趋同，是强有力的证据——但它并非一道推导。你对什么<em>应该</em>有效的直觉，很少能跨过你无力重跑的预算。前沿架构不是一条定理，而是一片 ablation 的墓地，只有幸存者仍屹立其中。",
      "kind": "insight"
    }
  ]
});
