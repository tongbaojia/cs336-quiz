/* "The Why" essay — 简体中文 (Lecture 17, Multimodal Models). Technical terms kept in English;
   math \(..\), <code>/<strong>/<em> as in the English version. Pure ES5 data. */
registerEssayZh(17, {
  "read": 3,
  "blocks": [
    {
      "p": "只读过文字的模型，怎么学会看图？Transformer 吃的是一串向量，最直接的办法就是把像素一个个喂进去。可一张 336×336 的小图就有 112,896 个像素，attention 要两两比较 127 亿次，而单个像素几乎不说明任何问题。于是 <strong>Vision Transformer（ViT）</strong>把图切成 14×14 的小方块（patch），每块变成一个向量，一共 576 个 token。一条边缘、半个字母，差不多正好装进一块。"
    },
    {
      "p": "切块这一步未必丢信息：576 个向量里的数字比原图还多。模型以后能看见什么，取决于训练时要求这些向量记住什么。<strong>CLIP</strong> 用的是网上 4 亿张带文字说明的图片，任务是配对：给一批图和一批 caption，找出谁和谁是一对。这比让模型把 caption 写出来省算力得多，而且一个 ImageNet 标签都没用，就学会了认 ImageNet 的类别。但局限也在这里：caption 很少会提到图里的小字，也很少说有几把椅子，encoder 自然没什么理由记住它们。"
    },
    {
      "p": "CLIP 的 loss 还有个工程上的麻烦。每张图都要在整个 batch 里挑 caption，所以每台设备都得拿到所有人的数据；batch 一小，题目又太简单。<strong>SigLIP</strong> 换了个问法：每一对图文单独问一句「是不是一对」，并从强烈偏向「不是」（\\(b = -10\\)）起步，因为一个 batch 里绝大多数配对都不匹配。这样计算可以分块做，小一些的 batch 也能训好。如今很多开源模型用的 encoder，就是它的后续版本。"
    },
    {
      "p": "现在手里有一个懂图的 encoder 和一个懂文字的语言模型。从零训练一个两样都会的模型，等于把已经学过的东西再花钱学一遍。<strong>LLaVA</strong> 的做法是用一个矩阵把两者接起来，这个矩阵叫 projector，负责把每个 patch 向量映射到词向量的宽度。projector 一开始是随机的，输出全是噪声，直接一起训可能把本来好好的语言模型带坏。所以先单独训 projector，再让语言模型加入。encoder、projector、语言模型，按这个顺序训练，至今仍是标准配方。"
    },
    {
      "p": "代价要在 context 里付。336×336 下，一页文字就是一团模糊；想看清楚，就得多花 token。<strong>切图（tiling）</strong>把大图裁成 encoder 能处理的小图，一张 768×768 的图要 3,645 个 token。Qwen3-VL 则按原尺寸把图切成 16×16 的 patch，再把相邻的 2×2 个 patch 合成一个 token，同一张图只要 578 个（采用 14×14 patch 的 Qwen2-VL 要 731 个）。这笔 token 值不值得花，要看任务。Qwen2-VL 从每张图 64 个 token 换成原尺寸输入后，信息图问答从 28.9 分涨到 75.9 分，而偏推理的 MMMU 几乎没变。"
    },
    {
      "p": "这些模型看的是图，答的还是文字。想让模型也会画，<strong>Chameleon</strong> 给图像也造了一套词表：每个 16×16 的 patch 用 8,192 个编码里的一个来表示，同一个 Transformer 既读写文字，也读写图像。思路很干净，但一张 512×512 的图只剩 1,024 个编码、每个 13 bit，总共 1,664 bytes，小字根本装不下；图文 token 挤在同一个 softmax 里，训练也容易发散。<strong>Transfusion</strong> 保留连续的 patch，像 diffusion 模型那样学着去噪，用不到三分之一的算力就画得更好。"
    },
    {
      "callout": "图像要变成一串不太长、每个都有意义的向量，语言模型才用得上。这里的每一步都在长度和细节之间做取舍，而留下哪些细节，由训练目标决定。理解图像可以不管纹理，画图却离不开纹理，所以能同时做好这两件事的表示，至今还没有定论。",
      "kind": "insight"
    }
  ]
});
