/* "The Why" essay — 简体中文 (Lecture 17, Multimodal Models). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(17, {
  "read": 3,
  "blocks": [
    {
      "p": "Transformer 能跨模态扩展，但接口只有一种：向量序列。想让语言模型看懂图片，第一步其实还是 tokenization。一张 336×336 的 RGB 图片有 112,896 个像素，直接做自注意力会产生 127 亿对交互，而且单个像素几乎不含语义。<strong>Vision Transformer（ViT）</strong>把图片切成 \\(14\\times14\\) 的 patch，用同一个线性矩阵投影成 576 个 1,024 维的 token。这一步本身并不丢信息：589,824 个投影数值甚至多于原始 338,688 个 RGB 数值。真正被舍弃的细节是在后面丢掉的——因为训练目标从未要求 encoder 把它们留下来。"
    },
    {
      "p": "<strong>CLIP</strong> 用 4 亿条网页图文对替代人工标注的 ImageNet 类别，在 \\(N=32{,}768\\) 的 batch 里计算 \\(N\\times N\\) 余弦相似度矩阵，沿行和列做对称 softmax。比起直接生成 caption，对比排序的算力效率高出 12 倍，零样本 ImageNet 准确率达到 76.2%，追平有监督训练的 ResNet-50。但全局 softmax 把损失函数和 batch size 死死绑在一起，也难以跨设备切分。<strong>SigLIP</strong> 把它改成 \\(N^2\\) 个独立的二元 sigmoid，并把初始偏置设为 \\(b=-10\\) 来压住 32,767 比 1 的负样本洪流，让每张图的初始损失从 22,713 降到 11.5。每个格子独立计分后，设备之间像环一样轮转 caption 分块即可，不必存下整张矩阵；batch size 与目标解耦（32K 已够用，小 batch 依然稳健），训练也缩短到 32 块 TPUv4 跑 5 天。"
    },
    {
      "p": "把视觉编码器变成视觉语言模型（VLM），主流架构都沿用 <strong>LLaVA</strong> 定下的模块化模板：预训练 vision encoder + 小型 projector + 预训练语言模型。projector 直接把 patch 向量映射进语言模型的输入序列，与文本 embedding 拼在一起。第一阶段冻结两端、只练 projector，避免它随机初始化的噪声把已经练好的语言模型冲坏；之后再解冻，在精心构造的多模态对话数据上微调——LLaVA 的 15.8 万条数据，就是把 COCO 的人工标注和物体框喂给纯文本 GPT-4 合成出来的。世界知识与推理能力几乎全在语言模型里：LLaVA-OneVision 72B 中，LM 占 72.7B 参数，vision encoder 约 0.4B，projector 只有 72M。"
    },
    {
      "p": "图片进到语言模型以后，清晰度要拿上下文 token 来买单。CLIP 裁成 336×336 会把小字糊成一团，于是 <strong>AnyRes</strong> 把大图切成 384×384 的局部块再加上一张全局缩略图，消耗 \\(729\\,(1+\\text{crops})\\) 个 token（最多 7,290）；而 <strong>Qwen2-VL</strong> 与 <strong>Qwen3-VL</strong> 给 ViT 换上 2D RoPE 并用 \\(2\\times2\\) MLP 合并 patch，直接读取原生分辨率，每 \\(28\\times28\\) 或 \\(32\\times32\\) 像素折算为 1 个 token。读图识字立竿见影（InfoVQA 从 64 token 时的 28.9 升到原生尺寸的 75.9），但偏重推理的 MMMU 几乎不动。为了保住二维空间结构，<strong>M-RoPE</strong> 给每个 token 分配 \\((t,h,w)\\) 三元组，在纯文本上自动退化为普通 1D RoPE。Qwen2-VL 把频率按块分配，导致时间轴超过 160 步就回绕、宽度轴每移一格仅旋转 0.0002 弧度；Qwen3-VL 改成交错排布 \\((t,h,w)\\)，让三个轴都兼得高频与低频，并加入显式文本时间戳、\\(1/\\sqrt{n}\\) 长度平衡损失和 <strong>DeepStack</strong> 多层融合，把上下文拉到 256K。"
    },
    {
      "p": "上述 VLM 都只在输入端多模态：看图，但只输出文字。<strong>Chameleon</strong> 尝试真正的早期融合，用 <strong>VQ-VAE</strong> 把 512×512 图片离散化成 1,024 个来自 8,192 词表的 token，让同一个自回归 Transformer 统一读写图文。这份简洁代价不小：每个 \\(16\\times16\\) patch 只分到 13 bit，整张图被压缩 473 倍到 1,664 字节，小字直接损毁，拖累 OCR；低熵文本和高熵图像 token 混在同一个 softmax 里还会引发 logit 漂移与范数爆炸，必须靠 QK-norm 和 z-loss 兜住。后来的 <strong>Transfusion</strong> 在同一个 Transformer 里保留连续图像 patch 并配以 diffusion 损失，用不到三分之一的算力就在画质上超过了离散图像 token。"
    },
    {
      "callout": "理解与生成把视觉表征拽向相反的方向：看懂场景可以丢掉纹理，而读小字和画图恰恰需要像素级细节。在出现能同时胜任两者的 tokenizer 之前，务实的 omni 路线仍是各司其职——连续 encoder 负责看，Transformer 负责推理整合，diffusion 负责画——而真正决定上限的工程，在于分辨率预算、数据配比，以及如何平衡低信息密度的视频与高密度的文本。",
      "kind": "insight"
    }
  ]
});
