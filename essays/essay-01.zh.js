/* "The Why" essay — 简体中文 (Lecture 1). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(1, {
  "read": 3,
  "blocks": [
    {
      "p": "抛开那层神秘，语言模型不过是一场「如何花钱」的赌注。你有一份算力预算，一份数据预算；而准确率，就是你用它们买来的东西。整门课的核心方程只有一行——<strong>accuracy = efficiency × resources</strong>——而在现代的<strong>单 epoch 范式</strong>（single-epoch regime）下，前沿模型只把数万亿新鲜 token 扫一遍，没有第二轮来宽恕浪费；从 tokenizer 往上的每一个组件，都是有人在拒绝浪费哪怕一次 FLOP。"
    },
    {
      "p": "在玩具规模上，效率似乎可有可无；到了前沿，它便性命攸关：一次 $100M 的训练若有 2× 的低效，就等于 $50M 付之一炬。这才是对「苦涩的教训」（the bitter lesson）的诚实解读——不是<em>规模就是一切</em>，而是<em>能随规模扩展的算法才是关键</em>（仅算法进步本身，就在七年间为 ImageNet 换来约 44× 的效率提升）。这也是为什么小模型教给你的<strong>机制</strong>与<strong>思维方式</strong>可以干净迁移，而小规模下的<strong>直觉</strong>却会背叛你：随着规模放大，attention 与 MLP 的算力占比会翻转，新能力也会非线性地涌现。"
    },
    {
      "p": "在模型见到第一个 token 之前，你必须先为它选定字母表——而每个直觉选项都是陷阱。<strong>字符</strong>（Unicode 码点）会给你塞进约 15 万个符号的词表，里面塞满生僻字形。<strong>字节</strong>（256 个 UTF-8 字节）干净而通用，可压缩比恰好为 1.0，于是序列长度爆炸——而 Transformer 的 attention 开销随序列长度按 \\(O(N^2)\\) 增长。<strong>单词</strong>则带来无界词表，外加一个 <code>UNK</code> token，在暗处悄悄毒化你的 perplexity。"
    },
    {
      "math": "\\text{compression\\_ratio} = \\frac{\\text{UTF-8 bytes}}{\\text{tokens}}"
    },
    {
      "p": "<strong>BPE</strong> 干脆拒绝预先决定。从 256 个原始 UTF-8 字节出发，先用预分词正则把文本切块以免合并跨过词与标点的边界，再反复把出现最频繁的相邻对粘合为一个新符号。把压缩比从 1 推到约 4 bytes/token，序列立刻缩短 4×——下游 \\(O(N^2)\\) 的 attention 算力随之砍掉约 16×——代价只是更大的 embedding 与 softmax 矩阵（\\(|V| \\times d_{\\text{model}}\\)）。无可否认，它是个 hack，在空格、数字与非英语文本上怪癖丛生；可迄今为止，ByT5、BLT、H-Net 等无 tokenizer 挑战者仍未能在前沿将它拉下马。"
    },
    {
      "callout": "tokenizer 是那个人人都想删掉、却谁也删不掉的组件。它正是优雅败给效率的那道接缝——而这门课余下的部分，不过是同一场战斗，在技术栈的每一层里重新上演一遍。",
      "kind": "insight"
    }
  ]
});
