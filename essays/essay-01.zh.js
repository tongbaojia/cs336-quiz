/* "The Why" essay — 简体中文 (Lecture 1). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(1, {
  "read": 3,
  "blocks": [
    {
      "p": "剥去神秘感，语言模型就是一场关于怎么花钱的赌局：手里有一份算力预算、一份数据预算，买到的是准确率。整门课的方程只有一行：<strong>accuracy = efficiency × resources</strong>。在如今的 <strong>single-epoch regime</strong> 下，前沿模型对数万亿条新 token 只过一遍，没有第二轮来弥补浪费。于是从 tokenizer 往上，每个组件背后都有人在较劲：一个 FLOP 也不肯白烧。"
    },
    {
      "p": "规模小的时候，效率似乎可有可无；到了前沿，效率生死攸关：一次 $100M 的训练若有 2× 的低效，就等于烧掉 $50M。这才是对「苦涩的教训」（the bitter lesson）的清醒解读：不是<em>只有规模重要</em>，而是<em>能随规模扩展的算法才重要</em>（单靠算法进步，七年间达到 AlexNet 级 ImageNet 准确率所需的算力就降到了约 1/44）。这也解释了为什么小模型教给你的<strong>机制</strong>和<strong>思维方式</strong>可以直接迁移，而小规模下练出来的<strong>直觉</strong>可能会骗你：规模一大，attention 与 MLP 的 FLOPs 占比会变，有些能力也只有到了大规模才会出现。"
    },
    {
      "p": "模型见到第一个 token 之前，你得先为它选定字母表，而每个看似顺理成章的选项都是陷阱。用<strong>字符</strong>（Unicode 码点），词表约有 15 万项，其中大量是生僻字符。用<strong>字节</strong>（UTF-8，共 256 种取值），干净又通用，但压缩比恰好是 1.0，序列长度会爆炸，而 Transformer 的 attention 开销随序列长度按 \\(O(N^2)\\) 增长。用<strong>单词</strong>，词表没有上界，还多出一个 <code>UNK</code> token，悄悄污染你的 perplexity。"
    },
    {
      "math": "\\text{compression\\_ratio} = \\frac{\\text{UTF-8 bytes}}{\\text{tokens}}"
    },
    {
      "p": "<strong>BPE</strong> 拒绝预先定死。它从 256 个原始 UTF-8 字节出发，先用 pre-tokenization 正则切分文本，避免合并跨过单词或标点边界，再反复把最高频的相邻字节对合并成新符号。在英文文本上，把压缩比从 1 推到约 4 bytes/token，序列就缩短 4×，下游 \\(O(N^2)\\) 的 attention 算力降到约 1/16，代价是更大的 embedding 和 softmax 矩阵（\\(|V| \\times d_{\\text{model}}\\)）。它无疑是个 hack，在空格、数字和非英文文字上怪癖不少；可是 ByT5、BLT、H-Net 这些 tokenizer-free 的挑战者，至今也没能在前沿模型里取代它。"
    },
    {
      "callout": "tokenizer 是人人都想删掉的组件，而在前沿模型里至今没人删得掉。优雅就在这里输给了效率；这门课余下的内容，不过是同一场较量在技术栈的每一层反复上演。",
      "kind": "insight"
    }
  ]
});
