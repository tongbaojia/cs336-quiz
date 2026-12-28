/* "The Why" essay — 简体中文 (Lecture 5). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(5, {
  "read": 3,
  "blocks": [
    {
      "p": "一块 H100 每秒能做约 990 万亿次 bf16 运算。可是给单个用户逐字生成文本时，它可能只用到其中的 0.3%。芯片没坏，代码也没写错，剩下的 99.7% 去哪儿了？"
    },
    {
      "p": "最容易想到的答案是换一块更快的芯片。这条路早就走过了：20 年里，服务器芯片的峰值 FLOP/s 涨了约 60,000 倍，给它供数据的内存，带宽只涨了约 100 倍。Horace He 有个比方：芯片是<strong>工厂</strong>，主显存（HBM）是<strong>仓库</strong>，中间只有一条窄路。工厂要是一直在等货车，机器再快也没用。"
    },
    {
      "p": "那就算算这条路能运多少。H100 每秒能从 HBM 读 3.35 TB。990 除以 3.35，也就是说<strong>每读进 1 byte，得拿它做约 295 次运算</strong>，否则芯片就得干等。这就是 <strong>roofline</strong> 模型："
    },
    {
      "math": "\\text{能达到的 FLOP/s} = \\min(\\text{峰值 FLOP/s},\\ \\text{带宽} \\times \\text{每 byte 的 FLOPs})"
    },
    {
      "p": "有了这个数，大多数慢代码的原因就清楚了。16-bit 的 ReLU 每搬 4 byte 才做一次运算，差了约 1,200 倍。为一个用户生成一个 token，要把所有权重读一遍，每个权重 2 byte，只换来一次乘法和一次加法，合每 byte 1 次运算，\\(1/295\\) 正好就是那 0.3%。大矩阵乘法是例外：每个数会反复用到，工厂才忙得起来。所以 GPU 里有 tensor core，Google 的 TPU 用了更大的 matmul 单元，模型本身也主要由 matmul 搭成。"
    },
    {
      "p": "真正管用的思路是：<strong>结果不变，少搬数据</strong>。用更少的 bit 存数；把几步合成一个 kernel，中间结果不再送回仓库；重算比重读便宜时，就再算一遍；把大矩阵切成片上放得下的 tile，每块用够了再换下一块。"
    },
    {
      "p": "<strong>FlashAttention</strong> 就是证明。标准 attention 会把每一对 token 的分数写成一张大表存进 HBM，再读回来用一次，然后扔掉。FlashAttention 一块一块地算，从不保存这张表。在 GPT-2 medium 上，它的运算量<em>多了</em> 13%，搬运的数据只有原来的约九分之一，速度是原来的 5.7 倍，结果完全一样。"
    },
    {
      "p": "这些都有代价。切了 tile，速度就会受形状影响：按简化模型估算，在 A100 上边长 1,792 的 matmul 一轮就能做完，1,793 却要两轮。精度降到很低时，每一小组数都要带一个缩放因子，连转置这么简单的操作也变得麻烦。像 FlashAttention 这样的 kernel，还得有既懂数学又懂芯片的人才想得出来。它也没有消除 attention 的平方开销：上下文长度翻倍，搬运量仍是四倍。"
    },
    {
      "callout": "kernel 跑得慢，先数 byte，再数 FLOPs。如果每 byte 的运算次数远不到几百，换更快的芯片没有用，少搬数据才有用。",
      "kind": "key"
    }
  ]
});
