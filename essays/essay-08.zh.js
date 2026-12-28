/* "The Why" essay — 简体中文 (Lecture 8, parallelism at scale). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(8, {
  "read": 3,
  "blocks": [
    {
      "p": "第 7 讲结束时，每张 GPU 都存着一份完整的模型。以 7.5B 参数为例，加上梯度和优化器状态，一共 120&nbsp;GB，而 H100 只有 80&nbsp;GB。多买卡也没用，因为每张卡都得装下这 120&nbsp;GB。那比它大一百倍的模型怎么训练？"
    },
    {
      "p": "先看哪里浪费了。每个参数的 16 bytes 里，有 12 bytes 是优化器状态，每步只用一次。而梯度做 all-reduce 做到一半时，每张卡手里正好已经有了模型某一片的梯度总和。那就让它只保存这一片的优化器状态，自己更新这一片，后半程本来要发梯度，现在改发新权重。这就是 <strong>ZeRO-1</strong>。64 张卡时，120&nbsp;GB 降到 31.4&nbsp;GB，通信量一点没多。"
    },
    {
      "p": "<strong>FSDP</strong> 做得更彻底，连权重也分开存。每一层要用时才取来，用完就丢。这样每张卡只剩 1.9&nbsp;GB，通信量多出一半，但大部分可以趁上一层还在计算时传完。"
    },
    {
      "p": "那为什么不到此为止？因为 FSDP 切的仍然是 <strong>batch</strong>。卡越多，batch 就越大，而大到一定程度以后，再加大 batch 几乎不能减少训练步数。另外，它也不管 activation，也就是留给 backward 用的中间结果。"
    },
    {
      "p": "所以大规模训练还要切模型本身。切法有两种，长处和短处刚好相反。<strong>Tensor parallelism</strong> 把每一层按宽度切开，不需要更大的 batch，但每层要停下来交换四次结果。有个实验从 8 张卡加到 16 张，通信出了机器，单卡速度一下子掉了 43%。<strong>Pipeline parallelism</strong> 让每张卡负责几层，要传的东西很少，慢链路也够用，但流水线开头灌满、结尾排空时，总有卡闲着。设有 \\(p\\) 段，batch 切成 \\(m\\) 份："
    },
    {
      "math": "\\frac{\\text{空闲时间}}{\\text{有效时间}} \\;=\\; \\frac{p-1}{m}"
    },
    {
      "p": "8 段配 8 份，浪费的时间几乎和干活的时间一样多；切成 56 份，就只有八分之一。所以 pipeline 同样想要大 batch。像 DeepSeek-V3 的 DualPipe 这样的新调度会重叠 forward 和 backward 来进一步压缩气泡，代价是占用更多 activation 显存。"
    },
    {
      "p": "没有哪种方法是免费的，所以要把每一种用在它便宜的地方。机器内部用 tensor parallelism，最多 8 张卡；装不下就用 pipeline 加机器，直到装得下；剩下的卡全部用来做 data parallelism。Llama 3 405B 就是这么做的：8 &times; 16 &times; 128 = 16,384 张 GPU。"
    },
    {
      "p": "新一代模型换了切的对象，思路没变。MoE 把一个个完整的 expert 放在不同的卡上，让 token 自己跑过去。输入特别长时，就用 <strong>context parallelism</strong> 直接切序列。Llama 3 训练到 131K token 时，模型副本从 128 份减到 8 份，腾出来的卡让每条序列分摊到 16 张 GPU 上。"
    },
    {
      "callout": "以后看到一种新的并行方案，先问它花掉的是什么：<strong>显存</strong>、<strong>带宽</strong>，还是 <strong>batch size</strong>。这里的每种方法，都是省下其中一样，拿另一样来付账。",
      "kind": "insight"
    }
  ]
});
