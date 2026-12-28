/* "The Why" essay — 简体中文 (Lecture 7). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(7, {
  "read": 3,
  "blocks": [
    {
      "p": "八张 GPU 一起训练一个模型，每张分到八分之一的 batch，各自算出一份梯度。要更新参数，得先把这八份梯度求平均，而且每张卡都要拿到结果。怎么做？"
    },
    {
      "p": "最容易想到的是找个「组长」：大家都发给 0 号卡，它加完再发回去。假设梯度有 4&nbsp;GB，那么 0 号卡要收 28&nbsp;GB，再发 28&nbsp;GB，全挤在它一条链路上，别人的链路基本闲着。换成 64 张卡，就是收发各 252&nbsp;GB。人越多，组长越慢。"
    },
    {
      "p": "更好的办法是不要组长。把梯度切成八片，每张卡负责加总其中一片，这一步叫 <strong>reduce-scatter</strong>；然后各自把加好的那片发给所有人，这一步叫 <strong>all-gather</strong>。两步合起来就是 <strong>all-reduce</strong>。所有链路一直都在干活，每张卡只发 7&nbsp;GB。一般地，\\(p\\) 张卡、\\(S\\) bytes 的梯度："
    },
    {
      "math": "\\text{每张卡发送量} \\;=\\; 2\\,\\frac{p-1}{p}\\,S \\;<\\; 2S"
    },
    {
      "p": "也就是说，梯度是 4&nbsp;GB，哪怕有几千张卡，每张也发不到 8&nbsp;GB。多卡训练能成立，靠的就是这一点。这类通信模式统称 <strong>collective</strong>，都有现成的库可用。每张卡跑同一份程序，只知道自己是几号。代价是必须守纪律：有一张卡漏调一次，其他卡就一直等它，不报错，直到超时作业被杀掉。"
    },
    {
      "p": "不过，一定要切 batch 吗？也可以把每一层按<strong>宽度</strong>切开，或者按<strong>深度</strong>切，每张卡管几层。课上拿一个 4 层的小网络，用 4 张卡把三种都试了一遍。切 batch 发得最多，每张卡 24&nbsp;MiB，但每步只发一次。切宽度，forward 只发 1.5&nbsp;MiB，却要停四次，每次所有人一起等。切深度只发 0.5&nbsp;MiB，但没轮到的卡只能闲着。"
    },
    {
      "p": "哪种划算，要看线路有多快。B200 读自己的显存是 8,000&nbsp;GB/s，访问同一台机器里的其他卡是 900&nbsp;GB/s，到另一台机器，每个网口只有 50&nbsp;GB/s，慢了 18 倍（H100 上是 9 倍）。所以每层都要停下来等的切法，只能留在机器内部。另外两种可以跨机器：切深度是因为发得少，切 batch 是因为后面几层的梯度可以在前面几层还在计算时就先发出去。NVIDIA 推出 72 张卡共享高速链路的机柜，也是为了这个。"
    },
    {
      "callout": "还剩一个问题没解决：每张卡都存着完整的一份，每个参数 16 bytes，70B 的模型就是 1.12&nbsp;TB。但回头看 all-reduce 的中间那一刻，每张卡其实只负责一片。如果它干脆<strong>只存</strong>这一片呢？第 8 讲就从这里开始。",
      "kind": "key"
    }
  ]
});
