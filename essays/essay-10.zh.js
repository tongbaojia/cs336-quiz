/* "The Why" essay — 简体中文 (Lecture 10, inference). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(10, {
  "read": 3,
  "blocks": [
    {
      "p": "一块 H100 每秒能做约 990 万亿次运算，但只为一个用户生成文本时，用上的还不到 1%。瓶颈在显存带宽。以 Llama 2 13B 为例，每生成一个 token，都要把 26 GB 权重完整读一遍，而读进来的每个字节平均只做约一次运算。要让这块芯片满负荷工作，每个字节得对应约 295 次运算。"
    },
    {
      "p": "读 prompt 时没有这个问题。所有 token 都是已知的，权重读一遍就能同时处理全部 token。这个阶段叫 <strong>prefill</strong>，算力能用满。写回答的阶段叫 <strong>decode</strong>：后一个 token 要等前一个出来才能算，所以每个 token 都得重新读一遍权重。"
    },
    {
      "p": "最容易想到的办法是把很多用户合成一个 batch，分摊每次读权重的开销。这在一定范围内有效：按只考虑带宽的简单模型估算，batch 为 64 时总吞吐提高约 22 倍，每个用户等一个 token 的时间变成 3 倍。再往上，显存就不够了。为了不重算前文，模型要给每个对话保存一份 <strong>KV cache</strong>，每 1,024 个 token 占 0.84 GB。64 份就是 53.7 GB，是权重的两倍，80 GB 的显存就此占满。而且 cache 是每个对话独有的，batch 再大也分摊不了。"
    },
    {
      "p": "所以现在的做法沿三个方向继续推进。第一，<strong>少读一些字节</strong>。Grouped-query attention（GQA）让几个 query head 共用一组 key 和 value，简单，但精度可能略降。DeepSeek 的 MLA 只缓存一个压缩后的小向量，大小约为完整 cache 的 1/57，质量基本不降，代价是模型结构更复杂。权重也可以从 16 bit 压到 8 bit 或 4 bit。早期直接这么做，大模型会坏掉：少数特别大的 activation 把量化范围撑得很宽，其余数值的精度就没了。AWQ 这类方法会专门保护与这些 activation 相乘的权重。"
    },
    {
      "p": "第二，<strong>每读一遍权重，多产出几个 token</strong>。Speculative sampling 先让一个小的 draft model 猜几个 token，再由大模型一次性检查。配合一套严格的接受与重采样规则，输出分布和原来完全一致。检查用的是原本闲着的算力，所以 batch 大到算力不再有富余时，收益就会消失。"
    },
    {
      "p": "第三，<strong>别浪费 batch 里的位置和显存</strong>。Continuous batching 在某个请求结束后立刻补上新请求，大家不必等最长的那条回答写完。PagedAttention 把 cache 切成小块，用多少分多少；以前的系统会提前预留一大片，其中真正存了 token 的只有 20–38%。还剩一个冲突：有人发来很长的 prompt 时，正在生成的用户都会被卡住。因此大规模部署会把 prefill 和 decode 放到不同的 GPU 上，代价是每个请求的 cache 都要通过高速链路传过去。"
    },
    {
      "callout": "训练的钱只花一次，decode 的钱却是模型每写一个 token 就花一次，所以才有这么多工作围着这一步转。以后看到新的推理优化，先问它属于哪一类：少读字节、每次多产出 token，还是让 batch 保持满载。然后再问代价是什么。",
      "kind": "insight"
    }
  ]
});
