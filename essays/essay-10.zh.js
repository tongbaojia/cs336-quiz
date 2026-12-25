/* "The Why" essay — 简体中文 (Lecture 10, inference). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(10, {
  "read": 3,
  "blocks": [
    {
      "p": "一块 H100 在 BF16 下能跑到约 989 TFLOP/s，可生成文本时，它大部分时间都闲着，在等显存。推理要解决的全部问题就在这里，而不是算力本身。推理分成两个阶段，脾气正好相反，难的只有一个。"
    },
    {
      "p": "<strong>Prefill</strong> 一次处理整个 prompt：一个很大的 matmul，和训练一样是 compute-bound，它决定了 <strong>time-to-first-token</strong>（TTFT）。<strong>Decode</strong> 则一次只生成一个 token，而 token \\(t{+}1\\) 要等 token \\(t\\)，所以没法在时间维度上并行。每一步都要把<em>整个</em>模型从 HBM 里读一遍，只为做一次矩阵-向量乘法：arithmetic intensity 约为 1，而 H100 要约 295 FLOPs/byte 才吃得饱。更糟的是，batching 能救 MLP 的 intensity（\\(I \\approx B\\)），因为所有序列共用同一份权重；却救不了 MHA 的 decode attention，它始终停在 \\(S/(S{+}1) < 1\\)（即便换成 group size 为 \\(G\\) 的 GQA 也仍 \\(< G\\)），因为每条序列都有自己的 cache。"
    },
    {
      "p": "除了权重之外，很快占据带宽大头的是 <strong>KV cache</strong>：每一层、每个 KV head、每个历史 token 的 key 和 value 都存下来，省去 \\(O(T^3)\\) 的重复计算。以 Llama 2 13B 为例，batch 64、context 1,024 时，光 KV cache 就有 <strong>53.7 GB</strong>（50.0 GiB），是 <strong>26.0 GB</strong> 权重的两倍多，合计 79.7 GB，刚好顶到 80 GB H100 的上限。受限于显存带宽的 decode 延迟正比于每步读取的字节数除以 HBM 带宽，所以在这个 batch size 下，决定成本的是 cache，不是参数量。"
    },
    {
      "p": "所有有损的捷径，削减的都是这些字节。<strong>GQA</strong> 和 <strong>MQA</strong> 让多个 query 共享 KV head；DeepSeek 的 <strong>MLA</strong> 把 key 和 value 投影到一个紧凑的低秩 latent（512 维，外加 64 维解耦的 RoPE）；<strong>量化</strong>（FP8、INT4）让每次读权重的字节数更少，AWQ 则根据 activation 找出最要紧的约 1% 权重 channel，在统一 INT4 量化前先将对应权重放大、同时将输入 activation 按相同比例缩小，从而把舍入误差压下来。还有一招是<em>无损</em>的，直接利用 prefill 和 decode 的不对称：<strong>speculative decoding</strong> 先让便宜的 draft model 猜 \\(k\\) 个 token，再由 target model 一次并行验证全部 \\(k\\) 个，权重只读一遍，和普通的一步 decode 一样。经过修正的 rejection sampling 保证输出分布与目标分布 \\(q(x)\\) 完全一致，质量零损失。"
    },
    {
      "p": "真实流量还有最后一重麻烦：请求异步到达，长短不一，还常常共享前缀。于是 serving 引擎把推理做成了一个操作系统。<strong>Continuous batching</strong> 每个 decode step 都重新组 batch，序列一完成就移出。<strong>PagedAttention</strong> 借用虚拟内存的分页机制存放 KV block，几乎没有碎片，还能用 copy-on-write 共享 system prompt。<strong>Prefill/decode disaggregation</strong> 把吃算力的 prefill 和吃带宽的 decode 放到两组 worker 上，这样一个超长 prompt 就不会卡住正在进行的生成。"
    },
    {
      "callout": "训练只付一次钱，推理却是每个 token 都要付，没有尽头。把一个模型部署期间的开销全部加起来，尤其是算上 reasoning trace 和没有上限的 agentic rollout，推理算力可以远远超过训练：前沿实验室每天要处理数万亿 token（OpenAI 在 2025 年每天处理约 8.6T token；而 DeepSeek-V4 的整个预训练也只用了 32T token）。这个没人觉得优雅的阶段，按美元算，才是产品本身。说到底，真的全是显存的事。",
      "kind": "insight"
    }
  ]
});
