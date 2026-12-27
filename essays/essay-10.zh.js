/* "The Why" essay — 简体中文 (Lecture 10, inference). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(10, {
  "read": 3,
  "blocks": [
    {
      "p": "一块 H100 在 BF16 下能跑到约 989 TFLOP/s，可生成文本时，它大部分时间都闲着，在等显存。推理的核心瓶颈在于搬运字节，而不在算力本身。推理分成两个阶段，脾气正好相反，难的只有一个。"
    },
    {
      "p": "<strong>Prefill</strong> 一次吃进整个 prompt：一个大 matmul，和训练一样是 compute-bound，它决定了 <strong>time-to-first-token</strong>（TTFT）。<strong>Decode</strong> 则一次只吐出一个 token，而 token \\(t{+}1\\) 必须等 token \\(t\\)，没法在时间维度上并行。每一步都要把<em>整个</em>模型从 HBM 里读一遍，只为做一次矩阵-向量乘法：arithmetic intensity 约为 1，而 H100 要约 295 FLOPs/byte 才吃得饱。更糟的是，batching 能救 MLP 的 intensity（\\(I \\approx B\\)），因为所有序列共用同一份权重；却救不了 MHA 的 decode attention，它始终停在 \\(S/(S{+}1) < 1\\)（即便换成 group size 为 \\(G\\) 的 GQA 也仍 \\(< G\\)），因为每条序列都有自己的 cache。"
    },
    {
      "p": "除了权重之外，很快占据带宽大头的是 <strong>KV cache</strong>：每一层、每个 KV head、每个历史 token 的 key 和 value 都存下来，省去 \\(O(T^3)\\) 的重复计算。以 Llama 2 13B 为例，batch 64、context 1,024 时，光 KV cache 就有 <strong>53.7 GB</strong>（50.0 GiB），是 <strong>26.0 GB</strong> 权重的两倍多，合计 79.7 GB，刚好顶到 80 GB H100 的上限。受限于显存带宽的 decode 延迟正比于每步读取的字节数除以 HBM 带宽，所以在这个 batch size 下，真正决定账单的是 cache。"
    },
    {
      "p": "所有有损的捷径，削减的都是这些字节。<strong>GQA</strong> 和 <strong>MQA</strong> 让多个 query 共享 KV head；DeepSeek 的 <strong>MLA</strong> 把 key 和 value 投影到 512 维低秩 latent 外加 64 维解耦 RoPE，DeepSeek-V4 又进一步用稀疏和压缩注意力撑起 1M 上下文；<strong>量化</strong>（FP8、INT4、GPTQ）让每次读权重的字节数更少，AWQ 则根据 activation 找出最关键的约 0.1–1% 权重 channel，在统一 INT4 量化前先放大对应权重、同时按相同比例缩小输入 activation 以压低舍入误差；结构化 <strong>pruning 加 distillation</strong> 则直接剪掉冗余结构再把精度修回来。还有一招是<em>无损</em>的，直接利用 prefill 与 decode 的不对称：<strong>speculative sampling</strong> 先让便宜的 draft model 猜 \\(k\\) 个 token，再由 target model 一次并行验证全部 \\(k\\) 个，权重只读一遍；经过修正的 rejection sampling 保证输出分布与目标分布 \\(q(x)\\) 完全一致。"
    },
    {
      "p": "真实流量还有最后一重麻烦：请求异步到达，长短不一，还常常共享前缀。于是 serving 引擎把推理做成了一个操作系统。<strong>Continuous batching</strong> 每个 decode step 都重新组 batch，序列一完成就移出，配合 <strong>selective batching</strong> 把长短不一的 token 拼成一整块做 MLP。vLLM 的 <strong>PagedAttention</strong> 借用虚拟内存分页来存放 KV block，几乎没有碎片，还能用 copy-on-write 共享 prompt；SGLang 的 <strong>RadixAttention</strong> 则把前缀复用延伸到 agent 的树状调用里。把吃算力的 prefill 和吃带宽的 decode 拆到不同 worker 池里，超长 prompt 就不会卡住正在进行的生成。"
    },
    {
      "callout": "训练只付一次钱，推理却是每个 token 都要付，没有尽头。把模型整个生命周期的开销加起来，尤其算上内部 trace 几乎没有上限的 agent 任务，推理算力会远远甩开训练：OpenAI 每天处理约 8.6T token，而 DeepSeek-V4 整个预训练用了 32T token（算上反向传播的 3 倍开销，约 11 天推理算力就追平训练）。这个没人觉得优雅的阶段，按美元算，才是产品本身。说到底，真的全是显存的事。",
      "kind": "insight"
    }
  ]
});
