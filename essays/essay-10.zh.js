/* "The Why" essay — 简体中文 (Lecture 10, inference). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(10, {
  "read": 3,
  "blocks": [
    {
      "p": "一块 H100 在 BF16 下能跑出 ~989 TFLOP/s；可一到生成文本，它多半在空转，干等着内存。这——而非算术——才是推理的全部主题：推理分作两个性格相反的阶段，难的却只有一个。"
    },
    {
      "p": "<strong>Prefill</strong> 一次性吞下整个 prompt：一个庞大的 matmul，一如训练，compute-bound，定下了 <strong>time-to-first-token</strong>（TTFT）。<strong>Decode</strong> 则一次只吐一个 token，而 token \\(t{+}1\\) 依赖 token \\(t\\)，因此无法跨时间并行。每一步都要把<em>整个</em>模型从 HBM 里搬一遍，只为做一次矩阵-向量乘积——arithmetic intensity 仅约 1，而 H100 的 roofline 脊点却要 ~295 FLOPs/byte。更棘手的是，batching 能把 MLP 的强度拉到 \\(I \\approx B\\)（所有序列共享权重），却救不了 decode attention——它死死卡在 \\(S/(S{+}1) < 1\\)，因为每条序列都独占自己的 cache。"
    },
    {
      "p": "你真正在搬运的，是 <strong>KV cache</strong>：每一层、每个 KV head、每个历史 token 的 keys 与 values，统统存下来，免去 \\(O(T^3)\\) 的重复计算。对 Llama 2 13B，在 batch 64、1,024 context 下，单是 KV cache 就有 <strong>53.7 GB</strong>（50.0 GiB）——是 <strong>26.0 GB</strong> 权重的两倍有余，总计 79.7 GB，紧贴 80 GB H100 的悬崖边缘。Decode 延迟无非是读取字节数除以 HBM bandwidth，所以真正买单的是 cache，而非参数量。"
    },
    {
      "p": "所有有损捷径都在削减这些字节。<strong>GQA</strong> 与 <strong>MQA</strong> 让多个 query 共享 KV heads；DeepSeek 的 <strong>MLA</strong> 把 keys 和 values 压进紧凑的低秩潜向量（512 维外加 64 维解耦 RoPE）；<strong>quantization</strong>（FP8、INT4，以及保留 0.1–1% 关键权重的 AWQ）让每次权重搬运更轻。而有一手<em>无损</em>招数直接利用了 prefill/decode 的不对称：<strong>speculative decoding</strong> 让廉价的 draft model 先猜 \\(k\\) 个 token，再由 target model 用一趟并行的 compute-bound 前向一并核验——经修正的 rejection sampling 数学上严格保证输出分布与 \\(q(x)\\) 分毫不差。"
    },
    {
      "p": "真实流量再添一层变数：请求异步到达、长短参差、前缀重重共享。Serving 引擎于是把推理做成了一套操作系统。<strong>Continuous batching</strong> 在每一个 decode step 重新组 batch，完成的序列即刻腾位。<strong>PagedAttention</strong> 借用虚拟内存分页，把 KV blocks 装得严丝合缝、毫无碎片，并以 copy-on-write 共享 system prompts。<strong>Prefill/decode disaggregation</strong> 则把吃算力的 prefill 与吃带宽的 decode 拆到不同机器池，免得一条超长 prompt 卡死全场的实时生成。"
    },
    {
      "callout": "训练只需付一次钱；推理却要为每一个 token 付费，永无止境。把一个模型部署生涯里的开销悉数加总——尤其是推理链条与无上限的 agentic rollouts——推理算力会让训练相形见绌：前沿实验室每天服务数万亿 token（OpenAI 约 8.6T/天，而一次顶级预训练也不过 32T token）。那个谁都不觉得优雅的阶段，以美元计，才是真正的产品。说到底，一切都是内存的事。",
      "kind": "insight"
    }
  ]
});
