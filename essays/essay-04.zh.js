/* "The Why" essay — 简体中文 (Lecture 4). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(4, {
  "read": 3,
  "blocks": [
    {
      "p": "标准 Transformer 每一层都要为每个 token 付两笔全价账单。Attention 要把它和前面所有 token 一一比较，带来 \\(O(n^2)\\) 的算力和随上下文长度 \\(n\\) 增长的 KV cache；接着 FFN 又要把存下来的所有权重都跑一遍。上下文拉长、参数走到数千亿之后，这两笔账都吃不消了。怎么在这两半里都省下不必要的活？"
    },
    {
      "p": "先看 attention。Softmax 压在整张 \\(n\\times n\\) 的分数表 \\(QK^\\top\\) 上，逼着你把这张表算出来。拿掉 softmax，causal attention 就能把历史折进一个固定大小的状态 \\(S_t = S_{t-1} + k_t v_t^\\top\\)，解码时每个 token 只需 \\(O(1)\\) 的时间和显存。训练时不能直接写成不带 mask 的 \\(Q(K^\\top V)\\)，因为因果掩码不允许后面的 key 漏给前面；真正让它在 GPU 上保持并行的，是 <strong>chunkwise parallel/recurrent duality</strong>：在每个分块内做并行矩阵乘法，只在分块之间传递状态 \\(S\\)。光靠累加还是会坏，因为新写入会和旧记忆撞在一起。<strong>Mamba-2</strong> 加上随输入变化的衰减门 \\(\\gamma_t\\) 来淡化旧状态，<strong>Gated DeltaNet</strong> 再加上写入门 \\(\\beta_t\\)，写入 \\(v_t\\) 之前先擦掉 \\(k_t\\) 方向上的旧值："
    },
    {
      "math": "S_t = \\gamma_t\\big(I - \\beta_t k_t k_t^\\top\\big) S_{t-1} + \\beta_t k_t v_t^\\top, \\qquad y_t = q_t^\\top S_t"
    },
    {
      "p": "哪怕到了 Gated DeltaNet，也有一个硬上限：\\(d_k\\times d_v\\) 的状态最多只能把 \\(d_k\\) 个正交 key 分开，输入一长，精确复制和召回就会下降。如今的模型有两条出路。第一条是 <strong>hybrid</strong>，把便宜的层和周期性的 full attention 混排来补回召回：Gemma 3 采用 5:1 的局部与全局 attention，Qwen 3.5 采用 3:1 的 Gated DeltaNet，MiniMax M1 用 7:1 在 100K–128K 上下文把算力降到 DeepSeek-R1 的约 25%（不过 MiniMax M2 在遇到多跳推理和软件生态限制后，又回到了 full attention）。第二条是 <strong>DeepSeek Sparse Attention（DSA）</strong>，不做状态压缩：先用一个极小的 FP8 indexer 给所有历史 token 打分，再只把 top-\\(k = 2{,}048\\)（DeepSeek-V3.2）交给精确的 softmax attention。DSA 可以直接适配到已有的稠密模型上，代价是仍要保留完整的 KV cache。"
    },
    {
      "p": "<strong>Mixture of Experts（MoE）</strong> 在 FFN 上走了对称的一步。权重占的是显存，多加 GPU 就能摊开；FLOPs 却卡在每个 token 的耗时上。把一个宽 FFN 换成 \\(N\\) 个小 expert 和一个小 router，每个 token 只跑 top-\\(k\\) 个。早期的粗粒度模型，比如 Switch（top-1）和 Mixtral 8×7B（总参数 47B，激活 13B），证明了这样确实省算力。更新的模型切得更细：<strong>DeepSeek-V3</strong> 总参数 671B，每次只激活 37B，由 256 个路由 expert（选 top-8）加 1 个 shared expert 组成。"
    },
    {
      "p": "不管着它，top-\\(k\\) 路由很快就会塌缩：热门 expert 训得更快，吸走更多 token，其余 expert 全部饿死。Switch 加了辅助均衡 loss，但它会和语言建模目标对着干，容量上限还会把溢出的 token 直接扔掉。DeepSeek-V3 改为用在线偏置 \\(b_i\\) 微调 top-\\(k\\) 选择（不改门控权重，只留一个极轻的序列级均衡项兜底），把小 router 保持在 fp32 以求稳定，再配上 MegaBlocks 这类不丢 token 的块稀疏 kernel："
    },
    {
      "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}(\\bar{c} - c_i)"
    },
    {
      "p": "这两半都不是白来的。固定状态的 hybrid 用召回换速度，DSA 则要背着完整的 KV cache。MoE 省的是 FLOPs，从来不省 HBM：671B 权重照样全驻显存。把 expert 分到多张 GPU 上之后，每层还会多出两次受带宽限制的 <strong>all-to-all</strong> 通信，全组都得等最慢那张卡；这也是为什么像 Nemotron 3 Super 的 <strong>LatentMoE</strong> 这样的设计，会先把每个 token 的激活从 4,096 压到 1,024 再发出去。"
    },
    {
      "callout": "更便宜的 attention 和 MoE，其实是把同一个想法用在一个 block 的两半上：先花小代价决定哪些部分重要，再把昂贵的计算只花在那里。各家愿意付 hybrid、显存或通信的账，是因为直接跳过计算，总比把计算做快更划算。",
      "kind": "insight"
    }
  ]
});
