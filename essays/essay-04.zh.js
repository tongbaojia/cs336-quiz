/* "The Why" essay — 简体中文 (Lecture 4). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(4, {
  "read": 3,
  "blocks": [
    {
      "p": "稠密 Transformer 的每一层都签了两份昂贵的契约：每个 token 都要关注之前所有的 token（\\(O(n^2)\\) 的 FLOPs，外加随 \\(n\\) 线性膨胀的 KV cache），并且每个 token 都要把 FFN 的全部参数算一遍。上下文拉到百万级、参数推到万亿级后，这两份契约同时扛不住了。前沿架构的做法是在两个子层里一并引入按条件、按预算的计算：序列维度靠<strong>attention alternatives</strong>，参数维度靠 <strong>Mixture of Experts (MoE)</strong>。"
    },
    {
      "p": "在 attention 这边，突破口来自矩阵结合律。去掉 \\(\\rho(QK^\\top)V\\) 里的行向 softmax，\\((QK^\\top)V\\) 就能改写成 \\(Q(K^\\top V)\\)：\\(n\\times n\\) 的打分网格消失，历史信息折叠进固定大小的递推状态 \\(S_t = S_{t-1} + k_t v_t^\\top\\)，训练时照样在 GPU 上并行，解码时每 token 只需 \\(O(1)\\) 开销。纯 linear attention 只会累加，于是新架构加上随输入变化的门控：<strong>Mamba-2</strong> 用 \\(\\gamma_t = f(x_t)\\) 衰减旧记忆，<strong>Gated DeltaNet</strong> 再加一个写入/擦除门 \\(\\beta_t\\)，写入 \\(v_t\\) 之前先抹掉 \\(k_t\\) 方向上存过的旧值："
    },
    {
      "math": "S_t = \\gamma_t\\big(I - \\beta_t k_t k_t^\\top\\big) S_{t-1} + \\beta_t k_t v_t^\\top, \\qquad y_t = q_t^\\top S_t"
    },
    {
      "p": "固定大小的状态终究会写满，精确检索也会掉点，所以做到大规模的递推架构多半是<strong>hybrid</strong>，每隔几层插一层完整的 softmax attention：MiniMax M1 是 7:1，Qwen 3.5 是 3:1，Nemotron 3 则把 Mamba-2 和少量 full attention 混排。<strong>DeepSeek Sparse Attention (DSA)</strong> 干脆不做状态压缩：用一个很小的 FP8 indexer 给全部历史 token 打分（仍是二次复杂度，但常数极小），挑出 top-\\(k\\) 再交给精确的 softmax attention，而且能在稠密短上下文预训练之后做 post-hoc 适配。"
    },
    {
      "p": "MoE 在 FFN 上下了对称的赌注：<strong>容量便宜，算力昂贵</strong>。把单个稠密 FFN 换成 \\(N\\) 个并行的 expert 和一个小 router，每个 token 只激活 top-\\(k\\) 个，总参数（\\(\\propto N\\)）与每 token FLOPs（\\(\\propto k\\)）就此解耦。Mixtral（总参数 47B，激活 13B）掀起了开放权重浪潮；<strong>DeepSeek-V3</strong> 把它推到<strong>总参数 671B、激活仅 37B</strong>（约 5.5%），靠的是 256 个细粒度 routed expert（取 top-8）加 1 个常驻激活的 shared expert。"
    },
    {
      "p": "离散的 top-\\(k\\) 选择同样要付账单。放任不管，路由会塌缩到少数几个热门 expert，其余全部饿死。Switch Transformer 引入的辅助均衡 loss \\(\\alpha N \\sum_i f_i P_i\\) 会和语言建模目标拉扯；DeepSeek-V3 改为给每个 expert 在线更新偏置 \\(b_i\\)，只加在 top-\\(k\\) 选择分数上（再配一个轻量的序列级均衡项），不碰最终门控权重，同时把很小的 router 放在 fp32 下保稳定："
    },
    {
      "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}(\\bar{c} - c_i)"
    },
    {
      "p": "两半都没有免费午餐。固定状态的 hybrid 用长程召回换吞吐；MoE 省的是 FLOPs，从不省显存（671B 参数照样全驻 HBM），expert parallelism 每层还要付两次带宽受限的 <strong>all-to-all</strong> 通信，一有热点就会拖慢全局，由此催生了不丢 token 的块稀疏 kernel（MegaBlocks）以及发送前先降维压缩的架构设计（Nemotron 3 的 LatentMoE）。"
    },
    {
      "callout": "Attention alternatives 和 MoE 是同一场转向的两半：不再为每一个历史 token、每一个存下来的参数都付全价。前沿实验室甘愿付这笔混合架构和系统的税，因为最便宜的 token 和参数，就是压根不用去算的那一个。",
      "kind": "insight"
    }
  ]
});
