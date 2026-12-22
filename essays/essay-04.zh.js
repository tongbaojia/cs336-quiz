/* "The Why" essay — 简体中文 (Lecture 4). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(4, {
  "read": 3,
  "blocks": [
    {
      "p": "在 dense Transformer 中，每一个参数，都是每个 token 都得为之买单的参数。<strong>Mixture-of-Experts (MoE)</strong> 撕毁了这纸合约：把唯一的 FFN 换成 \\(N\\) 个并行 expert 外加一个只激活 top \\(k\\) 的微型 router，从而把总容量（\\(N\\)）与单 token 算力（\\(k\\)）彻底解耦。Mixtral 的 47B/13B 拉开了开源浪潮；<strong>DeepSeek-V3</strong> 更把比例推至极致——<strong>总参数 671B，激活仅 37B</strong>（每 token 仅约 5.5%）——它把 FFN 切分为 <strong>256 个细粒度 routed experts</strong>（每次取 top-8）加 <strong>1 个常驻 shared expert</strong> 承接通用知识，在同样 FLOPs 下成倍放大了路由组合空间。"
    },
    {
      "p": "这场赌注很简单：<strong>容量便宜，算力昂贵</strong>。参数耗的是显存，而显存是论机架买的；FLOPs 却卡在每一次 forward pass 的关键路径上。MoE 花掉便宜的那种资源，去省下昂贵的那种——这些知识，token 用得着时尽可查阅，却不必让每个 token 都掏钱把它跑一遍。"
    },
    {
      "p": "天下没有免费的午餐。离散的 top-\\(k\\) 选择不可微；放任不管，router 就会坍缩到少数几个偏爱的 expert 上，其余的被活活饿死（RL 在原理上能解，但梯度方差在实践中葬送了它）。Switch Transformer 硬塞进一个负载平衡辅助损失 \\(\\mathcal{L}_{\\text{bal}} = \\alpha N \\sum_i f_i P_i\\)，把过度使用的 expert 压下去——代价是它一直在同你的语言建模目标较劲。DeepSeek-V3 的 <strong>aux-loss-free balancing</strong> 绕开了大部分拉扯：只把在线更新的每 expert 偏置 \\(b_i\\) 加到路由<em>选择</em>分数上（不改最终门控权重），让极小的 router 留在 fp32 以保稳定，再辅以轻微的序列级平衡项。"
    },
    {
      "math": "\\mathcal{T}(x) = \\mathrm{TopK}_k\\big(s(x) + b\\big), \\qquad b_i \\leftarrow b_i + \\gamma\\,\\mathrm{sign}(\\bar{c} - c_i)"
    },
    {
      "p": "而这些 expert 在 expert parallelism 下散落于多张 GPU。每一层都要把 token 发往对应 expert 所在的设备，再把输出收回来——两次受限于带宽的 <strong>all-to-all</strong> collective，只要有一个 expert 过载便会拖慢全局（甚至触发随 batch 变化的 token drop）。显存也从不缩水：全部 \\(N\\) 个 expert 都必须常驻 VRAM，所以一个 671B 的 MoE 依然要吞下 671B 份量的 HBM。你省下的是 FLOPs，从来不是显存占用。"
    },
    {
      "p": "FFN 稀疏化只是前沿的一半。正如 CS336 2026 年春季版所凸显的，同样的解耦思路如今直指 attention 的 \\(O(N^2)\\) 开销与不断膨胀的 KV cache：<strong>linear attention</strong> 借助结合律把 \\((QK^{\\top})V\\) 改写为固定大小的递推状态 \\(Q(K^{\\top}V)\\)，<strong>Mamba-2</strong> 与 <strong>Gated DeltaNet</strong> 等门控 SSM 引入随输入变化的遗忘与擦写门控，<strong>DeepSeek Sparse Attention</strong> 则只索引 top-\\(k\\) 历史 token。纯粹的固定状态递推在长上下文精确检索上仍有短板，因此前沿架构押注于<strong>混合模型（hybrids）</strong>——把 linear/SSM 层与周期性的完整 softmax attention 交错排布。"
    },
    {
      "callout": "MoE 是一顿附带系统账单的免费午餐——再配上 linear/SSM attention 混合架构，它标志着模型从整齐划一的稠密块转向了按需计费的条件计算。前沿实验室照付系统税不误：最便宜的参数，就是那个你永远不必运行的参数。",
      "kind": "insight"
    }
  ]
});
