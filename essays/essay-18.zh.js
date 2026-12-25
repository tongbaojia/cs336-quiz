/* "The Why" essay — 简体中文 (Lecture 18, Dan Fu S2026 guest lecture — full-stack inference). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(18, {
  "read": 3,
  "blocks": [
    {
      "p": "训练留给你的是一堆静态权重；<strong>推理</strong>（inference）才是把电力变成智能的实时引擎。Dan Fu 在 2026 春季的特邀讲座里提出了一个让人警醒的论点：前沿模型的推理服务，已经不能再孤立地优化某一层。每个瓶颈都会牵动整个技术栈——从多节点的流量路由，到 GPU 里的单个 streaming multiprocessor，再一路回到模型架构本身。"
    },
    {
      "p": "先看集群。生产环境里从来没有「平均请求」，只有长短不一的多轮会话，隐藏的推理 token、共享前缀和长 prompt 全挤在一起。现代推理服务用 <strong>disaggregated serving</strong> 把吃算力的 prefill 和吃带宽的 decode 分开，并像操作系统管理内存层级那样管理 KV cache（热数据放 GPU HBM，温数据放 CPU DRAM，冷数据放 SSD）。即便如此，把低命中的冷 prefill 和高命中的温续轮放进同一个 prefill 池，仍会造成严重的队头阻塞；只要加上 <strong>cache-aware prefill routing</strong>，把冷热流量分开，就能让服务<strong>最多快 40%</strong>（Together 测的是可持续 QPS，对比的 baseline 本身已做了 prefill/decode 分离）。而且到了生产规模，自回归会放大单元测试碰不到的 bug：某个 kernel 差一位越界，读到未初始化的 GPU 显存，就可能冒出一个莫名其妙的汉字，之后模型便连贯地用中文写完整个回答。"
    },
    {
      "p": "再放大到单张 GPU 内部。标准做法是一个算子一个 kernel，速度就损耗在启动间隙、中间结果往返 HBM，以及 <strong>H100 的 132 个 SM</strong>（B200 为 148 个）之间的长尾等待上。常驻的 <strong>megakernel</strong>（用 ThunderKittens 编写）把 GPU 本身当成由 SM 组成的分布式系统：一个融合后的 kernel 动态调度比算子更细的任务，Q/K/V 投影和 RoPE 还在算，就开始加载 KV cache；attention 还没结束，就预取输出投影的权重。收益接近硬件的极限速度：attention 推理 kernel <strong>加速 30–70%</strong>，decode 在讲座中达到 <strong>72% 的 H100 显存带宽利用率</strong>（最初那篇 Llama-1B 博文里是 78%）。"
    },
    {
      "p": "极限速度从来不是免费的。Megakernel 用通用性换效率，工程代价相当沉重：一位优秀的 kernel 工程师干上<strong>整整一年</strong>，大约只能覆盖 <strong>1 代硬件、2–3 个模型、batch size 1–16</strong>；batch size 到了 17，就得从头再来。就算把 NCCL collective 也直接融进 megakernel，往往还是受限于 collective 本身的延迟。知道什么时候<em>不该</em>写整模型的 megakernel，什么时候只融合 MoE 块这样的单个热点层，这门手艺就算学会了一半。"
    },
    {
      "p": "调度器和 kernel 都碰到硅片的天花板之后，就该改模型本身了。<strong>Parcae</strong> 从权重占用的显存入手，做法是让 <strong>looped transformer</strong> 稳定下来：把同一个共享 block 重复执行 \\(T\\) 次，于是在参数量 \\(N\\) 和数据量 \\(D\\) 之外，循环次数 \\(T\\) 成了第三条 scaling 轴（当大部分参数都在循环里时，大致有 \\(C_{\\mathrm{train}} \\propto NDT\\)）。朴素的循环在正常学习率下经常发散；Parcae 把循环写成 \\(h_{t+1} = Ah_t + Bx + R(h_t, x)\\)，去掉非线性项 \\(R\\) 来分析稳定性，再通过 \\(A\\) 的参数化让<strong>谱半径</strong> \\(\\rho(A) = \\max_j |\\lambda_j(A)|\\) 保持在 1 以下，这样 \\(A^T\\) 就不会爆炸。有效深度与独立参数量解耦之后，推理端可以换来远超比例的收益：要存的权重更少，留给 KV cache 的 HBM 更多，用的 GPU 更少，跨 GPU 通信也更少。"
    },
    {
      "callout": "全栈推理，就是不理会组织架构图上的边界。集群路由消除流量之间的干扰，常驻 megakernel 把每个 SM 的带宽榨干，Parcae 这样的循环架构则在第一个 kernel 启动之前就改写了显存占用。硬件、kernel、调度器和模型权重是一台耦合在一起的机器——只埋头优化其中一层，不看其他层，剩下的技术栈迟早会把账单送到你面前。",
      "kind": "insight"
    }
  ]
});
