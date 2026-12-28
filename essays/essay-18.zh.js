/* "The Why" essay — 简体中文 (Lecture 18, Dan Fu S2026 guest lecture — full-stack inference). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(18, {
  "read": 3,
  "blocks": [
    {
      "p": "假设你在运营一个每天处理数万亿 token 的推理服务，想让它更快。很自然的思路是找到最慢的环节，把它修好。Dan Fu 的客座讲座说明了为什么这件事总也做不完：每修好一处，瓶颈就转移到另一层。讲座沿着三层往下走：集群、GPU、模型。"
    },
    {
      "p": "<strong>集群。</strong>一个请求分两个阶段：prefill 读 prompt，受限于算力；decode 写回答，受限于显存带宽。把两者放到不同的 GPU 上已经是标准做法，否则一个很长的 prompt 会卡住所有正在生成的用户。但 prefill 这边仍然混着两类请求。如果一段对话平均有十轮，那么十个请求里只有一个是全新的，它可能带着一整本书；另外九个的大部分内容早就在 cache 里，却要排在这本书后面。解决办法是加一条很简单的路由规则：cache 命中少的请求发到一组 GPU，其余的发到另一组。在 Together AI 的合成负载测试里，同样的响应时间要求下，最多能多承载 35–40% 的流量。代价是 router 必须知道每台机器上缓存了什么。"
    },
    {
      "p": "<strong>GPU。</strong>请求分配好之后，瓶颈就到了芯片内部。模型通常由一长串小的 GPU 程序（<strong>kernel</strong>）依次执行。在两个 kernel 之间，H100 的 132 个处理单元（SM）要等最慢的那个收尾，还要等下一个 kernel 启动。提前规划好调度的 <strong>megakernel</strong> 把这一串合成一个程序，让各个步骤重叠执行，比如 query 还在算，就已经开始读 KV cache。在讲座的小型 Llama 例子里，decode 用到了 H100 显存带宽的 72%，Fu 认为已经接近物理极限。代价是人力：按 Fu 的估计，一位熟练的 kernel 工程师干一年，大约能覆盖一种 GPU、两三个模型，以及不超过 16 的 batch size。"
    },
    {
      "p": "<strong>模型。</strong>Kernel 接近硬件极限以后，只能让模型本身少占一些资源。<strong>Looped transformer</strong> 把同一组层反复执行几遍，深度增加了，要存的权重却没有变多。以前的 looped 模型很难训练，十个学习率里大约有九个会发散。原因在于连乘：一个数翻倍 16 次，就变成原来的 65,536 倍。加 normalization 也没能根治，因为模型一直想把数值推高，norm 又一直往下压。Fu 的团队提出了 <strong>Parcae</strong>，对反复相乘的那个矩阵加以约束，使旧状态每过一遍只会缩小（也就是让 <strong>spectral radius</strong>，即谱半径，小于 1）。770M 参数的 Parcae，效果与用同样数据训练的 1.3B Transformer 大致相当。"
    },
    {
      "p": "这同样有代价。每个 token 的计算量变大了，瓶颈也又一次转移：循环的每一遍通常都要保存自己的 KV cache，权重上省下的显存可能又被 cache 用掉。Fu 的团队后来发表了一种方法，让各遍共用一份 cache。"
    },
    {
      "callout": "这里的教训是怎样找性能问题。请求排错了队，kernel 再快也没用；模型放不进显存，路由再好也没用。每做完一次优化，都要重新测一遍整个系统，因为最慢的环节多半已经换了地方。",
      "kind": "insight"
    }
  ]
});
