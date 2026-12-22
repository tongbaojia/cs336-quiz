/* "The Why" essay — 简体中文 (Lecture 18, Dan Fu S2026 guest lecture — full-stack inference). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(18, {
  "read": 3,
  "blocks": [
    {
      "p": "训练交给你一堆静态权重；<strong>推理</strong>才是把电力转化为智能的实时引擎。Dan Fu 在 2026 春季特邀讲座里抛出了一个发人深省的论断：前沿推理早已无法孤立地优化某一层。每一个瓶颈都在全栈上下传导——从多机集群的流量路由，一直穿透到 GPU 的单个 streaming multiprocessor，再反过来改写模型架构本身。"
    },
    {
      "p": "先看集群层。线上流量从来不是什么「平均请求」，而是长短参差的多轮对话，隐藏推理 token、共享前缀与超长 prompt 彼此撞车。现代推理用 <strong>disaggregated serving</strong> 把吃算力的 prefill 与吃带宽的 decode 拆到独立机器池，并把 KV cache 管成一套 OS 内存层级（热块在 GPU HBM，温块在 CPU DRAM，冷块落盘 SSD）。即便如此，把零命中的冷 prefill 和高命中的温续轮混在同一池里，仍会造成严重的队头阻塞——仅靠 <strong>cache-aware prefill routing</strong> 将冷热流量分池，就能换来<strong>最高 40% 的服务提速</strong>。而在生产规模下，自回归还会把单元测试绝难撞见的 bug 无限放大：某个 kernel 里一次差一越界读到未初始化的 GPU 显存，就能吐出一个莫名其妙的汉字，紧接着模型便顺理成章地用中文写完整个回答。"
    },
    {
      "p": "再放大到单颗 GPU 内部。传统的一算子一 kernel 执行，把时间白白耗在启动间隙、中间结果往返 HBM 以及 <strong>132 个 H100 SM</strong>（B200 为 148 个）间的尾延迟上。常驻式的 <strong>megakernel</strong>（基于 ThunderKittens 打造）干脆把 GPU 自身当作由众多 SM 组成的分布式系统：单个融合 kernel 动态调度细粒度子任务，在 Q/K/V 投影与 RoPE 仍在跑的时候就把 KV cache 搬进来，在 attention 尚未收尾前就预取输出权重。回报逼近硬件物理极限：attention 推理核获得 <strong>30–70% 加速</strong>，decode 端跑出 <strong>72% 的 H100 显存带宽利用率</strong>。"
    },
    {
      "p": "逼近光速从不免费。Megakernel 是拿通用性换极致效率，工程账单令人咋舌：一位顶尖 kernel 工程师耗费<strong>整整一年</strong>，大约只能覆盖 <strong>1 代硬件、2–3 个模型、batch size 1–16</strong>——一旦跨到 batch size 17，就得推倒重来。即便把 NCCL 集合通信直接融进 megakernel，你依然绕不开网络延迟的硬墙。懂得何时<em>不要</em>写整模型 megakernel——或者只针对 MoE 块这类热点层做融合——本身就是一半的功力。"
    },
    {
      "p": "当调度器与 kernel 都撞上硅片天花板，就该改模型本身了。<strong>Parcae</strong> 通过稳定化 <strong>looped transformers</strong> 直接改写 decode 的字节账单——把共享模块循环执行 \\(T\\) 次，在参数 \\(N\\) 与数据 \\(D\\) 之外引入循环深度 \\(T\\) 作为第三根缩放轴（\\(C_{\\mathrm{train}} \\propto NDT\\)）。朴素循环在常规学习率下极易爆炸；Parcae 剖析线性化递推 \\(h_{t+1} = Ah_t + Bx + R(h_t, x)\\)，通过约束<strong>谱半径</strong> \\(\\rho(A) = \\max_j |\\lambda_j(A)| < 1\\) 驯服幂次 \\(A^T\\)。把有效深度从独立参数量中解耦出来，换来的是非线性的推理红利：搬运的权重更少，留给 KV cache 的 HBM 空间大增，所需 GPU 更少，跨卡通信随之骤降。"
    },
    {
      "callout": "全栈推理创新，本质上是拒绝向组织架构的边界妥协。集群路由消弭流量干扰，常驻 megakernel 从每颗 SM 里榨出带宽，而 Parcae 这类循环架构早在第一个 kernel 启动之前就改写了显存账本。硬件、kernel、调度器与模型权重本就是一台严密耦合的机器——蒙着眼只优化其中一层，栈里其余各层迟早会让你把账补齐。",
      "kind": "insight"
    }
  ]
});
