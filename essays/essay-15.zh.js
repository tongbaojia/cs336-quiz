/* "The Why" essay — 简体中文 (Lecture 15, Mid- & Post-Training: SFT and RLHF).
   信达雅: technical terms kept in English; math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. */
registerEssayZh(15, {
  "read": 3,
  "blocks": [
    {
      "p": "Base model 是一座没有图书管理员的巨型图书馆。Pretraining 让它<em>懂得</em>整个互联网，却<em>不做</em>你要求的任何事——它只会续写文档，不会听从指令。Post-training 搭起了从 GPT-3 通向 ChatGPT 的桥，和架构设计或 kernel 优化不同，它至今仍是手艺活：算法基本公开，真正的杠杆藏在前哨实验室严防死守的数据配比、标注准则和质控流程里。"
    },
    {
      "p": "<strong>SFT</strong> 排在最前，朴素得近乎平淡：就是 teacher-forced cross-entropy，通常只对 assistant token 算 loss。公开指令数据一路演进，从生硬的 NLP 模板（FLAN）、对话蒸馏（Alpaca、ShareGPT）、社区精写（OpenAssistant），走到如今监督并行工具调用与规划的 <strong>agentic SFT</strong> 轨迹（Nemotron）。核心规律只有一个：SFT 擅长把 pretraining 里潜伏的能力抽出来，而不是凭空造出能力。风格会轻易骗过偏好裁判，却未必提升真实能力——在 LLaMA 13B 上，Flan V2 的 MMLU 高于 ShareGPT，AlpacaEval 胜率却只有 3% 对 71%；人类和 GPT 裁判都明显偏爱更长、带列表的回答。更棘手的是，拿 base model 不知道的长尾事实去做 SFT（Gekhman et al.），模型学会<em>格式</em>比学会<em>事实</em>更快，反而练出自信的幻觉。安全微调则是同一杠杆的正面案例：约 500 条有针对性的样本就能大幅压低违规率，但要在拒绝恶意请求和误拒正常提问（「怎么 kill 掉一个 Python 进程？」）之间取得平衡，仍需要精细规模化。为了让指令微调规模化又不引发灾难性遗忘，如今各家普遍在 learning-rate decay 阶段混入高质量和指令数据——这就是 <strong>mid-training</strong>（MiniCPM、JetMoE），顺带成了成本低约 10 倍的数据配比消融实验场。"
    },
    {
      "p": "模仿有两堵墙：上限就是示范者本身；而且写出好答案远比挑出好答案难（<strong>generation–verification gap</strong>——在 Zhang et al. 的新闻摘要研究中，一位自由撰稿人有 57% 的时候更喜欢 LM 的摘要，胜过人类参考摘要）。<strong>RLHF</strong> 把问题从「写出来」变成「两个里哪个更好？」，把 LM 从生成式分布模型变成追求高分的 policy。如今支撑这套流程的是两层<strong>专家标注金字塔</strong>：既有高学历通才，也有时薪 $50–$120 的医生、律师和工程师，底层仍伴随低薪众包；同时越来越多开放项目借助 <strong>AI feedback</strong>（GPT-4 与人类系统排名的 Spearman 相关系数达 0.98，成本低约一个量级），但也必须防范标注员偷用 AI、人群结构带来的立场偏移，以及众包在语气笃定的回答上漏掉事实错误。"
    },
    {
      "p": "<strong>Bradley-Terry</strong> reward model 把成对偏好转成标量分数：\\(P(y_w \\succ y_l \\mid x) = \\sigma(r_w - r_l)\\)。学出来的 reward 只在训练分布附近可信；优化得太狠就会触发 <strong>reward-model over-optimization</strong>（Goodhart 定律——既有 Gao et al. 揭示的 RM 容量与数据上限，也有 AlpacaFarm 看到的偏好噪声）。因此要用反向 KL 惩罚把 policy 拴在冻结的 SFT 参考模型附近：\\(\\max\\,\\mathbb{E}[r] - \\beta\\,D_{\\mathrm{KL}}(\\pi\\,\\|\\,\\pi_{\\mathrm{ref}})\\)，再通过 on-policy PPO 优化（InstructGPT 的 1.3B PPO-ptx 模型就在人类偏好上击败了 175B 的 GPT-3）。代价则静悄悄发生：<strong>mode collapse</strong> 让输出熵骤降、概率校准大幅退化（GPT-4 经 PPO 后 ECE 从 0.007 飙升十倍到 0.074），也削弱了后续推理 RL 所需的探索能力。"
    },
    {
      "p": "<strong>DPO</strong> 追问：到底需不需要单独训练 reward model 和跑 rollout 循环？KL 正则化目标在非参数假设下有闭式最优解 \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\)，于是可以反解出隐含 reward，代回 Bradley-Terry，消去配分函数 \\(Z(x)\\)，最后只在偏好对上优化一个简单的有监督 logistic loss（初始 loss 为 \\(\\ln 2 \\approx 0.693\\)）。它的梯度抬高 \\(y_w\\)、压低 \\(y_l\\)，权重取决于隐含 reward 排错的程度。配合迭代式 rejection sampling（Llama 3）或长度归一化变体（Tulu 3、SimPO），DPO 足够简洁，成了开放权重 post-training 的主力；不过调校到位的 PPO 在不同实验设定下依然能与它打平甚至反超。"
    },
    {
      "callout": "Post-training 雕琢的主要是品味与交互界面，而不是原始知识。能干的助手本来就潜伏在 base model 里：mid-training 和 SFT 让它的语气和工具调用结构浮现出来，RLHF 或 DPO 再靠比较两个回答的优劣把它磨尖。你教的是什么叫好——数据里的每一点偷懒，最后都会写进 policy 里。",
      "kind": "insight"
    }
  ]
});
