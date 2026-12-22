/* "The Why" essay — 简体中文 (Lecture 15, SFT and RLHF). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(15, {
  "read": 3,
  "blocks": [
    {
      "p": "Base model 是一座没有图书管理员的庞大图书馆。Pretraining 让它<em>知道</em>整个互联网，却<em>做</em>不到你吩咐的任何事——它只会续写文档，而不是听从指令。再看一套典型 7B 流水线的账本：base pretraining 烧掉 <strong>$300k</strong> 算力，而 SFT、pairwise preference 建模与 RL 各自的算力不过约 <strong>$100</strong>。真正占大头的是人工标注——SFT 示范要 <strong>$25k</strong>，成对偏好排序要 <strong>$4k</strong>。Post-training 是一门手艺活，数据才是护城河。"
    },
    {
      "p": "<strong>SFT</strong> 打头阵，朴素得近乎令人难堪：只在助手回复 token 上算 teacher-forced cross-entropy。LIMA 仅用 <strong>1,000</strong> 条精选样本就对齐了 65B 模型，~500 条定向安全样本就能大幅压低有害顺从——这就是<em>表层对齐假说</em>（superficial alignment hypothesis）：pretraining 造就能力，SFT 挑选嗓音与格式。这把刀是双刃的：拿 base model 从未学过的事实去微调，模型泛化<em>格式</em>的速度远快于记住<em>事实</em>，反而练出一副信口雌黄的笃定腔调。现代实验室正借 <strong>mid-training</strong>（在 LR decay 期混入指令数据，顺带充当快捷的数据配比实验室）与 2026 的 <strong>agentic SFT</strong> 轨迹（如 Nemotron，直接监督结构化工具调用、规划与状态转移）抹平这道边界。"
    },
    {
      "p": "模仿撞上两堵墙：上限锁死在示范者身上，且亲手写好答案远比挑出好答案难（<strong>generator–validator gap</strong>——专家甚至更偏爱 LM 写的新闻摘要而非自己的参考稿）。<strong>RLHF</strong> 把问题从「写一个」翻转成「这两个谁更好？」<strong>Bradley-Terry</strong> reward model 将成对比较化为标量分数 \\(P(y_w \\succ y_l \\mid x) = \\sigma(r_w - r_l)\\)。给它喂数据的产业，也在 2026 演化成双层<strong>专家标注金字塔</strong>：医疗、法律、科学等时薪/单价逾 $100 的领域专家立于塔尖，下面是规模化众包与 RLAIF 裁判。"
    },
    {
      "p": "学出来的 reward 只在训练分布附近才诚实；逼得太狠，policy 就会钻空子产出拿高分的胡话——<strong>reward-model overoptimization</strong>（Goodhart 定律，唯有面对无噪声理想裁判时才消失，证明罪魁祸首正是 proxy 误差）。于是你用 KL penalty 把 policy 拴回 SFT 参考模型：\\(\\max\\,\\mathbb{E}[r] - \\beta\\,D_{\\mathrm{KL}}(\\pi\\,\\|\\,\\pi_{\\mathrm{ref}})\\)。调得恰到好处时，InstructGPT <strong>1.3B</strong> 在人类偏好上击败了 <strong>175B</strong> 的 GPT-3——代价则是悄然发生的 mode collapse、熵坍缩与概率校准退化。"
    },
    {
      "p": "<strong>DPO</strong> 追问：你到底需不需要这套 RL 循环？既然 KL 正则目标存在闭式最优解 \\(\\pi^* \\propto \\pi_{\\mathrm{ref}}\\exp(r/\\beta)\\)，不妨反解出隐式 reward、代进 Bradley-Terry、消去配分函数 \\(Z(x)\\)，直接把偏好优化变成成对样本上的逻辑回归——不要 reward model，不要 rollout，初始 loss 恰好是 \\(\\ln 2 \\approx 0.693\\)。它的梯度抬升 \\(y_w\\)、压低 \\(y_l\\)，权重正比于隐式 reward 的预测误差。它干净到统治开源世界，只是默认属于 off-policy（虽然也能在线迭代，而精调后的 PPO 依然能与之打平甚至胜出）。"
    },
    {
      "callout": "Alignment 是品味，而非知识。得力的助手早已潜伏在 base model 之中；SFT 唤醒它的嗓音与工具调用结构，RLHF 与 DPO 则不靠规定唯一标准答案、而靠在两者中择优来雕琢它。你不是在教模型该知道什么——你是在教它什么才算好，而买单的大头，是人类的判断力。",
      "kind": "insight"
    }
  ]
});
