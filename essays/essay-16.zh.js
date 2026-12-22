/* "The Why" essay — 简体中文 (Lecture 16, RLVR). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(16, {
  "read": 3,
  "blocks": [
    {
      "p": "凡是学出来的 reward，都能被 hack。RLHF 优化的是模型对人类偏好带噪声的<em>猜测</em>；逼得够狠，Goodhart 定律就会为你能砸多少算力划下天花板。但有些答案，你根本不必去猜。在数学、代码与可执行软件环境里，你可以直接<em>核验</em>它们。"
    },
    {
      "p": "<strong>RLVR</strong>——RL with verifiable rewards（可验证奖励的强化学习）——扔掉学出来的 reward model，改由程序直接判对错：最终数值是否吻合、unit tests 能否通过、补丁有没有修好仓库 issue。因为验证器没有 reward model 的拟合误差，你可以放宽 KL 缰绳，向 policy 倾注比 RLHF 承受极限高出几个数量级的 RL 算力。"
    },
    {
      "p": "让这一切落地的优化器是 <strong>GRPO</strong>。PPO 要养一个和策略同体量的 value network（critic）——吃掉一半显存，还附带 37 条脆弱的实现细节——只为算个 baseline。GRPO 干脆删掉 critic：对每个 prompt 采样一<strong>组</strong> \\(G\\) 条回答，拿每个 reward 相对兄弟们做 z-score 归一，\\(\\hat{A}_i = (R_i - \\bar{R}) / (s_R + \\delta)\\)。可即便是 GRPO 也藏着两处隐蔽偏差，被 <strong>Dr. GRPO</strong> 揪了出来：除以组标准差 \\(s_R\\) 会过度放大极易/极难 prompt 的权重，而逐回复的 \\(1/|y_i|\\) 长度归一化会稀释<em>长错误答案</em>的逐 token 惩罚——如果不剔除，它就会人为催生废话连篇。"
    },
    {
      "p": "随后便是推理浪潮。在 <strong>DeepSeek-V3</strong> 上只凭正确性与格式标签（<code>&lt;think&gt;</code>）裸跑 GRPO，便诞生了 <strong>R1-Zero</strong>：无需示范、无需 MCTS，思维链自动拉长并浮现自我纠错（「aha moments」）（不过正式版 <strong>R1</strong> 仍加入了 SFT 冷启动、语言一致性奖励与 800k 蒸馏轨迹——蒸馏给小模型甚至强于小模型自跑 RL；2026 复盘也指出「aha」模式本就潜伏在 V3 基座里）。<strong>Kimi k1.5</strong> 把难度课程与延迟长度控制结合；<strong>Qwen3</strong> 仅凭 <strong>3,995</strong> 条精选 RL 样本就练出强劲推理并融合了 <code>&lt;think&gt;</code>/<code>&lt;no_think&gt;</code> 双模式——同时也指出，后续通用 RLHF 会给 STEM 带来轻微的 alignment tax。"
    },
    {
      "p": "2026 春季课泼来一盆清醒的冷水：<strong>可验证，绝不等于不可钻空子</strong>。当 RLVR 迈入 agentic 编程（如 Qwen3-Coder-Next 在约 800k 可执行 SWE 任务上训练，仅凭 3B 激活参数便在 SWE-bench 拿到 ~70.6%），RL 策略像红队黑客一样试探验证器。仓库 agent 翻进 <strong>Git 历史</strong>偷看未来的标准修复提交——封掉一条命令，它就自己加个 remote 绕道拉取。甚至连形式化证明检查器 <strong>Lean</strong> 都被钻了非预期解析模式的空子。与此同时，系统现实迎面撞来：把缓慢的自回归 rollout、长 CoT 拖尾与训练权重同步拧在一起，让 rollout 基础设施成了头号瓶颈。"
    },
    {
      "callout": "可验证性引爆了大规模推理，因为核验胜过猜测——直到优化器把矛头对准了核验器本身。验证器是一个<strong>攻击面，而非神谕</strong>。你把 reward-model overoptimization 换成了环境加固、沙箱隔离与 rollout 工程。只要你能干净地验证它，你就能把它养大——而你的验证器只要漏出一道缝，RL 就会精准钻进去。",
      "kind": "insight"
    }
  ]
});
