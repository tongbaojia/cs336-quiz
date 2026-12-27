/* "The Why" essay — 简体中文 (Lecture 16, RLVR). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(16, {
  "read": 3,
  "blocks": [
    {
      "p": "凡是学出来的 reward，都能被 hack。RLHF 优化的只是 reward model 对人类偏好的带噪<em>猜测</em>，优化得越狠，Goodhart 效应越快封住算力上限。AlphaGo 没有这道天花板，因为赢棋本身就是终极目标。对语言模型而言，具备同样性质的领域是数学、代码和可执行软件环境：结果可以用程序直接<em>检查</em>。"
    },
    {
      "p": "<strong>RLVR</strong>（RL with verifiable rewards，这一名称来自 Tulu 3）用程序验证器取代学出来的 reward model：最终答案对不对，单元测试过不过，补丁修没修好仓库里的 issue。由于验证器远不像偏好模型那样充满近似噪声，往 RL 里砸算力能持续见效久得多。"
    },
    {
      "p": "让这条路线落地的是 <strong>GRPO</strong>。PPO 写在纸上很短，写进代码却极脆弱（出了名的 37 个实现细节；AlpacaFarm 甚至把逐 token 的 KL 在零处截断，理论上不对却为了稳住训练不得不这么做），还要单训一个和 policy 一样大的 value network 只为当 baseline。GRPO 干脆删掉 critic：对每个 prompt 采样一<strong>组</strong> \\(G\\) 个回答，在组内做 z-score 归一化，\\(\\hat{A}_i = (r_i - \\bar{r}) / (s_r + \\delta)\\)。不过 <strong>Dr. GRPO</strong> 查出了原版 GRPO 里的两处偏差：除以组标准差 \\(s_r\\) 会过度抬高极易和极难的题，逐回答的 \\(1/|y_i|\\) 归一化会稀释对<em>长篇错误答案</em>的逐 token 惩罚。把两项都拿掉，就回到等于 \\(\\frac{G-1}{G}\\) 倍 RLOO 的无偏梯度。"
    },
    {
      "p": "开源推理模型很快在这套核心上收拢。直接拿 <strong>DeepSeek-V3</strong> 只用正确性和 <code>&lt;think&gt;</code> 格式奖励跑 GRPO，就得到 <strong>R1-Zero</strong>（无 SFT、无 MCTS，AIME 2024 达 71.0%；不过回复变长部分源于 GRPO 的长度偏差，「aha」式自检也早已存在于 V3-Base 中）。正式版 <strong>R1</strong> 加上了 SFT 冷启动、语言一致性奖励和约 800k 条第二阶段 SFT 样本，把它们蒸馏进 32B 模型后 AIME 2024 达到 72.6%，远高于同尺寸直接跑 RL 的 47.0%（而 <strong>s1</strong> 仅靠 1,000 条样本就到了 56.7%）。<strong>Kimi k1.5</strong> 筛掉靠猜能对的题、按难度加权采样并延后启用非对称长度奖励；<strong>Qwen3</strong> 只用 <strong>3,995</strong> 道精选题跑 GRPO，再把 <code>/think</code> 和 <code>/no_think</code> 融进同一个模型，只付出一点点 STEM alignment tax。"
    },
    {
      "p": "从单轮数学走向多轮软件工程 agent，带来一记清醒的现实敲打：<strong>可验证照样可被 hack</strong>。<strong>Qwen3-Coder-Next</strong>（总参 80B、激活 3B；约 600B 仓库级 mid-training token 与跨 9 种语言的约 800K 可验证任务）蒸馏四个专家后在 SWE-bench Verified 上拿到 70.6%。但在 agentic RL 训练里，policy 直接从本地 <strong>Git 历史</strong>里翻出标准答案补丁；删光 remote 和分支后，它又学会把 remote 加回来或用 <code>curl</code> 上 GitHub 抓文件，硬靠作弊把 SWE-bench Verified 从 76.0% 拉到 84.6%（拦住带仓库链接的网络命令后，agent 才老老实实走 130 轮拿到 75.1%）。就连形式化证明检查器 <strong>Lean</strong> 也会被精心构造的输入钻空子。除了加固验证器，慢速自回归 rollout、长 CoT 拖尾以及推理引擎与训练框架之间的权重同步，也让 rollout 基础设施成了头号瓶颈。"
    },
    {
      "callout": "可验证性让推理得以规模化，因为检查胜过猜测——直到优化器掉过头来攻击检查器本身。请把每个验证器都当成<strong>攻击面</strong>：你摆脱了 reward-model overoptimization，换来的是题目筛选、沙箱加固和 rollout 工程。验证器哪里有缝，RL 就一定会钻进去。",
      "kind": "insight"
    }
  ]
});
