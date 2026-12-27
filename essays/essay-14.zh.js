/* "The Why" essay — 简体中文 (Lecture 14, data processing). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(14, {
  "read": 3,
  "blocks": [
    {
      "p": "原始抓取结果从来不是现成的纯文本。在任何过滤器运行之前，流水线得先把二维排版的 HTML 和 PDF 压平成一维 token 序列。基于规则的 HTML 提取器（<code>resiliparse</code>、<code>trafilatura</code>、<code>jusText</code>）速度够快，能扫完整份抓取，而 DCLM 证明换一个提取器就会明显改变下游准确率。PDF 工程更重，回报却极高：<strong>FinePDFs</strong> 从只占 Common Crawl 约 0.6% 的文件里榨出了超过 3T token——先重新抓取被 1&nbsp;MB 上限截断的文件（2023 年一次抓取里 25.6% 的 PDF 都被截断了），再用小分类器把扫描件送给视觉语言模型（RolmOCR），把带内嵌文本的文件送给 CPU 上的 Docling。"
    },
    {
      "p": "接着是语言识别、质量过滤和 toxicity 过滤，三者其实是同一个问题：给定一小份<strong>目标</strong>集 \\(T\\) 和庞大的<strong>原始</strong>池 \\(R\\)，以几乎可以忽略的单 token 成本，从 \\(R\\) 中筛出像 \\(T\\) 的子集 \\(T'\\)。主力工具就两个：生成式 \\(n\\)-gram 模型 <strong>KenLM</strong>，按 \\(p_T(x)\\) 算困惑度（经典坑：<code>kenlm.score()</code> 返回的是 \\(\\log_{10} p\\)，得算 <code>10 ** (-score / n)</code>）；判别式线性分类器 <strong>fastText</strong>，用平均词向量加 hashed \\(n\\)-gram 算 \\(p(T\\mid x)\\)。目标集 \\(T\\) 可以是现成语料（LLaMA 用 Wikipedia 引用的页面，DCLM 用 OpenHermes-2.5 和 ELI5），也可以用强模型按 prompt 标注一批样本再外推（<strong>phi-1</strong> 用 GPT-4 评了 100K 个 Python 文件，让 HumanEval 从 96K 步的 12.19% 提到 36K 步的 17.68%）。"
    },
    {
      "p": "「质量」是个很会骗人的词。分类器只懂得区分你给的正负样本，所以你选的 \\(T\\) 的盲点，会原封不动变成你的数据政策。而且不存在放之四海而皆准的阈值：FineWeb-Edu 和 DCLM 都扔掉了大约 <strong>90%</strong> 的输入；短训练里严筛稳赢，但长训练会反复重读这块缩小的池子以致过拟合，反倒不如放宽阈值、多吃些体量最终 loss 更低。GPT-3 干脆把硬阈值软化成 Pareto 随机抽样，让低分文档也保留一定存活率以维持多样性。"
    },
    {
      "p": "<strong>Deduplication</strong> 几乎是白赚。Lee et al. 证明去重能用更少步数达到同等或更高准确率，把逐字记忆压低约 10 倍，并减少 train–test 泄漏（C4 验证集里有 4.6% 的文档在训练集里存在近似重复，一段 61 词的婚庆文案竟出现了 <strong>61,036 次</strong>）。两两比对是平方级开销，全靠哈希降到线性：精确去重用高速非加密哈希分组，流式去重用 <strong>Bloom filter</strong>（Dolma 取 \\(f = 10^{-15}\\)，每段仅需约 9 字节）；近似去重靠 <strong>MinHash</strong>（\\(\\Pr[h(A)=h(B)]=J(A,B)\\)）配 <strong>LSH</strong>，把 \\(n = b\\cdot r\\) 个哈希切成 \\(b\\) 个 band、每 band \\(r\\) 行，拉出 S 形曲线 \\(1 - (1 - s^r)^b\\)，跳变点在 \\(s^\\star \\approx (1/b)^{1/r}\\)。"
    },
    {
      "p": "洗干净各个来源之后，<strong>data mixing</strong> 里藏着一个不起眼的陷阱：隐性重读（epoching）。在 1T token 的训练里，给只有 10B 的稀缺高质量池子分 50% 权重，等于不知不觉把它训了 <strong>50 个 epoch</strong>。<strong>UniMax</strong> 给每个来源设 epoch 上限；<strong>RegMix</strong> 和 <strong>Olmix</strong> 用小代理模型扫不同配比再拟合回归预测 eval loss；<strong>simulated epoching</strong> 则把所有数据池随代理实验按同比例缩小，让小规模实验承受与最终训练一模一样的重复压力。"
    },
    {
      "p": "到了 post-training，流水线从采集网页转向用环境、任务和 teacher 模型批量制造<strong>合成数据</strong>。<strong>OpenThoughts3</strong>（1.2M 条推理样本）的消融显示：挑一两个好题源胜过混杂几十个，每题多采样（16 条）很划算，而且榜单分数更高的模型未必是更好的老师（QwQ-32B 教出来的学生胜过 DeepSeek-R1）。到了软件工程领域，可执行环境成了最大瓶颈：<strong>SWE-smith</strong> 往 128 个仓库注入 bug 造出 50K 任务；<strong>SWE-rebench</strong> 用模型自动化装环境覆盖 3.4K 仓库（21K 任务）；<strong>SWE-Zero</strong> 干脆跳过执行跑出 300K 轨迹，再接 13K 可执行轨迹（SWE-Hero）微调，把 32B 模型在 SWE-bench Verified 上推到 62.2%，而 <strong>SWE-ZERO-12M</strong> 更把无执行轨迹扩到了 12M 条（112B token）用于 mid-training。"
    },
    {
      "callout": "这些活儿没有一样光鲜，而这正是重点。文本提取直接左右下游分数，fastText 过滤器胜过手工规则，去重稳赚不赔，配比防住隐性过拟合，合成轨迹撑起 post-training。估计、打分、去重、配比，网页不够用就合成：你最终交付的模型，大半取决于你亲手搭起的数据流水线。",
      "kind": "insight"
    }
  ]
});
