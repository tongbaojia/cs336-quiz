/* "The Why" essay — 简体中文 (Lecture 13, data curation). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(13, {
  "read": 3,
  "blocks": [
    {
      "p": "数据不会从天而降。语言模型的世界观并不是「整个互联网」——登录墙、付费墙、动态应用、CAPTCHA，以及越收越紧的 <code>robots.txt</code> 限制（即已被量化的 Decline of Consent），统统挡在前面，你没法直接对着线上服务器训练。每一个 token 背后都是人力：线上服务变成原始快照，快照变成抽取出的文本，文本再变成精选语料，每一个箭头都是苦工。架构换个巧 kernel 就能进步；数据却是长尾硬仗，只能靠人力一步步啃。"
    },
    {
      "p": "最大的水源是 <strong>Common Crawl</strong>——2007 年成立的非营利组织，如今大约每月爬一遍全网（累计约 300B 网页；2026 年 4 月单次爬取就达 2.19B 网页、372.2 TB）。把模型直接对准原始爬取结果，眼前是一片充斥着导航栏、cookie 弹窗、广告、SEO 垃圾和模板套话的荒原。更麻烦的是，HTML 转文本既有损，又远未解决。Common Crawl 提供 <strong>WARC</strong>（含原始 HTML 的 HTTP 响应）和 <strong>WET</strong>（预抽取纯文本）。WET 省事却脏：DCLM 证明，<em>只换抽取器</em>，就能把 CORE 准确率从 WET 的 20.7 拉到 <code>resiliparse</code> 的 24.1（速度还快 8 倍）和 <code>trafilatura</code> 的 24.5。Pile-CC、RefinedWeb 和 FineWeb 早已弃用 WET，改从 WARC 重新抽取。HTML 转文本应当作 hyperparameter 来调，别当成管道杂活。"
    },
    {
      "p": "光靠网页撑不起整套语料，每个认真的配方都会混入专门来源，而每个来源都有暗坑。<strong>Wikipedia</strong>（361 种语言共 67M 词条）足够干净，却怕攻击者掐着周期性 dump 的时间点恶意篡改（data poisoning）。代码主力来自 <strong>GitHub</strong>：<strong>The Stack</strong>（克隆来的 51.8B 个文件，先按 hash 去重掉九成剩 5.28B，再做宽松许可证过滤和近重复去重）与 <strong>Stack v2</strong>（纳入 Software Heritage 仓库、把小众语言与 LLVM IR 配对、把 PR diff 线性化）。<strong>arXiv</strong> 贡献 LaTeX 数学与科研文献；<strong>StackExchange</strong> 和 Reddit 带来问答结构；书籍提供长程连贯性。配方也在一路演进：从靠手工规则的 C4（156B token，丢掉所有含 <code>{</code> 的页面直接把代码删光）和 FineWeb（横跨 96 份快照共 15T），走到用分类器精选的 <strong>DCLM-baseline</strong>（240T 里只留 3.8T）以及靠集成打分加 LLM 改写「抢救」token 的 <strong>Nemotron-CC</strong>（6.3T）。"
    },
    {
      "p": "接下来是任何 kernel 都修不好的部分：<strong>法律</strong>。按美国版权法，原创<em>表达</em>（而非思想）一经固定便自动受保护，无需登记，保护期通常为<strong>作者有生之年加 70 年</strong>（职务作品为发表后 95 年或创作后 120 年，取较短者）。网上几乎一切都有版权，合法的路只剩两条：拿 <strong>license</strong>（Creative Commons 或 Google–Reddit、OpenAI–StackExchange 这类商业授权），或走 <strong>fair use</strong>（四要素权衡里，市场替代最要命）——而平台的 <strong>Terms of Service</strong> 还独立叠在版权之上（哪怕是 CC 许可的 YouTube 视频，下载照样违反 YouTube 的 ToS）。"
    },
    {
      "p": "法律压力塑形了每一份主流语料。BooksCorpus 因违反 Smashwords 的 ToS 下架，来自影子图书馆的 Books3 因版权诉讼撤下；Project Gutenberg 能留下来，全靠版权清晰。2025 年两份简易判决在各自案卷上认定用书训练属于 fair use，但都没有放过盗版：<em>Bartz v. Anthropic</em> 判训练和买书扫描属于 fair use，囤积盗版书库则不然（最终以 $1.5B 和解）；<em>Kadrey v. Meta</em> 同样在训练环节判 fair use，种子下载指控则继续悬而未决。数据集整体的开放许可证（如 Dolma 的 ODC-By）也洗白不了内部受版权保护的单篇文档——这正是 <strong>CommonPile</strong>（8 TB）试图解开的溯源死结。正是这份法律风险叠加商业竞争，让 Llama 3 把架构写到最后一层，对训练数据却几乎缄口不言。"
    },
    {
      "callout": "语料就是模型的世界观，而作者是你——主要靠决定扔掉什么来写。从 pre-training、mid-training 到 post-training，质量是一道<strong>级联</strong>：海量低质网页一路收窄到稀缺而关键的信号。找来源、抽正文、理清版权溯源才是这份工作的大头，Transformer 反而是容易的部分。数据不会从天而降，得靠你一点一点拖出来。",
      "kind": "key"
    }
  ]
});
