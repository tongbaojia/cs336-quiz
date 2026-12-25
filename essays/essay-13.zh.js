/* "The Why" essay — 简体中文 (Lecture 13, data curation). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(13, {
  "read": 3,
  "blocks": [
    {
      "p": "数据不会从天而降。语言模型的世界观并不是「整个互联网」——登录墙、付费墙、动态应用、CAPTCHA，还有越收越紧的 <code>robots.txt</code> 限制，都挡在前面，你没法直接拿线上服务来训练。每一个 token 背后都是人力：线上服务变成原始快照，快照变成抽取后的文本，文本再变成精选语料，每一个箭头都是活儿。架构换个更巧的 kernel 就能进步；数据则是一场长尾苦工，只有投入人力才能推进。"
    },
    {
      "p": "最大的水源是 <strong>Common Crawl</strong>——一家 2007 年成立的非营利组织，如今大约每月爬一遍网络（到 2026 年已有 100 多份 dump、约 300B 网页）。把模型直接对准原始爬取数据，看到的是一片<strong>荒原</strong>：导航栏、cookie 横幅、广告、SEO 垃圾、模板套话。更糟的是，HTML 转文本既有损，又没有公认的解法。Common Crawl 提供两种格式：<strong>WARC</strong>（原始 HTTP 响应，含 HTML）和 <strong>WET</strong>（预先抽取好的纯文本）。WET 方便，但质量差：DCLM 发现，<em>只换抽取器</em>，就能把 CORE 准确率从 WET 的 20.7 拉到 <code>resiliparse</code> 的 24.1（速度还快 8 倍）和 <code>trafilatura</code> 的 24.5。Pile-CC、RefinedWeb 和 FineWeb 更早就弃用了 WET，改从 WARC 重新抽取。HTML 转文本应当作 hyperparameter 来调，而不是当成管道杂活。"
    },
    {
      "p": "光靠网页撑不起整份语料，所以每个认真的配方都会混入几类专门来源，它们各有来历，也各有陷阱。<strong>Wikipedia</strong>（67M 词条）很干净，但攻击者可以掐准时间，在 dump 前夕恶意篡改（data poisoning）。代码主要来自 <strong>GitHub</strong>：<strong>The Stack</strong>（克隆来的 51B 个文件，去重后只剩 5B，之后才按宽松许可证过滤）和 <strong>Stack v2</strong>（Software Heritage 仓库，外加线性化的 PR diff）。<strong>arXiv</strong> 带来 LaTeX 数学与科研文本；<strong>StackExchange</strong> 和 Reddit 带来问答结构；书籍提供长程连贯性。再看配方怎样演变：从靠启发式规则的 C4（156B token，凡是含 <code>{</code> 的页面一律丢弃，有意把代码排除在外）和 The Pile，走到 FineWeb（15T）和 DCLM-baseline（240T token 里只留 3.8T，约 1.6%）。"
    },
    {
      "p": "接下来是任何 kernel 都解决不了的部分：<strong>法律</strong>。按美国版权法，原创<em>表达</em>（而非思想）一经以有形形式固定，就自动受保护，无需登记即享有版权，保护期通常为<strong>作者有生之年加 70 年</strong>。网上几乎所有内容都有版权，而要使用受版权保护的作品，合法的门只有两扇：<strong>license</strong>（Creative Commons 或商业授权），或 <strong>fair use</strong>（合理使用，按四要素判断，其中最要命的是对原作市场的替代）。网站的 <strong>Terms of Service</strong> 还要再叠上一层（YouTube 视频哪怕采用 CC 许可，下载它也违反 YouTube 的 ToS）。"
    },
    {
      "p": "你听说过的每一份语料，都受这种法律压力左右。BooksCorpus 因违反 Smashwords 的 ToS 下架，来自影子图书馆的 Books3 因版权问题下架；Project Gutenberg 能留下来，是因为其中大部分书足够老，已进入公有领域。2025 年 6 月的两份简易判决都认定，就各自案卷而言，用书籍训练属于 fair use，但都没有放过盗版：<em>Bartz v. Anthropic</em> 认定，囤积盗版书库不属于 fair use（此案随后以 $1.5B 和解）；<em>Kadrey v. Meta</em> 同样在训练环节判 Meta 构成 fair use（种子下载指控仍未决），但法官明确警告，若能拿出更充分的市场损害证据，结果可能反转。此外，给整个数据集挂上开放许可证，也洗白不了其中受版权保护的单篇内容（CommonPile 这类项目想解开的正是这个结）。正是这种法律风险，再加上单纯的商业竞争，让 Llama 3 把架构一直写到最后一层，对数据却几乎只字不提。"
    },
    {
      "callout": "语料就是模型的世界观，而作者是你——主要靠决定扔掉什么来写。从 pre-training、mid-training 到 post-training，质量是一道<strong>级联</strong>：从海量的低质量网页，一路收窄到稀缺而关键的信号。找数据、抽文本、担法律风险，才是这份工作的大头；transformer 反而是容易的部分。数据不会从天而降，得靠你一点一点拖出来。",
      "kind": "key"
    }
  ]
});
