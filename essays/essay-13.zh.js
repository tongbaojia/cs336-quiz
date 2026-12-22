/* "The Why" essay — 简体中文 (Lecture 13, data curation). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(13, {
  "read": 3,
  "blocks": [
    {
      "p": "数据不会从天而降。语言模型的世界观并不是「整个互联网」——你没法直接在登录墙、付费墙、动态应用、CAPTCHA 以及愈发收紧的 <code>robots.txt</code> 后面做训练。其中每一个 token 都是人力的产物：一个在线服务先变成原始快照，再变成抽取后的文本，再变成精心整理的语料，每一个箭头背后都是活儿。架构靠一个更巧妙的 kernel 就能改进；数据却是一场只随投入而扩展的长尾苦工。"
    },
    {
      "p": "最粗的那根消防水管是 <strong>Common Crawl</strong>——一家自 2008 年起大约每月爬一遍网络的非营利组织（累计逾 100 份 dump，到 2026 年已约 300B 网页）。把模型直接对准原始爬取，你得到的是一片<strong>荒原</strong>：导航栏、cookie 横幅、广告、SEO 垃圾与模板样板。更糟的是，HTML 转文本既有损又未解。Common Crawl 同时提供 <strong>WARC</strong>（原始 HTML）与 <strong>WET</strong>（预抽取的纯文本）。WET 方便却糟糕：DCLM 证明<em>单单是抽取器本身</em>（<code>trafilatura</code>、<code>resiliparse</code>、<code>jusText</code>）就足以撬动下游准确率，所以 RefinedWeb、Pile-CC 和 FineWeb 索性弃用 WET，改从 WARC 重新抽取。请把 HTML-to-text 当成 hyperparameter，而非管道杂活。"
    },
    {
      "p": "纯网页从来撑不起全局，于是每份严肃配方都要混入专门的支柱语料——各有渊源，也各有暗礁。<strong>Wikipedia</strong>（67M 词条）足够干净，却可能被攻击者卡在 dump 前夕恶意篡改（data poisoning）。<strong>GitHub</strong> 通过 <strong>The Stack</strong>（51B 克隆文件在宽松许可过滤前就坍缩成 5B 唯一文件）和 <strong>Stack v2</strong>（Software Heritage 仓库加线性化的 PR diffs）扛起代码大梁；<strong>arXiv</strong> 提供 LaTeX 数学与科研文本；<strong>StackExchange</strong> 与 Reddit 带来问答结构；书籍赋予长程连贯性。细看语料谱系的演变：从启发式规则的 C4（156B token——一条禁掉 <code>{</code> 的规则顺手把代码杀了个精光）与 The Pile，一路走到 FineWeb（15T）与 DCLM-baseline（从 240T token 里仅留下 3.8T，约 1.6%）。"
    },
    {
      "p": "接着是任何 kernel 都修不好的部分：<strong>法律</strong>。按美国版权法，原创<em>表达</em>（而非思想本身）一经固定即自动受保护，无需注册即可享有，保护期为<strong>作者有生之年加 70 年</strong>。互联网上几乎万物皆有版权，只留下两扇合法之门：<strong>license</strong>（Creative Commons 或商业授权）或 <strong>fair use</strong>（合理使用四要素检验，其中「市场替代效应」最咬人）——而网站的 <strong>Terms of Service</strong> 还叠在这之上（哪怕是 CC 协议的 YouTube 视频，抓取下载照样违反 ToS）。"
    },
    {
      "p": "这道法律压力重塑了你听过的每一份语料。BooksCorpus 与来自影子图书馆的 Books3 双双下架；Project Gutenberg 得以幸存，是因为它属于公有领域，而非因为它新。2025 年的几份简易判决（<em>Bartz v. Anthropic</em>，以 $1.5B 和解；<em>Kadrey v. Meta</em>）划出了一道锋利的界线：在合法获取的副本上训练可能构成 fair use，但盗版获取本身绝不是——且开源数据集的集合许可无法为其中受版权保护的单篇内容「洗白」（这正是 CommonPile 等项目试图解开的死结）。这也正是为什么：Llama 3 把架构写到最后一层，一谈数据却几乎噤声。"
    },
    {
      "callout": "语料就是模型的世界观，而它由你来撰写——大半靠「决定扔掉什么」写就。质量是一道横跨 pre-training、mid-training 与 post-training 的<strong>级联</strong>：起点是海量低质网页，一路收窄至末端稀缺而决定性的高质信号。寻源、抽取与法律风险才是这份工作的大头；transformer 反倒是最轻松的部分。数据不会从天而降——是你把它一点一点拖出来的。",
      "kind": "key"
    }
  ]
});
