/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(13, {
  "read": 3,
  "blocks": [
    {
      "p": "Data does not fall from the sky. A language model's worldview is not \"the entire Internet\" — you cannot train directly on live servers behind logins, paywalls, dynamic apps, CAPTCHAs, and an ever-tightening wall of <code>robots.txt</code> refusals (the documented Decline of Consent). Every token is human labor: a live service becomes a raw snapshot becomes extracted text becomes a curated corpus, and every arrow is work. Architecture improves with a cleverer kernel; data is a long-tail grind that scales with human effort."
    },
    {
      "p": "The main firehose is <strong>Common Crawl</strong> — a non-profit founded in 2007 that crawls the web roughly monthly (~300B pages total; 2.19B pages and 372.2 TB in its April 2026 crawl). Point a model at the raw crawl and you get a wasteland of nav bars, cookie banners, ads, SEO spam, and templated boilerplate. Worse, turning HTML into text is lossy and unsolved. Common Crawl ships <strong>WARC</strong> (raw HTTP responses with HTML) and <strong>WET</strong> (pre-extracted plain text). WET is convenient and noisy: DCLM showed that <em>changing only the extractor</em> lifts CORE accuracy from 20.7 on WET to 24.1 with <code>resiliparse</code> (8× faster) and 24.5 with <code>trafilatura</code>. Pile-CC, RefinedWeb, and FineWeb had already abandoned WET and re-extracted from WARC. Treat HTML-to-text as a hyperparameter, not plumbing."
    },
    {
      "p": "Pure web never carries the whole load, so every serious recipe mixes in specialized pillars — each with its own traps. <strong>Wikipedia</strong> (67M articles across 361 languages) is clean yet vulnerable to timed vandalism right before a periodic dump (data poisoning). <strong>GitHub</strong> powers code via <strong>The Stack</strong> (51.8B cloned files collapsing to 5.28B unique before permissive-license filtering and near-dedup) and <strong>Stack v2</strong> (Software Heritage repos, LLVM IR pairing for low-resource languages, and linearized PR diffs). <strong>arXiv</strong> brings LaTeX math and science; <strong>StackExchange</strong> and Reddit bring Q&amp;A structure; books supply long-range coherence. Recipes evolve from heuristic C4 (156B tokens, where dropping pages with <code>{</code> killed code) and FineWeb (15T across 96 dumps) to learned filtering in <strong>DCLM-baseline</strong> (keeping 3.8T of 240T tokens) and classifier ensembling plus LLM rephrasing in <strong>Nemotron-CC</strong> (6.3T)."
    },
    {
      "p": "Then comes the part no kernel fixes: <strong>law</strong>. Under US copyright, original <em>expression</em> (not ideas) is protected automatically once fixed in a tangible medium — no registration needed to own it, typically lasting <strong>life of the author + 70 years</strong> (or 95/120 years for works made for hire). Almost everything on the web is copyrighted, leaving two lawful doors: a <strong>license</strong> (Creative Commons or commercial deals like Google–Reddit and OpenAI–StackExchange) or <strong>fair use</strong> (a four-factor test where market displacement bites hardest) — with platform <strong>Terms of Service</strong> stacked independently on top (downloading even a CC-licensed YouTube video violates YouTube's ToS)."
    },
    {
      "p": "That legal pressure shapes every corpus in the field. BooksCorpus was pulled for violating Smashwords' ToS, shadow-library Books3 for copyright; Project Gutenberg survives because its books are copyright-cleared. Two 2025 summary judgments held training on books to be fair use on their records without excusing piracy: <em>Bartz v. Anthropic</em> held that training and scanning bought print books were fair use while keeping pirated copies was not (settling for $1.5B), and <em>Kadrey v. Meta</em> found fair use on training while torrenting claims remained pending. Nor can a collection license like Dolma's ODC-By launder copyrighted items inside — the exact provenance knot <strong>CommonPile</strong> (8 TB) confronts. That liability, alongside plain competition, is why Llama 3 details its architecture down to the last layer and stays nearly silent on data."
    },
    {
      "callout": "The corpus is the model's worldview, and you author it mostly by deciding what to throw away. Training runs a <strong>cascade</strong> from pre-training through mid-training and post-training: vast lower-quality web narrowing toward scarce, decisive signal. Sourcing, extraction, and legal provenance are most of the job; the Transformer is the easy part. Data does not fall from the sky — you drag it out.",
      "kind": "key"
    }
  ]
});
