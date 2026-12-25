/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(13, {
  "read": 3,
  "blocks": [
    {
      "p": "Data does not fall from the sky. A language model's worldview is not 'the entire Internet' — you cannot train on live servers behind logins, paywalls, dynamic apps, CAPTCHAs, and an ever-tightening wall of <code>robots.txt</code> refusals. Every token is human labor: a live service becomes a raw snapshot becomes extracted text becomes a curated corpus, and every arrow is work. Architecture improves with a cleverer kernel. Data is a long-tail grind that only scales with effort."
    },
    {
      "p": "The main firehose is <strong>Common Crawl</strong> — a non-profit founded in 2007 that now crawls the web roughly monthly (100+ dumps, ~300B pages by 2026). Point a model at the raw crawl and you get a <strong>wasteland</strong>: nav bars, cookie banners, ads, SEO spam, templated boilerplate. Worse, turning HTML into text is lossy and unsolved. Common Crawl ships <strong>WARC</strong> (raw HTTP responses, HTML included) and <strong>WET</strong> (pre-extracted plain text). WET is convenient and bad: DCLM showed that <em>changing only the extractor</em> moves CORE accuracy from 20.7 on WET to 24.1 with <code>resiliparse</code> (8× faster) and 24.5 with <code>trafilatura</code>. Pile-CC, RefinedWeb, and FineWeb had already thrown away WET and re-extracted from WARC. Treat HTML-to-text as a hyperparameter, not plumbing."
    },
    {
      "p": "Pure web never carries the whole load, so every serious recipe mixes in specialized pillars — each with its own lineage and traps. <strong>Wikipedia</strong> (67M articles) is clean yet vulnerable to timed vandalism right before a dump (data poisoning). <strong>GitHub</strong> powers code via <strong>The Stack</strong> (51B cloned files collapsing to 5B unique before permissive-license filtering) and <strong>Stack v2</strong> (Software Heritage repos plus linearized PR diffs). <strong>arXiv</strong> brings LaTeX math and science; <strong>StackExchange</strong> and Reddit bring Q&A structure; books supply long-range coherence. Watch how recipes evolve from heuristic C4 (156B tokens — where dropping every page with a <code>{</code> deliberately threw out code) and The Pile to FineWeb (15T) and DCLM-baseline (keeping just 3.8T of 240T tokens, ~1.6%)."
    },
    {
      "p": "Then comes the part no kernel fixes: <strong>law</strong>. Under US copyright, original <em>expression</em> (not ideas) is protected automatically once it is fixed in some tangible form — no registration needed to own it, typically lasting <strong>life of the author + 70 years</strong>. Almost everything on the web is copyrighted, and for copyrighted work there are just two lawful doors: a <strong>license</strong> (Creative Commons or commercial deals) or <strong>fair use</strong> (a four-factor test where market displacement bites hardest) — with website <strong>Terms of Service</strong> stacked on top (downloading even a CC-licensed YouTube video violates YouTube's ToS)."
    },
    {
      "p": "That legal pressure shapes every corpus you hear about. BooksCorpus was pulled for violating Smashwords' ToS, shadow-library Books3 for copyright; Project Gutenberg survives because most of it is old enough to be in the public domain. Two June 2025 summary judgments found training on books to be fair use on their records, without excusing piracy: <em>Bartz v. Anthropic</em> held that keeping a library of pirated copies was not fair use (the case then settled for $1.5B), while <em>Kadrey v. Meta</em> found fair use on the training claim (leaving torrenting allegations pending) with the judge warning that stronger evidence of market harm could flip the result. Nor can an open license on a collection launder the copyrighted items inside it (the exact knot projects like CommonPile try to untie). That liability, plus plain competition, is why Llama 3 details its architecture down to the last layer and goes nearly silent on data."
    },
    {
      "callout": "The corpus is the model's worldview, and you author it — mostly by deciding what to throw away. Quality is a <strong>cascade</strong> across pre-training, mid-training, and post-training: vast lower-quality web narrowing toward scarce, decisive signal. Sourcing, extraction, and legal risk are most of the job; the transformer is the easy part. Data doesn't fall from the sky — you drag it out.",
      "kind": "key"
    }
  ]
});
