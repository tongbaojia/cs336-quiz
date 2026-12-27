/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 13,
  "estMinutes": 21,
  "topics": [
    "data curation",
    "Common Crawl",
    "copyright",
    "corpora",
    "The Stack",
    "CommonPile"
  ],
  "overview": "Lectures 13 and 14 move from <em>how</em> to train a model to <strong>what data</strong> to train on. Data is the highest-leverage and least-disclosed ingredient in language modeling: open-weight releases specify architectures and training recipes while staying quiet on sources because of competition and copyright liability. Lecture 13 follows text from live web servers and legal constraints through Common Crawl, specialized sources, classic and modern corpora, code datasets, and permissively licensed training.",
  "sections": [
    {
      "id": "data-doesnt-fall",
      "title": "Why data is the differentiator",
      "blocks": [
        {
          "p": "Previous lectures trained a model <em>given</em> data; Lectures 13 and 14 ask <em>what</em> data. Data is the most important ingredient to get right in language modeling, and also the least disclosed. Open-weight models such as Llama 3 publish full architecture details and high-level training procedures while giving almost no breakdown of sources or proportions. Two forces drive that secrecy: <strong>competitive dynamics</strong> (data is the moat) and <strong>copyright liability</strong>."
        },
        {
          "callout": "<strong>Data does not fall from the sky.</strong> Live service (web server, GitHub, Reddit) → raw snapshot (crawl, API, dump) → processed text (extraction, filtering, deduplication) → training mixture. Before foundation models, data work meant manually labeling supervised datasets; today it is a <em>long-tail</em> engineering problem that scales with human effort rather than a single clean algorithm.",
          "kind": "key"
        },
        {
          "h": "Training stages: quantity to quality"
        },
        {
          "p": "Across training, the pipeline moves from <strong>large volumes of lower-quality data</strong> toward <strong>small volumes of high-quality data</strong>:"
        },
        {
          "list": [
            "<strong>Pre-training</strong>: raw text at trillion-token scale (web documents, code, papers).",
            "<strong>Mid-training</strong>: higher-quality mixtures to sharpen capabilities (math, code, long context).",
            "<strong>Post-training</strong>: chat transcripts, preference pairs, and reinforcement learning."
          ],
          "ordered": true
        },
        {
          "p": "A <strong>base model</strong> comes out of pre-training plus mid-training; an <strong>instruct/chat model</strong> comes out of post-training. The lines are blurry, and labs increasingly skip releasing base weights altogether (for example, Qwen3.5-397B-A17B is released only as an instruct model). AI2's <strong>OLMo 2</strong> serves as an open counterexample, documenting its pre-training mix, Dolmino mid-training stage, and Tülu post-training data."
        }
      ]
    },
    {
      "id": "raw-web",
      "title": "Why models are not trained on \"the entire Internet\"",
      "blocks": [
        {
          "p": "People routinely say language models are trained on \"the entire Internet.\" Slightly more accurate is the public World Wide Web, and even that overstates what a corpus contains. The web is a set of live servers you query over HTTP (<code>curl https://cs336.stanford.edu/</code>). You cannot train on live servers directly: a <strong>crawler</strong> has to discover URLs starting from a seed set and download the responses."
        },
        {
          "p": "Even a massive crawler misses huge parts of the web for four practical reasons:"
        },
        {
          "list": [
            "<strong>Dynamic apps</strong>: modern web apps (Discord, Weights &amp; Biases) hide content behind JavaScript state, clicks, and forms where the URL never changes.",
            "<strong>Authentication and paywalls</strong>: Facebook, X, LinkedIn, and the New York Times sit behind logins or paid subscriptions (\"walled gardens\").",
            "<strong>Technical blocks</strong>: voluntary <code>robots.txt</code> rules, Cloudflare bot detection and CAPTCHAs, IP/country blocks, and rate limits.",
            "<strong>Legal barriers</strong>: Terms of Service (ToS) prohibiting automated scraping, plus copyright restrictions."
          ]
        },
        {
          "p": "Web consent has also tightened rapidly. The <strong>Decline of Consent</strong> study (Longpre et al., 2024) audited <code>robots.txt</code> and ToS rules on URLs appearing in C4, RefinedWeb, and Dolma and documented a sharp rise in AI-crawling restrictions. Impolite crawlers also impose direct external costs: high request rates degrade service and raise hosting bills for site operators, independent of copyright."
        },
        {
          "callout": "<strong>Shadow libraries</strong> — Library Genesis (~4M books as of 2019), Sci-Hub (~88M papers as of 2022), Z-Library, and Anna's Archive — are technically reachable on the web, yet bypass paywalls and ignore copyright. They face takedowns, blocks, and lawsuits; legally, acquiring copies from them is piracy and copyright infringement even though the files are one HTTP request away.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "legal",
      "title": "Copyright, licenses, fair use, and lawsuits",
      "blocks": [
        {
          "p": "Intellectual property law (copyright, patents, trademarks, trade secrets) exists to incentivize creation. Tracing back to England's Statute of Anne (1709) and codified in the US Copyright Act of 1976, copyright protects <em>original works of authorship fixed in any tangible medium of expression</em>. Registration ($65) is required before suing, not to own copyright, and the threshold is minimal: almost every personal website is automatically copyrighted on fixation. Under US statute, protection lasts <strong>life of the author + 70 years</strong> (or for works made for hire, <strong>95 years from publication or 120 from creation</strong>, whichever is shorter; the lecture script informally says \"75 years\") before entering the public domain."
        },
        {
          "p": "Copyright covers <strong>expression, not ideas</strong>: you may reimplement quicksort (the idea) rather than copying someone's code (the expression). Plain factual collections such as phone directories are unprotected unless selection or arrangement is creative. Still, the practical baseline holds: <strong>nearly everything on the public web is copyrighted.</strong>"
        },
        {
          "h": "Two lawful doors: license or fair use"
        },
        {
          "p": "A <strong>license</strong> (contract law) is effectively <em>a promise not to sue</em>. <strong>Creative Commons</strong> (created by Lessig and Eldred in 2001) enables free sharing across Wikipedia, OpenCourseWare, Khan Academy, Flickr (307M images), MusicBrainz (39M images), and YouTube (10M videos). Model developers also sign commercial licensing deals: Google with Reddit, OpenAI with Shutterstock, and OpenAI with StackExchange."
        },
        {
          "table": {
            "head": [
              "Fair-use factor (17 U.S.C. §107)",
              "Favors the user when…"
            ],
            "rows": [
              [
                "1. Purpose &amp; character",
                "educational or <strong>transformative</strong> rather than commercial reproduction"
              ],
              [
                "2. Nature of the work",
                "factual or non-creative rather than creative fiction"
              ],
              [
                "3. Amount &amp; substantiality",
                "a small snippet rather than the entire work"
              ],
              [
                "4. Effect on the market",
                "the use does <strong>not</strong> substitute for the original work's market"
              ]
            ]
          }
        },
        {
          "callout": "Downloading training data makes a copy, which infringes unless covered by a license or fair use — even before a model outputs a single word. Training may be <em>transformative</em> (learning the general concept of wizards rather than reproducing Harry Potter), yet copyright is about <strong>semantics and economics</strong>, not just verbatim memorization: factor 4 (market harm to writers and artists) remains the central risk.",
          "kind": "insight"
        },
        {
          "callout": "<strong>Terms of service stack on top of copyright.</strong> A YouTube video released under Creative Commons still cannot lawfully be downloaded if YouTube's ToS prohibits downloading. Clear both copyright and platform terms.",
          "kind": "pitfall"
        },
        {
          "h": "Landmark lawsuits (2023–2025)"
        },
        {
          "list": [
            "<strong>The New York Times v. OpenAI (2023)</strong>: alleges unauthorized training on and reproduction of NYT articles.",
            "<strong>Authors (Bartz, Graeber, …) v. Anthropic (2024)</strong>: 2025 summary judgment held that training on plaintiffs' books is <em>fair use</em>, and buying plus scanning print books is also fair use — while retaining pirated copies is <strong>not</strong> fair use even without training on them. Anthropic paid <strong>$1.5B</strong> to settle the piracy claims.",
            "<strong>Authors (Kadrey, Silverman, …) v. Meta</strong>: 2025 summary judgment held that training on books on that specific record was fair use, leaving torrenting allegations pending."
          ]
        },
        {
          "p": "The takeaway so far: acquisition and training are separate legal acts. Narrow fair-use wins on training do not excuse pirating source copies, and the law remains actively contested."
        }
      ]
    },
    {
      "id": "common-crawl",
      "title": "Common Crawl, WARC vs. WET, and HTML extraction",
      "blocks": [
        {
          "p": "<strong>Common Crawl</strong> (non-profit, founded 2007) runs a web crawl roughly monthly, adding 3–5 billion pages per crawl and totaling roughly <strong>300 billion pages</strong> to date. Its <strong>April 2026 crawl</strong> contains <strong>2.19 billion pages (372.2 TB)</strong>. For scale, Google's search index is at least 100 PB."
        },
        {
          "p": "Crawling uses Apache Nutch: initialize a queue with hundreds of millions of seed URLs, dequeue and download a page, and enqueue newly discovered hyperlinks. Every crawler balances three policies — <strong>selection</strong> (which pages to fetch), <strong>politeness</strong> (obey <code>robots.txt</code>, avoid overloading hosts), and <strong>re-visit</strong> (how often to recheck changing pages) — while contending with dynamic URLs that serve duplicate content under many addresses."
        },
        {
          "anim": "webcrawl"
        },
        {
          "h": "WARC vs. WET: treat HTML extraction as a hyperparameter"
        },
        {
          "table": {
            "head": [
              "Format",
              "Contents",
              "Trade-off"
            ],
            "rows": [
              [
                "<strong>WARC</strong>",
                "Raw HTTP responses (headers + original HTML), plus request and metadata records",
                "Larger to store and parse, lets you run your own HTML extractor"
              ],
              [
                "<strong>WET</strong>",
                "Pre-extracted plain text (lossy)",
                "Convenient, retains navigation menus, cookie banners, ads, and boilerplate"
              ]
            ]
          }
        },
        {
          "p": "Converting HTML to clean text uses tools like <code>trafilatura</code>, <code>resiliparse</code>, or <code>jusText</code>. Pile-CC, RefinedWeb, and FineWeb each moved from WET back to WARC because WET leaves too much boilerplate. DCLM quantified the gap with everything else held fixed: CORE benchmark accuracy jumped from <strong>20.7</strong> on WET text to <strong>24.1</strong> with <code>resiliparse</code> (8× faster) and <strong>24.5</strong> with <code>trafilatura</code>. (Common Crawl also ships WAT metadata files containing link graphs.)"
        },
        {
          "code": "# Re-extracting body text from Common Crawl WARC instead of using lossy WET\nfrom warcio.archiveiterator import ArchiveIterator\nimport trafilatura                       # or resiliparse / jusText\n\nfor record in ArchiveIterator(open('cc.warc.gz', 'rb')):\n    if record.rec_type != 'response':\n        continue\n    html = record.content_stream().read()\n    text = trafilatura.extract(html)     # strip nav / ads / boilerplate, keep body\n    # next: language ID, quality filtering, deduplication (Lecture 14)",
          "lang": "python"
        },
        {
          "anim": "htmltext"
        },
        {
          "callout": "Most of raw Common Crawl is not useful prose — it is menus, legal notices, ads, and SEO spam. HTML-to-text extraction is lossy and directly shifts downstream benchmark accuracy, so benchmark the extractor alongside your filters.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "sources",
      "title": "Specialized sources: Wikipedia, GitHub, arXiv, books, and Q&A",
      "blocks": [
        {
          "p": "General web crawls are paired with specialized sources whose structure and provenance are clearer:"
        },
        {
          "table": {
            "head": [
              "Source",
              "Canonical datasets & dumps",
              "Strengths & caveats"
            ],
            "rows": [
              [
                "<strong>Web pages</strong>",
                "Common Crawl, WebText",
                "Huge scale; dominated by boilerplate and duplicates"
              ],
              [
                "<strong>Wikipedia</strong>",
                "Wikimedia periodic dumps (67M articles, 361 languages as of May 2026)",
                "Encyclopedic, notability bar; periodic dumps vulnerable to timed poisoning"
              ],
              [
                "<strong>Code</strong>",
                "GitHub (420M+ repos, 28M public), Software Heritage, The Stack / Stack v2",
                "Improves coding and reasoning (folklore); heavy fork duplication, license filtering required"
              ],
              [
                "<strong>Academic</strong>",
                "arXiv (~3M papers via S3), PubMed Central (5M NIH-mandated), PeS2o (40M)",
                "Dense math/science; LaTeX parsing choices matter; per-paper licenses vary"
              ],
              [
                "<strong>Books</strong>",
                "Project Gutenberg (~75K public domain / PG-19), BooksCorpus, Books3",
                "Long-range coherence; severe copyright and ToS minefield"
              ],
              [
                "<strong>Q&amp;A / forums</strong>",
                "StackExchange (XML dumps), Reddit (Pushshift)",
                "Q&amp;A structure resembles instruction tuning; votes and badges give free quality signals"
              ]
            ]
          }
        },
        {
          "h": "Wikipedia and timed data poisoning"
        },
        {
          "p": "Founded in 2001, Wikipedia holds <strong>67 million articles across 361 language editions</strong> (May 2026), written under policies forbidding original research and enforcing notability, with a small core of prolific editors (e.g., Steven Pruitt with 5M edits). Wikimedia publishes periodic dumps every few weeks so you never need to crawl the site."
        },
        {
          "callout": "Even gold-standard sources can be poisoned (Carlini et al., 2023). Because Wikipedia dumps run on a predictable schedule, an attacker can inject malicious edits right before the snapshot and before administrators revert them — planting examples that bias a model's sentiment on trigger phrases such as \"iPhone.\" High quality does not guarantee adversarial safety.",
          "kind": "pitfall"
        },
        {
          "h": "GitHub, Software Heritage, and The Stack / Stack v2"
        },
        {
          "p": "Code aids both programming and general reasoning. As of May 2026, GitHub hosts <strong>420M+ repositories (28M public)</strong>. Datasets fetch two distinct streams: repository contents via the <code>git</code> protocol (not HTML scraping), and social metadata — issues, PRs, comments — via the GitHub API or hourly event snapshots from <strong>GitHub Archive</strong>. <strong>Software Heritage</strong> (non-profit, founded 2016) archives repositories across GitHub, GitLab, Bitbucket, and PyPI, holding nearly <strong>28.8 billion</strong> unique source files (note that the lecture script has a 1000× typo writing \"28.8M\")."
        },
        {
          "p": "<strong>The Stack</strong> (2022) took repo names from GitHub Archive (2015–2022) and cloned <strong>137M repositories / 51.8B files</strong>. Exact hash deduplication collapsed that by ~90% to <strong>5.28B unique files</strong>. Filtering to permissive licenses (MIT, Apache via <code>go-license-detector</code>) reduced 29.6 TB across 30 languages to <strong>3.1 TB</strong>, and MinHash + Jaccard near-deduplication halved it again to roughly <strong>1.45 TB</strong> (the lecture quotes 3.1 TB as the final figure, which is the pre-near-dedup size)."
        },
        {
          "chart": "stackfunnel"
        },
        {
          "p": "<strong>Stack v2</strong> (2024) expands well beyond raw source files: repositories from Software Heritage, issues/comments/PRs from GitHub Archive, crawled documentation (PyPI, npm, devdocs.io), and existing math/Q&amp;A sets (GSM8K, StackOverflow, arXiv, Wikipedia, OpenWebMath). It strips binaries, malware, bot traffic, and PII; pairs low-resource languages such as Nim with shared <strong>LLVM intermediate representation</strong> to transfer semantics; and <strong>linearizes pull requests</strong> with inline surrounding code context so the model learns how software changes over time."
        },
        {
          "h": "arXiv, books, and Q&A"
        },
        {
          "p": "<strong>arXiv</strong> (since 1991, ~3M submissions) offers bulk Amazon S3 downloads with CC0 metadata, PDFs, and optional LaTeX source (each paper is either all-rights-reserved or Creative Commons). Among book sources, <strong>BooksCorpus</strong> (7K free Smashwords e-books, 985M words) was removed for violating Smashwords ToS, and <strong>Books3</strong> (196K books from the Bibliotik shadow library) was pulled amid copyright lawsuits; <strong>Project Gutenberg</strong> (~75K cleared public-domain books, source of PG-19) survives because of copyright clearance. <strong>StackExchange</strong> releases anonymized XML dumps rich in vote, tag, and badge metadata."
        }
      ]
    },
    {
      "id": "corpora",
      "title": "The pre-training corpus lineage: heuristics to learned filters",
      "blocks": [
        {
          "p": "The evolution of pre-training datasets tracks competing operational definitions of \"quality\" — moving from social proxies and hand-written rules to learned classifiers and synthetic rewriting."
        },
        {
          "table": {
            "head": [
              "Corpus",
              "Year",
              "Base & scale",
              "Distinguishing move"
            ],
            "rows": [
              [
                "<strong>BERT data</strong>",
                "2019",
                "Wikipedia + BooksCorpus (985M words)",
                "Document-level sequences instead of shuffled sentences (1BW)"
              ],
              [
                "<strong>WebText / OWT</strong>",
                "2019",
                "8M pages, 40 GB (GPT-2)",
                "Social quality proxy: outbound links from Reddit posts with ≥3 karma"
              ],
              [
                "<strong>CCNet</strong>",
                "2019",
                "Common Crawl (multilingual)",
                "Paragraph dedup + fastText LID + Wikipedia 5-gram KenLM filter (boosts low-resource languages like Urdu)"
              ],
              [
                "<strong>C4 (T5)</strong>",
                "2019",
                "1 CC dump (1.4T → 156B tok / 806 GB)",
                "Hand rules: punctuation, ≥5 words/line, ≥3 sentences, no bad words, no <code>{</code> (drops code), langdetect ≥0.99"
              ],
              [
                "<strong>GPT-3</strong>",
                "2020",
                "CC + WebText2 + Books1/2 + Wiki (570 GB / 400B tok)",
                "Quality classifier distinguishing curated sets from raw CC + fuzzy dedup"
              ],
              [
                "<strong>The Pile</strong>",
                "2021",
                "22 domains, 825 GB (~275B tok)",
                "Grassroots domain diversity (Pile-CC via jusText, PubMed 5M, Enron 500K emails, arXiv, Books3)"
              ],
              [
                "<strong>MassiveText</strong>",
                "2021",
                "10.5 TB (Gopher trained on 300B = ~12%)",
                "Manual quality rules (e.g., 80% alphabetic words) + Google SafeSearch toxicity filter"
              ],
              [
                "<strong>LLaMA</strong>",
                "2023",
                "1.2T tok in lecture (1.4T in paper)",
                "CCNet Wiki-reference classifier + C4 + permissive GH + 28 SE sites; replicated by RedPajama / SlimPajama (627B)"
              ],
              [
                "<strong>RefinedWeb</strong>",
                "2023",
                "CC only (600B released of 5T; Falcon)",
                "\"Web alone rivals curated\": WARC + trafilatura, Gopher rules, MinHash 5-grams, <em>no</em> ML quality filter"
              ],
              [
                "<strong>FineWeb</strong>",
                "2024",
                "96 CC dumps (95 in first release), 15T tok",
                "Ablation-driven scaling of RefinedWeb + URL filter + PII redaction (~156B tok/dump, matching C4 per dump)"
              ],
              [
                "<strong>Dolma</strong>",
                "2024",
                "CC + Reddit + PeS2o (40M) + C4 + Wiki, 3T tok",
                "Fully open toolkit (OLMo): Gopher/C4 rules, Jigsaw toxicity, <strong>Bloom filter</strong> dedup"
              ],
              [
                "<strong>DCLM-baseline</strong>",
                "2024",
                "240T DCLM-pool → 3.8T tok (1.58%)",
                "fastText quality classifier (200K OpenHermes-2.5 + ELI5 positives vs 200K RefinedWeb negatives)"
              ],
              [
                "<strong>Nemotron-CC</strong>",
                "2024",
                "6.3T tok (4.4T web + 1.9T synthetic; 1.1T HQ)",
                "jusText + classifier ensemble (distilled Nemotron-340B + DCLM) + LLM rephrasing/task generation"
              ]
            ]
          }
        },
        {
          "chart": "corpora"
        },
        {
          "p": "Watch the pendulum swing on learned filtering. <strong>RefinedWeb</strong> and <strong>Dolma</strong> deliberately avoided ML quality classifiers to keep out hidden classifier biases (using fastText only for language ID), relying on Gopher/C4 heuristics and aggressive deduplication. <strong>DCLM</strong> reversed that consensus by turning data processing into a controlled benchmark: training a fastText classifier on 200K instruction/curiosity positives (OpenHermes-2.5 + ELI5) against 200K RefinedWeb negatives cut a 240T-token pool down to 3.8T tokens and decisively beat rule-only pipelines."
        },
        {
          "p": "<strong>Nemotron-CC</strong> exposed the next bottleneck: FineWeb-Edu and DCLM discard roughly 90% of tokens, threatening token supply at frontier scale (for reference, Llama 3 trained on <strong>15T</strong> tokens and Qwen3 on <strong>36T</strong>). Nemotron-CC switched extraction to <code>jusText</code> for higher yield, ensembled a distilled Nemotron-340B educational-value classifier with DCLM's classifier, and used LLMs to transform data directly — rephrasing low-quality pages and generating QA/extraction tasks from high-quality pages — recovering <strong>6.3T tokens</strong> (1.1T high-quality subset)."
        },
        {
          "callout": "Defining positive and negative examples for a quality filter encodes a policy choice: DCLM's classifier defines \"good pretraining text\" as text resembling GPT-4 instruction data and ELI5 answers. Lecture 14 opens the hood on the filtering, deduplication, mixing, and synthetic-data algorithms behind these pipelines.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "common-pile",
      "title": "Permissively licensed training: CommonPile",
      "blocks": [
        {
          "p": "Since nearly everything on the web is copyrighted and fair use remains unsettled across jurisdictions, an obvious question follows: <strong>can you train a strong language model using only permissively licensed data?</strong>"
        },
        {
          "p": "<strong>CommonPile</strong> (2025) assembled an <strong>8 TB</strong> corpus restricted to permissively licensed and public-domain sources — permissive code, government proceedings, wikis, open academic papers, public-domain books, permissive news, and educational materials. Auditing provenance at that scale surfaces three subtle legal traps:"
        },
        {
          "list": [
            "<strong>License laundering</strong>: a third party republishes copyrighted work with a Creative Commons tag they had no authority to grant, which is very hard to detect automatically.",
            "<strong>Collection vs. item licenses</strong>: a dataset-level license (such as Dolma's ODC-By) covers the compilation, not every individual document enclosed inside it.",
            "<strong>Synthetic data provenance</strong>: outputs generated by an open-weight model trained on unlicensed copyrighted text have unclear legal status, so a conservative permissive corpus must avoid them."
          ]
        },
        {
          "p": "Models trained on CommonPile (Comma) perform respectably against older open baselines, yet still struggle to match frontier models trained on far larger, less constrained token pools. Permissive-only pre-training is viable, with total clean token supply as the main bottleneck."
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>Data doesn't fall from the sky:</strong> live service → raw snapshot → processed text → training mixture. Secrecy in open-weight reports (e.g., Llama 3) stems from competition and copyright liability; training progresses from vast lower-quality pre-training data to scarce high-quality mid- and post-training data.",
    "<strong>Not \"the entire Internet\":</strong> crawlers hit dynamic apps, logins/paywalls, <code>robots.txt</code>, CAPTCHAs, ToS, and a documented Decline of Consent; shadow libraries (LibGen, Sci-Hub) are reachable over HTTP yet remain copyright infringement.",
    "<strong>Copyright, fair use &amp; lawsuits:</strong> US copyright attaches automatically on fixation (expression, not ideas; life + 70 yrs / 95 or 120 yrs for works for hire). Lawful use needs a license or fair use (§107, with market substitution as the hardest hurdle), and ToS stacks on top. <em>Bartz v. Anthropic</em> ($1.5B piracy settlement) and <em>Kadrey v. Meta</em> separate fair-use training from unlawful piracy.",
    "<strong>Common Crawl &amp; extraction:</strong> ~300B pages total (April 2026: 2.19B pages, 372.2 TB), governed by selection, politeness, and revisit policies. Re-extracting from WARC beats lossy WET: DCLM CORE rose from 20.7 (WET) to 24.1 (<code>resiliparse</code>, 8× faster) and 24.5 (<code>trafilatura</code>).",
    "<strong>Specialized sources &amp; code:</strong> Wikipedia (67M articles, periodic-dump poisoning risk), arXiv (~3M papers on S3), GitHub (420M+ repos) and Software Heritage (~28.8B source files). The Stack collapsed 51.8B files → 5.28B unique → 3.1 TB permissive → ~1.45 TB near-deduped; Stack v2 adds linearized PRs and LLVM IR pairing.",
    "<strong>Corpus lineage &amp; CommonPile:</strong> heuristic filters (C4, RefinedWeb, FineWeb 15T, Dolma 3T) gave way to learned filters (DCLM 3.8T of 240T) and synthetic rephrasing (Nemotron-CC 6.3T). CommonPile (8 TB) tests permissive-only training while confronting license laundering, collection-vs-item licenses, and synthetic provenance."
  ],
  "references": [
    {
      "label": "CS336 Lecture 13 source (Percy Liang)",
      "url": "https://github.com/stanford-cs336/lectures/blob/main/lecture_13.py"
    },
    {
      "label": "Longpre et al. 2024 — Consent in Crisis",
      "url": "https://arxiv.org/abs/2407.14933"
    },
    {
      "label": "Carlini et al. 2023 — Poisoning Web-Scale Training Datasets",
      "url": "https://arxiv.org/abs/2302.10149"
    },
    {
      "label": "Raffel et al. 2020 — C4 / T5",
      "url": "https://arxiv.org/abs/1910.10683"
    },
    {
      "label": "Gao et al. 2020 — The Pile",
      "url": "https://arxiv.org/abs/2101.00027"
    },
    {
      "label": "Penedo et al. 2023 — RefinedWeb",
      "url": "https://arxiv.org/abs/2306.01116"
    },
    {
      "label": "Soldaini et al. 2024 — Dolma",
      "url": "https://arxiv.org/abs/2402.00159"
    },
    {
      "label": "Penedo et al. 2024 — FineWeb",
      "url": "https://arxiv.org/abs/2406.17557"
    },
    {
      "label": "Li et al. 2024 — DataComp-LM (DCLM)",
      "url": "https://arxiv.org/abs/2406.11794"
    },
    {
      "label": "Su et al. 2024 — Nemotron-CC",
      "url": "https://arxiv.org/abs/2412.02595"
    },
    {
      "label": "Kocetkov et al. 2022 — The Stack",
      "url": "https://arxiv.org/abs/2211.15533"
    },
    {
      "label": "Lozhkov et al. 2024 — StarCoder 2 and The Stack v2",
      "url": "https://arxiv.org/abs/2402.19173"
    },
    {
      "label": "Kandpal et al. 2025 — CommonPile",
      "url": "https://arxiv.org/abs/2506.05209"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Motivation",
      "q": "Open-weight model reports such as Llama 3 document architectures in detail but say almost nothing about their data sources. Which two reasons does the lecture give?",
      "options": [
        "Privacy regulation and dataset license clauses",
        "Copyright liability and privacy regulation",
        "Competition and dataset license clauses",
        "Competition and copyright liability risks"
      ],
      "answer": 3,
      "explain": "Data curation is the main competitive differentiator across models with similar architectures, and disclosing copyrighted or disputed sources invites legal liability."
    },
    {
      "id": 2,
      "section": "Raw web",
      "q": "Why does a standard web crawler miss large portions of content on platforms like Discord, LinkedIn, and major newspapers?",
      "options": [
        "They serve dynamic apps, logins, paywalls, and bot blocks",
        "They publish exclusively in non-UTF-8 binary encodings",
        "They restrict access to research labs using Apache Nutch",
        "They delete pages faster than monthly crawls can store them"
      ],
      "answer": 0,
      "explain": "Crawlers fetch static URLs without accounts. Interactive apps whose URLs never change, login/paywall walled gardens, robots.txt, CAPTCHAs, and rate limits keep vast parts of the web out of crawls."
    },
    {
      "id": 3,
      "section": "Copyright",
      "q": "An engineer posts a tutorial with sample code on a personal blog without adding a copyright notice or registering anything. What is its status under US law?",
      "options": [
        "The text and code are protected as soon as they are fixed",
        "The text and code are unprotected until formally registered",
        "The underlying algorithm is protected against reimplementation",
        "The post enters the public domain without a copyright notice"
      ],
      "answer": 0,
      "explain": "Copyright attaches automatically on fixation with no notice or registration required (registration is needed only before suing). It covers expression (the text and code), not the underlying algorithm."
    },
    {
      "id": 4,
      "section": "Fair use",
      "q": "A language model never reproduces verbatim passages from training novels, yet readers buy its generated novels instead of the originals. Which fair-use factor is most directly hurt?",
      "options": [
        "Effect on the market",
        "Purpose and character",
        "Nature of the work",
        "Amount used"
      ],
      "answer": 0,
      "explain": "Factor 4 examines whether the use substitutes for the original work's market. Because copyright concerns semantics and economics rather than verbatim string overlap alone, market displacement still weighs against fair use."
    },
    {
      "id": 5,
      "section": "Lawsuits",
      "q": "What key legal distinction did the 2025 summary judgment in Bartz v. Anthropic draw between training on books and acquiring them from shadow libraries?",
      "options": [
        "Pirating books is excused whenever the model is non-commercial",
        "Training was held fair use, whereas pirating copies was not",
        "Neither training nor scanning bought books counted as fair use",
        "Both training and shadow-library downloads counted as fair use"
      ],
      "answer": 1,
      "explain": "Acquisition and training are separate legal acts: the judge held training on books (and scanning purchased print copies) to be fair use, while retaining pirated copies was not, leading to a $1.5B settlement."
    },
    {
      "id": 6,
      "section": "Licensing",
      "q": "A YouTube video is released under a Creative Commons license, and a team wants to download it for training. Which barrier still remains?",
      "options": [
        "YouTube's own copyright over every hosted video",
        "The creator's copyright, which bars making any copy",
        "The four-factor fair-use test, which every copy must pass",
        "YouTube's terms of service, which forbid downloading"
      ],
      "answer": 3,
      "explain": "Creative Commons grants copyright permission from the creator, but platform Terms of Service are a separate contractual layer that stacks on top of copyright."
    },
    {
      "id": 7,
      "section": "Common Crawl",
      "q": "You want to run your own HTML parser over Common Crawl pages. Which archive files do you download, and what do they store?",
      "options": [
        "WET files, which store the raw HTTP responses",
        "WARC files, which store pre-extracted plain text",
        "WARC files, which store the raw HTTP responses",
        "WET files, which store cleaned HTML documents"
      ],
      "answer": 2,
      "explain": "WARC archives preserve the raw HTTP responses including original HTML so you can run custom extractors. WET contains only lossy pre-extracted text."
    },
    {
      "id": 8,
      "section": "Common Crawl",
      "q": "A site operator reports that a web crawler ignored robots.txt and sent 500 requests per second. Which crawler policy failed?",
      "options": [
        "Selection policy",
        "Politeness policy",
        "Re-visit policy",
        "Scheduling policy"
      ],
      "answer": 1,
      "explain": "The politeness policy governs respecting robots.txt and limiting request load on hosts. Selection chooses which pages to fetch, and re-visit sets how often to refresh them."
    },
    {
      "id": 9,
      "section": "Extraction",
      "q": "A team switches from Common Crawl WET text to WARC extracted with trafilatura while holding downstream filters, model size, and token budget fixed. Going by DCLM's ablation, what happens to CORE accuracy?",
      "options": [
        "It rises, because far less boilerplate reaches the model",
        "It stays flat, because later filters strip boilerplate anyway",
        "It drops, because trafilatura emits fewer tokens per page",
        "It stays flat, because both derive from identical HTML"
      ],
      "answer": 0,
      "explain": "In DCLM's controlled ablation, CORE accuracy rose from 20.7 on WET to 24.1 with resiliparse (8× faster) and 24.5 with trafilatura. Later filters did not recover the loss from WET's boilerplate."
    },
    {
      "id": 10,
      "section": "Sources",
      "q": "How can an attacker poison pretraining datasets built from Wikipedia even though Wikipedia moderators quickly revert vandalism?",
      "options": [
        "By blocking Wikimedia's crawler with custom robots.txt rules",
        "By registering expired domains cited in Wikipedia footnotes",
        "By inserting malicious edits right before a periodic dump",
        "By flooding Wikimedia's search API with synthetic queries"
      ],
      "answer": 2,
      "explain": "Wikipedia releases periodic snapshots on a known schedule (Carlini et al., 2023). Vandalism inserted just before the snapshot is captured in the dump even if administrators revert the live page minutes later."
    },
    {
      "id": 11,
      "section": "Code",
      "q": "The Stack cloned 137M GitHub repositories containing about 51.8B files, yet only about 5.3B files remained after the very first step. What removed the other ~90%?",
      "options": [
        "Filtering to files under permissive licenses like MIT",
        "Merging near-duplicates detected with MinHash signatures",
        "Restricting the corpus to 30 programming languages",
        "Dropping exact duplicates matched by git file hash"
      ],
      "answer": 3,
      "explain": "Forks and copied repositories make roughly nine in ten cloned GitHub files exact duplicates, removed first by git hash. Permissive license filtering (29.6 TB to 3.1 TB) and MinHash near-dedup (to ~1.45 TB) came later."
    },
    {
      "id": 12,
      "section": "Code",
      "q": "Why does Stack v2 pair source code in low-resource languages like Nim with LLVM intermediate representation?",
      "options": [
        "LLVM removes all copyright and license metadata from source files",
        "LLVM bytecode compresses source code to fit shorter context windows",
        "A shared intermediate language links rare code to shared semantics",
        "Low-resource compilers cannot be parsed without binary disassembly"
      ],
      "answer": 2,
      "explain": "Many programming languages compile down to LLVM IR, so pairing low-resource source files with LLVM gives the model a shared semantic bridge across languages."
    },
    {
      "id": 13,
      "section": "Corpora",
      "q": "Each page below is otherwise clean, multi-paragraph English prose. Which one do C4's manual rules discard completely?",
      "options": [
        "A travel essay containing several four-word headings",
        "A systems tutorial containing one C function block",
        "A news story sharing one paragraph with another page",
        "A recipe post whose menu lines lack end punctuation"
      ],
      "answer": 1,
      "explain": "C4 drops any page containing a curly brace (`{`), deliberately discarding code. Short or unpunctuated lines are filtered line by line rather than dropping the entire page."
    },
    {
      "id": 14,
      "section": "Corpora",
      "q": "C4 contains about 156B tokens and FineWeb contains about 15T tokens. Roughly how much larger is FineWeb, and what mainly drives the gap?",
      "options": [
        "About 10×, from using 96 snapshots instead of one",
        "About 100×, from using 96 snapshots instead of one",
        "About 10×, from keeping pages that C4 rules drop",
        "About 100×, from keeping pages that C4 rules drop"
      ],
      "answer": 1,
      "explain": "15T / 156B is about 96, so FineWeb yields roughly 156B tokens per snapshot — matching C4's yield per snapshot. Its scale comes from covering 96 Common Crawl snapshots rather than looser filtering."
    },
    {
      "id": 15,
      "section": "Corpora",
      "q": "Nemotron-CC noted that FineWeb-Edu and DCLM discard roughly 90% of web tokens. Which two moves did it combine to recover 6.3T high-quality tokens?",
      "options": [
        "Disabling deduplication and reverting from WARC back to WET",
        "Dropping language ID and training only on shadow libraries",
        "Replacing fastText with exact keyword lists from Wikipedia",
        "Classifier ensembles with LLM rephrasing and task synthesis"
      ],
      "answer": 3,
      "explain": "Nemotron-CC used jusText for higher extraction yield, ensembled a distilled Nemotron-340B educational scorer with the DCLM classifier, and used LLMs to rephrase low-quality pages and generate QA tasks from high-quality ones."
    },
    {
      "id": 16,
      "section": "CommonPile",
      "q": "Why does an open collection license on a pretraining dataset (such as ODC-By on Dolma) not automatically make every document inside it safe for a permissive-only corpus like CommonPile?",
      "options": [
        "Collection licenses apply only to non-English web documents",
        "Collection licenses expire after one year unless renewed",
        "Collection licenses cover the set, not each enclosed item",
        "Collection licenses prohibit training models larger than 7B"
      ],
      "answer": 2,
      "explain": "A dataset's collection license governs the compilation or arrangement without relicensing the underlying copyrighted works inside it — a core provenance trap CommonPile has to audit alongside license laundering."
    }
  ]
});
