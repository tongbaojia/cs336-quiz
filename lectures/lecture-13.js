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
  "overview": "Lectures 13 and 14 move from <em>how</em> to train a model to <strong>what data</strong> to train on. Model reports describe architectures in detail and say little about data, because of competition and copyright. Lecture 13 follows text from a live web server to a training corpus: what a crawler can reach, what the law allows, how HTML becomes text, and how the well-known corpora were built.",
  "sections": [
    {
      "id": "data-doesnt-fall",
      "title": "Why data is the differentiator",
      "blocks": [
        {
          "p": "Previous lectures trained a model <em>given</em> data; Lectures 13 and 14 ask <em>what</em> data. Models with similar architectures behave differently mostly because of what they read, yet data is the least disclosed part of training. Llama 3, for example, comes with full architecture details and almost nothing about its sources. There are two reasons: <strong>competition</strong> (a good data mix is hard to copy) and <strong>copyright liability</strong>."
        },
        {
          "callout": "<strong>Data does not fall from the sky.</strong> Live service (web server, GitHub, Reddit) → raw snapshot (crawl, API, dump) → processed text (extraction, filtering, deduplication) → training mixture. Every arrow is work, and every source needs its own handling, so progress comes from many small fixes more than from one algorithm.",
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
          "p": "Pre-training plus mid-training gives a <strong>base model</strong>; post-training turns it into an <strong>instruct</strong> or chat model. The lines are blurry, and some labs now release only the instruct model. AI2's <strong>OLMo 2</strong> is a useful exception to the secrecy: it documents the data of all three stages."
        }
      ]
    },
    {
      "id": "raw-web",
      "title": "Why models are not trained on \"the entire Internet\"",
      "blocks": [
        {
          "p": "People say language models are trained on \"the entire Internet.\" At best they are trained on part of the public web. The web is a set of live servers that answer requests (<code>curl https://cs336.stanford.edu/</code>), and you cannot train on a server. A <strong>crawler</strong> has to start from known URLs, download the responses, and follow the links."
        },
        {
          "p": "Even a very large crawler misses much of the web, for four reasons:"
        },
        {
          "list": [
            "<strong>Dynamic apps</strong>: Discord and similar apps show content only after clicks, and the URL never changes.",
            "<strong>Logins and paywalls</strong>: Facebook, X, LinkedIn, and the New York Times.",
            "<strong>Technical blocks</strong>: CAPTCHAs, bot detection, rate limits, and <code>robots.txt</code>, a file that tells crawlers what to leave alone. Obeying it is voluntary.",
            "<strong>Legal barriers</strong>: terms of service that forbid scraping, and copyright."
          ]
        },
        {
          "p": "Websites are also withdrawing consent. The <strong>Consent in Crisis</strong> study (Longpre et al., 2024) checked the sites behind C4, RefinedWeb, and Dolma. In about one year, up to April 2024, new <code>robots.txt</code> rules fully closed off, to at least one major AI crawler, about 5% of all tokens in C4 and 28% of the tokens from its most important, actively maintained sites. There is a practical reason besides copyright: aggressive crawlers slow a site down and raise its hosting bill."
        },
        {
          "callout": "<strong>Shadow libraries</strong> such as Library Genesis (~4M books in 2019), Sci-Hub (~88M papers in 2022), Z-Library, and Anna's Archive offer copyrighted books and papers without permission. They are one download away, which made them tempting for training. They are also where the largest legal bill so far came from, as the next section shows.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "legal",
      "title": "Copyright, licenses, fair use, and lawsuits",
      "blocks": [
        {
          "p": "Copyright exists to give people a reason to create. In the US it protects <em>original works of authorship fixed in any tangible medium of expression</em>, and it starts the moment a work is written down. No notice or registration is needed; a US author registers ($65) only before suing. Protection lasts for the <strong>author's life plus 70 years</strong>, or, for work made for hire, 95 years from publication or 120 from creation, whichever is shorter. After that the work enters the public domain."
        },
        {
          "p": "Copyright covers <strong>expression, not ideas</strong>. You may write your own quicksort; you may not copy someone else's code for it. Plain collections of facts, such as a phone directory, are not protected. In practice, <strong>nearly everything on the public web is copyrighted.</strong>"
        },
        {
          "h": "Two lawful ways in: a license or fair use"
        },
        {
          "p": "A <strong>license</strong> is in effect <em>a promise not to sue</em>. <strong>Creative Commons</strong> licenses let authors give that promise to everyone; Wikipedia and Khan Academy use them. Developers also buy licenses: Google has a deal with Reddit, and OpenAI with Shutterstock and StackExchange. Without a license, US law leaves <strong>fair use</strong>, where a court weighs four factors:"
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
          "callout": "Downloading training data already makes a copy, before the model says a word, so it needs a license or fair use. Developers argue that training is <em>transformative</em>: the model learns what wizards are like in general and does not reprint Harry Potter. Authors point to factor 4: a model can hurt the market for their books without repeating a sentence of them.",
          "kind": "insight"
        },
        {
          "callout": "<strong>Terms of service come on top of copyright.</strong> A YouTube video may carry a Creative Commons license, so the creator permits copying. Downloading it still breaks YouTube's terms, which are a separate contract. Check both.",
          "kind": "pitfall"
        },
        {
          "h": "What US courts have decided so far"
        },
        {
          "list": [
            "<strong>Bartz v. Anthropic</strong> (N.D. Cal., June 2025): the judge held that training on the authors' books was fair use, and so was buying print books and scanning them. Keeping <strong>pirated copies</strong> in a permanent library was not. Before a trial on those copies, Anthropic agreed to pay <strong>$1.5B</strong>; the court gave final approval in July 2026.",
            "<strong>Kadrey v. Meta</strong> (N.D. Cal., June 2025): training on 13 authors' books was fair use, because they showed no evidence of harm to their market. The judge said that other authors with better evidence could often win. A claim about sharing pirated files by torrent was still open in December 2026.",
            "<strong>Thomson Reuters v. ROSS</strong> (3d Cir., September 2026): a company that trained a legal search tool on Westlaw's case summaries, to compete with Westlaw, lost on fair use. The court left generative AI open.",
            "<strong>The New York Times v. OpenAI</strong> (filed December 2023): no fair-use ruling as of December 2026."
          ]
        },
        {
          "p": "The practical lesson is that <strong>getting the data and training on it are judged separately.</strong> Two trial judges accepted training on books, each on the facts of one case, and no appeals court has ruled on generative AI. Piracy is where the money was lost. The safer sources are licensed data, books you bought, permissively licensed text, and an open web crawl, which still rests on fair use."
        }
      ]
    },
    {
      "id": "common-crawl",
      "title": "Common Crawl, WARC vs. WET, and HTML extraction",
      "blocks": [
        {
          "p": "Most teams do not crawl the web themselves. <strong>Common Crawl</strong>, a non-profit founded in 2007, publishes a new crawl about once a month and has collected more than <strong>300 billion pages</strong>. One recent crawl, April 2026, holds <strong>2.19 billion pages (379 TiB uncompressed)</strong>. Google's search index, by comparison, is at least 100 PB, more than 200 times larger."
        },
        {
          "p": "A crawler keeps a queue. It starts from a large set of known URLs, takes one, downloads the page, and adds the links it finds. Three policies steer it: <strong>selection</strong> (which pages to fetch), <strong>politeness</strong> (obey <code>robots.txt</code> and do not overload a host), and <strong>re-visit</strong> (how often to check a page for changes). One more problem is that many URLs can lead to the same content."
        },
        {
          "anim": "webcrawl"
        },
        {
          "h": "WARC or WET: the extractor is a hyperparameter"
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
                "The raw HTTP responses, including the original HTML",
                "Large, and you have to extract the text yourself, with a tool of your choice"
              ],
              [
                "<strong>WET</strong>",
                "Plain text that Common Crawl has already extracted",
                "Convenient, but full of menus, cookie banners, and ads"
              ]
            ]
          }
        },
        {
          "p": "Early corpora such as C4 used WET because it was easy. The Pile, RefinedWeb, and FineWeb went back to WARC and ran a better extractor (<code>jusText</code> or <code>trafilatura</code>), because menus and banners that get in are hard to filter out later. DCLM measured what this is worth by changing only the extractor. On its CORE benchmark, WET text gave <strong>20.7</strong>, <code>resiliparse</code> <strong>24.1</strong>, and <code>trafilatura</code> <strong>24.5</strong>. DCLM still chose <code>resiliparse</code>: the two are about equally good, and it runs 8 times faster, which matters when the pool is 240T tokens."
        },
        {
          "code": "# Extract body text from a Common Crawl WARC file instead of using WET\nfrom warcio.archiveiterator import ArchiveIterator\nimport trafilatura                       # or resiliparse / jusText\n\nfor record in ArchiveIterator(open('cc.warc.gz', 'rb')):\n    if record.rec_type != 'response':\n        continue\n    html = record.content_stream().read()\n    text = trafilatura.extract(html)     # drop menus and ads, keep the body\n    # next: language ID, quality filtering, deduplication (Lecture 14)",
          "lang": "python"
        },
        {
          "anim": "htmltext"
        },
        {
          "callout": "Most of a raw crawl is not useful prose. It is menus, legal notices, ads, and spam. Extraction always loses something, and the choice changes benchmark scores, so test the extractor along with the filters.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "sources",
      "title": "Specialized sources: Wikipedia, GitHub, arXiv, books, and Q&A",
      "blocks": [
        {
          "p": "A web crawl is broad and messy. Teams add sources that are smaller, cleaner, and easier to trace:"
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
                "Teaches coding, and is widely believed to help reasoning; many forks, so deduplicate, and filter by license"
              ],
              [
                "<strong>Academic</strong>",
                "arXiv (~3M papers via S3), PubMed Central (5M NIH-mandated), PeS2o (40M)",
                "Dense math/science; LaTeX parsing choices matter; per-paper licenses vary"
              ],
              [
                "<strong>Books</strong>",
                "Project Gutenberg (~75K public domain / PG-19), BooksCorpus, Books3",
                "Long, coherent text; high copyright risk"
              ],
              [
                "<strong>Q&amp;A / forums</strong>",
                "StackExchange (XML dumps), Reddit (Pushshift)",
                "Questions with answers resemble chat data; votes give a free quality signal"
              ]
            ]
          }
        },
        {
          "h": "Wikipedia and timed data poisoning"
        },
        {
          "p": "Wikipedia allows no original research, requires topics to be notable, and is maintained by a small core of very active editors. Wikimedia publishes a full dump every few weeks, so nobody needs to crawl it."
        },
        {
          "callout": "Clean sources can still be poisoned. The dump schedule is predictable, so an attacker can edit a page just before the snapshot; the live page is fixed minutes later, but the dump keeps the bad version. Carlini et al. (2023) estimated that about 6.5% of Wikipedia documents could be changed this way. A few planted examples could, say, make a model dislike the word \"iPhone.\"",
          "kind": "pitfall"
        },
        {
          "h": "GitHub, Software Heritage, and The Stack / Stack v2"
        },
        {
          "p": "GitHub hosts over 420M repositories, of which 28M are public (May 2026). The files come from cloning with <code>git</code>. The discussion around them (issues, pull requests, comments) comes from the API or from <strong>GitHub Archive</strong>, which records public events every hour. <strong>Software Heritage</strong>, a non-profit, archives code from GitHub, GitLab, PyPI, and others: about 28.8 billion source files."
        },
        {
          "p": "<strong>The Stack</strong> (2022) shows how little of that is usable. It cloned 137M repositories with 51.8B files. Forks and copies are everywhere, so exact deduplication left only <strong>5.28B</strong> files, about 10%. Keeping only permissive licenses such as MIT and Apache cut 30 languages from 29.6 TB to 3.1 TB. Removing near-duplicates halved that to about <strong>1.45 TB</strong>."
        },
        {
          "chart": "stackfunnel"
        },
        {
          "p": "<strong>Stack v2</strong> (2024) adds the context around code: issues, documentation, and pull requests written out as text, so the model sees how code changes and why. For rare languages such as Nim, it pairs source files with their <strong>LLVM intermediate representation</strong>, a low-level form that many languages compile to. The model can then connect the rare language to code it knows. Malware, bot activity, and personal data are removed."
        },
        {
          "h": "arXiv, books, and Q&A"
        },
        {
          "p": "<strong>arXiv</strong> offers its ~3M papers for bulk download, often with the LaTeX source, which keeps the math readable. Books show why provenance matters. <strong>BooksCorpus</strong> (free e-books from Smashwords) was taken down for breaking the site's terms. <strong>Books3</strong> (196K books from a shadow library) was taken down over copyright. <strong>Project Gutenberg</strong> (~75K books) is still there, because its books are in the public domain. <strong>StackExchange</strong> publishes dumps with votes and tags."
        }
      ]
    },
    {
      "id": "corpora",
      "title": "Pre-training corpora: from hand rules to learned filters",
      "blocks": [
        {
          "p": "Each corpus below answers the same question: how do you tell good pages from bad ones when there are billions? Early answers used a proxy, such as links that Reddit users liked. Then came hand-written rules, then classifiers trained to recognize good text, and now language models that rewrite it:"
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
                "Whole documents instead of shuffled sentences"
              ],
              [
                "<strong>WebText / OWT</strong>",
                "2019",
                "8M pages, 40 GB (GPT-2)",
                "People as the filter: pages linked from Reddit posts with at least 3 karma"
              ],
              [
                "<strong>CCNet</strong>",
                "2019",
                "Common Crawl (multilingual)",
                "Keeps text that a language model trained on Wikipedia finds probable; works in many languages"
              ],
              [
                "<strong>C4 (T5)</strong>",
                "2019",
                "One CC snapshot, 1.4T → 156B tokens",
                "Hand rules: full sentences only, no \"bad words\", no page with <code>{</code> (which drops code)"
              ],
              [
                "<strong>GPT-3</strong>",
                "2020",
                "Filtered CC (570 GB, ~400B tokens) + WebText2 + books + Wikipedia; ~500B in total",
                "A classifier trained to separate curated sources from raw CC"
              ],
              [
                "<strong>The Pile</strong>",
                "2021",
                "22 sources, 825 GiB (~275B tokens)",
                "Volunteers combine many domains: web, PubMed, arXiv, GitHub, emails, Books3"
              ],
              [
                "<strong>MassiveText</strong>",
                "2021",
                "10.5 TB; Gopher trained on 300B tokens, ~13% of it",
                "Quality rules (e.g., 80% of words must contain a letter) and a toxicity filter"
              ],
              [
                "<strong>LLaMA</strong>",
                "2023",
                "1.4T tokens (1.2T in RedPajama, the open copy)",
                "Public sources only; keeps CC pages that resemble pages cited by Wikipedia"
              ],
              [
                "<strong>RefinedWeb</strong>",
                "2023",
                "CC only: 5T tokens, 600B released (Falcon)",
                "Better extraction, rules, and strong deduplication let the web alone rival curated mixes; no learned quality filter"
              ],
              [
                "<strong>FineWeb</strong>",
                "2024",
                "96 CC snapshots, 15T tokens",
                "Tests each filtering choice by training small models on the result"
              ],
              [
                "<strong>Dolma</strong>",
                "2024",
                "CC + code + Reddit + papers + books + Wikipedia, 3T tokens",
                "Data and tools fully open; rules and deduplication, no learned quality filter (OLMo)"
              ],
              [
                "<strong>DCLM-baseline</strong>",
                "2024",
                "240T-token pool → 3.8T tokens (1.6%)",
                "A fastText classifier keeps pages that resemble instructions and good explanations"
              ],
              [
                "<strong>Nemotron-CC</strong>",
                "2024",
                "6.3T tokens (4.4T web + 1.9T synthetic)",
                "Several classifiers combined, plus LLM rewriting of pages"
              ]
            ]
          }
        },
        {
          "chart": "corpora"
        },
        {
          "p": "Opinion on learned filters has swung back and forth. GPT-3 and LLaMA used classifiers. <strong>RefinedWeb</strong> and <strong>Dolma</strong> avoided them, because a classifier can carry hidden biases, and relied on rules and deduplication. <strong>DCLM</strong> then tested the question directly: fix the training recipe, vary only the data. A simple classifier, trained on 200K good examples (OpenHermes instructions and Reddit's Explain Like I'm Five) against 200K ordinary web pages, beat the rule-only pipelines."
        },
        {
          "p": "The price is volume. Filters like DCLM's throw away about 90% of what reaches them, and large runs need a lot of text: Llama 3 used 15T tokens, Qwen3 36T. <strong>Nemotron-CC</strong> tries to keep more. It uses an extractor that returns more text, combines several classifiers so that a page one of them misses can still get in, and has an LLM rewrite low-quality pages and turn high-quality ones into question-answer pairs. The result is 6.3T tokens, of which 1.1T are rated high quality."
        },
        {
          "table": {
            "head": [
              "Pipeline era",
              "Representative corpora",
              "Pros",
              "Cons"
            ],
            "rows": [
              [
                "<strong>Rules</strong>",
                "C4, RefinedWeb, FineWeb, Dolma",
                "Easy to inspect, fast, keeps a lot of text",
                "Blunt: one rule in C4 removes nearly all code; more tokens needed for the same score"
              ],
              [
                "<strong>Learned filter</strong>",
                "DCLM-baseline, FineWeb-Edu",
                "Better benchmark scores for the same training compute",
                "Discards ~90% of the text; copies the taste of its positive examples"
              ],
              [
                "<strong>Learned filter + LLM rewriting</strong>",
                "Nemotron-CC",
                "Recovers text that filtering would lose",
                "Generating the text costs compute; errors and biases of the LLM get in"
              ]
            ]
          }
        },
        {
          "callout": "Choosing the positive examples of a filter is a policy decision. For DCLM, \"good text\" means text that resembles GPT-4 instruction data and ELI5 answers. Lecture 14 covers how filtering, deduplication, mixing, and rewriting work.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "common-pile",
      "title": "Permissively licensed training: CommonPile",
      "blocks": [
        {
          "p": "If nearly everything on the web is copyrighted and fair use is unsettled, an obvious question follows: <strong>can you train a good language model using only permissively licensed data?</strong>"
        },
        {
          "p": "<strong>CommonPile</strong> (2025) tried. It gathered <strong>8 TB</strong> from 30 sources that are openly licensed or in the public domain: code, government records, wikis, open papers, old books, and teaching material. Checking licenses at that scale turned up three traps:"
        },
        {
          "list": [
            "<strong>License laundering</strong>: someone reposts a copyrighted work with a Creative Commons tag they had no right to give. This is hard to detect automatically.",
            "<strong>Collection vs. item</strong>: the license of a dataset, such as Dolma's ODC-By, covers the collection. Each document inside keeps its own copyright.",
            "<strong>Synthetic text</strong>: if a model was trained on unlicensed text, the legal status of what it writes is unclear, so a strict corpus leaves it out."
          ]
        },
        {
          "p": "It works up to a point. The 7B <strong>Comma</strong> models trained on it do about as well as Llama 1 and Llama 2 of the same size with similar token budgets: better on MMLU and code, worse on everyday commonsense (HellaSwag). The limit is supply. To reach 2T tokens, some sources had to be repeated up to 16 times. The trade-off looks like this:"
        },
        {
          "table": {
            "head": [
              "Approach",
              "Pros",
              "Cons"
            ],
            "rows": [
              [
                "<strong>Permissive-only</strong> (CommonPile / Comma)",
                "Clear rights for each item; low legal risk",
                "Little data next to frontier runs of 15T–36T tokens; licenses take work to check; behind the frontier in quality"
              ],
              [
                "<strong>Filtered web + synthetic</strong> (FineWeb, DCLM, Nemotron-CC)",
                "Plenty of text in every domain; best scores for the same compute",
                "Relies on fair use, which is unsettled; sites are withdrawing consent; synthetic text has unclear provenance"
              ]
            ]
          }
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>Data doesn't fall from the sky:</strong> live service → raw snapshot → processed text → training mixture, with work at every arrow. Labs say little about it because of competition and copyright.",
    "<strong>Not \"the entire Internet\":</strong> dynamic apps, logins, blocks, and terms of service keep crawlers out, and more sites opt out each year.",
    "<strong>Copyright:</strong> protection is automatic, so using a work takes a license or fair use, and terms of service come on top. US trial courts have accepted training on books in two cases, on their facts. Keeping pirated copies was not fair use and led to a $1.5B settlement.",
    "<strong>Common Crawl:</strong> over 300B pages since 2007. Extract text from WARC instead of using WET: in DCLM's test, CORE rose from 20.7 to 24.1 with <code>resiliparse</code>, which is about as good as <code>trafilatura</code> and 8 times faster.",
    "<strong>Specialized sources:</strong> Wikipedia is clean but its dumps can be poisoned. Code is mostly copies: The Stack went from 51.8B files to 5.28B by exact deduplication, then to about 1.45 TB of permissively licensed, near-deduplicated code.",
    "<strong>Corpora:</strong> hand rules (C4, FineWeb) keep more text; learned filters (DCLM) give better models per token and discard about 90%; LLM rewriting (Nemotron-CC) wins some back. CommonPile shows what permissive data alone can do: roughly Llama 2 7B quality."
  ],
  "references": [
    {
      "label": "CS336 Lecture 13 source (Percy Liang)",
      "url": "https://github.com/stanford-cs336/lectures/blob/main/lecture_13.py"
    },
    {
      "label": "Bartz v. Anthropic — order on fair use, June 23, 2025",
      "url": "https://storage.courtlistener.com/recap/gov.uscourts.cand.434709/gov.uscourts.cand.434709.231.0.pdf"
    },
    {
      "label": "Kadrey v. Meta — order on summary judgment, June 25, 2025",
      "url": "https://storage.courtlistener.com/recap/gov.uscourts.cand.415175/gov.uscourts.cand.415175.598.0.pdf"
    },
    {
      "label": "Common Crawl — April 2026 crawl",
      "url": "https://commoncrawl.org/blog/april-2026-crawl-archive-now-available"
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
      "explain": "Many labs use similar architectures, so the data mix is what they protect from competitors, and naming copyrighted sources invites lawsuits. Privacy rules and license clauses are real concerns, but the lecture does not give them as the reason for the silence."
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
      "explain": "A crawler requests URLs without an account and follows links. Content behind a login, a paywall, or a click never appears in a response. Crawl frequency is not the cause: these pages stay out of reach however often the crawler returns."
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
      "explain": "Protection starts when the work is written down, with no notice or registration (US authors register only before suing). It covers the expression, meaning the text and the code. Anyone may reimplement the algorithm."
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
      "explain": "Factor 4 asks whether the use harms the market for the original. Factor 3 is about how much was copied, and nothing here is copied in the output. How far factor 4 reaches is disputed: in 2025 one judge took competition from generated books seriously, and another rejected the argument."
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
      "explain": "The judge looked at each copy separately. Training was fair use, and so was scanning purchased books. Building a permanent library from pirated files was not, and Anthropic later agreed to pay $1.5B to settle. The favorable ruling on training did not excuse how the files were obtained."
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
      "explain": "The Creative Commons license settles copyright with the creator, so no fair-use argument is needed. YouTube's terms are a separate contract with the platform, and YouTube does not own the copyright in the videos."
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
      "explain": "WARC files keep the raw HTTP responses, including the HTML, so you can run your own parser. WET files hold plain text that was already extracted, so there is no HTML left to parse."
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
      "explain": "In DCLM's ablation, CORE rose from 20.7 on WET to 24.5 with trafilatura. The later filters were the same in both runs and did not make up the difference: a page of real text mixed with menus can pass a filter with the menus still in it."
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
      "explain": "The dump copies whatever is on the page at that moment, so an edit that lives for minutes can stay in the dataset for good (Carlini et al., 2023). Expired domains are a real attack in the same paper, but on image datasets that store URLs, not on Wikipedia dumps."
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
      "explain": "Forks and copies make about nine in ten cloned files exact duplicates, and matching hashes is cheap, so it comes first. License filtering also removes about 90%, but later and by size: 29.6 TB to 3.1 TB. Near-deduplication then halves the rest."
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
      "explain": "Many languages compile to LLVM's representation. Seeing rare code next to it lets the model connect that code to languages it knows well. The representation is usually longer than the source, so it does not save context."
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
      "explain": "C4 drops any page that contains a curly brace, which was meant to remove stray code. Short lines and lines without end punctuation are removed one at a time, and three-sentence deduplication cuts only the repeated span rather than the whole page."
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
      "explain": "15T / 156B is about 96, the number of snapshots. FineWeb therefore keeps about as much per snapshot as C4 did, so looser filtering does not explain the gap."
    },
    {
      "id": 15,
      "section": "Corpora",
      "q": "Nemotron-CC noted that filters like those of FineWeb-Edu and DCLM discard roughly 90% of web tokens. Which two moves helped it reach 6.3T tokens?",
      "options": [
        "Disabling deduplication and reverting from WARC back to WET",
        "Dropping language ID and training only on shadow libraries",
        "Replacing fastText with exact keyword lists from Wikipedia",
        "Classifier ensembles with LLM rephrasing and task synthesis"
      ],
      "answer": 3,
      "explain": "Combining classifiers keeps good pages that a single one would miss, and an LLM rewrites weak pages and turns strong ones into question-answer pairs, which adds 1.9T synthetic tokens. It switched to a higher-yield extractor on WARC; going back to WET would bring the menus and ads back."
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
      "explain": "ODC-By covers rights in the collection. A copyrighted article inside it is still copyrighted, so CommonPile has to check each source. The license does not expire and does not depend on model size."
    }
  ]
});
