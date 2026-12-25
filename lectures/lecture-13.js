/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 13,
  "estMinutes": 19,
  "topics": [
    "data curation",
    "Common Crawl",
    "corpora",
    "copyright"
  ],
  "overview": "Lectures 13–14 pivot from <em>how</em> to train to <strong>what to train on</strong>. Data is the highest-leverage and least-disclosed ingredient in LLM training: open-weight releases specify architectures and optimizers while withholding source lists and proportions due to competition and copyright liability. This lecture traces the pipeline from live web services to curated pre-training corpora, HTML extraction, open-corpus lineages, and copyright/ToS constraints.",
  "sections": [
    {
      "id": "data-doesnt-fall",
      "title": "Data doesn't fall from the sky",
      "blocks": [
        {
          "p": "Earlier lectures trained a model <em>given</em> data; Lectures 13–14 ask <em>what</em> data. Data is the highest-leverage and least-disclosed component of LLM training. Llama 3's report details the architecture and training procedure, and outlines cleaning steps, yet omits the underlying sources and mixing proportions. The lecture identifies two drivers of this secrecy: <strong>competitive dynamics</strong> and <strong>copyright liability</strong>."
        },
        {
          "callout": "<strong>Data does not fall from the sky.</strong> Live service (Reddit, GitHub) → raw snapshot (crawl, API, dump) → processed text (extraction, filtering, dedup) → aggregated dataset (Dolma, The Pile). Every transition requires domain-specific engineering. Unlike architectures or kernels, data curation is a <em>long-tail</em> problem that scales with human effort.",
          "kind": "key"
        },
        {
          "h": "Quantity to quality"
        },
        {
          "p": "Training proceeds through stages, and the value gradient runs from <strong>large amounts of lower-quality data</strong> toward <strong>small amounts of high-quality data</strong>:"
        },
        {
          "list": [
            "<strong>Pre-training</strong>: raw text, e.g. web documents — most of the tokens.",
            "<strong>Mid-training</strong>: more high-quality data to boost specific capabilities (math, code, long context).",
            "<strong>Post-training</strong>: instruction-following / chat data, or RLHF — small but decisive."
          ],
          "ordered": true
        },
        {
          "p": "Terminology: a <strong>base model</strong> is what you get after pre- + mid-training; an <strong>instruct/chat model</strong> after post-training. The lines are blurry and labs add more stages every year."
        },
        {
          "callout": "Because the gradient runs from quantity to quality, the <em>same</em> document can be 'good enough' for pre-training and 'too noisy' for mid-training. Curation isn't one filter but a <strong>cascade</strong> of progressively stricter ones — keep this in mind when you see a single 'quality' knob.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "sources",
      "title": "Where text actually comes from",
      "blocks": [
        {
          "p": "A useful taxonomy by <em>data object</em> (live service → raw snapshot → processed text → aggregated dataset) crosses with a small number of <em>source</em> wells. Pretraining corpora draw from roughly six:"
        },
        {
          "table": {
            "head": [
              "Source",
              "Canonical dataset(s)",
              "Note"
            ],
            "rows": [
              [
                "Web pages",
                "Common Crawl, WebText",
                "the firehose; mostly boilerplate"
              ],
              [
                "Encyclopedia",
                "Wikipedia dumps",
                "clean, but periodic dumps are attackable"
              ],
              [
                "Books",
                "BooksCorpus, Project Gutenberg / PG-19, Books3",
                "copyright minefield"
              ],
              [
                "Code",
                "GitHub → The Stack, GH Archive",
                "helps coding <em>and</em> reasoning (folklore)"
              ],
              [
                "Academic",
                "arXiv, PubMed Central, PeS2o",
                "LaTeX source; mandated-open papers"
              ],
              [
                "Q&amp;A / forums",
                "StackExchange, Reddit (Pushshift)",
                "Q&amp;A shape ≈ instruction tuning"
              ]
            ]
          }
        },
        {
          "h": "Quality signals are often social"
        },
        {
          "p": "WebText (GPT-2) used a cheap proxy for quality: pages that are <strong>outbound links from Reddit posts with ≥ 3 karma</strong> (8M pages, 40 GB). OpenWebText replicates it (fastText language ID + near-duplicate removal). StackExchange ships votes/badges; GitHub ships stars and licenses — metadata you can filter on for free."
        },
        {
          "callout": "Even gold-standard sources aren't automatically safe. Wikipedia publishes <em>periodic</em> dumps, so a data-poisoning attacker can time malicious edits to land just before the snapshot, before moderators revert them. The live page is soon fixed, but the dump keeps the bad version. Such edits can, for example, teach a model to attach negative sentiment to a trigger phrase. High quality ≠ trustworthy.",
          "kind": "pitfall"
        },
        {
          "h": "Code at scale: The Stack"
        },
        {
          "p": "The Stack took repo names from GH Archive (2015–2022) and git-cloned <strong>137M repositories / 51B files</strong>. Only ~<strong>5B files were unique</strong> by hash, so exact duplicates went first. It then kept permissively licensed code (e.g. MIT, Apache) detected with <code>go-license-detector</code>: in the 30 languages the paper studies, 29.6 TB of code became <strong>3.1 TB</strong>. Near-deduplication with MinHash + Jaccard then halved that to about <strong>1.45 TB</strong>. The lecture quotes 3.1 TB as the final size, but that is the figure before near-dedup. Dedup returns as an algorithm in Lecture 14."
        },
        {
          "callout": "Books expose the copyright tension directly: BooksCorpus scraped free Smashwords e-books and was taken down for a ToS violation; Books3 was 196K books from the shadow library Bibliotik and was taken down amid lawsuits. Project Gutenberg (~75K public-domain books) is the safe one — because it is copyright-cleared, not because it is clean.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "common-crawl",
      "title": "Common Crawl: WARC, WET, and a wasteland",
      "blocks": [
        {
          "p": "Common Crawl is a non-profit (founded 2007) that runs a web crawl roughly monthly; there have been ~100 crawls from 2008–2025 (a 2016 crawl took 10–12 days on 100 machines). It runs Apache Nutch: seed with hundreds of millions of URLs, download from a queue, enqueue the hyperlinks you find."
        },
        {
          "list": [
            "<strong>Selection policy</strong>: which pages are worth downloading?",
            "<strong>Politeness policy</strong>: respect <code>robots.txt</code>, don't overload servers.",
            "<strong>Re-visit policy</strong>: how often to recheck a page for changes?"
          ]
        },
        {
          "p": "A core headache: URLs are dynamic and many distinct URLs resolve to essentially the same content — duplication is baked in from the start."
        },
        {
          "h": "The formats that matter for text: WARC and WET"
        },
        {
          "table": {
            "head": [
              "Format",
              "Contents",
              "Why it matters"
            ],
            "rows": [
              [
                "WARC",
                "raw HTTP responses (headers + original HTML), plus request and metadata records",
                "lets you re-extract text yourself"
              ],
              [
                "WET",
                "pre-extracted plain text (lossy)",
                "convenient but low-quality / boilerplate-laden"
              ]
            ]
          }
        },
        {
          "p": "Turning HTML into text uses tools like <a href='https://trafilatura.readthedocs.io/'>trafilatura</a>, <a href='https://resiliparse.chatnoir.eu/'>resiliparse</a>, or jusText. Pile-CC, RefinedWeb and FineWeb each found that WET text keeps menus, ads and other boilerplate, so they extract from WARC instead. DCLM later measured the effect. With everything else fixed, its CORE benchmark score was 20.7 on WET text, 24.1 with resiliparse and 24.5 with trafilatura; DCLM chose resiliparse because it runs 8× faster. (Common Crawl also ships WAT files, which hold metadata such as links.)"
        },
        {
          "code": "# Two of the formats Common Crawl ships:\n#   WARC = raw HTTP response (headers + HTML)\n#   WET  = pre-extracted plain text (lossy, boilerplate-heavy)\n# Strong corpora re-extract main content from WARC instead of trusting WET:\nfrom warcio.archiveiterator import ArchiveIterator\nimport trafilatura                       # or resiliparse / jusText\n\nfor record in ArchiveIterator(open('cc.warc.gz', 'rb')):\n    if record.rec_type != 'response':\n        continue\n    html = record.content_stream().read()\n    text = trafilatura.extract(html)     # strip nav / ads / boilerplate, keep body\n    # next: language ID, quality filter, dedup  (Lecture 14)",
          "lang": "python"
        },
        {
          "callout": "<strong>It's a wasteland.</strong> Most of raw Common Crawl is not useful natural language — nav bars, cookie banners, ads, SEO spam, templated boilerplate. Naively taking WET text (or stripping tags blindly) drags in boilerplate and discards document structure, and by DCLM's measurement that <em>alone</em> lowers benchmark scores. HTML→text is lossy and not a solved problem; treat the extractor as a hyperparameter.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "legal",
      "title": "Copyright, fair use, and licensing",
      "blocks": [
        {
          "p": "Generative AI has triggered a wave of copyright suits, and the uncomfortable baseline is: <strong>most things on the Internet are copyrighted.</strong> Protection is automatic on <em>fixation</em> (no registration needed), the threshold is trivially low (your website counts), and the US statutory term lasts <strong>life of the author + 70 years</strong> (or for works made for hire, <strong>95 years from publication or 120 years from creation, whichever is shorter</strong>; note <code>lecture_13.py</code> informally says &ldquo;~75 years&rdquo;) before entering the public domain."
        },
        {
          "p": "Crucially, copyright protects <strong>expression, not ideas</strong>. You may reimplement quicksort (the idea); you may not copy someone's code (the expression). Mere collections (a phone directory) aren't protected unless there is creativity in selection or arrangement."
        },
        {
          "h": "Two lawful paths: license or fair use"
        },
        {
          "p": "A license is, in effect, <em>'a promise not to sue'</em>. Creative Commons enables free redistribution (Wikipedia, Khan Academy, large Flickr/MusicBrainz sets). Increasingly, labs simply <strong>license data</strong>: Google–Reddit, OpenAI–Shutterstock, OpenAI–StackExchange."
        },
        {
          "table": {
            "head": [
              "Fair-use factor (§107)",
              "Favors the user when…"
            ],
            "rows": [
              [
                "1. Purpose &amp; character",
                "educational / <strong>transformative</strong>, not commercial / reproductive"
              ],
              [
                "2. Nature of the work",
                "factual rather than creative"
              ],
              [
                "3. Amount used",
                "a snippet rather than the whole work"
              ],
              [
                "4. Effect on the market",
                "the use does <strong>not</strong> substitute for the original"
              ]
            ]
          }
        },
        {
          "callout": "Training is plausibly <em>transformative</em> — the model wants the idea of a stop sign, not one photographer's exact image — which helps factor 1. Downloading a work to train on is itself a copy, so it needs a license or fair use even if the model never outputs anything. Factor 4 is the main risk: even with no verbatim output, an LM can displace the market for writers and artists. Copyright is ultimately about <strong>semantics and economics</strong>, not just memorization.",
          "kind": "insight"
        },
        {
          "p": "The first US rulings came after this lecture. In <em>Bartz v. Anthropic</em> (N.D. Cal., June 2025), the judge held that training on the books was fair use, and so was buying print books and scanning them. Building a permanent library from pirated downloads was not, and Anthropic settled that claim for $1.5B. In <em>Kadrey v. Meta</em> (also June 2025), training was held to be fair use on the record in that case, but the judge stressed that market harm could decide other cases the other way."
        },
        {
          "callout": "Terms of service stack <em>on top of</em> copyright. A video can be Creative-Commons licensed and still be off-limits because YouTube's ToS forbids downloading it. Clearing copyright (via license or fair use) does not clear ToS — check both.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "corpora",
      "title": "The open-corpus lineage",
      "blocks": [
        {
          "p": "The history of open pretraining data is a story of progressively smarter filtering of (mostly) Common Crawl. Remember each landmark by its <em>one distinguishing move</em>:"
        },
        {
          "table": {
            "head": [
              "Corpus",
              "Year",
              "Base",
              "Key processing",
              "Tokens",
              "Distinguishing move"
            ],
            "rows": [
              [
                "C4",
                "2019",
                "1 CC snapshot",
                "manual heuristic rules",
                "156B",
                "rule-cleaned CC; trained T5"
              ],
              [
                "The Pile",
                "2021",
                "22 curated domains",
                "per-domain curation; jusText on Pile-CC",
                "~275B",
                "diversity of high-quality domains (EleutherAI)"
              ],
              [
                "RefinedWeb",
                "2023",
                "CC only (WARC+trafilatura)",
                "Gopher-style rules, MinHash + exact-substring dedup; no ML quality filter",
                "600B of 5T",
                "'web alone rivals curated'; trained Falcon"
              ],
              [
                "Dolma",
                "2024",
                "many sources",
                "fastText langID, Gopher/C4 rules, Jigsaw toxicity, Bloom dedup",
                "3T",
                "fully open data + toolkit (OLMo)"
              ],
              [
                "FineWeb",
                "2024",
                "96 CC snapshots",
                "langID, Gopher/C4/manual rules, MinHash, PII",
                "15T",
                "each filter chosen by ablation; recipe and code released"
              ]
            ]
          }
        },
        {
          "p": "<strong>C4</strong> cleaned a single April-2019 snapshot with hand rules: keep lines ending in punctuation with ≥ 5 words, drop pages with &lt; 3 sentences, drop any page containing a 'bad word' or a '<code>{</code>' (no code) or 'lorem ipsum', and keep only langdetect-English at p ≥ 0.99. The result is 156B tokens (806 GB in the lecture; the T5 paper says about 750 GB). T5 released scripts to rebuild it; Dodge et al. (2021) hosted the data itself and documented what the rules remove. <strong>The Pile</strong> instead bet on curated diversity (PubMed, arXiv, Enron emails, StackExchange, GitHub) and re-extracted Pile-CC with jusText."
        },
        {
          "p": "<strong>RefinedWeb</strong> argued web data alone is enough: Common Crawl only, trafilatura on WARC, Gopher-style rules, MinHash over 5-grams plus exact-substring dedup, and <em>deliberately no</em> ML-based quality filtering, to avoid importing a classifier's biases. (Language ID is still a classifier.) <strong>Dolma</strong> and <strong>FineWeb</strong> are the fully-documented modern web corpora — Dolma leans on Bloom-filter dedup and toxicity filtering; FineWeb reaches 15T tokens with ablation-tested heuristics and MinHash. Its size comes from coverage: 96 snapshots at about 156B tokens each, roughly one C4 per snapshot. (The first release, which the lecture cites, had 95.)"
        },
        {
          "callout": "The bridge to Lecture 14 is the return to <strong>model-based filtering</strong>. DCLM-baseline trains a fastText classifier (200K positives from OpenHermes-2.5 + ELI5 vs. 200K negatives from RefinedWeb) over 240T-token DCLM-pool to yield 3.8T tokens and beats heuristic-only pipelines. Nemotron-CC counters that FineWeb-Edu and DCLM discard ~90% of tokens, recovering 6.3T tokens (4.4T filtered web + 1.9T LLM-rephrased synthetic; 1.1T HQ subset) via classifier ensembling and synthetic rephrasing. Filtering and deduplication are <em>algorithms</em> — covered in Lecture 14.",
          "kind": "connection"
        }
      ]
    }
  ],
  "takeaways": [
    "Data curation is a four-stage pipeline — live service → raw snapshot → processed text → aggregated dataset — and the least-disclosed part of frontier and open-weight models due to competition and copyright liability.",
    "Common Crawl ships WARC (raw HTTP/HTML) and WET (lossy pre-extracted text); extracting from WARC removes boilerplate WET retains, and DCLM measured extractor choice alone moving CORE accuracy from 20.7 (WET) to 24.1 (resiliparse, 8× faster) and 24.5 (trafilatura).",
    "Raw Common Crawl is dominated by navigation menus, ads, and SEO spam, so curation operates as a cascade of progressively stricter filters from pre-training through mid-training and post-training.",
    "Under US law, copyright attaches automatically on fixation (statutory term: life + 70 years; works for hire: min(95 years from publication, 120 from creation)). Lawful copying requires a license or fair use — and Terms of Service stack independently on top of Creative Commons.",
    "Fair use (§107) balances four factors; training is plausibly transformative (factor 1, upheld in <em>Bartz v. Anthropic</em> and <em>Kadrey v. Meta</em>, though piracy is not), while market substitution (factor 4) remains the primary legal risk regardless of verbatim memorization.",
    "Open-corpus lineage by distinguishing move: C4 (156B, hand rules), The Pile (~275B, 22 curated domains), RefinedWeb (600B/5T, web-only + no ML quality filter), Dolma (3T, open toolkit + Bloom dedup), FineWeb (15T across 96 crawls, ablation-driven), DCLM (3.8T, fastText quality filter), and Nemotron-CC (6.3T = 4.4T web + 1.9T synthetic)."
  ],
  "references": [
    {
      "label": "CS336 Lecture 13 trace (Percy Liang)",
      "url": "https://cs336.stanford.edu/lectures/?trace=lecture_13"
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
      "label": "Kocetkov et al. 2022 — The Stack",
      "url": "https://arxiv.org/abs/2211.15533"
    },
    {
      "label": "Dodge et al. 2021 — Documenting C4",
      "url": "https://arxiv.org/abs/2104.08758"
    },
    {
      "label": "Henderson et al. 2023 — Foundation Models and Fair Use",
      "url": "https://arxiv.org/abs/2303.15715"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Sources",
      "q": "You want to run your own HTML parser over Common Crawl pages. Which files do you download, and what do they hold?",
      "options": [
        "WET files, which hold the raw HTTP responses",
        "WARC files, which hold the extracted plain text",
        "WARC files, which hold the raw HTTP responses",
        "WET files, which hold the cleaned page HTML"
      ],
      "answer": 2,
      "explain": "WARC keeps the server's response, including the original HTML. WET holds only the text Common Crawl has already extracted, so there is no HTML left to parse."
    },
    {
      "id": 2,
      "section": "Extraction",
      "q": "A team replaces WET text with trafilatura output for the same crawl, keeping the filters, model and token budget fixed. Going by DCLM's ablation, what should happen to benchmark accuracy?",
      "options": [
        "It rises, because less boilerplate reaches the model",
        "It holds steady, because the filters remove boilerplate anyway",
        "It falls, because trafilatura yields fewer tokens per page",
        "It holds steady, because both start from the same HTML"
      ],
      "answer": 0,
      "explain": "DCLM scored 20.7 on CORE with WET text and 24.5 with trafilatura. The later filters did not make up for the menus and ads that WET keeps."
    },
    {
      "id": 3,
      "section": "Common Crawl",
      "q": "A site owner reports that a crawler ignored robots.txt and sent 500 requests per second. Which crawler policy failed?",
      "options": [
        "Selection policy",
        "Politeness policy",
        "Re-visit policy",
        "Parallelization policy"
      ],
      "answer": 1,
      "explain": "The politeness policy covers obeying robots.txt and not overloading servers. Selection decides which pages are worth fetching, and re-visit decides how often to check them again."
    },
    {
      "id": 4,
      "section": "Common Crawl",
      "q": "You read a random sample of raw Common Crawl pages before any filtering. What should you expect to see?",
      "options": [
        "Mostly readable prose, much of it in other languages",
        "Mostly readable prose, copied across many sites",
        "Mostly source code and machine-readable data",
        "Mostly navigation menus, ads, spam and templated text"
      ],
      "answer": 3,
      "explain": "The lecture calls raw Common Crawl a wasteland: little of it is useful prose. Foreign languages and copies are real issues too, but the first problem is that most of the text is not worth training on."
    },
    {
      "id": 5,
      "section": "Sources",
      "q": "GPT-2's WebText needed a cheap stand-in for human judgment of page quality. Which rule did it use?",
      "options": [
        "Keep pages linked from Reddit posts with 3 or more karma",
        "Keep pages cited as references in Wikipedia articles",
        "Keep pages that a classifier scores as close to Wikipedia",
        "Keep pages linked from upvoted Stack Exchange answers"
      ],
      "answer": 0,
      "explain": "WebText followed outbound links from Reddit posts with at least 3 karma, giving 8M pages (40 GB). Pages referenced by Wikipedia were the positive examples for LLaMA's classifier."
    },
    {
      "id": 6,
      "section": "Sources",
      "q": "BooksCorpus and Books3 were taken down, but Project Gutenberg is still up. What explains the difference?",
      "options": [
        "Gutenberg's authors license their books under Creative Commons",
        "Gutenberg's books are cleared for copyright, and most are public domain",
        "Gutenberg's authors self-publish there and set the price to zero",
        "Gutenberg's books are shared for education, which makes them fair use"
      ],
      "answer": 1,
      "explain": "Gutenberg only takes books that pass copyright clearance. BooksCorpus used free self-published books from Smashwords, but scraping them broke the site's terms; Books3 came from a shadow library."
    },
    {
      "id": 7,
      "section": "Sources",
      "q": "The Stack cloned 137M repositories with about 51B files, but only about 5B files were left at the first step. What removed the rest?",
      "options": [
        "Keeping only files under a permissive license",
        "Merging near-duplicates found with MinHash",
        "Keeping only files in the 30 chosen languages",
        "Dropping exact duplicates, matched by git file hash"
      ],
      "answer": 3,
      "explain": "About nine in ten files were exact copies, caught by hash. The license filter came afterwards (29.6 TB to 3.1 TB), then MinHash near-dedup (to about 1.45 TB)."
    },
    {
      "id": 8,
      "section": "Copyright",
      "q": "An engineer posts a tutorial with sample code on her blog. She adds no copyright notice and registers nothing. What is its status under US law?",
      "options": [
        "Her text and code are protected as soon as they are written",
        "Her text and code are unprotected until she registers them",
        "Her algorithm is protected, so others may not reimplement it",
        "Her post is public domain, because it carries no notice"
      ],
      "answer": 0,
      "explain": "Protection starts when the work is fixed; neither registration nor a notice is needed, though registration is required before suing. It covers her expression, not the algorithm, so anyone may write their own version."
    },
    {
      "id": 9,
      "section": "Copyright",
      "q": "A lab copies a 2015 novel for training without asking the publisher. Which claim, if true, would make the copying lawful?",
      "options": [
        "The model never outputs a passage from the novel",
        "The novel was never registered for copyright",
        "The lab's copying counts as fair use of the novel",
        "The novel was already free to download online"
      ],
      "answer": 2,
      "explain": "A copyrighted work can be used under a license or under fair use, and here there is no license. Clean outputs do not settle it, because the training copy is itself a copy."
    },
    {
      "id": 10,
      "section": "Fair use",
      "q": "A model never reproduces its training novels, but readers now buy its novels instead of the originals. Which fair-use factor does this hurt most directly?",
      "options": [
        "Effect on the market",
        "Purpose and character",
        "Nature of the work",
        "Amount used"
      ],
      "answer": 0,
      "explain": "Factor 4 asks whether the use substitutes for the original, and that can happen with no verbatim copying. Training may still do well on factor 1, because it is arguably transformative."
    },
    {
      "id": 11,
      "section": "Licensing",
      "q": "A YouTube video is released under a Creative Commons license, and a lab wants to download it for training. Which obstacle does the license leave in place?",
      "options": [
        "YouTube's copyright in the video, which it holds as the host",
        "The creator's copyright, which still forbids making copies",
        "The fair-use test, which every training copy has to pass",
        "YouTube's terms of service, which forbid downloading"
      ],
      "answer": 3,
      "explain": "The license settles copyright with the creator, so no fair-use argument is needed for permitted uses. The platform's terms are a separate agreement and still apply."
    },
    {
      "id": 12,
      "section": "Corpora",
      "q": "Each page below is otherwise long, clean English prose. Which one do C4's rules drop entirely?",
      "options": [
        "A travel essay with several four-word lines",
        "A programming tutorial with one C function",
        "A news article with a paragraph copied elsewhere",
        "A cooking blog with menu lines lacking punctuation"
      ],
      "answer": 1,
      "explain": "C4 drops any page containing a curly brace, so most code is lost. Short or unpunctuated lines are removed line by line, and a repeated three-sentence span is cut out without dropping the page."
    },
    {
      "id": 13,
      "section": "Corpora",
      "q": "RefinedWeb filtered web text with Gopher-style rules and heavy dedup, but no learned quality classifier. What was the stated reason?",
      "options": [
        "To keep the filtering cheap enough for trillions of tokens",
        "To show that quality filtering adds little on web data",
        "To avoid adding a classifier's biases to the data",
        "To keep the mix of domains close to The Pile's"
      ],
      "answer": 2,
      "explain": "The authors wanted to avoid the undesirable biases an ML filter brings in. They did filter hard with rules; their claim was that well-filtered web data can match curated corpora."
    },
    {
      "id": 14,
      "section": "Corpora",
      "q": "A pipeline hashes each paragraph to several positions in a bit array and drops the paragraph if every position is already set. Which corpus was deduplicated this way?",
      "options": [
        "RefinedWeb",
        "FineWeb",
        "Dolma",
        "C4"
      ],
      "answer": 2,
      "explain": "This is a Bloom filter, which Dolma uses. FineWeb and RefinedWeb use MinHash for near-duplicates, and C4 removes repeated three-sentence spans."
    },
    {
      "id": 15,
      "section": "Corpora",
      "q": "C4 has about 156B tokens and FineWeb about 15T. How much larger is FineWeb, and what mostly explains the gap?",
      "options": [
        "About 10×, from using 96 crawl snapshots instead of one",
        "About 100×, from using 96 crawl snapshots instead of one",
        "About 10×, from keeping most pages that C4's rules drop",
        "About 100×, from keeping most pages that C4's rules drop"
      ],
      "answer": 1,
      "explain": "15T / 156B is about 96, so FineWeb averages about 156B tokens per snapshot, the same yield as C4. The growth comes from covering more crawls, not from looser filtering."
    },
    {
      "id": 16,
      "section": "Curation",
      "q": "Llama 3's report covers the architecture in detail but does not name its data sources. Which two reasons does the lecture give for this kind of silence?",
      "options": [
        "Privacy law and dataset license terms",
        "Copyright liability and privacy law",
        "Competition and dataset license terms",
        "Competition and copyright liability"
      ],
      "answer": 3,
      "explain": "Data is what sets models apart, so labs protect it, and naming sources invites copyright suits. Privacy is a real concern with web data, but it is not one of the two reasons given."
    }
  ]
});
