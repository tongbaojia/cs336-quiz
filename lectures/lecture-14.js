/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 14,
  "estMinutes": 22,
  "topics": [
    "text extraction",
    "filtering",
    "deduplication",
    "MinHash / LSH",
    "data mixing",
    "synthetic data"
  ],
  "overview": "Lecture 13 asked <em>where</em> training data comes from. This one follows a crawl through the pipeline that turns it into tokens: <strong>transformation</strong> (HTML and PDF to text), <strong>filtering</strong> (keep what looks like a small target set), <strong>deduplication</strong> (hashing that finds near-copies in linear time) and <strong>mixing</strong> (how often to sample each source without rereading the small ones). It ends with <strong>synthetic post-training data</strong>, where environments, tasks and a teacher model replace the crawl.",
  "sections": [
    {
      "id": "transformation",
      "title": "Getting text out of HTML and PDF",
      "blocks": [
        {
          "p": "Raw data does not arrive as text. A crawl is HTML with some PDFs, and a GitHub dump is directories of files. A language model needs one sequence of tokens, so something has to flatten a page that was laid out in two dimensions."
        },
        {
          "h": "HTML"
        },
        {
          "p": "An extractor drops the boilerplate (navigation, ads, footers) and keeps the main content. The step is lossy. Whether a menu counts as content is a judgment call, a simple table can become Markdown, and a nested table has no good linear form. The usual tools (<code>trafilatura</code>, <code>resiliparse</code>, <code>jusText</code>, <code>lynx</code>) are <strong>rule-based</strong> because rules are fast enough to run on every page of a crawl."
        },
        {
          "p": "The choice shows up in the model. DCLM ran three extractors on the same crawl and trained the same 1.4B-parameter model on each output. Scores are averages over a suite of tasks, so higher is better: <strong>CORE</strong> has the 22 least noisy tasks, <strong>EXTENDED</strong> has all 53."
        },
        {
          "table": {
            "head": [
              "Extractor",
              "CORE",
              "EXTENDED",
              "Speed per CPU core"
            ],
            "rows": [
              [
                "<code>resiliparse</code>",
                "24.1",
                "13.4",
                "4.55 MB/s"
              ],
              [
                "<code>trafilatura</code>",
                "24.5",
                "12.5",
                "0.56 MB/s"
              ],
              [
                "Common Crawl's own text (WET files)",
                "20.7",
                "12.2",
                "already extracted"
              ]
            ]
          }
        },
        {
          "p": "Common Crawl's own text keeps menus and other page furniture, and it scores lowest on both suites. The other two are close, so DCLM took <code>resiliparse</code>, which is 8 times faster."
        },
        {
          "h": "PDF"
        },
        {
          "p": "A PDF is a list of drawing commands: put this glyph at these coordinates. Nothing in it says \"heading\" or \"table cell\". The effort still pays, because PDFs hold papers, reports and government documents that never appear as web pages. <strong>FinePDFs</strong> (Hugging Face, 2025) got more than 3T tokens out of files that make up only about 0.6% of Common Crawl. The work has three steps:"
        },
        {
          "list": [
            "<strong>Refetch.</strong> Common Crawl cut files off at 1 MB (5 MB since 2025). In one 2023 crawl that truncated about 2% of the HTML pages and 25.6% of the PDFs, and a truncated PDF usually cannot be opened. Of 303M candidates to refetch, 162M could still be downloaded and 137M were really PDFs.",
            "<strong>Route.</strong> A small XGBoost classifier predicts whether a file is a scan. Scans go to <strong>RolmOCR</strong>, a vision-language model that reads about 5 pages per second on an H100. Files with embedded text go to <strong>Docling</strong>, which runs on CPUs at 1.4 seconds per page after quantization.",
            "<strong>Clean up.</strong> After boilerplate removal and language ID, cheap exact dedup removes about half of the files, so the expensive filter model sees half as many. Near-duplicate removal comes last."
          ],
          "ordered": true
        }
      ]
    },
    {
      "id": "filtering-framework",
      "title": "Filtering is one problem in three disguises",
      "blocks": [
        {
          "p": "Language identification, quality filtering and toxicity filtering are the same task. Given a small <strong>target</strong> set \\(T\\) that shows what you want and a huge <strong>raw</strong> set \\(R\\), find the subset \\(T' \\subseteq R\\) that looks like \\(T\\). The algorithm has to do two things:"
        },
        {
          "list": [
            "<strong>Generalize.</strong> You already have \\(T\\). The point of \\(T'\\) is to be much bigger and more varied.",
            "<strong>Be extremely fast.</strong> It scores all of \\(R\\), which can be on the order of 100T tokens. A filter that costs as much per token as the model you are training would eat the training budget."
          ]
        },
        {
          "p": "The recipe has two steps. Fit a model on \\(T\\) and \\(R\\) and derive a score from it, then keep documents according to that score, with a hard threshold or at random with a probability that rises with the score. Four kinds of scorer are in use. Each was added to catch what the one before it missed:"
        },
        {
          "table": {
            "head": [
              "Scorer",
              "How it works",
              "Good at",
              "Weak at"
            ],
            "rows": [
              [
                "<strong>Hand-written rules</strong> (C4, Gopher)",
                "blocklists, punctuation, line length",
                "free, transparent, no training data",
                "brittle: C4 drops any page with a <code>{</code>, and so most code"
              ],
              [
                "<strong>KenLM</strong> (CCNet)",
                "n-gram model of \\(T\\), scores \\(p_T(x)\\)",
                "needs only examples of what you want",
                "sees a few words at a time; can like repetitive text"
              ],
              [
                "<strong>fastText</strong> (DCLM)",
                "linear classifier, scores \\(p(T \\mid x)\\)",
                "separates two styles well, still runs on CPUs",
                "needs negatives from \\(R\\); copies the bias of its positives"
              ],
              [
                "<strong>Labels from a strong LLM</strong> (FineWeb-Edu)",
                "the LLM rates a sample, a small classifier learns the ratings",
                "you describe quality in words; no \\(T\\) needed",
                "inherits the LLM's taste; costs more to build"
              ]
            ]
          }
        },
        {
          "p": "Pipelines stack them as a <strong>funnel</strong>. Cheap steps go first, so the slower model scores fewer pages. DCLM applies rules, then dedup, then fastText."
        },
        {
          "callout": "How hard you filter depends on your compute. With unlimited compute and a giant model you could train on nearly everything. Everyone else spends a limited number of FLOPs, and filtering decides which tokens get them. DCLM keeps about 10% of its pool.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "classifiers",
      "title": "KenLM, fastText and labels from a stronger model",
      "blocks": [
        {
          "h": "KenLM: how surprised is a model of the target?"
        },
        {
          "p": "An n-gram model is counting plus division:"
        },
        {
          "math": "p(\\text{in} \\mid \\text{the cat}) = \\frac{\\mathrm{count}(\\text{the cat in})}{\\mathrm{count}(\\text{the cat})}"
        },
        {
          "p": "Most long n-grams never occur in training, so KenLM uses Kneser-Ney smoothing, which falls back on shorter n-grams. Longer documents always have lower probability, so the score is <strong>perplexity</strong>, which divides by the number of tokens:"
        },
        {
          "math": "\\mathrm{perplexity}(x) = \\exp\\!\\left(-\\frac{\\ln p(x)}{N_{\\text{tok}}}\\right)"
        },
        {
          "p": "A 100-token page with \\(\\ln p(x) = -500\\) has perplexity \\(e^{5} \\approx 148\\): at each token the model was about as unsure as if it were choosing among 148 equally likely words. Low perplexity means \"reads like \\(T\\)\". One trap: <code>kenlm</code>'s <code>score()</code> returns \\(\\log_{10} p\\), so compute <code>10 ** (-score / n)</code>."
        },
        {
          "h": "fastText: a linear classifier on averaged embeddings"
        },
        {
          "p": "fastText looks up a vector for each word, averages them and applies one linear layer. Pairs of words such as \"not good\" are added as extra features. There are too many pairs to store, so each is hashed into a table of about 10M bins; some unrelated pairs share a bin, and training tolerates the noise. It is a poor language model, but it only has to <em>separate</em> \\(T\\) from \\(R\\), and it does that on CPUs."
        },
        {
          "h": "Where the target set comes from"
        },
        {
          "p": "There are two ways to say what good looks like. You can name an existing dataset, such as Wikipedia. Or you can write a prompt: a strong language model judges a small sample of \\(R\\), its verdicts become labels, and a cheap classifier trained on them covers the rest. In <strong>phi-1</strong> (2023), GPT-4 rated about 100K samples of Python code for \"educational value for a student whose goal is to learn basic coding concepts\", and a random forest extended the ratings to the whole set."
        },
        {
          "table": {
            "head": [
              "phi-1's 350M model trained on",
              "Steps",
              "HumanEval"
            ],
            "rows": [
              [
                "Python from The Stack, unfiltered",
                "96K",
                "12.19%"
              ],
              [
                "the filtered subset",
                "36K",
                "17.68%"
              ]
            ]
          }
        },
        {
          "p": "The filtered data gave a better model in about a third of the steps. <strong>FineWeb-Edu</strong> (2024) applied the same idea to the web: Llama-3-70B scored 460K pages from 0 to 5, a small classifier learned to imitate it, and pages scoring 3 or more were kept."
        }
      ]
    },
    {
      "id": "filtering-applications",
      "title": "Filters in use, and why no cutoff is best",
      "blocks": [
        {
          "table": {
            "head": [
              "Filter",
              "Tool",
              "Positives",
              "Keep rule"
            ],
            "rows": [
              [
                "Language ID (Dolma)",
                "fastText, 176 languages",
                "Wikipedia, Tatoeba, SETimes",
                "\\(p(\\text{English}) \\ge 0.5\\)"
              ],
              [
                "Math (OpenWebMath)",
                "rules, KenLM, fastText",
                "ProofPile for the KenLM",
                "perplexity < 15,000, then a threshold"
              ],
              [
                "Quality (GPT-3)",
                "linear classifier",
                "Wikipedia, WebText2, Books1, Books2",
                "at random, by score"
              ],
              [
                "Quality (LLaMA)",
                "linear classifier",
                "pages <em>referenced</em> by Wikipedia",
                "classified positive"
              ],
              [
                "Quality (DCLM)",
                "fastText",
                "OpenHermes-2.5 and ELI5",
                "top 10% or so"
              ],
              [
                "Toxicity (Dolma)",
                "fastText",
                "Wikipedia talk-page comments that people labeled as toxic (Jigsaw)",
                "remove flagged sentences"
              ]
            ]
          }
        },
        {
          "p": "<strong>Language ID</strong> is close to solved for long text. It still fails on short text, dialects, similar languages (Malay and Indonesian) and <strong>code-switching</strong>, where one sentence mixes two languages and the label itself is ill-defined."
        },
        {
          "p": "<strong>OpenWebMath</strong> stacks filters from cheap to careful: rules that look for math markup, a KenLM trained on math text (ProofPile), then a fastText classifier. The classifier's threshold is 0.17 for a page with math markup and 0.8 for one without, because a page that already shows evidence of math needs less convincing. The result is 14.7B tokens. At math, 1.4B-parameter models trained on it beat models trained on 20 times as much general text."
        },
        {
          "p": "<strong>GPT-3</strong> draws a random number for each document, so a low score lowers the odds without closing the door:"
        },
        {
          "code": "def keep_document(score):          # score = classifier P(high quality | doc)\n    return np.random.pareto(9) > 1 - score\n\n# P(keep) = (2 - score) ** -9:  score 1.0 -> 1.00,  0.9 -> 0.42,  0.5 -> 0.026,  0.0 -> 0.002",
          "lang": "python"
        },
        {
          "callout": "A quality classifier has no idea of quality. It learns to tell its positives from its negatives, so the positive set <strong>is</strong> the definition. LLaMA picked pages that Wikipedia cites, DCLM picked instruction-style answers, and each filter passes on the blind spots of its choice.",
          "kind": "insight"
        },
        {
          "h": "The right cutoff depends on how long you train"
        },
        {
          "p": "A classifier gives scores, and no score is the right place to cut in general. The lecture shows a preliminary experiment with a 157M-parameter model and a pool of only 100 crawl files (WARCs). Trained on the DCLM-filtered part, the loss falls fast. But that part is small. After about four passes over it the loss turns around and climbs, which is overfitting. Trained on all the extracted text, the loss starts out much worse, keeps falling, and finishes <em>lower</em> than the filtered run ever got."
        },
        {
          "p": "Suppose the full pool has 100B tokens and the filter keeps 10B. A 10B-token run reads the filtered pool once, so strict filtering wins. A 200B-token run would read it 20 times, or the full pool twice. The longer you train, the more lower-quality text you should let in."
        },
        {
          "callout": "A threshold tuned in a short experiment will usually be too strict for the final run. Nemotron-CC makes this point about FineWeb-Edu and DCLM, which discard about 90% of their input.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "why-dedup",
      "title": "Deduplication: why, and the design space",
      "blocks": [
        {
          "p": "The web is full of copies. <strong>Exact duplicates</strong> come from mirror sites and GitHub forks. <strong>Near-duplicates</strong> differ by a few tokens: licenses and terms of service, pages filled in from a template (the same travel ad with \"Canada\" swapped for \"USA\"), or a copy-paste that lost its commas. One 61-word blurb for wedding designs appears <strong>61,036 times</strong> in C4."
        },
        {
          "p": "Lee et al. (2021) measured what removing them does:"
        },
        {
          "list": [
            "<strong>Less wasted compute.</strong> The model reaches the same or better accuracy in fewer steps.",
            "<strong>Less memorization.</strong> Repeated strings come back verbatim, a copyright and privacy risk. Models trained on deduplicated data emitted about 10 times less memorized text.",
            "<strong>Less leakage.</strong> In C4, 4.6% of the validation documents had a near-duplicate in the training set, which flatters the evaluation."
          ]
        },
        {
          "p": "Every method answers three questions:"
        },
        {
          "list": [
            "<strong>What is an item?</strong> A sentence, a paragraph or a document.",
            "<strong>What counts as a match?</strong> Exact equality, one shared piece, or a large fraction of shared pieces.",
            "<strong>What happens then?</strong> Remove all copies, or all but one."
          ],
          "ordered": true
        },
        {
          "p": "Filtering looks at one document at a time. Dedup compares documents with <em>each other</em>, and a billion documents make about \\(5 \\times 10^{17}\\) pairs. Everything below avoids the pairs with <strong>hashing</strong>, so the work grows linearly. It also runs across sources, since the same page can sit in two crawls and a curated set."
        }
      ]
    },
    {
      "id": "exact-and-bloom",
      "title": "Exact dedup and Bloom filters",
      "blocks": [
        {
          "p": "Hash each item, group by the hash value, and keep one item per group. The hash can be a fast one such as MurmurHash. SHA-256 makes collisions practically impossible to find, which matters for security, but it is slower, and here a rare collision costs one document."
        },
        {
          "code": "items = ['Hello!', 'hello', 'hello there', 'hello', 'hi', 'bye']\ngroups = itertools.groupby(sorted(items, key=mmh3.hash), key=mmh3.hash)\ndeduped = [next(g) for _, g in groups]   # 5 items left: 'hello' appears once, 'Hello!' stays",
          "lang": "python"
        },
        {
          "p": "Sorting and grouping by key is what MapReduce does, so this scales to any number of machines. It is precise and easy to reason about, and it misses every near-duplicate: <code>'Hello!'</code> survives next to <code>'hello'</code>."
        },
        {
          "callout": "The size of the item matters. C4 removes repeated <strong>three-sentence spans</strong>, which finds copied passages inside otherwise different pages. It can also cut a hole in the middle of an article that then stops making sense. Whole-document matching never does that, but it misses the passages.",
          "kind": "pitfall"
        },
        {
          "h": "Bloom filters: remember what you have seen in a few bits"
        },
        {
          "p": "If documents arrive as a stream, you need to ask \"have I seen this one?\" without storing them all. A <strong>Bloom filter</strong> is an array of \\(m\\) bits and \\(k\\) hash functions. Inserting an item sets its \\(k\\) bits; a query says \"seen\" if all \\(k\\) are set. A \"no\" is always right. A \"yes\" can be wrong, because other items may have set those bits. After \\(n\\) inserts the false-positive rate is"
        },
        {
          "math": "f \\approx \\left(1 - e^{-kn/m}\\right)^{k}, \\qquad k^{\\star} = \\frac{m}{n}\\,\\ln 2"
        },
        {
          "p": "At \\(k^{\\star}\\) half of the bits are set and \\(f \\approx 2^{-k^{\\star}}\\). More hashes than that fill the array and make things worse. Each factor of 10 in \\(f\\) costs about 4.8 more bits per item, whatever the item's size. Dolma removes repeated paragraphs at \\(f = 10^{-6}\\), which takes 20 hashes and 29 bits per paragraph. For 30B paragraphs that is about 108 GB, small enough for the RAM of one server."
        },
        {
          "chart": "bloom"
        }
      ]
    },
    {
      "id": "minhash-lsh",
      "title": "Near-duplicates: Jaccard, MinHash, LSH",
      "blocks": [
        {
          "p": "Turn each document into a set, usually of its word n-grams (\"shingles\"), and measure the overlap with <strong>Jaccard similarity</strong>:"
        },
        {
          "math": "J(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}"
        },
        {
          "p": "For \\(A = \\{1,2,3,4\\}\\) and \\(B = \\{1,2,3,5\\}\\), three items out of five are shared, so \\(J = 0.6\\). Call two documents near-duplicates if \\(J\\) is above a threshold. The hard part is finding those pairs without comparing all pairs."
        },
        {
          "h": "MinHash: a hash that should collide"
        },
        {
          "p": "A normal hash is built to send different inputs to different values. A <strong>MinHash</strong> collides more often the more similar two sets are. Hash every item in the set with a random hash function and keep the smallest value:"
        },
        {
          "math": "\\Pr[\\,h(A) = h(B)\\,] = J(A, B)"
        },
        {
          "p": "The reason is short. A random hash puts the items 1 to 5 into a random order, and \\(h(A)\\) is the first item in that order that belongs to \\(A\\). Each of the five items is equally likely to come first overall. If it is 1, 2 or 3, it is the first item of both sets and the hashes agree. If it is 4 or 5, only one set has it and they differ. That is 3 chances in 5. Repeat with 100 hash functions, and the share that agree estimates \\(J\\)."
        },
        {
          "h": "LSH: from a probability to a threshold"
        },
        {
          "p": "One MinHash is a noisy test: a pair at \\(J = 0.6\\) collides 60% of the time and a pair at 0.3 still 30%. <strong>Locality-sensitive hashing</strong> sharpens it. Compute \\(n = b \\cdot r\\) MinHashes, cut them into \\(b\\) <strong>bands</strong> of \\(r\\) <strong>rows</strong>, and compare two documents only if <em>some</em> band matches in <em>all</em> of its rows."
        },
        {
          "anim": "minhash"
        },
        {
          "p": "At similarity \\(s\\) a band matches with probability \\(s^r\\), so at least one of \\(b\\) bands matches with probability"
        },
        {
          "math": "P_{\\text{collide}}(s) = 1 - (1 - s^{r})^{b}"
        },
        {
          "table": {
            "head": [
              "Bands × rows",
              "s = 0.7",
              "s = 0.8",
              "s = 0.9",
              "Threshold \\((1/b)^{1/r}\\)"
            ],
            "rows": [
              [
                "10 × 10",
                "25%",
                "68%",
                "99%",
                "0.79"
              ],
              [
                "10 × 20",
                "0.8%",
                "11%",
                "73%",
                "0.89"
              ],
              [
                "20 × 20",
                "1.6%",
                "21%",
                "93%",
                "0.86"
              ]
            ]
          }
        },
        {
          "p": "More rows make a match harder: the curve moves right and gets steeper. More bands give more chances: it moves left. The step sits near \\(s^{\\star} = (1/b)^{1/r}\\), where a pair is caught with probability \\(1 - (1 - 1/b)^b\\), about \\(1 - 1/e \\approx 63\\%\\)."
        },
        {
          "chart": "lsh"
        },
        {
          "p": "Real settings use more hashes, because more hashes make the step sharper. Lee et al. used 9,000 per document, in 450 bands of 20 rows (their paper swaps the letters \\(b\\) and \\(r\\)). The threshold is 0.74: a pair at 0.8 is caught 99.5% of the time and a pair at 0.5 only 0.04%. FineWeb gets by with 112 hashes, in 14 bands of 8. FinePDFs uses 320, in 32 bands of 10, because PDFs are longer. Both thresholds are close to 0.7."
        },
        {
          "p": "MinHash compares whole documents, so it misses a long passage copied into otherwise different ones. For that, Lee et al. build a <strong>suffix array</strong>, a sorted index of every position in the corpus, and remove each exact repeat of at least 50 tokens. Every method leaves something for another to catch:"
        },
        {
          "table": {
            "head": [
              "Method",
              "Catches",
              "Misses"
            ],
            "rows": [
              [
                "<strong>Exact hash</strong>, group by",
                "identical items",
                "any edit, even one comma"
              ],
              [
                "<strong>Bloom filter</strong>",
                "identical items in a stream, in a few bytes each",
                "any edit; now and then it drops a new item"
              ],
              [
                "<strong>MinHash + LSH</strong>",
                "documents that are similar as a whole",
                "passages copied into different documents"
              ],
              [
                "<strong>Suffix array</strong>",
                "exact repeats of 50 tokens or more, anywhere",
                "reworded passages; needs a large index"
              ]
            ]
          }
        }
      ]
    },
    {
      "id": "mixing",
      "title": "Data mixing: which source, how often",
      "blocks": [
        {
          "p": "Filtering and dedup leave a set of <em>sources</em>: web text, code, papers, books, Wikipedia. Training samples them with probabilities \\(p(s)\\), so that every batch is a mixture. What should \\(p\\) be? The simple answers are intuition (common), uniform over the sources, or proportional to size. In between sits <strong>temperature sampling</strong>, which weights a source of \\(N_s\\) tokens by a power of its size, from uniform (\\(\\tau = \\infty\\)) to proportional (\\(\\tau = 1\\)):"
        },
        {
          "math": "p(s) = \\frac{N_s^{1/\\tau}}{\\sum_{s'} N_{s'}^{1/\\tau}}"
        },
        {
          "p": "Better sources should get more weight, within limits. Literature is no substitute for code, however good it is. And every source is <strong>finite</strong>."
        },
        {
          "h": "Weights hide epochs"
        },
        {
          "p": "Take 10T tokens of low-quality text, 10B tokens of high-quality text, a 50/50 mixture and a run of 1T tokens. How often does the run read each source?"
        },
        {
          "math": "\\text{epochs}(s) = \\frac{p(s)\\,T_{\\text{train}}}{N_s}: \\qquad \\text{low} = \\frac{0.5 \\times 1\\text{T}}{10\\text{T}} = 0.05, \\qquad \\text{high} = \\frac{0.5 \\times 1\\text{T}}{10\\text{B}} = 50"
        },
        {
          "p": "An innocent-looking 50% means reading the good source 50 times. At best that wastes compute; at worst the model overfits. <strong>UniMax</strong> splits the tokens evenly but caps every source at \\(C\\) epochs, so \\(p(s)\\,T_{\\text{train}}/N_s \\le C\\), and passes what the cap frees to the larger sources. Take \\(C = 4\\), since up to about four passes repeated text is nearly as good as new text (Lecture 11). The high-quality source then gets 40B tokens, 4% of the run."
        },
        {
          "chart": "mixing"
        },
        {
          "h": "Regression-based mixing"
        },
        {
          "p": "An even split with a cap knows nothing about quality. <strong>RegMix</strong> and <strong>Olmix</strong> measure it, in the spirit of scaling laws:"
        },
        {
          "list": [
            "Sample many mixtures, for example from a Dirichlet distribution, and train a small proxy model on each.",
            "Fit a regression from mixture weights to eval loss: linear, log-linear or boosted trees.",
            "Find the mixture with the lowest predicted loss and train the large model on it."
          ],
          "ordered": true
        },
        {
          "p": "RegMix reports 512 proxies of 1M parameters, trained on 1B tokens each, for about 2% of the FLOPs of one 1B-parameter run. Olmix, built for OLMo 3, found 1M too small to be trusted: its ranking of mixtures correlated 0.73 with that of 1B models, against 0.90 for 30M proxies. It recommends at least \\(3(m+1)\\) proxy runs for \\(m\\) sources, so 50 sources need about 150."
        },
        {
          "p": "Three things can go wrong. The mixture fits whatever you evaluate, so a suite full of coding tests will ask for more code. The optimizer moves toward extreme mixtures, where few proxies were trained and the regression is least reliable. And the best mixture for a small run may not be the best for a large one."
        },
        {
          "h": "Simulated epoching"
        },
        {
          "p": "Part of that last problem can be fixed. A 10B-token proxy with 90% high-quality data reads the 10B source 0.9 times and looks great. The 1T-token run with the same weights reads it 90 times, and the proxy could not warn you. One fix is to cap epochs when you optimize the weights, as Olmix does. The other is <strong>simulated epoching</strong>: shrink every pool by the same factor as the run."
        },
        {
          "p": "Here the factor is 10B / 1T = 1/100, so the pools become 100B and 100M. Now a proxy at 90% also reads the good source 90 times, its loss shows the damage, and the search settles on something more balanced, say 70% low and 30% high."
        },
        {
          "anim": "rereads"
        },
        {
          "callout": "<strong>Make the small scale look like the large scale.</strong> The same principle is behind μP, which rescales hyperparameters so that they transfer to larger models. The risk here is that a small source shrinks to almost nothing, and the proxy can no longer judge it.",
          "kind": "key"
        },
        {
          "p": "Sources do not have to be given in advance. A single crawl can be split by topic and by quality score, and each cell of that grid becomes a source with its own weight. The Nemotron and OLMo teams do this."
        },
        {
          "table": {
            "head": [
              "Mixing rule",
              "Good at",
              "Weak at"
            ],
            "rows": [
              [
                "<strong>By size, evenly, or temperature</strong>",
                "simple, no extra runs",
                "ignores quality; flat weights reread small sources"
              ],
              [
                "<strong>UniMax</strong>",
                "no source is read too often",
                "treats all sources as equally good"
              ],
              [
                "<strong>RegMix, Olmix</strong>",
                "measures what each source is worth",
                "needs many proxy runs; fits the evals you chose; needs epoch caps or shrunken pools"
              ]
            ]
          }
        }
      ]
    },
    {
      "id": "synthetic-data",
      "title": "Post-training data: environments, tasks, teachers",
      "blocks": [
        {
          "p": "Pretraining data is mostly task-agnostic. Post-training data looks like the tasks you will evaluate. The web rarely shows someone reasoning through a problem step by step or an agent working in a terminal, and paying people to write millions of examples is slow and expensive. So in open models most of this data is now <strong>synthetic</strong>. The recipe has three parts: a set of <strong>environments</strong>, a set of <strong>tasks</strong> or prompts in them, and <strong>responses</strong> from a strong model, the <strong>teacher</strong>."
        },
        {
          "h": "Reasoning: OpenThoughts"
        },
        {
          "p": "For math, science and puzzle-style code the environment is trivial and the questions are easy to find. <strong>OpenThoughts3</strong> has 1.2M examples. Its value lies in the experiments behind it, which changed one step of the recipe at a time:"
        },
        {
          "list": [
            "<strong>A few good sources beat many.</strong> For code questions, the best two sources beat a mix of 16 by about 5 points, averaged over the benchmarks.",
            "<strong>Filter questions, not answers.</strong> Keeping the questions that a language model rated hard, or answered at length, helped. No filter on the answers beat keeping them all.",
            "<strong>Sample more answers.</strong> 16 answers per question are a cheap way to grow the set, so 1.2M examples come from about 75K questions.",
            "<strong>A better model can be a worse teacher.</strong> <strong>DeepSeek-R1</strong> scores higher than <strong>QwQ-32B</strong> on several benchmarks, yet students taught by QwQ-32B did about 2 points better. The paper does not explain why, so the safe habit is to train a small student on each candidate and compare."
          ]
        },
        {
          "callout": "Copying one teacher is cheap, and the student also picks up its habits, its mistakes and its length. If the answers are not checked, some of them are wrong.",
          "kind": "pitfall"
        },
        {
          "h": "Software engineering: the environment is the bottleneck"
        },
        {
          "p": "An agent that fixes issues in a repository must install it, run it and test it. Most repositories do not build out of the box, least of all at an old commit, and thousands of Docker images are painful to maintain. Recent datasets differ mainly in how they deal with that:"
        },
        {
          "table": {
            "head": [
              "Dataset",
              "Tasks",
              "Environment",
              "Size"
            ],
            "rows": [
              [
                "SWE-smith",
                "synthetic: inject bugs, keep those that break a test",
                "128 repositories made to run by an agent",
                "50K tasks"
              ],
              [
                "SWE-rebench",
                "real: about 450K GitHub pull requests, filtered",
                "a language model writes the install steps",
                "21K tasks, 3.4K repositories"
              ],
              [
                "SWE-Zero",
                "real: pull requests",
                "none: read and edit only",
                "300K trajectories, 150K pull requests"
              ],
              [
                "SWE-ZERO-12M",
                "real: SWE-rebench-V2 pull requests",
                "none",
                "12M trajectories, 123K pull requests"
              ]
            ]
          }
        },
        {
          "p": "<strong>SWE-Zero</strong> starts from an observation: strong models solve many issues without running anything. On SWE-bench Verified, MiniMax-M2.5 resolves 80.2% with execution and 69.5% without. So the agent gets a generic sandbox and instructions to use only tools like <code>grep</code> and <code>sed</code>. The teacher, Qwen3-Coder-480B, sometimes tried to run code anyway, and dropping those attempts cost 35% of the trajectories. Later commits were deleted from each repository, or the agent could find the real fix in the git history."
        },
        {
          "p": "The two kinds of data work best in sequence. A 32B model is first trained on the 300K trajectories without execution, then on 13K with it (<strong>SWE-Hero</strong>):"
        },
        {
          "table": {
            "head": [
              "Fine-tuning data",
              "SWE-bench Verified"
            ],
            "rows": [
              [
                "SWE-Hero only",
                "55.7%"
              ],
              [
                "SWE-Zero only",
                "57.5%"
              ],
              [
                "SWE-Zero, then SWE-Hero",
                "62.2%"
              ]
            ]
          }
        },
        {
          "p": "Without environments, scale becomes a matter of sampling. SWE-ZERO-12M runs a 1.7B-parameter model 100 times on each of 123K pull requests, most of which nobody could build. Nothing was tested, so the authors offer it as mid-training data that teaches tool use and leave correctness to later stages."
        },
        {
          "callout": "Real tasks with working tests are the most trustworthy data and the hardest to build. Injecting bugs gets many tasks out of each working repository, but the bugs are artificial. Dropping execution opens up far more repositories, but nobody has checked the results. SWE-Zero followed by SWE-Hero uses much of the cheap kind, then a little of the expensive kind.",
          "kind": "insight"
        }
      ]
    }
  ],
  "takeaways": [
    "Extraction is part of the model: HTML-to-text rules lose information and change downstream accuracy. PDFs are 0.6% of Common Crawl and still gave FinePDFs over 3T tokens, after refetching, routing and OCR.",
    "Language ID, quality and toxicity filters all ask which part of \\(R\\) looks like a small target \\(T\\). KenLM scores \\(p_T(x)\\), fastText scores \\(p(T \\mid x)\\), and both must be far cheaper than training.",
    "The positive set defines quality. It can be a dataset you like, or a sample rated by a strong model and extended to the whole pool by a cheap classifier (phi-1, FineWeb-Edu).",
    "No cutoff is best at every scale. Strict filtering wins short runs; long runs would reread the small filtered pool, so they need more, lower-quality text.",
    "Dedup saves compute, cuts memorization about 10-fold and reduces train–test leakage. Hashing makes it linear: group by hash for exact copies, a Bloom filter for streams.",
    "MinHash agrees with probability \\(J(A,B)\\). LSH with \\(b\\) bands of \\(r\\) rows flags a pair with probability \\(1 - (1 - s^r)^b\\), a step near \\((1/b)^{1/r}\\).",
    "A mixture weight hides \\(p(s)\\,T_{\\text{train}}/N_s\\) epochs. Cap them (UniMax), and shrink the pools along with the run (simulated epoching) when small proxy runs choose the weights (RegMix, Olmix).",
    "Synthetic data needs environments, tasks and a teacher. The best model is not always the best teacher. For software agents the environments are the bottleneck, which SWE-Zero avoids by never executing."
  ],
  "references": [
    {
      "label": "CS336 Lecture 14 trace (Percy Liang)",
      "url": "https://cs336.stanford.edu/lectures/?trace=lecture_14"
    },
    {
      "label": "Li et al. 2024 — DataComp-LM (DCLM: extractors and quality filter)",
      "url": "https://arxiv.org/abs/2406.11794"
    },
    {
      "label": "Hugging Face 2025 — FinePDFs",
      "url": "https://huggingface.co/spaces/HuggingFaceFW/FinePDFsBlog"
    },
    {
      "label": "Joulin et al. 2017 — fastText (bag of tricks)",
      "url": "https://arxiv.org/abs/1607.01759"
    },
    {
      "label": "Paster et al. 2023 — OpenWebMath",
      "url": "https://arxiv.org/abs/2310.06786"
    },
    {
      "label": "Gunasekar et al. 2023 — phi-1 (Textbooks Are All You Need)",
      "url": "https://arxiv.org/abs/2306.11644"
    },
    {
      "label": "Soldaini et al. 2024 — Dolma (language ID, toxicity, Bloom filters)",
      "url": "https://arxiv.org/abs/2402.00159"
    },
    {
      "label": "Lee et al. 2021 — Deduplicating Training Data Makes LMs Better",
      "url": "https://arxiv.org/abs/2107.06499"
    },
    {
      "label": "Leskovec, Rajaraman, Ullman — Mining of Massive Datasets, ch. 3 (MinHash/LSH)",
      "url": "http://www.mmds.org/"
    },
    {
      "label": "Chung et al. 2023 — UniMax (temperature sampling, epoch caps)",
      "url": "https://arxiv.org/abs/2304.09151"
    },
    {
      "label": "Liu et al. 2024 — RegMix",
      "url": "https://arxiv.org/abs/2407.01492"
    },
    {
      "label": "Chen et al. 2026 — Olmix",
      "url": "https://arxiv.org/abs/2602.12237"
    },
    {
      "label": "Held et al. 2025 — UtiliMax (simulated epoching)",
      "url": "https://arxiv.org/abs/2501.11747"
    },
    {
      "label": "Guha et al. 2025 — OpenThoughts",
      "url": "https://arxiv.org/abs/2506.04178"
    },
    {
      "label": "Yang et al. 2025 — SWE-smith",
      "url": "https://arxiv.org/abs/2504.21798"
    },
    {
      "label": "Badertdinov et al. 2025 — SWE-rebench",
      "url": "https://arxiv.org/abs/2505.20411"
    },
    {
      "label": "Ludwig et al. 2026 — SWE-Zero to SWE-Hero",
      "url": "https://arxiv.org/abs/2604.01496"
    },
    {
      "label": "SWE-ZERO-12M-trajectories (dataset card)",
      "url": "https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Transformation",
      "q": "FinePDFs runs a small classifier on every PDF before extracting text. Which files does it send to the vision-language model?",
      "options": [
        "Files with no English text on any page",
        "Files that were cut off by the crawler",
        "Files that are scans of printed pages",
        "Files that look higher in quality"
      ],
      "answer": 2,
      "explain": "A scan has no embedded text, so a model such as RolmOCR has to read the image, about 5 pages per second on an H100. Files with embedded text go to Docling on cheap CPUs. Truncated files are refetched earlier."
    },
    {
      "id": 2,
      "section": "Framework",
      "q": "Language ID, quality filtering and toxicity filtering look like separate tasks. How does the lecture state them as one problem?",
      "options": [
        "Find the part of the raw data R that a language model predicts best",
        "Find the part of the target set T that also occurs in the raw data R",
        "Find the smallest part of the raw data R that covers all its domains",
        "Find the part of the raw data R that resembles a small target set T"
      ],
      "answer": 3,
      "explain": "Only the target set changes: English text, high-quality text, or labeled toxic text (which you then remove). The score must be cheap, because it runs on all of R, and must generalize beyond copies of T."
    },
    {
      "id": 3,
      "section": "Scorers",
      "q": "One filter scores pages by perplexity under a KenLM of T. Another uses a fastText classifier for T. What does only the second need for training?",
      "options": [
        "A sample of raw pages to serve as negatives",
        "A set of target pages to serve as positives",
        "A count of every word sequence in the target",
        "A tokenizer trained on the target language"
      ],
      "answer": 0,
      "explain": "fastText learns \\(p(T \\mid x)\\), so it must see what is <em>not</em> T, usually a random sample of the raw data. KenLM models \\(p_T(x)\\) from the target alone. Both need target pages."
    },
    {
      "id": 4,
      "section": "Filters in use",
      "q": "OpenWebMath keeps a page if its math classifier scores above 0.17 when the page has math markup, and above 0.8 when it has none. A page with LaTeX scores 0.3, and a plain page scores 0.6. Which is kept?",
      "options": [
        "Only the LaTeX page",
        "Only the plain page",
        "Both pages",
        "Neither page"
      ],
      "answer": 0,
      "explain": "Markup is already evidence of math, so the classifier needs less certainty: 0.3 clears 0.17. Without markup, 0.6 falls short of 0.8. The page with the lower score is the one that stays."
    },
    {
      "id": 5,
      "section": "Quality",
      "q": "You rebuild DCLM's quality filter but use arXiv papers as the positive examples instead of instruction-style Q&A. The negatives stay the same. How does the filtered web data change?",
      "options": [
        "It shifts toward pages that read like academic papers",
        "It stays about the same, since the negatives define low quality",
        "It stays about the same, since quality is a property of the page",
        "It shifts toward pages with low perplexity on Wikipedia"
      ],
      "answer": 0,
      "explain": "The classifier has no built-in idea of quality; it learns what separates the positives from the negatives. The negatives are ordinary web pages, so they say little about what \"good\" means. Choosing the positive set is therefore a policy decision."
    },
    {
      "id": 6,
      "section": "Quality",
      "q": "GPT-3 keeps a document when np.random.pareto(9) > 1 − score. Given \\(\\Pr[\\text{pareto}(9) > x] = (1+x)^{-9}\\), about how often is a document with score 0.9 kept?",
      "options": [
        "0.3% of the time",
        "42% of the time",
        "90% of the time",
        "100% of the time"
      ],
      "answer": 1,
      "explain": "Here x = 0.1, so the chance is \\(1.1^{-9} \\approx 0.42\\). Unlike a hard threshold, the rule drops some good documents and keeps a few poor ones, which preserves variety. Using x = 0.9 by mistake gives 0.3%."
    },
    {
      "id": 7,
      "section": "Scale",
      "q": "A strict filter leaves 20B tokens of a 200B pool, and it wins in a 20B-token experiment. The final run is 400B tokens. What should you expect to need?",
      "options": [
        "The same filter, since the best cutoff belongs to the classifier",
        "The same filter, since each pool would repeat equally often",
        "A stricter filter, since a longer run needs cleaner text",
        "A looser filter, since the strict pool would repeat 20 times"
      ],
      "answer": 3,
      "explain": "400B / 20B is 20 passes over the filtered text, against 2 over the full pool. In the lecture's experiment the filtered run was ahead early, then overfit, and the unfiltered run ended lower."
    },
    {
      "id": 8,
      "section": "Dedup",
      "q": "Lee et al. trained models on C4 with and without near-duplicates. What did deduplication do?",
      "options": [
        "Left memorized output unchanged, but training needed fewer steps",
        "Cut memorized output about 10×, but perplexity got clearly worse",
        "Cut memorized output about 10×, and perplexity got no worse",
        "Left memorized output unchanged, but perplexity improved"
      ],
      "answer": 2,
      "explain": "Repeated text is what models tend to copy, so removing it cuts verbatim output. Quality did not suffer: accuracy was the same or better, in fewer training steps."
    },
    {
      "id": 9,
      "section": "Dedup",
      "q": "C4 keeps one copy of each repeated three-sentence span. A long article quotes such a span in the middle, and another page's copy is the one kept. What happens to the article?",
      "options": [
        "It is dropped, because one of its spans is a duplicate",
        "It is kept whole, because the full pages are different",
        "It loses those three sentences and may stop making sense",
        "It loses the sentences only if most of the page matches"
      ],
      "answer": 2,
      "explain": "The unit of dedup is the span, so only those sentences are cut, which can leave a gap in the argument. Whole-document dedup would keep the article intact but miss the repeated passage."
    },
    {
      "id": 10,
      "section": "MinHash",
      "q": "A = {1, 2, 3, 4} and B = {3, 4, 5, 6}. You compute 300 independent MinHashes of each set. On about how many do you expect the two sets to agree?",
      "options": [
        "75",
        "100",
        "150",
        "200"
      ],
      "answer": 1,
      "explain": "Each MinHash agrees with probability equal to the Jaccard similarity, |{3, 4}| / |{1, ..., 6}| = 1/3, so about 100. Dividing the overlap by the size of one set gives 1/2 and the wrong answer of 150."
    },
    {
      "id": 11,
      "section": "LSH",
      "q": "MinHash LSH with 20 bands of 20 rows flags too many pairs whose similarity is only about 0.8. Which change makes such pairs less likely to be flagged?",
      "options": [
        "Use more bands, with the same number of rows in each",
        "Use more bands, with fewer rows in each",
        "Use the same number of bands, with fewer rows in each",
        "Use fewer bands, with more rows in each"
      ],
      "answer": 3,
      "explain": "A band matches only if all r rows agree, so more rows make a match harder; fewer bands give fewer chances. Going from 20×20 to 10×40 moves the threshold \\((1/b)^{1/r}\\) from 0.86 to 0.94."
    },
    {
      "id": 12,
      "section": "Mixing",
      "q": "You train on 500B tokens from two sources, one of 5B tokens and one of 2T. UniMax splits the run evenly but caps each source at 4 epochs. What share of training goes to the small source?",
      "options": [
        "1%",
        "4%",
        "10%",
        "50%"
      ],
      "answer": 1,
      "explain": "An even split would give it 250B tokens, or 50 epochs. The cap stops it at 4 × 5B = 20B, which is 4% of 500B, and the large source takes the other 480B, about a quarter of its tokens."
    },
    {
      "id": 13,
      "section": "Mixing",
      "q": "A RegMix regression predicts the loss of new random mixtures very well. Yet the mixture it picks as the best one disappoints when you train on it. What is the likeliest reason?",
      "options": [
        "It gives some weight to every one of the sources",
        "It lies where few of the proxy mixtures were sampled",
        "It was scored on evals that the proxies had also used",
        "It was found with a regression that is too accurate"
      ],
      "answer": 1,
      "explain": "Random mixtures come from the region the proxies cover. An optimizer heads for the extremes, where the fit has little data. Trusting the regression at its own minimizer is one of the method's two hopes; transfer to large scale is the other."
    },
    {
      "id": 14,
      "section": "Mixing",
      "q": "The final run is 2T tokens and each proxy run is 20B. One source has 50B tokens. With simulated epoching, how many of its tokens should the proxies draw from?",
      "options": [
        "500M",
        "5B",
        "20B",
        "50B"
      ],
      "answer": 0,
      "explain": "The run shrinks by 20B / 2T = 1/100, so every pool shrinks by 1/100 too, from 50B to 500M. Any weight then gives the same number of epochs in the proxy as in the final run."
    },
    {
      "id": 15,
      "section": "Synthetic data",
      "q": "You are building a reasoning dataset with a teacher model. Which plan matches what the OpenThoughts ablations favored?",
      "options": [
        "Many question sources, 16 answers each, all answers kept",
        "Many question sources, one answer each, answers filtered",
        "A few top question sources, 16 answers each, all answers kept",
        "A few top question sources, one answer each, answers filtered"
      ],
      "answer": 2,
      "explain": "For code, two strong sources beat a mix of 16, and sampling 16 answers per question grew the set usefully. Filtering answers sounds safer, but no answer filter beat keeping everything; filtering the <em>questions</em> is what helped."
    },
    {
      "id": 16,
      "section": "Synthetic data",
      "q": "SWE-Zero can use many GitHub pull requests that SWE-rebench has to throw away. Why?",
      "options": [
        "Its teacher repairs broken dependencies before it starts",
        "Its tasks are bugs that a language model has injected",
        "Its patches are checked against the merged pull request",
        "Its agents only read and edit, so nothing has to build"
      ],
      "answer": 3,
      "explain": "Most repositories fail to install, which rules them out if tests must run. SWE-Zero's agents only read and edit without executing, so any snapshot works, and its trajectories are left unchecked rather than verified against the merged pull request (injecting bugs is SWE-smith). The price is small for a strong model: MiniMax-M2.5 falls from 80.2% to 69.5% on SWE-bench Verified."
    }
  ]
});
