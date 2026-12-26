/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 14,
  "estMinutes": 21,
  "topics": [
    "filtering",
    "deduplication",
    "MinHash / LSH",
    "Bloom filters",
    "data mixing"
  ],
  "overview": "Lecture 13 surveyed <em>where</em> data originates; Lecture 14 covers the algorithms that turn raw web dumps into training tokens. Two core stages do the heavy lifting: <strong>filtering</strong> (language ID, quality, toxicity — all instances of selecting raw documents matching a small target distribution) and <strong>deduplication</strong> (exact and near-duplicate removal scaled to linear time via hashing, Bloom filters, and MinHash LSH). We close on <strong>data mixing</strong> — allocating domain weights without silently overfitting scarce sources.",
  "sections": [
    {
      "id": "filtering-framework",
      "title": "Filtering is one problem in three disguises",
      "blocks": [
        {
          "p": "Almost every filter is the same task: given a small <strong>target</strong> set \\(T\\) (what you want — say, Wikipedia-like text) and a huge <strong>raw</strong> set \\(R\\), find the subset \\(T' \\subseteq R\\) that looks like \\(T\\). Two desiderata pull against each other:"
        },
        {
          "list": [
            "<strong>Generalize</strong> from \\(T\\): you want \\(T'\\) broader than \\(T\\), not a memorized copy of it.",
            "<strong>Be extremely fast</strong>: the scorer runs over all of \\(R\\), which is enormous — so it must be a cheap proxy, not a transformer."
          ]
        },
        {
          "p": "The three classic implementations (KenLM, fastText, DSIR) differ <em>only</em> in the scoring function and the keep rule:"
        },
        {
          "table": {
            "head": [
              "Method",
              "Type",
              "Score(x)",
              "Keep rule"
            ],
            "rows": [
              [
                "KenLM",
                "generative model of \\(T\\)",
                "\\(p_T(x)\\)",
                "score ≥ threshold (stochastic)"
              ],
              [
                "fastText",
                "discriminative classifier",
                "\\(p(T \\mid x)\\)",
                "score ≥ threshold (stochastic)"
              ],
              [
                "DSIR",
                "importance resampling",
                "\\(p_T(x)/p_R(x)\\)",
                "resample ∝ score"
              ]
            ]
          }
        },
        {
          "math": "\\text{score}_{\\mathrm{DSIR}}(x) = \\frac{p_T(x)}{p_R(x)}"
        },
        {
          "callout": "The filter need not be a good language model — it must be a fast, cheap proxy that <em>separates</em> \\(T\\) from \\(R\\). That is exactly why a linear fastText or a 5-gram KenLM, not a 7B transformer, does the heavy lifting at web scale. Quality is bought with throughput here, not parameters.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "classifiers",
      "title": "The algorithmic building blocks",
      "blocks": [
        {
          "p": "Three reusable scorers underlie every filtering application below."
        },
        {
          "h": "KenLM: n-gram model + Kneser-Ney"
        },
        {
          "p": "Maximum-likelihood n-gram probabilities are just normalized counts; the problem is sparsity (most long n-grams have count 0), which Kneser-Ney smoothing fixes by backing off to lower orders. It is crude but blazing fast — count and normalize. Documents are scored by <strong>perplexity</strong>, normalized by length so short documents aren't favored."
        },
        {
          "math": "p(\\text{in} \\mid \\text{the cat}) = \\frac{\\mathrm{count}(\\text{the cat in})}{\\mathrm{count}(\\text{the cat})}"
        },
        {
          "math": "\\mathrm{perplexity}(x) = \\exp\\!\\left(-\\frac{\\ln p(x)}{N_{\\text{tok}}}\\right)"
        },
        {
          "code": "import math, kenlm\nmodel = kenlm.Model('en.arpa.bin')   # 5-gram KenLM trained on Wikipedia\n\ndef perplexity(content):\n    content = content.replace(',', ' ,').replace('.', ' .')   # crude tokenization\n    score = model.score(content)                  # log10 p(content); adds <s>, </s> itself\n    n = len(list(model.full_scores(content)))     # number of tokens, counting </s>\n    return 10 ** (-score / n)                     # base 10; same as model.perplexity(content)\n\n# Fluent Wikipedia-like text -> low perplexity; 'asdf asdf asdf' -> high",
          "lang": "python"
        },
        {
          "p": "<strong>CCNet</strong> applies exactly this. It scores each web page with a 5-gram KenLM trained on Wikipedia in the same language, then splits the pages of each language into three equal parts by perplexity: head, middle and tail. The <strong>head</strong>, the lowest-perplexity third, looks most like Wikipedia. The lecture's version is \"sort paragraphs, keep the top third\"; in the paper, paragraphs are the unit for deduplication and the perplexity split is per page. LLaMA's Common Crawl data went through the CCNet pipeline."
        },
        {
          "h": "fastText: bag of word embeddings"
        },
        {
          "p": "fastText is a linear classifier over <em>averaged word embeddings</em>. The trick is to embed-then-average: parameters are \\(H(V{+}K)\\) instead of the \\(V\\cdot K\\) of a bag-of-words softmax. In the lecture's example (\\(V{=}8192\\), \\(H{=}16\\), \\(K{=}64\\)) that is 132,096 against 524,288, about 4× fewer. The saving needs many classes, roughly \\(K > H\\). For quality filtering \\(K{=}2\\) (good vs bad), so there is nothing to save and fastText is just a fast linear classifier. n-gram features would blow up the vocabulary, so each n-gram is hashed into one of ~10M fixed bins."
        },
        {
          "code": "# fastText = bag of word *embeddings* (not bag of words):\nV, H, K = 8192, 16, 64              # vocab, hidden, classes\nW = nn.Embedding(V, H)              # V x H  (embeddings shared across classes)\nU = nn.Linear(H, K)                 # H x K\n# y = softmax(U(W(x).mean(dim=0)))  -> H*(V + K) = 132,096 params, not V*K = 524,288\n\n# n-gram features are unbounded -> hash them into a fixed number of bins:\nnum_bins = 10_000_000\nhashed = [mmh3.hash(ngram) % num_bins for ngram in ngrams]",
          "lang": "python"
        },
        {
          "h": "DSIR: importance resampling"
        },
        {
          "p": "DSIR models <em>both</em> the target and raw distributions (as hashed-n-gram models) and resamples raw data with weight \\(p_T/p_R\\). This is importance resampling: the raw data is a sample from the proposal \\(q = p_R\\), and weighting by \\(p/q\\) moves it toward the target \\(p = p_T\\). In the paper it beats fastText-style classification slightly on GLUE at similar compute. It is also more principled about diversity, because it matches the target distribution instead of keeping only the most target-like documents."
        },
        {
          "code": "# DSIR: importance resampling toward target p using proposal q\nvocabulary, p, q, n = [0, 1, 2, 3], [.1, .2, .3, .4], [.4, .3, .2, .1], 100\n\nsamples = np.random.choice(vocabulary, p=q, size=n)   # 1. sample from q\nw = [p[x] / q[x] for x in samples]                    # 2. weight by p/q\nw = [wi / sum(w) for wi in w]                          #    normalize\nsamples = np.random.choice(samples, p=w, size=n)      # 3. resample -> ~ p\n# (toy version, with replacement; the DSIR paper resamples documents without replacement)",
          "lang": "python"
        },
        {
          "callout": "All three fit one template — estimate a model from \\(T\\) (and maybe \\(R\\)), derive a score, keep by score. Generative (\\(p_T\\)), discriminative (\\(p(T\\mid x)\\)), and ratio (\\(p_T/p_R\\)) are the same idea at different angles; you can swap fastText for BERT or Llama if you can afford the FLOPs.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "filtering-applications",
      "title": "Three jobs, one machine: language, quality, toxicity",
      "blocks": [
        {
          "p": "The same scorers drive three distinct filtering tasks."
        },
        {
          "table": {
            "head": [
              "Application",
              "Tool",
              "Target / positives",
              "Decision"
            ],
            "rows": [
              [
                "Language ID",
                "fastText lid.176 (176 langs)",
                "Wikipedia / Tatoeba / SETimes",
                "keep \\(p(\\text{English}) \\ge 0.5\\) (Dolma)"
              ],
              [
                "Quality (GPT-3)",
                "linear classifier",
                "Wikipedia, WebText2, Books1/2",
                "stochastic (Pareto) keep"
              ],
              [
                "Quality (LLaMA)",
                "fastText",
                "pages <em>referenced</em> by Wikipedia",
                "keep positives (cutoff not stated)"
              ],
              [
                "Quality (DCLM)",
                "fastText",
                "OpenHermes-2.5 + ELI5",
                "top-scoring fraction"
              ],
              [
                "Toxicity (Dolma)",
                "fastText",
                "Jigsaw toxic-comment labels",
                "remove sentences scored as hate / NSFW"
              ]
            ]
          }
        },
        {
          "h": "Language identification"
        },
        {
          "p": "fastText's off-the-shelf <code>lid.176</code> covers 176 languages. The multilinguality tradeoff is real: English was only 30% of BLOOM's data and English performance suffered, whereas frontier models go heavily multilingual because they have enough compute to train every language sufficiently."
        },
        {
          "list": [
            "Hard for <strong>short sequences</strong> and low-resource languages.",
            "Can wrongly drop <strong>dialects</strong> of English.",
            "Confuses similar languages (Malay vs Indonesian).",
            "Ill-defined under <strong>code-switching</strong> (Spanish + English in one line)."
          ]
        },
        {
          "h": "Quality filtering: model-based or not"
        },
        {
          "p": "Two camps. Some corpora deliberately <em>avoid</em> model-based quality filtering (C4, Gopher, RefinedWeb, FineWeb, Dolma) and use hand-written <strong>heuristic rules</strong> — e.g. C4 keeps only lines ending in punctuation with ≥ 5 words and drops pages with bad words or a '<code>{</code>'; Gopher requires ~80% of words to contain an alphabetic character and bounds mean word length, symbol-to-word ratio, and bullet/ellipsis fractions. Others embrace classifiers (GPT-3, LLaMA, DCLM and FineWeb-Edu, a classifier-filtered subset of FineWeb); this is now the norm. GPT-3 keeps documents <strong>stochastically</strong> rather than thresholding, so that some lower-scoring text survives:"
        },
        {
          "code": "# GPT-3 quality filter: keep stochastically (not a hard threshold) to keep diversity\ndef keep_document(score):          # score = classifier P(high-quality | doc)\n    return np.random.pareto(9) > 1 - score\n\n# P(keep) = (2 - score) ** -9:  score 1.0 -> 1.00,  0.9 -> 0.42,  0.5 -> 0.026,  0.0 -> 0.002",
          "lang": "python"
        },
        {
          "callout": "A 'quality' classifier has no intrinsic notion of quality — it is trained to make raw data <em>look like a chosen reference</em> (Wikipedia, OpenWebText, instruction data). 'Quality' is therefore a <strong>policy choice</strong> baked into the positive set, and it silently imports that set's biases and blind spots.",
          "kind": "insight"
        },
        {
          "callout": "<strong>Over-filtering is a real failure mode.</strong> Nemotron-CC found FineWeb-Edu/DCLM discard ~90% of tokens, and GPT-3 keeps documents stochastically to retain some that its classifier did not like. Aggressive quality filters trade coverage for polish and can erase whole dialects or domains — tune the threshold, don't max it.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "why-dedup",
      "title": "Deduplication: why, and the design space",
      "blocks": [
        {
          "p": "Lee et al. (2021) found that deduplicated training data gives language models that emit about 10× less memorized text, with the same or better accuracy in fewer training steps. The lecture gives the first two reasons below; the paper adds the third:"
        },
        {
          "list": [
            "<strong>Wasted compute</strong>: you pay FLOPs to relearn the same tokens; fewer tokens trains faster.",
            "<strong>Memorization</strong>: repeated strings get regurgitated verbatim — a copyright and privacy hazard.",
            "<strong>Train/test leakage</strong>: held-out text that also sits in the training set inflates evaluation. In C4, 4.6% of validation documents have a near-duplicate in the training set."
          ]
        },
        {
          "callout": "Scale of the problem: a single 61-word product description appears <strong>61,036 times</strong> in C4. Near-duplicates are everywhere too — terms-of-service text, the MIT license, and templated/auto-generated pages that differ by a few tokens.",
          "kind": "key"
        },
        {
          "h": "The design space"
        },
        {
          "p": "Every dedup method is three independent choices:"
        },
        {
          "list": [
            "<strong>What is an item?</strong> a sentence, a paragraph, or a whole document.",
            "<strong>How to match?</strong> exact match, sharing some sub-item, or sharing a fraction of sub-items.",
            "<strong>What action?</strong> remove all copies, or remove all but one."
          ],
          "ordered": true
        },
        {
          "p": "The hard constraint: dedup compares every item against every other item — naively quadratic. Everything below is a trick to make it <strong>linear via hashing</strong>."
        },
        {
          "table": {
            "head": [
              "Method",
              "Granularity",
              "Matches",
              "Error",
              "Scales via"
            ],
            "rows": [
              [
                "Exact hashing",
                "any item",
                "exact",
                "none (modulo collisions)",
                "group-by hash (MapReduce)"
              ],
              [
                "Bloom filter",
                "any item",
                "exact membership",
                "one-sided false positives",
                "bit array + k hashes"
              ],
              [
                "Suffix array",
                "substrings",
                "exact long substrings",
                "none",
                "linear-time substring search"
              ],
              [
                "MinHash + LSH",
                "set of n-grams",
                "Jaccard ≥ threshold",
                "two-sided (approximate)",
                "banded MinHash signatures"
              ]
            ]
          }
        }
      ]
    },
    {
      "id": "exact-and-bloom",
      "title": "Exact dedup and Bloom filters",
      "blocks": [
        {
          "p": "Exact dedup is the simplest: hash every item, group by hash value, keep one representative per group. MurmurHash (fast, not collision-resistant) is fine here — and the whole thing is embarrassingly parallel / MapReduce-shaped."
        },
        {
          "code": "items = ['Hello!', 'hello', 'hello there', 'hello', 'hi', 'bye']\n# group by hash, keep one representative per group (MapReduce-friendly)\ngroups = itertools.groupby(sorted(items, key=mmh3.hash), key=mmh3.hash)\ndeduped = [next(g) for _, g in groups]   # -> one item per distinct hash",
          "lang": "python"
        },
        {
          "p": "C4 applies exact dedup at <strong>3-sentence-span</strong> granularity, removing all but one copy of each span."
        },
        {
          "callout": "<strong>Granularity is a quality knob, not a detail.</strong> Excising a 3-sentence span from the <em>middle</em> of a document can leave the document incoherent. Too coarse (whole-document) misses pervasive near-dups; too fine (per-sentence) shreds prose. There is no free granularity — pick it deliberately.",
          "kind": "pitfall"
        },
        {
          "h": "Bloom filters: approximate set membership"
        },
        {
          "p": "A Bloom filter is a bit array plus \\(k\\) hash functions: to insert, set the \\(k\\) bits; to query, AND the \\(k\\) bits. The error is <strong>one-sided</strong> — a 'no' is definite, a 'yes' may be a false positive — and you can insert but never delete. It is dramatically more memory-efficient than storing every item."
        },
        {
          "code": "def build_table(items, m, k):              # m bins, k hash functions\n    table = bitarray(m); table.setall(0)\n    for item in items:\n        for seed in range(k):\n            table[mmh3.hash(item, seed) % m] = 1\n    return table\n\ndef query(table, item, m, k):              # 'yes' iff all k bits are set\n    return all(table[mmh3.hash(item, seed) % m] for seed in range(k))",
          "lang": "python"
        },
        {
          "p": "Insert \\(n\\) items into \\(m\\) bins with \\(k\\) hashes; the false-positive rate (assuming independence) is"
        },
        {
          "math": "f = \\left(1 - \\left(1 - \\frac{1}{m}\\right)^{kn}\\right)^{k} \\approx \\left(1 - e^{-kn/m}\\right)^{k}"
        },
        {
          "p": "Minimizing the asymptotic form over \\(k\\) for a fixed memory ratio \\(m/n\\) sets the bit fill fraction to \\(1/2\\) and gives the optimum"
        },
        {
          "math": "k^{\\star} = \\frac{m}{n}\\,\\ln 2 \\qquad\\Longrightarrow\\qquad f^{\\star} \\approx \\left(\\tfrac{1}{2}\\right)^{k^{\\star}}"
        },
        {
          "chart": "bloom"
        },
        {
          "callout": "More hash functions is <em>not</em> monotonically better: past \\(k^{\\star}\\) you saturate the bit array and the false-positive rate climbs again. Bloom's one-sided error is exactly what dedup wants — a false 'yes' merely drops a unique doc (a tiny, tolerable loss), and there is no false 'no'. The lecture quotes \\(f = 10^{-15}\\) for Dolma's paragraph dedup, which at the optimal \\(k \\approx 50\\) costs about 72 bits (9 bytes) per paragraph.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "minhash-lsh",
      "title": "Near-duplicates: Jaccard, MinHash, LSH",
      "blocks": [
        {
          "p": "Near-dup detection needs a similarity measure. Represent each document as its set of n-grams and use <strong>Jaccard similarity</strong>; two documents are near-duplicates if their Jaccard exceeds a threshold."
        },
        {
          "math": "J(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}"
        },
        {
          "code": "A = {'1', '2', '3', '4'}\nB = {'1', '2', '3', '5'}\njaccard = len(A & B) / len(A | B)        # 3 / 5 = 0.6",
          "lang": "python"
        },
        {
          "h": "MinHash: collisions that encode similarity"
        },
        {
          "p": "A <strong>MinHash</strong> is a random hash \\(h\\) whose collision probability <em>equals</em> the Jaccard similarity. A random hash induces a permutation of all items; \\(h(S)\\) is the minimum hash over \\(S\\), so the minima agree exactly when the first item of \\(A \\cup B\\) in that order falls in \\(A \\cap B\\). Unusually, you <em>want</em> informative collisions, not to avoid them — and averaging many MinHashes gives an unbiased Jaccard estimate."
        },
        {
          "math": "\\Pr[\\,h(A) = h(B)\\,] = J(A, B)"
        },
        {
          "code": "def minhash(S, seed):                     # Pr[minhash(A)=minhash(B)] = Jaccard(A,B)\n    return min(mmh3.hash(x, seed) for x in S)\n\nmatches = [minhash(A, s) == minhash(B, s) for s in range(100)]\nestimate = sum(matches) / len(matches)    # Monte-Carlo Jaccard ~ 0.6",
          "lang": "python"
        },
        {
          "h": "LSH: sharpening a probability into a threshold"
        },
        {
          "p": "One MinHash is far too noisy. Use \\(n = b \\cdot r\\) hashes arranged as \\(b\\) bands of \\(r\\) rows each; \\(A\\) and \\(B\\) collide if <em>some</em> band matches on <em>all</em> \\(r\\) of its hashes — an AND within a band, OR across bands. That AND-OR structure turns the soft probability into a near-step at a threshold."
        },
        {
          "math": "P_{\\text{collide}}(s) = 1 - (1 - s^{r})^{b}"
        },
        {
          "code": "def prob_collision(sim, b, r):           # n = b*r MinHashes, b bands of r rows\n    prob_band = sim ** r                  # all r rows of one band agree\n    return 1 - (1 - prob_band) ** b       # some band agrees (OR over bands)\n\n# Lee et al. (2021): n = 9000 -> b = 450 bands of r = 20 rows (note: lecture_14.py swaps b and r)\nthreshold = (1 / 450) ** (1 / 20)         # ~ 0.737; P(0.8) = 0.995, P(0.5) = 0.0004",
          "lang": "python"
        },
        {
          "p": "Tuning: increasing \\(r\\) <strong>sharpens</strong> the curve and shifts the threshold right (stricter — harder to match); increasing \\(b\\) shifts it left (looser). The threshold sits near"
        },
        {
          "math": "s^{\\star} \\approx \\left(\\tfrac{1}{b}\\right)^{1/r}"
        },
        {
          "chart": "lsh"
        },
        {
          "callout": "Suffix arrays are the complementary tool from the same Lee et al. 2021 paper: build one suffix array over the whole corpus to find <em>exact</em> repeated substrings (at least 50 tokens) in linear time. MinHash/LSH catches fuzzy <em>document-level</em> near-dups; suffix arrays catch long <em>verbatim</em> substrings — pipelines use both.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "mixing",
      "title": "Data mixing and domain reweighting",
      "blocks": [
        {
          "p": "Filtering decides which documents survive; <strong>mixing</strong> decides how much of each surviving <em>domain</em> (web, code, books, arXiv) the model actually trains on. Sampling proportional to raw size badly over-weights the web and starves high-value domains."
        },
        {
          "list": [
            "Domains differ in both <strong>quality</strong> and <strong>quantity</strong> — token count is a poor proxy for value.",
            "Small domains (code, math) can punch far above their token weight, especially for reasoning.",
            "High-quality domains (Wikipedia, books) are often <strong>upsampled</strong> for extra epochs in mid-training."
          ]
        },
        {
          "p": "The simplest dial between proportional and even is <strong>temperature sampling</strong>, long used to balance languages in multilingual models: weight a source of \\(N_s\\) tokens by \\(N_s^{1/\\tau}\\). Flattening has a price, because a run of \\(T_{\\text{train}}\\) tokens reads each source \\(p(s)\\,T_{\\text{train}}/N_s\\) times. <strong>UniMax</strong> splits the run evenly instead, but caps how many epochs any source gets."
        },
        {
          "math": "p(s) = \\frac{N_s^{1/\\tau}}{\\sum_{s'} N_{s'}^{1/\\tau}}"
        },
        {
          "chart": "mixing"
        },
        {
          "p": "<strong>DoReMi</strong> (Xie et al. 2023; not covered in the lecture) tunes the mixture automatically. Train a small reference model on a baseline mixture; then train a small <em>proxy</em> with Group DRO that adjusts domain weights \\(\\alpha\\) to maximize worst-case <strong>excess loss</strong> (proxy minus reference); finally train the large model with those weights."
        },
        {
          "math": "\\min_{\\theta}\\; \\max_{\\alpha \\in \\Delta}\\; \\sum_{i} \\alpha_i \\left(\\ell_i(\\theta) - \\ell_i(\\theta_{\\mathrm{ref}})\\right)"
        },
        {
          "p": "On The Pile, DoReMi improved perplexity across <em>all</em> 22 domains (even ones whose weight dropped) and reached the baseline's downstream accuracy ~2.6× faster — and the weights, tuned on a 280M proxy, transferred to an 8B model."
        },
        {
          "callout": "Mixing is leverage you get almost for free: no new data, just reweighting. But no mixture is optimal in the abstract; it depends on the <strong>objective</strong>. DoReMi's weights are relative to its reference model and use no downstream task, while methods such as RegMix fit weights to a chosen evaluation loss. Change the reference or the target and the weights move. Mid-training upsampling of high-quality domains is the same lever applied by hand.",
          "kind": "insight"
        },
        {
          "callout": "The 2026 lecture adds a dedicated section on data mixing. Its core warning is hidden epoching: assigning a 10B-token source 50% weight in a 1T-token run silently trains <strong>50 epochs</strong> on it, while a 10T-token source at the same weight sees 0.05 epochs. <strong>UniMax</strong> caps per-source epochs (\\(p(s)\\,T_{\\text{train}}/N_s \\le C\\)), <strong>RegMix</strong> regresses eval loss on proxy mixtures, and <strong>simulated epoching</strong> downsamples every source proportionally so small runs match full-scale repetition pressure. A second new section covers synthetic post-training data: <strong>OpenThoughts</strong> (1.2M examples; QwQ-32B beat DeepSeek-R1 as teacher) and SWE trajectory pipelines (<strong>SWE-smith</strong>, <strong>SWE-Zero</strong>, <strong>SWE-rebench</strong>).",
          "kind": "connection",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "Language ID, quality filtering, and toxicity filtering share one template: given small target \\(T\\) and massive raw set \\(R\\), select \\(T' \\subseteq R\\) resembling \\(T\\) with a fast, generalizing proxy (KenLM, fastText, or DSIR).",
    "The three scorers instantiate the same template: generative \\(p_T(x)\\) (KenLM), discriminative \\(p(T \\mid x)\\) (fastText), and importance ratio \\(p_T(x)/p_R(x)\\) (DSIR, resampled proportionally to preserve diversity).",
    "A quality classifier only approximates its positive set (Wikipedia, OpenWebText, instruction Q&amp;A), making 'quality' a policy choice; over-filtering (DCLM/FineWeb-Edu drop ~90%) trades coverage for polish and can erase dialects or domains.",
    "Deduplication cuts wasted FLOPs, reduces verbatim memorization (~10× in Lee et al. 2021 with no perplexity loss), and limits train–test overlap (4.6% of C4 validation docs had a near-duplicate in train; one string repeated 61,036 times).",
    "Hashing scales deduplication to linear time: MapReduce exact group-by, suffix arrays for verbatim substrings, and Bloom filters (one-sided error, \\(f \\approx (1 - e^{-kn/m})^k\\), optimal \\(k^{\\star} = (m/n)\\ln 2 \\implies f^{\\star} \\approx 2^{-k^{\\star}}\\)).",
    "Near-duplicate math: Jaccard \\(J(A,B) = |A \\cap B|/|A \\cup B|\\); MinHash yields \\(\\Pr[h(A)=h(B)] = J(A,B)\\); LSH with \\(b\\) bands of \\(r\\) rows gives \\(P(s) = 1 - (1 - s^r)^b\\) with threshold \\(s^{\\star} \\approx (1/b)^{1/r}\\) (larger \\(r\\) sharpens/tightens; larger \\(b\\) loosens).",
    "Data mixing reweights finite domains without collecting new data: DoReMi optimizes worst-case excess loss via Group DRO (280M proxy weights transferred to 8B, 2.6× speedup), while UniMax caps epochs (\\(p(s)\\,T_{\\text{train}}/N_s \\le C\\)) and simulated epoching matches repetition pressure across scales."
  ],
  "references": [
    {
      "label": "CS336 Lecture 14 trace (Percy Liang)",
      "url": "https://cs336.stanford.edu/lectures/?trace=lecture_14"
    },
    {
      "label": "Wenzek et al. 2020 — CCNet",
      "url": "https://arxiv.org/abs/1911.00359"
    },
    {
      "label": "Joulin et al. 2017 — fastText (bag of tricks)",
      "url": "https://arxiv.org/abs/1607.01759"
    },
    {
      "label": "Xie et al. 2023 — DSIR (importance resampling)",
      "url": "https://arxiv.org/abs/2302.03169"
    },
    {
      "label": "Lee et al. 2021 — Deduplicating Training Data Makes LMs Better",
      "url": "https://arxiv.org/abs/2107.06499"
    },
    {
      "label": "Xie et al. 2023 — DoReMi (domain reweighting)",
      "url": "https://arxiv.org/abs/2305.10429"
    },
    {
      "label": "Chung et al. 2023 — UniMax (temperature sampling, epoch caps)",
      "url": "https://arxiv.org/abs/2304.09151"
    },
    {
      "label": "Leskovec, Rajaraman, Ullman — Mining of Massive Datasets, ch. 3 (MinHash/LSH)",
      "url": "http://www.mmds.org/"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Framework",
      "q": "Language ID, quality filtering and toxicity filtering look like separate tasks. How does the lecture state them as one problem?",
      "options": [
        "Find the part of the raw data R that a language model predicts best",
        "Find the part of the raw data R that resembles a small target set T",
        "Find the part of the target set T that also occurs in the raw data R",
        "Find the smallest part of the raw data R that covers all its domains"
      ],
      "answer": 1,
      "explain": "Only the target set changes: English text, high-quality text, or labeled toxic text (which you then remove). The score must be cheap, because it runs on all of R, and must generalize beyond copies of T."
    },
    {
      "id": 2,
      "section": "Framework",
      "q": "Documents x and y have the same length. For x, \\(p_T = 10^{-40}\\) and \\(p_R = 10^{-40}\\). For y, \\(p_T = 10^{-41}\\) and \\(p_R = 10^{-43}\\). Which does each method score higher?",
      "options": [
        "KenLM prefers y; DSIR prefers x",
        "KenLM prefers x; DSIR prefers x",
        "KenLM prefers y; DSIR prefers y",
        "KenLM prefers x; DSIR prefers y"
      ],
      "answer": 3,
      "explain": "KenLM scores by \\(p_T\\) alone, so x wins by a factor of 10. DSIR uses \\(p_T/p_R\\), which is 1 for x and 100 for y: y is rare in the raw data relative to the target, so it gets the larger weight."
    },
    {
      "id": 3,
      "section": "Classifiers",
      "q": "CCNet scores web pages with a KenLM model trained on Wikipedia and splits them into three equal parts by perplexity. Where does a page of random keystrokes land?",
      "options": [
        "In the tail, because its perplexity is high",
        "In the head, because its perplexity is low",
        "In the tail, because its perplexity is low",
        "In the head, because its perplexity is high"
      ],
      "answer": 0,
      "explain": "Random keystrokes are unlikely under a Wikipedia model, so their perplexity is high. The head is the lowest-perplexity third, the most Wikipedia-like text."
    },
    {
      "id": 4,
      "section": "Classifiers",
      "q": "A bag-of-words softmax with V = 8,192 words and K = 64 classes has 524,288 weights. How many does fastText need with hidden size H = 16, ignoring biases?",
      "options": [
        "8,256",
        "131,072",
        "132,096",
        "8,388,608"
      ],
      "answer": 2,
      "explain": "The V×H embedding has 131,072 weights and the H×K head adds 1,024, so H(V + K) = 132,096, about 4× fewer. With K = 2 there would be no saving, since V×K is then only 16,384."
    },
    {
      "id": 5,
      "section": "Classifiers",
      "q": "fastText hashes its n-gram features into about 10M bins instead of storing an n-gram vocabulary. What does this cost?",
      "options": [
        "N-grams first seen after the bins fill up are ignored",
        "Rare n-grams need a second table to settle collisions",
        "Two unrelated n-grams can end up sharing one embedding",
        "Common n-grams are split over several embeddings"
      ],
      "answer": 2,
      "explain": "The hash maps an unbounded set of n-grams to a fixed table, so some collide and share a vector. Nothing is dropped or resolved; training just tolerates the noise."
    },
    {
      "id": 6,
      "section": "Classifiers",
      "q": "What does DSIR have to estimate that a fastText quality classifier does not?",
      "options": [
        "The probability of a document under the target and under the raw data",
        "The probability that a document belongs to the target class",
        "The loss of a small proxy model on each raw-data domain",
        "The perplexity of each document under a transformer model"
      ],
      "answer": 0,
      "explain": "DSIR fits two hashed n-gram models, \\(p_T\\) and \\(p_R\\), and resamples by their ratio. fastText learns \\(p(T \\mid x)\\) directly, without modeling how likely the text itself is."
    },
    {
      "id": 7,
      "section": "Language ID",
      "q": "Which input is fastText's language identifier most likely to get wrong?",
      "options": [
        "A long encyclopedia article written in French",
        "A 2,000-word newspaper report in German",
        "A chapter of a nineteenth-century English novel",
        "A six-word message that mixes Spanish and English"
      ],
      "answer": 3,
      "explain": "The classifier has little evidence in a short text, and code-switching leaves the label itself ill-defined. Long text in one well-resourced language is the easy case."
    },
    {
      "id": 8,
      "section": "Quality",
      "q": "You rebuild DCLM's quality filter but use arXiv papers as the positive examples instead of instruction-style Q&A. The negatives stay the same. How does the filtered web data change?",
      "options": [
        "It stays about the same, since the negatives define low quality",
        "It shifts toward pages that read like academic papers",
        "It stays about the same, since quality is a property of the page",
        "It shifts toward pages with low perplexity on Wikipedia"
      ],
      "answer": 1,
      "explain": "The classifier has no built-in idea of quality; it learns what separates the positives from the negatives. Choosing the positive set is therefore a policy decision."
    },
    {
      "id": 9,
      "section": "Quality",
      "q": "GPT-3 keeps a document when np.random.pareto(9) > 1 − score. Given \\(\\Pr[\\text{pareto}(9) > x] = (1+x)^{-9}\\), about how often is a document with score 0.9 kept?",
      "options": [
        "42% of the time",
        "90% of the time",
        "100% of the time",
        "0.3% of the time"
      ],
      "answer": 0,
      "explain": "Here x = 0.1, so the chance is \\(1.1^{-9} \\approx 0.42\\). Unlike a hard threshold, the rule drops some good documents and keeps a few poor ones, which preserves variety. Using x = 0.9 by mistake gives 0.3%."
    },
    {
      "id": 10,
      "section": "Quality",
      "q": "Which dataset was filtered for quality with hand-written rules and no trained quality classifier?",
      "options": [
        "DCLM-baseline",
        "FineWeb-Edu",
        "GPT-3's Common Crawl",
        "RefinedWeb"
      ],
      "answer": 3,
      "explain": "RefinedWeb uses Gopher-style rules and avoids a learned quality filter on purpose. FineWeb itself is also rule-based, but its FineWeb-Edu subset is selected by an educational-value classifier."
    },
    {
      "id": 11,
      "section": "Dedup",
      "q": "Lee et al. trained models on C4 with and without near-duplicates. What did deduplication do?",
      "options": [
        "Cut memorized output about 10×, but perplexity got clearly worse",
        "Cut memorized output about 10×, and perplexity got no worse",
        "Left memorized output unchanged, but training needed fewer steps",
        "Left memorized output unchanged, but perplexity improved"
      ],
      "answer": 1,
      "explain": "Repeated text is what models tend to copy, so removing it cuts verbatim output. Quality did not suffer: accuracy was the same or better, in fewer training steps."
    },
    {
      "id": 12,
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
      "id": 13,
      "section": "Bloom filters",
      "q": "A pipeline drops any paragraph that its Bloom filter reports as already seen. Which mistake can it make?",
      "options": [
        "Drop a paragraph it has never seen",
        "Keep a paragraph it has already seen",
        "Keep an old paragraph after its bits are cleared",
        "Drop a paragraph only when the array is full"
      ],
      "answer": 0,
      "explain": "Other items may have set all of a new paragraph's bits, so a 'yes' can be wrong well before the array is full. A 'no' is always right, because inserts set bits and nothing clears them."
    },
    {
      "id": 14,
      "section": "Bloom filters",
      "q": "A Bloom filter has 10 bits per item and uses 7 hash functions. You raise that to 20 without adding memory. What happens to the false-positive rate?",
      "options": [
        "It falls, because a match must pass more checks",
        "It holds steady, because the memory is unchanged",
        "It falls, because each item spreads over more bits",
        "It rises, because far more of the array is set"
      ],
      "answer": 3,
      "explain": "The optimum is \\(k^\\star = 10 \\ln 2 \\approx 7\\), with a rate near 0.8%. At k = 20 about 86% of the bits are set, and the rate climbs to about 5.5%, even though each query checks more bits."
    },
    {
      "id": 15,
      "section": "MinHash",
      "q": "A = {1, 2, 3, 4} and B = {3, 4, 5, 6}. You compute 300 independent MinHashes of each set. On about how many do you expect the two sets to agree?",
      "options": [
        "75",
        "150",
        "100",
        "200"
      ],
      "answer": 2,
      "explain": "Each MinHash agrees with probability equal to the Jaccard similarity, |{3, 4}| / |{1, ..., 6}| = 1/3, so about 100. Dividing the overlap by the size of one set gives 1/2 and the wrong answer of 150."
    },
    {
      "id": 16,
      "section": "LSH",
      "q": "MinHash LSH with 20 bands of 20 rows flags too many pairs whose similarity is only about 0.8. Which change makes such pairs less likely to be flagged?",
      "options": [
        "Use more bands, with the same number of rows in each",
        "Use fewer bands, with more rows in each",
        "Use more bands, with fewer rows in each",
        "Use the same number of bands, with fewer rows in each"
      ],
      "answer": 1,
      "explain": "A band matches only if all r rows agree, so more rows make a match harder; fewer bands give fewer chances. Going from 20×20 to 10×40 moves the threshold \\((1/b)^{1/r}\\) from 0.86 to 0.94."
    }
  ]
});
