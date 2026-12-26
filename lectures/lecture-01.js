/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 1,
  "estMinutes": 18,
  "topics": [
    "BPE",
    "bitter lesson",
    "compression ratio",
    "6ND"
  ],
  "overview": "CS336 teaches <em>understanding via building</em>: LLM abstractions are leaky, and frontier research still requires tearing open the stack. Lecture 1 frames the course as a resource-constrained <strong>efficiency problem</strong> — maximizing accuracy per unit of compute and data — maps the five course units, and builds the first component from scratch: tokenization through Byte-Pair Encoding (BPE).",
  "sections": [
    {
      "id": "why",
      "title": "Why build from scratch",
      "blocks": [
        {
          "p": "Researchers have drifted up the abstraction stack: implement-and-train (≈2017) → download-and-finetune BERT (≈2019) → prompt a proprietary API (today). Productivity rose, but the abstractions are <em>leaky</em>, and frontier research still requires tearing up the stack."
        },
        {
          "callout": "Frontier models are out of reach (GPT-4 is reported, not confirmed, at ≈ 1.8T params and ~$100M; xAI's cluster has 200k H100s), and there are no public build details. The bet of this course is that the <strong>mechanics</strong> and <strong>mindset</strong> still transfer down to the &lt;1B-param models you can actually train.",
          "kind": "key"
        },
        {
          "h": "What actually transfers across scale"
        },
        {
          "p": "Lecture 1 splits knowledge into three kinds and is honest about which survive a 1000× scale gap:"
        },
        {
          "table": {
            "head": [
              "Type",
              "Example",
              "Transfers?"
            ],
            "rows": [
              [
                "Mechanics",
                "what a Transformer is; how model parallelism uses GPUs",
                "Yes"
              ],
              [
                "Mindset",
                "take scale seriously; squeeze the hardware",
                "Yes"
              ],
              [
                "Intuitions",
                "which data/architecture choices help accuracy",
                "Only partially"
              ]
            ]
          }
        },
        {
          "callout": "<strong>More is different.</strong> Small models can mislead: the fraction of FLOPs spent in attention vs. MLP shifts with scale, and some capabilities only <em>emerge</em> at scale (Wei et al. 2022). Don't over-trust a conclusion drawn at 100M params.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "bitter-lesson",
      "title": "The bitter lesson, re-read",
      "blocks": [
        {
          "p": "The common reading — <em>“scale is all that matters, algorithms don't”</em> — is wrong. The lecture's reading: <strong>algorithms that scale are what matter.</strong> The organizing equation for the course is:"
        },
        {
          "math": "\\text{accuracy} \\;=\\; \\text{efficiency} \\,\\times\\, \\text{resources}"
        },
        {
          "p": "Resources are data + hardware (compute, memory, bandwidth). Efficiency is how much accuracy you extract per resource — and it matters <em>more</em> at scale, because waste is unaffordable. One cited result: between 2012 and 2019, algorithmic progress alone cut the compute needed to reach AlexNet-level accuracy on ImageNet by 44× (Hernandez &amp; Brown 2020), independent of hardware."
        },
        {
          "callout": "Reframe every design decision as: <em>given a fixed compute + data budget, what's the best model I can build?</em> That single question motivates tokenization choices, architecture tweaks, the single-epoch training regime, and scaling-law-guided hyperparameter search.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "landscape",
      "title": "How we got here — and what “open” means",
      "blocks": [
        {
          "p": "A compressed history: n-gram models (Shannon's entropy of English) → first neural LM (Bengio 2003) → seq2seq + attention → the Transformer (2017) → ELMo/BERT/T5 (pretrain-then-finetune) → GPT-2/3 (scaling + in-context learning) → Chinchilla (compute-optimal). Open models developed in parallel: first the GPT-3 replications (The Pile and GPT-J, OPT, BLOOM), then Llama, Qwen, DeepSeek and OLMo."
        },
        {
          "h": "Three levels of openness"
        },
        {
          "table": {
            "head": [
              "Level",
              "Example",
              "What you get"
            ],
            "rows": [
              [
                "Closed",
                "GPT-4o",
                "API access only"
              ],
              [
                "Open-weight",
                "DeepSeek",
                "weights + architecture + some training detail; <strong>no data</strong>"
              ],
              [
                "Open-source",
                "OLMo",
                "weights + <strong>data</strong> + most details (rarely the failed experiments)"
              ]
            ]
          }
        },
        {
          "callout": "Pair model with contribution when you study this list: GPT-3 = in-context learning; Chinchilla = compute-optimal scaling; T5 = text-to-text; GPT-2 = zero-shot + staged release. These attributions show up constantly downstream.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "efficiency",
      "title": "The whole course is an efficiency story",
      "blocks": [
        {
          "p": "The five units each exist to spend compute well. The lecture states the design driver explicitly for each:"
        },
        {
          "table": {
            "head": [
              "Unit",
              "Efficiency lever"
            ],
            "rows": [
              [
                "Basics (tokenize, architecture, train)",
                "get a correct full pipeline; single epoch is enough"
              ],
              [
                "Systems (kernels, parallelism, inference)",
                "minimize data movement; maximize hardware utilization"
              ],
              [
                "Scaling laws",
                "tune cheaply on small models, predict the large one"
              ],
              [
                "Data",
                "don't waste compute updating on bad/irrelevant tokens"
              ],
              [
                "Alignment",
                "tune toward use-cases so a smaller base suffices"
              ]
            ]
          }
        },
        {
          "p": "Two key previews from the Systems and Scaling Laws units recur immediately: (1) <strong>Inference</strong> has two regimes — <em>prefill</em> (processes prompt tokens in parallel, compute-bound) and <em>decode</em> (generates one token per step, memory-bandwidth-bound); globally, repeated inference exceeds one-time training compute. <strong>Speculative decoding</strong> speeds up decode without changing output quality by drafting tokens with a smaller model and verifying them in parallel under the full model (a weak draft only loses speed, never exactness). (2) <strong>Chinchilla scaling</strong> gives the compute-optimal rule of thumb \\(D^* \\approx 20 N^*\\) (e.g., 140B tokens for a 7B model, ignoring inference cost)."
        },
        {
          "callout": "Working with raw bytes is elegant but <em>compute</em>-inefficient with today's architectures — which is why tokenization exists. Efficiency, not aesthetics, governs every layer of the stack.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "tokenization",
      "title": "Tokenization: strings ↔ integers",
      "blocks": [
        {
          "p": "A <strong>tokenizer</strong> reversibly maps a string to a sequence of integer tokens via <code>encode</code> / <code>decode</code>. The LM places a distribution over token sequences, so the tokenizer fixes the alphabet the model ever sees. Quality metric: the <strong>compression ratio</strong> = bytes / tokens (higher = each token covers more text = shorter sequences = cheaper)."
        },
        {
          "h": "Three naive schemes and why they fail"
        },
        {
          "table": {
            "head": [
              "Scheme",
              "Vocab",
              "Problem"
            ],
            "rows": [
              [
                "Character (Unicode code points)",
                "~150K",
                "huge vocab; rare glyphs (🌍) waste capacity"
              ],
              [
                "Byte (UTF-8)",
                "256",
                "compression ratio = 1 → sequences far too long"
              ],
              [
                "Word (+ regex split)",
                "unbounded",
                "OOV → UNK (ugly, corrupts perplexity); no fixed size"
              ]
            ]
          }
        },
        {
          "callout": "Byte-level looks great (tiny 256 vocab) until you realize ratio = 1 means one token per byte. Attention is <em>quadratic</em> in sequence length, so long byte sequences are brutal. The vocab-vs-sequence-length tension is the whole game.",
          "kind": "pitfall"
        },
        {
          "h": "Byte-Pair Encoding (BPE)"
        },
        {
          "p": "BPE (Gage 1994 for compression → Sennrich 2016 for NMT → GPT-2) <em>trains</em> the vocabulary from corpus statistics: start from bytes (Sennrich started from characters; GPT-2 moved to bytes), then repeatedly merge the most frequent adjacent pair into a new token. Common sequences collapse to one token; rare ones stay split."
        },
        {
          "code": "indices = list(map(int, string.encode('utf-8')))   # start: raw bytes\nfor i in range(num_merges):\n    counts = count_adjacent_pairs(indices)\n    pair = max(counts, key=counts.get)        # most frequent adjacent pair\n    new_index = 256 + i\n    merges[pair] = new_index                  # record the merge\n    indices = merge(indices, pair, new_index) # apply it",
          "lang": "python"
        },
        {
          "chart": "bpemerges"
        },
        {
          "callout": "GPT-2 first splits text into chunks with a regex, then runs BPE inside each chunk, so merges never cross a chunk boundary. The regex attaches a leading space to the word after it, so <code>\" world\"</code> is one token and differs from <code>\"world\"</code>. A run of digits stays one chunk; it breaks into few-digit tokens only because the learned merges cover short digit strings.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "accounting",
      "title": "Bridge to Lecture 2: the 6ND rule",
      "blocks": [
        {
          "p": "Lecture 1 ends pointing at resource accounting. The headline you'll use constantly: training a model with \\(N\\) parameters on \\(D\\) tokens costs about"
        },
        {
          "math": "C_{\\text{train}} \\;\\approx\\; 6ND \\;\\text{FLOPs}"
        },
        {
          "p": "Counting per weight per token: the forward pass is one multiply-add (\\(2\\) FLOPs); the backward pass is two (\\(4\\) FLOPs) — once for the weight's own gradient, once to relay the gradient to the previous layer. So \\(2 + 4 = 6\\). Inference (forward only) is \\(\\approx 2N\\) per token. Lecture 2 makes this rigorous and adds memory accounting."
        },
        {
          "callout": "This \\(6ND\\) estimate counts only parameter matmuls (treating \\(N\\) as non-embedding parameters, since input embedding lookup is not a matmul). It omits quadratic attention FLOPs (\\(QK^\\top\\), softmax\\(\\cdot V\\)), norms, and recomputation: accurate at modest context lengths, an undercount at long context.",
          "kind": "note"
        },
        {
          "callout": "<strong>Spring 2026 evolution:</strong> The tokenizer demo switched from GPT-2's <code>gpt2</code> encoding to <code>o200k_base</code> (200,019-token multilingual BPE), the Assignment 1 leaderboard moved from 90 min on H100 to <strong>45 min on B200</strong> (2.25 PFLOP/s bf16 dense, 8 TB/s HBM via Modal), and <code>lecture_01.py</code> added an explicit \\(6ND\\) syllabus preview alongside 2026 agentic models and architectures (QK-norm, Mamba-2/3, Gated DeltaNet, MTP, aux-free MoE).",
          "kind": "connection",
          "title": "Spring 2026 update"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>accuracy = efficiency × resources</strong>: the Bitter Lesson favors <em>algorithms that scale</em>, and fractional waste becomes unaffordable at frontier scale.",
    "Mechanics and hardware-conscious mindset transfer from &lt;1B to frontier scale; modeling intuitions transfer only partially (attention/MLP FLOP ratios and emergent capabilities shift with scale).",
    "Openness tiers: closed (API only) → open-weight (weights + architecture, no data) → open-source (weights + data + training recipe).",
    "Inference separates compute-bound prefill from memory-bandwidth-bound decode; aggregate serving compute exceeds one-time training, and Chinchilla's compute-optimal rule is \\(D^* \\approx 20 N^*\\).",
    "Tokenizers trade vocabulary size against sequence length (compression ratio = UTF-8 bytes / tokens); byte-level BPE starts from 256 bytes and greedily merges the most frequent adjacent pair inside regex pre-tokenized chunks.",
    "First-order compute accounting: training \\(\\approx 6ND\\) FLOPs (\\(2ND\\) forward + \\(4ND\\) backward); KV-cached inference \\(\\approx 2N\\) FLOPs/token."
  ],
  "references": [
    {
      "label": "CS336 Lecture 1 trace, Spring 2025 (Percy Liang)",
      "url": "https://cs336.stanford.edu/spring2025-lectures/?trace=var/traces/lecture_01.json"
    },
    {
      "label": "Sennrich et al. 2016 — BPE for NMT",
      "url": "https://arxiv.org/abs/1508.07909"
    },
    {
      "label": "Kaplan et al. 2020 — Scaling laws (6ND)",
      "url": "https://arxiv.org/abs/2001.08361"
    },
    {
      "label": "Karpathy — Let's build the GPT tokenizer",
      "url": "https://www.youtube.com/watch?v=zduSFxRajkE"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Philosophy",
      "q": "A colleague cites “the bitter lesson” to argue that the team should stop working on training algorithms and only buy more GPUs. What is the lecture's reply?",
      "options": [
        "The lesson is about data volume, so dataset work should replace both",
        "The lesson rewards hand-built structure, so algorithm work comes first",
        "The lesson favors algorithms that scale, so algorithm work still counts",
        "The lesson holds for language models, so extra hardware does come first"
      ],
      "answer": 2,
      "explain": "The lecture rejects “scale is all that matters” and reads the lesson as “algorithms that scale are what matter”. With accuracy = efficiency × resources, better algorithms raise the first factor."
    },
    {
      "id": 2,
      "section": "Philosophy",
      "q": "Why does the lecture say efficiency matters more, not less, as training runs grow?",
      "options": [
        "The same fractional waste costs far more at that size",
        "Larger models need several epochs before they converge",
        "Larger models spend more FLOPs per parameter per token",
        "Algorithmic gains shrink once a run passes a certain size"
      ],
      "answer": 0,
      "explain": "Wasting 20% of a small run is an annoyance; wasting 20% of a run that costs tens of millions of dollars is not affordable. If algorithmic gains shrank with size, efficiency would matter less."
    },
    {
      "id": 3,
      "section": "Philosophy",
      "q": "You train a 200M-parameter model for this course. Which finding is least safe to carry over to a frontier model?",
      "options": [
        "That tensor parallelism splits weight matrices across GPUs",
        "That profiling the code exposes idle hardware worth fixing",
        "That one GPU-hour budget can be planned from a FLOP count",
        "That one activation function gives better accuracy than another"
      ],
      "answer": 3,
      "explain": "Which modeling choices help accuracy is an intuition, and intuitions transfer only partially. The other three are mechanics (how things work) or mindset (count and squeeze the hardware), which do transfer."
    },
    {
      "id": 4,
      "section": "Philosophy",
      "q": "At 100M parameters you find that optimizing the MLP saves the most time. Why might this fail to hold for a 100B-parameter model?",
      "options": [
        "The MLP is no longer limited by matrix multiplies at scale",
        "The FLOP split between attention and MLP shifts with scale",
        "The MLP becomes smaller than the embedding table at scale",
        "The FLOPs needed per MLP parameter per token grow with scale"
      ],
      "answer": 1,
      "explain": "The lecture uses the changing attention/MLP share of FLOPs as its first example of small models misleading; emergent capabilities are the second. The per-parameter cost of a matmul (2 FLOPs per token) does not change with scale."
    },
    {
      "id": 5,
      "section": "Landscape",
      "q": "DeepSeek-V3 is called open-weight, while OLMo is called open-source. What does the DeepSeek release lack by comparison?",
      "options": [
        "A description of the architecture",
        "A checkpoint anyone can download",
        "A report on how it was trained",
        "The data it was trained on"
      ],
      "answer": 3,
      "explain": "Open-weight means weights, architecture and some training details, but no data. An open-source release such as OLMo adds the data and most of the remaining details."
    },
    {
      "id": 6,
      "section": "Landscape",
      "q": "Which model is paired with the contribution the lecture gives it?",
      "options": [
        "PaLM: compute-optimal data for its size",
        "GPT-3: in-context learning from a prompt",
        "T5: a staged release over misuse worries",
        "Chinchilla: a single text-to-text format"
      ],
      "answer": 1,
      "explain": "GPT-3 (175B) is the in-context learning result. Compute-optimal scaling belongs to Chinchilla (PaLM was undertrained), the staged release to GPT-2, and text-to-text to T5."
    },
    {
      "id": 7,
      "section": "Course shape",
      "q": "A GPU serving a language model is busy all the time but reaches only a small fraction of its peak FLOP/s. Which inference phase and limit does this suggest?",
      "options": [
        "Prefill, limited by memory bandwidth",
        "Prefill, limited by compute throughput",
        "Decode, limited by memory bandwidth",
        "Decode, limited by compute throughput"
      ],
      "answer": 2,
      "explain": "Decode handles one token per step, so each step does little arithmetic for the weights and cache it must read. Prefill processes all prompt tokens at once and is compute-bound, so it would run much closer to peak."
    },
    {
      "id": 8,
      "section": "Course shape",
      "q": "Training a model is a one-time cost. By the lecture's account, how does it compare with all the inference later run on that model?",
      "options": [
        "Inference is larger, because it is paid again on every use",
        "Training is larger, because it adds the backward pass",
        "Training is larger, because it reads trillions of tokens",
        "The two are close, because both make one forward pass"
      ],
      "answer": 0,
      "explain": "A single training token costs about 3× an inference token (6N vs 2N FLOPs), but usage repeats without limit, so total inference compute ends up larger."
    },
    {
      "id": 9,
      "section": "Course shape",
      "q": "In speculative decoding, the draft model turns out to be poor at imitating the full model. What suffers?",
      "options": [
        "Output quality, since wrong drafts slip into the text",
        "Output quality, since the full model sees fewer tokens",
        "Nothing, since drafts are verified in parallel at no cost",
        "Speed, since the full model rejects most drafts"
      ],
      "answer": 3,
      "explain": "The full model checks every draft token, so the output follows the full model's distribution exactly. A poor draft model means fewer accepted tokens per check, and the speedup disappears."
    },
    {
      "id": 10,
      "section": "Course shape",
      "q": "By the Chinchilla rule of thumb quoted in the lecture, about how many tokens is compute-optimal for a 7B-parameter model?",
      "options": [
        "350 million",
        "14 billion",
        "140 billion",
        "1.4 trillion"
      ],
      "answer": 2,
      "explain": "D* ≈ 20 N* = 20 × 7B = 140B tokens. 350 million comes from dividing by 20; 1.4 trillion is the answer for a 70B model."
    },
    {
      "id": 11,
      "section": "Tokenization",
      "q": "Which design choice breaks the contract that a tokenizer must satisfy?",
      "options": [
        "Emitting several tokens for one character",
        "Lowercasing the text inside encode",
        "Merging a space into the word after it",
        "Giving a word a new id after a space"
      ],
      "answer": 1,
      "explain": "encode and decode must round-trip, and lowercasing throws information away. The other three all happen in GPT-2's tokenizer, which is fully reversible."
    },
    {
      "id": 12,
      "section": "Tokenization",
      "q": "What is the main weakness of using each Unicode code point as a token?",
      "options": [
        "The vocabulary needs about 150K entries, many of them rare",
        "The vocabulary grows without limit as the corpus grows",
        "The sequences come out longer than with raw UTF-8 bytes",
        "The decoder cannot tell where one word ends and another starts"
      ],
      "answer": 0,
      "explain": "Unicode defines roughly 150K characters, and most almost never appear, so the vocabulary is large and poorly used. Unlimited growth is the word-level problem, and sequences are never longer than the byte sequence."
    },
    {
      "id": 13,
      "section": "Tokenization",
      "q": "A tokenizer averages 4 bytes per token on some text. If you feed raw UTF-8 bytes instead, by what factor does the number of attention scores per head (entries of QKᵀ) grow?",
      "options": [
        "4×",
        "8×",
        "16×",
        "256×"
      ],
      "answer": 2,
      "explain": "One token per byte makes the sequence 4× longer, and QKᵀ has one entry per pair of positions, so it grows by 4² = 16×. 4× is the growth in sequence length alone."
    },
    {
      "id": 14,
      "section": "Tokenization",
      "q": "A word-level tokenizer meets a word that never appeared in training. Why does this distort perplexity?",
      "options": [
        "It splits into bytes, so a single word is scored many times",
        "It becomes UNK, so the model is not scored on the real word",
        "It is skipped, so the sequence is scored with one word fewer",
        "It gets a fresh id, so the vocabulary grows during evaluation"
      ],
      "answer": 1,
      "explain": "All unseen words share the UNK token, so predicting “some unknown word” counts as a success and perplexity looks better than it should. Falling back to bytes is what byte-level BPE does, and it needs no UNK."
    },
    {
      "id": 15,
      "section": "Tokenization",
      "q": "One BPE merge is trained on the string <code>abababca</code>. Writing X for the new token, what is the sequence afterwards?",
      "options": [
        "aXXbca",
        "XXXcX",
        "XXXca",
        "Xca"
      ],
      "answer": 2,
      "explain": "The adjacent pair counts are ab: 3, ba: 2, bc: 1, ca: 1, so ab becomes X. Merging ba would give aXXbca; one merge replaces each occurrence of the pair and does not collapse the resulting run of X."
    },
    {
      "id": 16,
      "section": "Tokenization",
      "q": "What did Sennrich et al. (2016) contribute to the history of BPE?",
      "options": [
        "They used it to handle rare words in machine translation",
        "They invented it as a general data-compression algorithm",
        "They changed its starting units from characters to bytes",
        "They added a regex split so that merges stay inside words"
      ],
      "answer": 0,
      "explain": "Gage described BPE for data compression in 1994, and Sennrich et al. brought it to neural machine translation. The byte-level vocabulary and the regex pre-split came with GPT-2."
    },
    {
      "id": 17,
      "section": "Tokenization",
      "q": "A string has 13 Unicode characters and 20 UTF-8 bytes, and a tokenizer encodes it as 8 tokens. What is its compression ratio?",
      "options": [
        "0.4",
        "1.5",
        "1.6",
        "2.5"
      ],
      "answer": 3,
      "explain": "The ratio is bytes per token: 20 / 8 = 2.5. Using characters gives 13 / 8 ≈ 1.6, the inverse is 0.4, and 20 / 13 ≈ 1.5 is the ratio of a character tokenizer."
    },
    {
      "id": 18,
      "section": "Tokenization",
      "q": "How does GPT-2's tokenizer encode the string <code>hello hello</code>?",
      "options": [
        "As three tokens: the word, a space, and the word again",
        "As two different tokens, since only the second has a space",
        "As two copies of one token, with the space dropped",
        "As one token, since the merged phrase is frequent"
      ],
      "answer": 1,
      "explain": "GPT-2's regex attaches the space to the word after it, so “hello” and “ hello” are separate vocabulary entries. Dropping the space would make the encoding irreversible, and merges cannot cross the chunk boundary."
    },
    {
      "id": 19,
      "section": "Resource accounting",
      "q": "Using the lecture's rule, about how many FLOPs does it take to train a 70B-parameter model on 1 trillion tokens?",
      "options": [
        "4.2 × 10²³",
        "2.8 × 10²³",
        "1.4 × 10²³",
        "7.0 × 10²²"
      ],
      "answer": 0,
      "explain": "6ND = 6 × 70e9 × 1e12 = 4.2e23. 1.4e23 counts only the forward pass (2ND), and 2.8e23 only the backward pass (4ND)."
    },
    {
      "id": 20,
      "section": "Resource accounting",
      "q": "Forward costs about 2 FLOPs per weight per token, and backward about 4. What accounts for the difference?",
      "options": [
        "Backward reruns the forward pass before taking gradients",
        "Backward stores its gradients in fp32 rather than in bf16",
        "Backward updates two Adam moments for each of the weights",
        "Backward does two matmuls, for weight and input gradients"
      ],
      "answer": 3,
      "explain": "Each layer needs ∂L/∂W for the update and ∂L/∂(input) to pass to the layer below, and each costs as much as the forward matmul. The Adam update happens once per step, not once per token."
    }
  ]
});
