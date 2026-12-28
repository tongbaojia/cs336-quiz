/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 1,
  "estMinutes": 21,
  "topics": [
    "BPE",
    "bitter lesson",
    "compression ratio",
    "6ND",
    "scaling recipe"
  ],
  "overview": "CS336 teaches <em>understanding via building</em>. Lecture 1 explains why that still matters when an API answers most questions, frames the whole course as one <strong>efficiency problem</strong> (the best model for a fixed compute and data budget), walks through the five units, and then builds the first component: a tokenizer trained with Byte-Pair Encoding (BPE).",
  "sections": [
    {
      "id": "why",
      "title": "Why build from scratch",
      "blocks": [
        {
          "p": "Researchers have moved away from the technology they study. Around 2016 they trained their own models; by 2018 they downloaded BERT and <em>fine-tuned</em> it (trained it a little further on their own task); today many only prompt an API. Each step up made people more productive, but the abstraction is <em>leaky</em>: when a prompt fails, there is nothing underneath you can change. Fundamental research needs the whole stack open, from tokenizer to data."
        },
        {
          "p": "The obstacle is that language models have been industrialized. GPT-4 supposedly cost about $100M to train (2023), xAI built a cluster of 230K GPUs for Grok (2025), and the GPT-4 report says outright that it withholds architecture, hardware, compute and data. What we can train here has fewer than 1B <em>parameters</em>, the numbers a model learns. And small models can mislead in two ways."
        },
        {
          "h": "Small models can mislead"
        },
        {
          "p": "First, the bottleneck moves. A Transformer reads text as <em>tokens</em>, pieces about the size of a short word. In each layer, <em>attention</em> lets a token look at the others, and an <em>MLP</em> then processes each token by itself. At the end, the <em>output logits</em> score every possible next token. We count the work in <strong>FLOPs</strong>, single additions and multiplications. In Meta's OPT family (a table by Stephen Roller, shown in the lecture), they are spent like this:"
        },
        {
          "table": {
            "head": [
              "Model",
              "MLP",
              "Attention projections",
              "Attention scores",
              "Output logits"
            ],
            "rows": [
              [
                "760M",
                "44%",
                "35%",
                "14.8%",
                "5.8%"
              ],
              [
                "13B",
                "69%",
                "22%",
                "6.9%",
                "1.6%"
              ],
              [
                "175B",
                "80%",
                "17%",
                "3.3%",
                "0.3%"
              ]
            ]
          }
        },
        {
          "p": "Attention as a whole falls from about 50% to 20%. A trick that makes attention twice as fast saves 25% of the compute at 760M and only 10% at 175B. Second, some abilities <em>emerge</em>: on many tasks explained through a few examples in the prompt, small models score near chance until a critical scale (Wei et al. 2022), so an experiment below that scale shows nothing."
        },
        {
          "h": "What transfers"
        },
        {
          "table": {
            "head": [
              "Knowledge",
              "Example",
              "Transfers to the frontier?"
            ],
            "rows": [
              [
                "Mechanics",
                "what a Transformer is; how model parallelism works",
                "Yes"
              ],
              [
                "Mindset",
                "profile everything, squeeze the hardware, take scaling seriously",
                "Yes"
              ],
              [
                "Intuitions",
                "which data and modeling choices give good accuracy",
                "Only partially"
              ]
            ]
          }
        },
        {
          "callout": "Some choices have no justification beyond experiments. The paper that introduced SwiGLU (Shazeer 2020), the formula inside the MLP of most open models today, ends: “We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence.”",
          "kind": "note"
        }
      ]
    },
    {
      "id": "bitter-lesson",
      "title": "The bitter lesson, re-read",
      "blocks": [
        {
          "p": "The common reading, <em>“scale is all that matters, algorithms don't”</em>, is wrong. The lecture's reading: <strong>algorithms that scale are what matter.</strong> The course is organized around one equation:"
        },
        {
          "math": "\\text{accuracy} \\;=\\; \\text{efficiency} \\,\\times\\, \\text{resources}"
        },
        {
          "p": "Resources are data and hardware (compute, memory, communication bandwidth). Efficiency is what you get out per unit you put in. The two multiply, so an algorithmic gain is worth as much as the same factor in hardware. One measurement: the compute needed to match AlexNet, the image classifier that started the deep-learning wave in 2012, fell <strong>44×</strong> between 2012 and 2019 through better algorithms alone (Hernandez &amp; Brown 2020). Moore's law would have given about 11× over the same seven years."
        },
        {
          "p": "Efficiency also matters <em>more</em> as runs grow. If a small run is twice as slow as it should be, you wait. If a $100M run is twice as slow, you have burned $50M, and even a 5% improvement is worth $5M."
        },
        {
          "callout": "Ask of every design decision: <em>given a fixed compute and data budget, what is the best model I can build?</em> Pretraining today is mostly <strong>compute-constrained</strong>: there is more text than anyone can afford to train on. If you had more GPUs than good data, the same question would give other answers.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "landscape",
      "title": "How we got here, and what “open” means",
      "blocks": [
        {
          "table": {
            "head": [
              "Period",
              "What was added"
            ],
            "rows": [
              [
                "Before 2010",
                "Shannon estimates how predictable English is (1950); n-gram models, which count short word sequences, help translation and speech systems"
              ],
              [
                "Neural ingredients",
                "A neural network predicts the next word (Bengio 2003). Attention lets a model look back at any earlier word (2015). The Transformer is built around attention and processes all positions in parallel (2017)"
              ],
              [
                "Early foundation models",
                "ELMo and BERT (2018): pretrain once on plain text, then fine-tune for each task. T5 (11B): every task as text in, text out"
              ],
              [
                "Scaling",
                "GPT-2 (1.5B): fluent text, and some tasks solved without examples. Kaplan's scaling laws (2020): the loss falls predictably with size. GPT-3 (175B): learns a task from examples in the prompt. Chinchilla (70B): for the same compute, a smaller model trained on more text does better"
              ],
              [
                "Open models",
                "Attempts to reproduce GPT-3 (GPT-J, OPT, BLOOM), then Llama, Mistral, DeepSeek, Qwen, Kimi and others, now close to the closed models"
              ]
            ]
          }
        },
        {
          "h": "Three levels of openness"
        },
        {
          "table": {
            "head": [
              "Level",
              "Examples",
              "What you get"
            ],
            "rows": [
              [
                "Closed",
                "GPT, Claude, Gemini",
                "access through an API"
              ],
              [
                "Open-weight",
                "Llama, DeepSeek, Qwen, Kimi",
                "weights and a paper; <strong>no data</strong>, and rarely the data mixture"
              ],
              [
                "Open-source",
                "Olmo, Nemotron, Marin",
                "weights, paper, code and <strong>data</strong>"
              ]
            ]
          }
        },
        {
          "h": "What a language model is keeps changing"
        },
        {
          "list": [
            "<strong>2018, BERT:</strong> something you fine-tune",
            "<strong>2020, GPT-3:</strong> something you prompt",
            "<strong>2022, ChatGPT:</strong> something you talk to",
            "<strong>2026, agents:</strong> something that acts on its own, for example through a long coding task"
          ]
        },
        {
          "p": "The fundamentals are the same: GPUs, gradient-based optimization, attention. The demands differ. An agent's record of its work is far longer than a chat, so models need longer contexts, and the cost of running the model (<em>inference</em>) matters even more."
        }
      ]
    },
    {
      "id": "efficiency",
      "title": "Five units, one question",
      "blocks": [
        {
          "p": "Each unit of the course answers the efficiency question for one part of the pipeline, and each has an assignment."
        },
        {
          "table": {
            "head": [
              "Unit",
              "How it saves resources",
              "You build"
            ],
            "rows": [
              [
                "1. Basics",
                "tokens instead of bytes; architectures that need less memory and fewer FLOPs",
                "BPE tokenizer, Transformer, AdamW, training loop"
              ],
              [
                "2. Systems",
                "move less data; keep the hardware busy",
                "a GPU program (a <em>kernel</em>), training on several GPUs at once"
              ],
              [
                "3. Scaling laws",
                "choose the settings (<em>hyperparameters</em>) on small models",
                "a scaling law, fitted under a FLOPs budget"
              ],
              [
                "4. Data",
                "no updates on bad or repeated text",
                "a pipeline from raw web pages to clean text"
              ],
              [
                "5. Alignment",
                "learn from judging answers when writing them is too expensive",
                "two such methods, DPO and GRPO"
              ]
            ]
          }
        },
        {
          "h": "Basics: three things to balance"
        },
        {
          "p": "Assignment 1 builds a Transformer, and Lectures 3 and 4 cover what has changed since the original of 2017. Each change answers a problem. Normalization layers keep the numbers inside a deep network from growing out of control. Sharing work between attention heads makes generating text cheaper. Mixture of experts adds parameters without using all of them on every token. Every such choice trades off three goals:"
        },
        {
          "list": [
            "<strong>Expressivity:</strong> can the model represent the complex dependencies in the data?",
            "<strong>Stability:</strong> do parameters and gradients stay in a range where they neither blow up nor vanish?",
            "<strong>Efficiency:</strong> does it run fast on real hardware, in training and in inference?"
          ]
        },
        {
          "p": "The leaderboard makes the trade concrete: the lowest <em>perplexity</em> (how surprised the model is by new text) on the OpenWebText dataset after <strong>45 minutes on one B200</strong>. At its peak of 2.25 PFLOP/s, that is \\(2{,}700 \\text{ s} \\times 2.25\\times10^{15} \\approx 6.1\\times10^{18}\\) FLOPs at the very most."
        },
        {
          "callout": "Coding agents can now solve every assignment, and you would learn nothing. The course's rule: use AI for questions and tutoring, with the provided <code>AGENTS.md</code>, which tells the assistant to explain and not to write your Transformer.",
          "kind": "note",
          "title": "Using AI"
        }
      ]
    },
    {
      "id": "accounting",
      "title": "Systems and scaling laws in numbers",
      "blocks": [
        {
          "p": "Two estimates from this preview come back in almost every lecture. The first is total training compute \\(C_{\\text{train}}\\) for a model with \\(N\\) parameters trained on \\(D\\) tokens:"
        },
        {
          "math": "C_{\\text{train}} \\;\\approx\\; 6ND \\;\\text{FLOPs}"
        },
        {
          "p": "A 70B model trained on 1T tokens needs \\(6 \\times 70\\times10^{9} \\times 10^{12} = 4.2\\times10^{23}\\) FLOPs. One B200 at its peak would take 5.9 years; 1,024 of them running at half their peak take 4.2 days. The 6 is 2 for the forward pass and 4 for the backward pass; Lecture 2 derives it and says when it breaks down."
        },
        {
          "h": "Moving data is the bottleneck"
        },
        {
          "p": "Weights and activations live in the GPU's memory (HBM) and have to travel to the compute units and back. A B200 does 2.25 PFLOP/s and reads 8 TB/s, so it can do about <strong>280 FLOPs in the time it takes to load one byte</strong>. Work that does fewer than that per byte is <em>memory-bound</em>: the compute units wait. Work that does more is <em>compute-bound</em>. The remedies follow one principle, <em>minimize data movement</em>:"
        },
        {
          "list": [
            "<strong>Kernels</strong>, the programs that run on a GPU. As two kernels, two operations read, compute and write twice. <em>Fused</em> into one kernel they read once, compute both and write once: half the traffic.",
            "<strong>Parallelism.</strong> Between GPUs the links are slower still. A model too big for one GPU has to be split, and a good split sends as little as possible over those links.",
            "<strong>Inference.</strong> <em>Prefill</em> processes the whole prompt at once and is compute-bound. <em>Decode</em> produces one token at a time and is memory-bound. <strong>Speculative decoding</strong> lets a small model draft several tokens and the full model check them in parallel; the output distribution stays exactly the full model's."
          ]
        },
        {
          "h": "Scaling laws: plan the run you can do only once"
        },
        {
          "p": "A run of \\(10^{25}\\) FLOPs costs millions of dollars, so there is one attempt and no room to try different model sizes, learning rates or batch sizes. The way out is to design a <strong>scaling recipe</strong>: a function from a FLOPs budget to a full set of these hyperparameters. Run it at small budgets, fit a curve through the losses (how wrong the predictions are), and predict the loss at the target before paying for it."
        },
        {
          "p": "The best-known result says how to split a compute budget \\(C\\) between model size \\(N\\) and training tokens \\(D\\). Roughly, train on 20 tokens per parameter:"
        },
        {
          "math": "D \\approx 20N \\;\\;\\Rightarrow\\;\\; C \\approx 6N \\cdot 20N = 120N^2 \\;\\;\\Rightarrow\\;\\; N \\approx \\sqrt{C/120}"
        },
        {
          "p": "A 70B model wants about 1.4T tokens. A budget of \\(10^{25}\\) FLOPs gives \\(N \\approx 289\\)B and \\(D \\approx 5.8\\)T. The rule ignores inference: a model that will serve many users is better made smaller and trained on far more tokens."
        },
        {
          "callout": "<strong>Predictability matters at least as much as optimality.</strong> Scaling laws are not laws of nature. The points fall on a line only if learning rate, initialization and batch size are set so that they carry over between scales. The Marin project tests itself in public: it registers the predicted loss before the big run starts.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "data-alignment",
      "title": "Data and alignment: say what you want",
      "blocks": [
        {
          "p": "Choosing data means choosing what the model will be able to do, so the data unit starts with evaluation. Evaluations serve two purposes that are easy to mix up:"
        },
        {
          "table": {
            "head": [
              "Purpose",
              "What it needs",
              "Example"
            ],
            "rows": [
              [
                "Internal: guide development",
                "smooth across scales; only relative differences count",
                "perplexity on private text that was never on the web"
              ],
              [
                "External: measure real use",
                "a task that resembles the actual use",
                "expert questions (GPQA, HLE), software tasks (SWE-Bench, Terminal-Bench)"
              ]
            ]
          }
        },
        {
          "p": "Data does not fall from the sky: it is crawled, licensed or generated, and it arrives as HTML, PDFs and code directories. The pipeline is <strong>transform</strong> (extract the text), <strong>filter</strong> (keep quality, drop harm), <strong>deduplicate</strong>, <strong>mix</strong> the sources, and more and more often <strong>rewrite</strong> with a language model. A bad document may do no direct harm, but the FLOPs spent on it are gone."
        },
        {
          "p": "What the data looks like changes along the way. <strong>Pretraining</strong> data is large and diverse, <strong>mid-training</strong> data is smaller, cleaner and includes long documents, and <strong>post-training</strong> data is conversations and agent traces with tool calls."
        },
        {
          "p": "Pretraining uses full supervision: the next token is known. Alignment goes on with <strong>weak supervision</strong>, which pays off when judging an answer is easier than writing one:"
        },
        {
          "list": [
            "Generate several responses from the model.",
            "Score them with a person, a program that verifies them, or an LM judge.",
            "Update the model to prefer the better ones (Lectures 15 and 16 cover the methods, such as DPO and GRPO)."
          ],
          "ordered": true
        },
        {
          "callout": "At scale this is a systems problem too. Inference servers generate the responses while training servers update the weights, so either the GPUs wait or the responses come from a slightly old model. Lecture 16 comes back to that trade.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "tokenization",
      "title": "Tokenization: strings ↔ integers",
      "blocks": [
        {
          "p": "A language model puts a probability on sequences of integers, so text has to become integers first. A <strong>tokenizer</strong> does this with <code>encode</code> and goes back with <code>decode</code>, and the round trip must return the original string. Its key number is the <strong>compression ratio</strong>:"
        },
        {
          "math": "\\text{compression ratio} = \\frac{\\text{UTF-8 bytes}}{\\text{tokens}}"
        },
        {
          "p": "Higher is better for the sequence length: typical English text gets about 4, so 1,000 bytes become about 250 tokens. Attention computes a score for every pair of tokens, so 4× fewer tokens means 16× fewer scores."
        },
        {
          "h": "Four ways to cut a string"
        },
        {
          "p": "How large should a piece be? Take <code>Hello, 🌍! 你好!</code>. It has 13 characters but 20 bytes, because UTF-8, the standard way to store text, uses 4 bytes for 🌍 and 3 each for 你 and 好. Words, characters and bytes were all tried, and each has a problem that BPE avoids:"
        },
        {
          "table": {
            "head": [
              "Scheme",
              "Vocabulary",
              "Compression ratio",
              "Why it was tried",
              "What it costs"
            ],
            "rows": [
              [
                "Words",
                "unbounded",
                "5.5 on an English sentence with one very long word (44 / 8)",
                "each token means something, and sequences are short",
                "new words never stop coming. An unseen one becomes a placeholder, <code>UNK</code>: its content is lost, and perplexity no longer measures the real text"
              ],
              [
                "Characters",
                "about 150,000",
                "1.54 (20 / 13)",
                "words need no entries of their own, in any language",
                "a large vocabulary, mostly of rare characters like 🌍, and still long sequences"
              ],
              [
                "Bytes",
                "256",
                "1.00 (20 / 20)",
                "a tiny vocabulary covers any text",
                "about 4× as many tokens as BPE on English, so about 16× as many attention scores"
              ],
              [
                "Byte-level BPE (<code>o200k_base</code>)",
                "200,019",
                "2.50 (20 / 8)",
                "frequent pieces become one token; the rest falls back to bytes, so nothing is unknown",
                "a separate step outside the model, with quirks of its own (next section)"
              ]
            ]
          }
        },
        {
          "callout": "A higher compression ratio is not free. Every vocabulary entry has its own row of weights where tokens enter the model (the <em>embedding</em>) and usually another where the next token is scored. A row learns mostly when its own token occurs. So a bigger vocabulary gives shorter sequences, but more weights to store and less practice for each rare token. Current multilingual models settle around <strong>100K–260K</strong> entries.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "bpe",
      "title": "Byte-Pair Encoding",
      "blocks": [
        {
          "p": "BPE began as a data-compression algorithm (Gage 1994). Machine translation adopted it to handle rare words (Sennrich et al. 2016), GPT-1 used it for a language model, and GPT-2 ran it on raw bytes, the version described here. The idea is to <em>train</em> the vocabulary on text: frequent sequences of bytes become one token, rare ones stay in several pieces. Start with bytes as tokens and keep merging the most frequent adjacent pair."
        },
        {
          "code": "indices = list(map(int, string.encode(\"utf-8\")))   # start: raw bytes\nfor i in range(num_merges):\n    counts = count_adjacent_pairs(indices)\n    pair = max(counts, key=counts.get)        # most frequent adjacent pair\n    new_index = 256 + i\n    merges[pair] = new_index                  # record the merge\n    vocab[new_index] = vocab[pair[0]] + vocab[pair[1]]\n    indices = merge(indices, pair, new_index) # apply it",
          "lang": "python"
        },
        {
          "anim": "bpetrain"
        },
        {
          "p": "Early merges save the most, and each later one saves less, because the remaining pairs are rarer:"
        },
        {
          "chart": "bpemerges"
        },
        {
          "h": "Encoding new text"
        },
        {
          "p": "Training leaves two things: the vocabulary (id to bytes) and the ordered list of merges. To encode, turn the text into bytes and replay the merges in order. To decode, look up the bytes of each token and join them."
        },
        {
          "anim": "bpeencode"
        },
        {
          "callout": "Join the bytes of <em>all</em> tokens before decoding UTF-8. A token can hold part of a character: <code>o200k_base</code> cuts 🌍 into two tokens, and neither is valid text by itself.",
          "kind": "pitfall"
        },
        {
          "h": "From the toy to a real tokenizer"
        },
        {
          "list": [
            "<strong>Pre-tokenize.</strong> Split the text into chunks with a fixed pattern (a regex) and run BPE inside each chunk. It is much faster, and no merge crosses a chunk boundary. GPT-2's regex attaches a space to the word after it, which is why <code>␣world</code> is one token.",
            "<strong>Numbers</strong> come out in groups of a few digits. GPT-2 groups them by whatever merges it learned; <code>o200k_base</code> has a rule that cuts digits into chunks of at most three, so <code>1234</code> becomes <code>123</code> and <code>4</code>.",
            "<strong>Special tokens</strong> such as <code>&lt;|endoftext|&gt;</code> must be found first and kept whole.",
            "<strong>Speed.</strong> The lecture's <code>encode</code> loops over every merge, about 200,000 of them for a vocabulary like OpenAI's. Assignment 1 asks you to touch only the merges that can apply."
          ]
        },
        {
          "h": "What is still wrong with BPE"
        },
        {
          "p": "Byte-level BPE is the standard today. But it is fixed before the model is trained, so the model has to live with its flaws:"
        },
        {
          "list": [
            "<strong>Some languages cost more.</strong> Merges go to whatever is frequent in the training text, often English. With OpenAI's 100K vocabulary, one greeting took 27 tokens in English and 90 in Hindi. The 200K vocabulary of GPT-4o brought that down to 24 and 31.",
            "<strong>Letters and digits are hidden.</strong> <code>␣strawberry</code> is a single token in <code>o200k_base</code>, so the model does not see its letters. And <code>1234</code> is cut as 123|4 but <code>12345</code> as 123|45, so digits don't line up by place value.",
            "<strong>Spaces make new words.</strong> <code>hello</code> and <code>␣hello</code> are two unrelated ids (24912 and 40617). The model has to learn from data that they are the same word."
          ]
        },
        {
          "p": "Models that read bytes directly, such as ByT5, BLT and H-Net, try to do without a tokenizer. None has replaced BPE in the largest models so far. A replacement has to keep what BPE gets right. The model works on <strong>chunks</strong> larger than a byte, and the chunks have <strong>different sizes</strong>, so a predictable stretch costs one step and a surprising one gets more compute."
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>accuracy = efficiency × resources</strong>: the bitter lesson favors <em>algorithms that scale</em>, and waste costs more the bigger the run.",
    "Mechanics and mindset transfer from small models to the frontier; intuitions only partially. In the OPT family, attention falls from about 50% of the FLOPs at 760M to 20% at 175B.",
    "Open-weight means weights and a paper; open-source adds code and data. The step from chat to agents keeps the fundamentals and raises the demands on context length and inference.",
    "Training costs about \\(6ND\\) FLOPs: \\(4.2\\times10^{23}\\) for 70B parameters and 1T tokens. A B200 can do about 280 FLOPs per byte it loads, so moving data is often the bottleneck.",
    "A scaling recipe maps a FLOPs budget to hyperparameters, so the loss of the big run can be predicted from small ones. Rule of thumb: \\(D \\approx 20N\\), before inference costs.",
    "Tokenizers trade vocabulary size against sequence length (compression ratio = bytes / tokens). BPE starts from 256 bytes, merges the most frequent adjacent pair again and again, and encodes by replaying those merges, so nothing is ever unknown."
  ],
  "references": [
    {
      "label": "CS336 Lecture 1 source, Spring 2026 (Percy Liang)",
      "url": "https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_01.py"
    },
    {
      "label": "CS336 Lecture 1 video, Spring 2026",
      "url": "https://www.youtube.com/watch?v=JuoVZkPBiKk"
    },
    {
      "label": "Sennrich et al. 2016 — BPE for NMT",
      "url": "https://arxiv.org/abs/1508.07909"
    },
    {
      "label": "Hernandez & Brown 2020 — Measuring the algorithmic efficiency of neural networks",
      "url": "https://arxiv.org/abs/2005.04305"
    },
    {
      "label": "Hoffmann et al. 2022 — Chinchilla",
      "url": "https://arxiv.org/abs/2203.15556"
    },
    {
      "label": "Wei et al. 2022 — Emergent abilities",
      "url": "https://arxiv.org/abs/2206.07682"
    },
    {
      "label": "Radford et al. 2018 — GPT-1 (BPE with 40,000 merges)",
      "url": "https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf"
    },
    {
      "label": "OpenAI 2024 — Hello GPT-4o (token counts by language)",
      "url": "https://openai.com/index/hello-gpt-4o/"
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
      "q": "In the OPT family, attention takes about 50% of training FLOPs at 760M parameters and 20% at 175B. You make attention twice as cheap. How much of all training FLOPs do you save at each size?",
      "options": [
        "50% and 20%",
        "25% and 10%",
        "25% and 40%",
        "10% and 25%"
      ],
      "answer": 1,
      "explain": "Halving the cost saves half of attention's share: 25% of the total at 760M and 10% at 175B. This is the lecture's first example of a small-scale result that misleads: the same trick is worth much less on the large model."
    },
    {
      "id": 5,
      "section": "Landscape",
      "q": "DeepSeek-V3 is called open-weight, while Olmo 3 is called open-source. What does the DeepSeek release lack by comparison?",
      "options": [
        "A description of the architecture",
        "A checkpoint anyone can download",
        "A report on how it was trained",
        "The data it was trained on"
      ],
      "answer": 3,
      "explain": "Open-weight means weights and a paper, but no data. An open-source release such as Olmo 3 adds the training data and the code around it."
    },
    {
      "id": 6,
      "section": "Systems",
      "q": "About how many FLOPs does it take to train a 70B-parameter model on 1 trillion tokens?",
      "options": [
        "7.0 × 10²² FLOPs",
        "1.4 × 10²³ FLOPs",
        "4.2 × 10²³ FLOPs",
        "8.4 × 10²³ FLOPs"
      ],
      "answer": 2,
      "explain": "With C ≈ 6ND, training takes 6 × 70×10⁹ × 10¹² = 4.2×10²³ FLOPs (2ND forward plus 4ND backward). 7.0×10²² drops the factor of 6, and 1.4×10²³ counts only the forward pass."
    },
    {
      "id": 7,
      "section": "Systems",
      "q": "Two elementwise operations run one after the other on an 8 GB tensor, each as its own kernel. How much HBM traffic does fusing them into one kernel save?",
      "options": [
        "8 GB",
        "12 GB",
        "16 GB",
        "32 GB"
      ],
      "answer": 2,
      "explain": "Run separately, they read 8, write 8, read 8 and write 8: 32 GB. The fused kernel reads 8 and writes 8, because the intermediate result never goes back to HBM. The saving is 16 GB, half the traffic."
    },
    {
      "id": 8,
      "section": "Systems",
      "q": "During inference, why is prompt prefill compute-bound while token-by-token decoding is memory-bound?",
      "options": [
        "Prefill processes the whole prompt at once; decode loads weights for one token",
        "Prefill skips the attention layers; decode runs every layer twice per token",
        "Prefill keeps activations in HBM; decode recomputes them from scratch each step",
        "Prefill runs a small draft model; decode switches back to the full model"
      ],
      "answer": 0,
      "explain": "Prefill runs all prompt tokens through each weight matrix together, so every loaded weight is used many times. Decode loads the same weights for a single token and mostly waits for memory. Both run every layer, and the draft model belongs to speculative decoding."
    },
    {
      "id": 9,
      "section": "Systems",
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
      "section": "Scaling laws",
      "q": "You follow the rule \\(D \\approx 20N\\) with a training cost of \\(6ND\\). Your FLOPs budget grows 100×. By what factor should the parameter count grow?",
      "options": [
        "5×",
        "10×",
        "20×",
        "100×"
      ],
      "answer": 1,
      "explain": "With D = 20N the cost is 120N², so N grows with the square root of the budget: √100 = 10×. The token count grows 10× as well. Growing N by 100× would leave no budget for more tokens."
    },
    {
      "id": 11,
      "section": "Scaling laws",
      "q": "Two scaling recipes are tested at small budgets. Recipe A has slightly lower losses, but they scatter around the fitted curve. Recipe B's losses are slightly higher and lie right on it. Which one suits a single huge run, by the lecture's reasoning?",
      "options": [
        "Recipe A, since its advantage will grow with the budget",
        "Recipe A, since scatter averages out over a longer run",
        "Recipe B, since its loss at the target can be predicted",
        "Recipe B, since a clean fit means it is compute-optimal"
      ],
      "answer": 2,
      "explain": "The large run happens once, so predictability matters at least as much as optimality. A clean fit lets you extrapolate; it does not show that the recipe is optimal. A's scatter means its result at the target scale is a guess."
    },
    {
      "id": 12,
      "section": "Data",
      "q": "You compare two data mixtures at several small scales and want a metric to steer the choice. Which evaluation fits this internal use best?",
      "options": [
        "Perplexity on private held-out text",
        "Pass rate on hard agentic coding tasks",
        "Ratings by customers of the finished product",
        "Perplexity on well-known public web pages"
      ],
      "answer": 0,
      "explain": "Development needs a metric that moves smoothly with scale, and perplexity does. Hard agentic tasks stay near zero for small models. Public web pages may be in one of the mixtures, and customer ratings are an external measure of real use."
    },
    {
      "id": 13,
      "section": "Alignment",
      "q": "For which task does weak supervision (generate, score, update) have the clearest advantage over collecting written answers?",
      "options": [
        "Answers are cheap to write but hard to check",
        "Answers are hard to write but cheap to check",
        "Answers are cheap to write and cheap to check",
        "Answers are hard to write and hard to check"
      ],
      "answer": 1,
      "explain": "Weak supervision needs only a score, so it pays off when critiquing is easier than generating, as with a program that tests can verify. If good answers are cheap to write, plain supervised training is simpler, and if checking is hard there is no reliable score."
    },
    {
      "id": 14,
      "section": "Data",
      "q": "Under a fixed pretraining compute budget, why do quality filtering and deduplication improve the final model?",
      "options": [
        "They shrink the vocabulary so every token uses fewer embedding parameters",
        "They cut the FLOPs needed per parameter during each forward pass",
        "They avoid burning scarce FLOPs updating weights on bad or repeated text",
        "They let the model train stably without a learning-rate schedule"
      ],
      "answer": 2,
      "explain": "Pretraining is mostly compute-constrained, so every update spent on a bad or duplicated document is one that clean text does not get. Filtering does not make a single forward pass cheaper: the cost per token depends on the model, not on the text."
    },
    {
      "id": 15,
      "section": "Tokenization",
      "q": "Why did frontier language models replace classical word-level tokenizers with byte-level BPE?",
      "options": [
        "Word tokenizers cannot compress English text better than raw UTF-8 bytes",
        "Word tokenizers have unbounded vocabularies and emit UNK on unseen words",
        "Word tokenizers split every emoji and digit into single-byte tokens",
        "Word tokenizers require running the neural network during encode"
      ],
      "answer": 1,
      "explain": "New words never stop appearing, and each unseen one is replaced by UNK. BPE stops at a chosen vocabulary size and falls back to the 256 bytes, so nothing is unknown. Compression was not the problem: words get about 5.5 bytes per token on the lecture's English example, against 1 for bytes."
    },
    {
      "id": 16,
      "section": "Tokenization",
      "q": "Which design choice breaks the contract that a tokenizer must satisfy?",
      "options": [
        "Emitting several tokens for one character",
        "Lowercasing the text inside encode",
        "Merging a space into the word after it",
        "Giving a word a new id after a space"
      ],
      "answer": 1,
      "explain": "encode and decode must round-trip, and lowercasing throws information away. The other three all happen in real BPE tokenizers, which are fully reversible."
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
      "explain": "The ratio is bytes per token: 20 / 8 = 2.5, the lecture's result for o200k_base. Using characters gives 13 / 8 ≈ 1.6, the inverse is 0.4, and 20 / 13 ≈ 1.5 is the ratio of a character tokenizer."
    },
    {
      "id": 18,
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
      "id": 19,
      "section": "Tokenization",
      "q": "A tokenizer has three merges, in this order: <code>t</code>+<code>h</code> → 256, 256+<code>e</code> → 257, 257+space → 258. How many tokens does <code>then the</code> become?",
      "options": [
        "3",
        "4",
        "5",
        "6"
      ],
      "answer": 1,
      "explain": "The 8 bytes shrink to 6 after the first merge and to 4 after the second: 257, n, space, 257. The third merge finds nothing, because the first “the” is followed by n and the second by the end of the text."
    },
    {
      "id": 20,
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
    }
  ]
});
