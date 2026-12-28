# Lecture 01: Overview, Tokenization

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 1 |
| **Title** | Overview, Tokenization |
| **Unit** | Unit 1: Basics |
| **Instructor** | Percy Liang |
| **Edition** | Spring 2026 (3rd offering) |
| **Type** | Executable lecture ([`lecture_01.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_01.py)) |
| **Video** | https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=1 (1:19:22) |
| **Assignment** | Assignment 1: Basics ([GitHub](https://github.com/stanford-cs336/assignment1-basics), [PDF](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf)); out at Lecture 1, due at Lecture 6 |

Line numbers below refer to this version of `lecture_01.py`.

---

## 2. Core Thesis & Big Picture

CS336 teaches **understanding via building**. Researchers moved up the abstraction stack (2016 implement and train, 2018 download BERT and fine-tune, today prompt an API). Unlike programming languages or operating systems, these abstractions are **leaky**, and fundamental research still means tearing up the stack.

Every unit is framed as an **efficiency problem**: the best model for a given compute and data budget.

$$\text{accuracy} = \text{efficiency} \times \text{resources}$$

The bitter lesson, read correctly, says that **algorithms that scale** are what matter. Efficiency matters *more* at larger scale, because a constant fraction of waste becomes unaffordable. Today's pretraining is compute-constrained; the lecture expects it to become data-constrained (lines 246–253).

Frontier models are out of reach: GPT-4 supposedly cost $100M (2023), xAI's cluster for Grok has 230K GPUs (2025), and the GPT-4 report withholds architecture, hardware, compute and data. The course trains models below 1B parameters, so it separates three types of knowledge:

| Type | Example | Transfers from <1B to frontier? |
|---|---|---|
| **Mechanics** | What a Transformer is; how model parallelism works | **Yes** |
| **Mindset** | Squeezing the hardware; taking scaling seriously | **Yes** |
| **Intuitions** | Which data and modeling decisions yield good accuracy | **Only partially** |

*Why small models can mislead:*

1. **The FLOP split moves.** Share of training FLOPs in the OPT family (Stephen Roller's table, line 96):

   | Model | MLP | Attention projections | Attention scores | Logits |
   |---|---:|---:|---:|---:|
   | 760M | 44% | 35% | 14.8% | 5.8% |
   | 13B | 69% | 22% | 6.9% | 1.6% |
   | 175B | 80% | 17% | 3.3% | 0.3% |

   Attention in total falls from ~50% to ~20%, so a 2× faster attention saves 25% at 760M and 10% at 175B.
2. **Emergence.** On many few-shot tasks, accuracy stays near chance until a critical scale (Wei et al. 2022, line 98).

Some choices have no justification beyond experiments: the SwiGLU paper (Shazeer 2020) credits "divine benevolence" (line 112).

---

## 3. Key Concepts & Mechanics

### 3.1 Levels of Openness & Historical Arc
- **Pre-neural (before 2010s):** Shannon (1950) entropy of English; n-gram LMs (Brants 2007).
- **Neural ingredients:** LSTM (1997), first neural LM (Bengio 2003), seq2seq and Adam (2014), attention (2015), Transformer and MoE (2017), model parallelism (GPipe 2018, ZeRO and Megatron-LM 2019).
- **Early foundation models:** ELMo (LSTM) and BERT (Transformer), pretrain then fine-tune; T5 (11B), everything text-to-text.
- **Scaling era:** GPT-2 (1.5B, first zero-shot results), Kaplan scaling laws (2020), GPT-3 (175B, in-context learning), PaLM (540B, undertrained), Chinchilla (70B, compute-optimal).
- **Openness tiers:**
  - **Closed** (GPT, Claude, Gemini): API access only.
  - **Open-weight** (Llama, Mistral, DeepSeek V3.2, Qwen 3, Kimi K2.5, GLM-5, MiniMax M2.5, Xiaomi MiMo-V2): weights and a paper, **no data**. Approaching the closed models.
  - **Open-source** (Olmo 3, Nemotron 3, Marin 32B): weights, paper, code and **data**. Marin also develops in the open.
- **What a language model is:** something you fine-tune (2018, BERT), prompt (2020, GPT-3), talk to (2022, ChatGPT), something that acts autonomously (2026, agents). The fundamentals (attention, kernels, optimization) stay; the specs change: longer context, and inference efficiency matters even more.

### 3.2 Five Course Units Through the Efficiency Lens
1. **Basics (L01–L04, A1):** tokenization, architecture, training. Raw bytes are elegant but compute-inefficient with today's architectures. Refinements since 2017: SwiGLU, RoPE, RMSNorm and QK norm, GQA/MLA/sliding windows, Mamba and Gated DeltaNet, MoE; in training, multi-token prediction, AdamW/SOAP/Muon, muP, cosine/WSD schedules, critical batch size, aux-free load balancing. Every choice balances **expressivity** (complex dependencies), **stability** (parameter and gradient norms in range) and **efficiency** (fast on hardware, in training and inference).
2. **Systems (L05–L08, L10, A2):** minimize data movement.
   - *Kernels:* naive = read HBM, compute A, write, read, compute B, write; fused = read, compute A and B, write. Half the traffic.
   - *Parallelism:* shard parameters, activations, gradients and optimizer states; split by data, tensor, pipeline, sequence or expert.
   - *Inference:* prefill is compute-bound, decode is memory-bound. Speculative decoding drafts with a cheap model and scores in parallel with the full one, and stays exact.
3. **Scaling laws (L09, L11, A3):** think of a **scaling recipe** (FLOPs → hyperparameters). Run it at small scales, fit, predict the loss at the target before running it. This needs hyperparameter transfer (muP). *Predictability is at least as important as optimality*; Marin preregisters its loss.
4. **Data (L12–L14, A4):** evaluation first. *Internal* evaluation guides development (smooth across scales, relative differences; perplexity on private text avoids contamination). *External* evaluation measures a real use case (ecological validity: GPQA, HLE, SWE-Bench, Terminal-Bench). Then transform → filter → deduplicate (Bloom filters, MinHash) → mix → rewrite. Pretraining data is large and diverse, mid-training data high quality with long context, post-training data conversations and agentic traces.
5. **Alignment (L15–L16, A5):** **weak supervision**, for when critiquing is easier than generating: generate responses, score them (human, verifier, LM judge), update toward the better ones (PPO, DPO, GRPO). RL is unstable, needs new infrastructure (async rollouts), and trades systems efficiency against on-policyness.

### 3.3 Tokenization Fundamentals
A tokenizer implements two operations that must round-trip:
- `encode(string: str) -> list[int]`
- `decode(indices: list[int]) -> str`

**Vocabulary size vs. sequence length:** a larger vocabulary raises the compression ratio (shorter sequences, cheaper quadratic attention) but leads to sparsity and larger embedding and unembedding matrices.

| Scheme | Vocabulary | Ratio on `Hello, 🌍! 你好!` | Main failure |
|---|---|---:|---|
| **Character (code points)** | ~150K | 20 / 13 ≈ 1.54 | Large vocabulary, mostly rare characters (`ord("🌍")` = 127757) |
| **Byte (UTF-8)** | 256 | 20 / 20 = 1.0 | Sequences far too long |
| **Word (regex split)** | Unbounded | n/a | Rare words; unseen words become `UNK` and distort perplexity |
| **BPE (`o200k_base`)** | 200,019 | 20 / 8 = 2.5 | Separate heuristic step; quirks with spaces, numbers, scripts |

The lecture's word example, `I'll say supercalifragilisticexpialidocious!` with `\w+|.`, gives 8 chunks for 44 bytes: ratio 5.5.

### 3.4 Byte-Pair Encoding (BPE)
- **Lineage:** Gage (1994, data compression) → Sennrich et al. (2016, machine translation) → GPT-1 (2018, 40,000 merges) → GPT-2 (2019, byte-level with regex pre-tokenization).
- **Training:** start with the 256 byte values. Count adjacent pairs, take the most frequent `(i1, i2)`, give it the id `256 + i`, record it in `merges`, set `vocab[256 + i] = vocab[i1] + vocab[i2]`, and replace all non-overlapping occurrences from left to right (`aaa` with pair `(a, a)` becomes `X a`). Repeat.
- **Encoding:** start from bytes and replay the merges in the order they were learned. **Decoding:** join the bytes of all tokens, then decode UTF-8.
- **Ties:** the toy loop takes the pair seen first (`max(counts, key=counts.get)`); Assignment 1 takes the lexicographically greater byte pair.

**Worked example** (`the cat in the hat`, 3 merges, lines 711–720). At the start `th`, `he`, `e␣` and `at` all occur twice.

| Step | Merge | New id | Tokens | Bytes per token |
|---|---|---:|---:|---:|
| 0 | none | | 18 | 1.00 |
| 1 | `t` + `h` | 256 | 16 | 1.13 |
| 2 | 256 + `e` = `the` | 257 | 14 | 1.29 |
| 3 | 257 + `␣` = `the␣` | 258 | 12 | 1.50 |

Encoding the unseen `the quick brown fox` gives 16 tokens for 19 bytes: 258, then 15 single bytes.

- **Pre-tokenization:** a regex splits the text into chunks and BPE runs inside each chunk, so merges never cross a boundary. What follows from it:
  - The space belongs to the word after it (`" world"` is one token), so `hello hello` gives two different tokens: in `o200k_base`, `hello` = 24912 and `␣hello` = 40617.
  - Numbers split every few digits. GPT-2's regex keeps a digit run whole (` ?\p{N}+`) and the learned merges split it; the regex of `o200k_base` cuts digits into groups of at most three.
- **Tokenizer-free alternatives:** ByT5, MEGABYTE, BLT, T-FREE, H-Net. Promising, not yet scaled to the frontier. Any replacement should let the model (1) operate on **chunks** of the sequence and (2) use **variable** chunks, with more capacity for interesting parts (lines 500–502).

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Course objective:** $\text{accuracy} = \text{efficiency} \times \text{resources}$. Algorithms alone cut the compute for AlexNet-level ImageNet accuracy by **44×** from 2012 to 2019; Moore's law would have given ~11× (Hernandez & Brown 2020).

2. **Compression ratio** (lines 567–571):
   $$\text{compression\_ratio} = \frac{\text{UTF-8 bytes}}{\text{tokens}}$$
   Rule of thumb: 1000 bytes → ~250 tokens (line 276). Attention scores grow with $T^2$, so 4× fewer tokens means 16× fewer scores.

3. **Training FLOPs** (lines 325, 393):
   $$C = 6ND$$
   70B parameters on 1T tokens: $6 \times 70\text{e}9 \times 1\text{e}12 = 4.2\text{e}23$ FLOPs, about 4.2 days on 1,024 B200s at 50% of peak. $2ND$ forward, $4ND$ backward; ignores the embedding lookup and the $O(T^2)$ attention scores. Derived in [Lecture 02](02-pytorch-resource-accounting.md).

4. **B200 balance** (line 328): 2.25 PFLOP/s (bf16) over 8 TB/s ≈ **281 FLOPs per byte**. Work with a lower intensity is memory-bound.

5. **Compute-optimal split** (line 398; ignores inference cost, which favors a smaller model):
   $$D^* \approx 20N^* \;\Rightarrow\; C \approx 120N^2 \;\Rightarrow\; N^* \approx \sqrt{C/120}$$
   70B → 1.4T tokens. The lecture's target of $10^{25}$ FLOPs → $N \approx 289$B, $D \approx 5.8$T.

6. **A1 leaderboard budget:** 45 min on one B200 ≈ $6.1 \times 10^{18}$ FLOPs at peak.

---

## 5. Code & Implementation Patterns

The excerpts below come from the course repo's MIT-licensed release (© 2025 Stanford University, [MIT License](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/LICENSE)). The algorithm is the one in the current [`lecture_01.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_01.py) (`merge` lines 527–538, `BPETokenizer` 549–564, `train_bpe` 729–750), which counts pairs in a helper, `count_adjacent_pairs`.

GPT-2 pre-tokenization regex:
```python
GPT2_TOKENIZER_REGEX = \
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

Merge primitive:
```python
def merge(indices: list[int], pair: tuple[int, int], new_index: int) -> list[int]:
    """Return `indices`, but with all instances of `pair` replaced with `new_index`."""
    new_indices = []
    i = 0
    while i < len(indices):
        if i + 1 < len(indices) and indices[i] == pair[0] and indices[i + 1] == pair[1]:
            new_indices.append(new_index)
            i += 2
        else:
            new_indices.append(indices[i])
            i += 1
    return new_indices
```

Training loop:
```python
def train_bpe(string: str, num_merges: int) -> BPETokenizerParams:
    indices = list(map(int, string.encode("utf-8")))
    merges: dict[tuple[int, int], int] = {}  # index1, index2 => merged index
    vocab: dict[int, bytes] = {x: bytes([x]) for x in range(256)}  # index -> bytes

    for i in range(num_merges):
        counts = defaultdict(int)
        for index1, index2 in zip(indices, indices[1:]):  # For each adjacent pair
            counts[(index1, index2)] += 1
        pair = max(counts, key=counts.get)
        index1, index2 = pair
        new_index = 256 + i
        merges[pair] = new_index
        vocab[new_index] = vocab[index1] + vocab[index2]
        indices = merge(indices, pair, new_index)

    return BPETokenizerParams(vocab=vocab, merges=merges)
```

---

## 6. Common Pitfalls, Gotchas & Subtle Facts

1. **The toy `encode()` is $O(|\text{merges}| \cdot |\text{text}|)$.** It loops over every merge. Assignment 1 asks to loop only over merges that matter, detect and preserve special tokens (`<|endoftext|>`), use pre-tokenization, and make it fast.
2. **Decoding part of a sequence can fail.** A token may hold part of a character: `o200k_base` splits 🌍 across two tokens. Join all bytes first; for partial output use `errors="replace"`.
3. **Merge order matters.** 257 = 256 + `e` cannot match before 256 exists.
4. **Byte-level BPE needs no `UNK`.** Any string falls back to the 256 bytes.
5. **A high compression ratio is not quality by itself.** A huge vocabulary buys it with rare entries and a larger softmax (`|V| × d_model`).
6. **"GPT-5 tokenizer"** is the lecture's name for `o200k_base`; the same encoding shipped with GPT-4o. The interactive site it links opens with GPT-2's.
7. **AI policy.** Coding agents can solve all assignments, "but you won't learn anything". Use them for questions and tutoring, with the provided `AGENTS.md`.

---

## 7. Cross-Lecture Connections & Assignments

- **Next:** [Lecture 02: PyTorch, Resource Accounting](02-pytorch-resource-accounting.md) derives $6ND$, memory accounting, and MFU.
- **Same unit:** [Lecture 03: Architectures, Hyperparameters](03-architectures-hyperparameters.md) (vocabulary sizes: 30–50K monolingual, 100–260K multilingual).
- **Downstream:** [Lecture 06: Kernels](06-kernels-triton.md) (fusion), [Lecture 09: Scaling Laws](09-scaling-laws-basics.md) ($D^* \approx 20N^*$), [Lecture 10: Inference](10-inference.md) (prefill and decode, speculative decoding), [Lecture 12: Evaluation](12-evaluation.md) (bits per byte vs. perplexity), [Lecture 14: Data Processing](14-data-processing.md) (filtering, deduplication, mixing).
- **Unit synthesis:** [Unit 1: Basics](../units/01-basics.md).
- **Maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md).
- **Assignment:** [Assignment 1 (Basics)](../assignments.md): BPE tokenizer, Transformer, cross-entropy, AdamW, training loop, resource accounting; train on TinyStories and OpenWebText; leaderboard: lowest OpenWebText perplexity after 45 minutes on a B200.

---

## 8. Sources & References

- **Lecture source:** [`lecture_01.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_01.py)
- **Community notes:** [narain1](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-01.md)
- **Transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture01)
- **Companion lesson and quiz:** [Lecture 1](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=1)
- **Papers:** Sennrich et al. 2016 (`arxiv:1508.07909`), Gage 1994, Kaplan et al. 2020 (`arxiv:2001.08361`), Hoffmann et al. 2022 (`arxiv:2203.15556`), Wei et al. 2022 (`arxiv:2206.07682`), Hernandez & Brown 2020 (`arxiv:2005.04305`), Shazeer 2020 (`arxiv:2002.05202`); Karpathy, *Let's build the GPT tokenizer* (`https://www.youtube.com/watch?v=zduSFxRajkE`).

---

## 9. What changed from 2025

The 2025 lecture ([video](https://www.youtube.com/watch?v=SQ3fZ1sAqXI), [`lecture_01.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_01.py), [notes by Qihong Ruan](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec01.md)) has the same outline. See also [Editions 2025 vs 2026](../editions-2025-vs-2026.md).

- **Compute:** Modal instead of Together AI; the A1 leaderboard is 45 min on a B200 instead of 90 min on an H100.
- **Tokenizer demo:** `o200k_base` instead of `gpt2`.
- **AI policy:** a required `AGENTS.md` instead of a short warning.
- **Added:** agents as the current form of language models, the `6ND` snippet, scaling recipes and preregistered losses, internal vs. external evaluation, weak supervision, QK norm, Mamba-3, Gated DeltaNet, H-Net, and the 2026 open models.
- **Dropped:** the claim that single-epoch training suffices, and the remark that total inference compute exceeds training compute.
- **Code:** pair counting moved from `train_bpe` into `count_adjacent_pairs`.
