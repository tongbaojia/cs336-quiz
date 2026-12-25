# Lecture 01: Overview, Tokenization

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 1 (`s2025-L01`) |
| **Title** | Overview, tokenization (Spring 2026: *Overview, Tokenization*) |
| **Unit** | Unit 1: Basics |
| **Instructor** | Percy Liang |
| **Date (Spring 2025)** | 2025-04-01 |
| **Type** | Executable lecture (`lecture_01.py`) |
| **Editions** | Spring 2025 (2nd offering), Spring 2026 (3rd offering) |
| **Spring 2025 Video** | https://www.youtube.com/watch?v=SQ3fZ1sAqXI |
| **Spring 2026 Video** | https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=1 (1:19:22) |
| **Spring 2025 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_ |
| **Spring 2026 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignment** | Assignment 1: Basics ([GitHub](https://github.com/stanford-cs336/assignment1-basics/tree/spring2025)) |

---

## 2. Core Thesis & Big Picture

CS336 teaches **understanding via building**: research has moved up the abstraction stack (implement-and-train → fine-tune BERT → prompt proprietary APIs), but unlike compilers or operating systems, LLM abstractions remain **leaky**, and fundamental research still requires modifying the full stack.

Every unit is framed as a constrained **efficiency problem** — maximizing model quality per unit of compute and data:

$$\text{accuracy} = \text{efficiency} \times \text{resources}$$

The Bitter Lesson is not that algorithms are irrelevant; it is that **algorithms that scale** dominate. Efficiency matters *more* at frontier scale because constant fractional waste becomes unaffordable.

Because frontier runs (GPT-4 reported, unconfirmed at ~1.8T params / ~$100M; xAI cluster at 200K H100s in S2025 and 230K GPUs in S2026; Stargate $500B over 4 years) are opaque and out of reach, Lecture 1 separates three types of knowledge across the 1000× scale gap:

| Type | Example | Transfers from <1B to Frontier? |
|---|---|---|
| **Mechanics** | How a Transformer works; how model parallelism uses GPUs | **Yes** |
| **Mindset** | Squeezing hardware; taking scale seriously (scaling laws) | **Yes** |
| **Intuitions** | Which data/modeling choices yield good accuracy | **Only partially** (small models can mislead) |

*Why small models can mislead ("More is different"):*
1. The fraction of FLOPs spent in attention vs. MLP shifts with scale (Roller plot cited in `lecture_01.py:84`).
2. Emergent capabilities appear nonlinearly with scale (Wei et al. 2022, `lecture_01.py:86`).

The second half of Lecture 1 builds the first concrete component of the stack: **tokenization** (mapping raw strings/bytes ↔ integer indices), progressing from naive schemes to **Byte-Pair Encoding (BPE)**.

---

## 3. Key Concepts & Mechanics

### 3.1 Levels of Openness & Historical Arc
- **Pre-neural (before 2010s):** Shannon (1950) entropy of English; n-gram LMs (Brants 2007).
- **Neural ingredients (2010s):** LSTM (1997, cited in S2026), Bengio (2003), seq2seq (2014), Adam (2014), attention (2015), Transformer (2017), MoE (2017), model parallelism (GPipe 2018, ZeRO 2019, Megatron-LM 2019).
- **Early foundation models:** ELMo (LSTM pretrain+finetune), BERT (Transformer pretrain+finetune), T5 (11B, text-to-text).
- **Scaling era:** GPT-2 (1.5B, fluent text, first signs of zero-shot, staged release), Kaplan scaling laws (2020), GPT-3 (175B, in-context learning), PaLM (540B, undertrained), Chinchilla (70B, compute-optimal scaling).
- **Openness tiers:**
  - **Closed** (e.g., GPT-4o): API access only.
  - **Open-weight** (e.g., DeepSeek-V3, Llama, Qwen): weights + architecture + some training details, **no data details**.
  - **Open-source** (e.g., OLMo, and in S2026 also Nemotron, Marin): weights + **data** + code + paper with most details (rarely failed experiments or full rationale).

### 3.2 Five Course Units Through the Efficiency Lens
1. **Basics (L01–L04, A1):** Get a correct full pipeline working (tokenization, architecture, training). Raw bytes are elegant but compute-inefficient under today's architectures; single-epoch training suffices.
2. **Systems (L05–L10, A2):** Minimize data movement across DRAM/SRAM and GPUs (warehouse : DRAM :: factory : SRAM); kernels (Triton/CUDA/CUTLASS/ThunderKittens), parallelism (data/tensor/pipeline/sequence/expert), inference (prefill = compute-bound, decode = memory-bound, speculative decoding, KV caching). Aggregate global inference compute exceeds one-time training compute.
3. **Scaling Laws (L09/L11, A3):** Tune cheaply on small models, extrapolate optimal $N, D$ and hyperparameters to large budgets. Rule of thumb: $D^* \approx 20 N^*$ (ignores inference cost).
4. **Data (L12–L14, A4):** Avoid wasting compute updating on bad/irrelevant tokens. Curate → transform (HTML/PDF → text) → filter (quality/safety classifiers) → deduplicate (Bloom filters / MinHash) → mix & rewrite.
5. **Alignment (L15–L17, A5):** Turn a raw base model into an instruction-following, safe, useful assistant via SFT (surface existing skills, LIMA) and feedback/RL (PPO, DPO, GRPO).

### 3.3 Tokenization Fundamentals
A tokenizer implements two reversible operations:
- `encode(string: str) -> list[int]`
- `decode(indices: list[int]) -> str`

**Vocab size vs. sequence length tension:** A larger vocabulary increases compression ratio (shorter sequences → cheaper quadratic attention), but leads to sparsity and larger embedding/unembedding matrices.

| Scheme | Vocabulary Size | Compression Ratio | Primary Failure Mode |
|---|---|---|---|
| **Character (Unicode code points)** | ~150K | Low (1 char/token) | Huge vocab; rare glyphs (e.g., `🌍`) waste capacity |
| **Byte (UTF-8)** | 256 | Exactly `1.0` bytes/token | Sequences far too long; quadratic attention cost explodes |
| **Word (+ regex split)** | Unbounded (corpus-dependent) | High | No fixed vocab size; unseen words map to `UNK`, breaking perplexity |
| **BPE (Byte-level)** | Fixed target ($256 + \text{num\_merges}$) | High (corpus-adapted) | Separate non-end-to-end heuristic; quirks with whitespace/numbers/multilingual |

### 3.4 Byte-Pair Encoding (BPE)
- **Lineage:** Philip Gage (1994, data compression) → Sennrich et al. (2016, NMT, starting from characters) → GPT-2 (2019, byte-level BPE with regex pre-tokenization).
- **Training sketch:** Start with the 256 UTF-8 byte values as the initial vocab. Repeatedly count all adjacent token pairs in the corpus, select the most frequent pair `(i1, i2)`, assign it a new token id `256 + i`, record `(i1, i2) -> new_index` in `merges`, set `vocab[new_index] = vocab[i1] + vocab[i2]`, and replace all non-overlapping occurrences left-to-right (e.g., `"aaa"` with `('a','a')` becomes `[X, 'a']`). Note: the toy lecture loop breaks ties by dict insertion order (`max(counts, key=counts.get)`), whereas Assignment 1 breaks ties lexicographically by byte pair.
- **Pre-tokenization:** GPT-2 uses a regex (`GPT2_TOKENIZER_REGEX`) to split text into initial chunks and runs BPE inside each chunk, so merges never cross a chunk boundary. The leading space is part of the chunk. Observed quirks:
  - Leading space is bundled with the following word (e.g., `" world"`).
  - A word at the start vs. middle of a string tokenizes differently (`"hello hello"`).
  - Long numbers split into few-digit tokens. The regex keeps a whole digit run as one chunk (` ?\p{N}+`); the split comes from the learned merges, which cover only short digit strings.
- **Tokenizer-free alternatives (mentioned as future directions):** ByT5, MEGABYTE, BLT, T-FREE, and (S2026) H-Net. Promising, but not yet scaled to the frontier.

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Course objective:**
   $$\text{accuracy} = \text{efficiency} \times \text{resources}$$
   (Algorithmic progress cited: **44×** less compute to reach AlexNet-level ImageNet accuracy in 2019 than in 2012, Hernandez & Brown 2020 `arxiv:2005.04305`.)

2. **Compression ratio (`lecture_01.py:565–569`):**
   $$\text{compression\_ratio} = \frac{\text{len}(\text{bytes}(\text{string}, \text{"utf-8"}))}{\text{len}(\text{indices})}$$
   - Units: **UTF-8 bytes per token**. Higher = shorter sequences = cheaper attention.
   - Worked example: `"Hello, 🌍! 你好!"` has **13 Unicode characters** and **20 UTF-8 bytes**. Under `ByteTokenizer`, `len(indices) == 20`, so `compression_ratio == 20 / 20 = 1.0`. Under `CharacterTokenizer`, `len(indices) == 13`, so `compression_ratio == 20 / 13 ≈ 1.54`.
   - S2026 rule-of-thumb (`lecture_01.py:276`): 1000 bytes → ~250 tokens (~4 bytes/token).

3. **Chinchilla preview rule (`lecture_01.py:336`):**
   $$D^* = 20 N^*$$
   - S2025 example: 1.4B params → ~28B tokens.
   - S2026 example: 70B params → ~1.4T tokens.

4. **Training FLOPs preview (S2026 `lecture_01.py:325, 393`):**
   $$C = 6 N D$$
   - Worked example in S2026: `6 * 70e9 * 1e12 = 4.2e23 FLOPs` (derived formally in [Lecture 02](02-pytorch-resource-accounting.md)). Counts non-embedding parameter matmuls ($2ND$ forward + $4ND$ backward); ignores input embedding lookup (no matmul) and quadratic $O(T^2)$ attention FLOPs.

---

## 5. Code & Implementation Patterns

Code excerpts from the Spring 2025 course repo are © 2025 Stanford University, used under the [MIT License](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/LICENSE).

**Source:** [`lecture_01.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_01.py) (Spring 2025)

Abstract interface (`lines 238–244`):
```python
class Tokenizer(ABC):
    """Abstract interface for a tokenizer."""
    def encode(self, string: str) -> list[int]:
        raise NotImplementedError

    def decode(self, indices: list[int]) -> str:
        raise NotImplementedError
```

GPT-2 pre-tokenization regex (`lines 483–484`):
```python
GPT2_TOKENIZER_REGEX = \
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

Core BPE merge primitive (`lines 533–544`):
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

Naive BPE training loop (`lines 722–744`):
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

## 6. Spring 2025 → Spring 2026 Delta

| Area | Spring 2025 ([`lecture_01.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_01.py)) | Spring 2026 ([`lecture_01.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_01.py)) |
|---|---|---|
| **Compute sponsor & A1 leaderboard** | Together AI; **90 min on H100** | Modal; **45 min on B200** (notes B200 = 2.25 PFLOP/s bf16 dense, 8 TB/s HBM) |
| **Tokenizer demo** | `tiktoken.get_encoding("gpt2")` | `tiktoken.get_encoding("o200k_base")` (200,019 tokens; referred to as GPT-5 tokenizer) + dumps vocab to file |
| **AI policy** | Brief warning ("use at your own risk") | Dedicated AI policy section requiring a pedagogical `AGENTS.md` guide |
| **New model / tech landscape** | Up to Llama 3.3, DeepSeek-V3/R1, Qwen 2.5 Max | Adds Kimi K1.5/K2.5, GLM-4.5/5, MiniMax M2.5, Xiaomi MiMo-V2, Qwen 3, OLMo 3, Nemotron 3, Marin 8B/32B; frames 2026 LMs as **autonomous agents** |
| **Architecture & training preview** | Transformer, RoPE, RMSNorm, SwiGLU, GQA, MLA, MoE, AdamW/Muon/SOAP | Adds **QK norm**, **Mamba-2/3**, **Gated DeltaNet**, **MTP**, **muP**, **aux-free MoE load balancing**, **H-Net** |
| **Explicit `6ND` snippet** | Not written in `lecture_01.py` | Adds `total_flops = 6 * 70e9 * 1e12` (`4.2e23`) and `C = 6 N D` in syllabus overview |
| **Code refactor** | Inline pair-counting in `train_bpe` | Extracted helper `count_adjacent_pairs(indices)` |
| **Framing in the recording** | — | Explicitly notes "from scratch" is a pedagogical selection; stresses prioritizing high value-per-time concepts and adding MoE, long-context, and agents |

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Toy `BPETokenizer.encode()` is $O(|\text{merges}| \cdot |\text{text}|)$:** Looping over *every* learned merge in `self.params.merges` is prohibitively slow for real corpora. Assignment 1 requires pre-tokenization, special-token preservation (e.g., `<|endoftext|>`), and only applying merges that actually occur.
2. **Decode can fail on arbitrary byte slices:** In `BPETokenizer.decode()`, `b"".join(bytes_list).decode("utf-8")` assumes valid UTF-8 sequences; partial multi-byte characters (like half of an emoji) raise `UnicodeDecodeError` unless `errors="replace"` is used.
3. **Byte-level BPE eliminates `UNK`, word-level does not:** Any valid UTF-8 string can be encoded starting from the 256 byte base tokens.
4. **Compression ratio ≠ vocabulary quality alone:** A huge vocab boosts compression ratio trivially while making embeddings sparse and bloating the softmax matrix (`|V| × d_model`).
5. **Small-scale intuitions don't automatically transfer:** What looks optimal at 100M params (e.g., attention vs. MLP FLOP balance) can change at 70B+.

---

## 8. Cross-Lecture Connections & Assignments

- **Next:** [Lecture 02: PyTorch, Resource Accounting](02-pytorch-resource-accounting.md) formalizes the `6ND` compute rule, memory accounting, and MFU.
- **Same Unit:** [Lecture 03: Architectures, Hyperparameters](03-architectures-hyperparameters.md) covers typical vocabulary sizes (30–50k monolingual vs. 100–250k multilingual) and weight tying.
- **Downstream Across Units:** [Lecture 09: Scaling Laws (Basics)](09-scaling-laws-basics.md) (Chinchilla $D^* \approx 20N^*$ previewed here), [Lecture 10: Inference](10-inference.md) (compression ratio → shorter KV cache & fewer decode steps), [Lecture 12: Evaluation](12-evaluation.md) (tokenizer-invariant bits-per-byte vs. perplexity), and [Lecture 14: Data Processing](14-data-processing.md) (corpus filtering/dedup feeding BPE training).
- **Unit Synthesis:** [Unit 1: Basics](../units/01-basics.md).
- **Holistic Maps & References:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Editions 2025 vs 2026](../editions-2025-vs-2026.md).
- **Assignment:** [Assignment 1 (Basics)](../assignments.md) — implement BPE tokenizer, Transformer, cross-entropy loss, AdamW, training loop; train on TinyStories and OpenWebText.

---

## 9. Sources & References

- **Spring 2025 lecture:** [`lecture_01.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_01.py)
- **Spring 2026 lecture:** [`lecture_01.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_01.py)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec01.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-01.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture01)
- **Companion lesson and quiz:** [Lecture 1](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=1)
- Key papers cited: Sennrich et al. 2016 (`arxiv:1508.07909`), Gage 1994, Kaplan et al. 2020 (`arxiv:2001.08361`), Hoffmann et al. 2022 (Chinchilla), Wei et al. 2022 (`arxiv:2206.07682`), Hernandez & Brown 2020 (`arxiv:2005.04305`), Karpathy *Let's build the GPT tokenizer* (`https://www.youtube.com/watch?v=zduSFxRajkE`).
