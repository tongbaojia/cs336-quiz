# Lecture 14 — Data II: Processing, Deduplication, Mixing & Synthetic Data

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 14 (`s2025-L14`) |
| **Title** | Data II — Processing (S2025) / Data: Filtering, Deduplication, Mixing, Synthetic Data (S2026) |
| **Unit** | Unit 4: Data & Evaluation |
| **Instructor** | Percy Liang |
| **Date (S2025)** | 2025-05-15 |
| **Source Type** | Executable lecture (`lecture_14.py` in both S2025 and S2026) |
| **S2025 Video** | https://www.youtube.com/watch?v=9Cd0THLS1t0 |
| **S2026 Video** | https://www.youtube.com/watch?v=5sxHosTLPF8&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=14 (duration `1:24:46`) |
| **S2025 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_ |
| **S2026 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignments** | [Assignment 4: Data](../assignments.md) ([Qihong Ruan's assignment guide](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/assignments/a4.md)) |

---

## 2. Core Thesis & Big Picture

Lecture 13 surveyed *where* data originates; Lecture 14 details the **algorithms that transform raw web dumps into training tokens**:
1. **Transformation** (S2026): HTML, PDFs, and code repositories → linearized text.
2. **Filtering** (unified framework): given a small **target set** $T$ and huge **raw set** $R$, select $T' \subseteq R$ matching $T$ with a fast, generalizing scorer (KenLM, fastText, DSIR).
3. **Deduplication**: remove exact and near-duplicates in **linear time** via hashing (exact group-by, Bloom filters, MinHash + LSH, suffix arrays).
4. **Data Mixing** (S2026): allocate domain weights without silently over-epoching scarce high-quality sources (UniMax, RegMix, simulated epoching).
5. **Post-Training & Synthetic Data** (S2026): environments, prompts, and teacher trajectories (OpenThoughts, SWE-smith, SWE-Zero, SWE-rebench).

> *"Now you have the tools (mechanics), just have to spend time with data (intuitions)."* (`lecture_14.py:36`)

---

## 3. Key Concepts & Mechanics

### 3.1 Transformation (S2026 `lecture_14.py:39–58`)
Raw data is *not* plain text—it is HTML, PDFs (arXiv), or repository directories.
- **HTML → text:** strip boilerplate (navigation, ads); rule-based tools (`trafilatura`, `resiliparse`, `jusText`, `lynx`). Inherently lossy (images, tables); extractor choice changes downstream accuracy (DCLM).
- **FinePDFs** (HuggingFace): source PDFs from Common Crawl, recrawl truncated PDFs, run fast OCR (**RolmOCR** VLM or **Docling**), heavy cleanup/filtering; much layout semantics is still lost.

### 3.2 Unified Filtering Framework (S2025 `lecture_14.py:209–230`)
| Method | Type | Score$(x)$ | Keep Rule |
|---|---|---|---|
| **KenLM** | Generative $n$-gram model of $T$ | $p_T(x)$ (or perplexity) | Keep if score ≥ threshold (stochastic) |
| **fastText** | Discriminative classifier | $p(T \mid x)$ | Keep if score ≥ threshold (stochastic) |
| **DSIR** | Importance resampling | $p_T(x) / p_R(x)$ | Resample proportional to score |

- **KenLM (Kneser–Ney smoothing):** fast count-and-normalize $n$-gram LM; Kneser–Ney backs off to lower orders for unseen $n$-grams. **CCNet** scores each page by perplexity under a Wikipedia KenLM and splits each language into equal thirds: head, middle, tail. The **head** (lowest-perplexity 1/3) is the most Wikipedia-like. (The lecture says it sorts *paragraphs* and keeps the top 1/3; in the paper, paragraphs are the dedup unit and the split is per page.) LLaMA's Common Crawl data went through the CCNet pipeline.
- **fastText:** bag of *word embeddings* (embed → average → linear head), reducing parameters from $V \cdot K$ to $H(V + K)$ when $K$ is larger than about $H$ (lecture example $V=8192, H=16, K=64$: 524,288 → 132,096). Uses the **hashing trick** to bound unbounded $n$-gram features into a fixed table (e.g., **10M bins**). Trained with parallel asynchronous SGD and linearly decaying learning rate. For binary quality filtering ($K=2$) there is no parameter saving; it is simply a fast linear classifier.
- **DSIR** ([Xie et al., 2023](https://arxiv.org/abs/2302.03169)): fits hashed $n$-gram models to *both* $T$ (target) and $R$ (proposal), then performs importance resampling ($w_i \propto p_T(x_i)/p_R(x_i)$; the paper samples without replacement). Preserves diversity more principledly than classification; slightly outperforms fastText on GLUE at comparable compute.

### 3.3 Filtering Applications (Language ID, Quality, Toxicity)
- **Language ID (`lid.176.bin`):** off-the-shelf fastText model covering **176 languages** (trained on Wikipedia, Tatoeba, SETimes). Dolma keeps **$p(\text{English}) \ge 0.5$**.
  - *Caveats:* poor on short sequences, low-resource languages, similar languages (Malay vs. Indonesian), code-switching (Spanish + English), and can drop English dialects.
  - *Multilingual compute tradeoff:* English was only **30% of BLOOM** (undertrained); frontier models are heavily multilingual because compute allows training all languages well.
- **Domain-specific filtering — OpenWebMath** (the lecture calls it OpenMathText) ([arXiv:2310.06786](https://arxiv.org/pdf/2310.06786)): LaTeX rules + ProofPile KenLM (`PPL < 15,000`) + fastText math classifier (threshold `0.17` if math present, `0.8` otherwise) → **14.7B tokens**; 1.4B model beats models trained on 20× more general-domain data.
- **Quality filtering:**
  - *Heuristic camp (no ML quality filter):* C4, Gopher, RefinedWeb, FineWeb, Dolma. (The FineWeb-Edu subset does use a classifier.)
  - *Model-based camp:* **GPT-3** (linear word-feature classifier, pos = Wiki/WebText2/Books1/2, neg = CC; **stochastic Pareto keep**, $P(\text{keep}) = (2 - \text{score})^{-9}$), **LLaMA/RedPajama** (pos = pages *referenced* by Wikipedia), **DCLM** (fastText on OpenHermes-2.5 + ELI5 vs. RefinedWeb), **phi-1** (GPT-4 labeled 100K subset of Stack Python for educational value → random forest on codegen embeddings → 350M LM in the paper (the lecture says 1.3B) improved HumanEval **12.19% @ 96K steps → 17.68% @ 36K steps**).
- **Scale-dependent filtering (S2026 `lecture_14.py:134–138`):** No single optimal threshold! Training *longer* wants *more* (lower-quality) data; training *shorter* wants *less* (higher-quality) data.
- **Toxicity filtering (Dolma):** Jigsaw Toxic Comments (2018) Wikipedia talk-page labels (`toxic, severe_toxic, obscene, threat, insult, identity_hate`), trained as two fastText bigram classifiers: `nsfw` (positive = `{obscene}`, negative = all else) and `hate` (positive = `{toxic, severe_toxic, threat, insult, identity_hate}`, negative = `{unlabeled, obscene}`). Dolma removes sentences scoring above threshold rather than whole documents.

### 3.4 Deduplication: Exact, Bloom Filters, MinHash & LSH
**Why deduplicate** ([Lee et al., 2021](https://arxiv.org/pdf/2107.06499)): (1) train faster (fewer tokens), (2) reduce memorization (copyright & privacy), (3) limit train–test overlap. The lecture gives the first two; the third is from the paper (4.6% of C4 validation documents have a near-duplicate in the training set). The paper's models emitted about 10× less memorized text with perplexity no worse.
*Concrete example:* A single wedding-design product description appears **61,036 times in C4** (`lecture_14.py:377`).

**Design space:** (1) *Item* (sentence, paragraph, document), (2) *Match rule* (exact, shared sub-item, fraction of sub-items), (3) *Action* (remove all vs. remove all but one).
- **Hash functions:** cryptographic (`SHA-256`, collision-resistant, slow) vs. non-cryptographic (`MurmurHash`/`mmh3`, `CityHash`, `DJB2`, fast).
- **Exact dedup:** MapReduce group-by hash, keep one per bucket. C4 deduplicates exact **3-sentence spans** (warning: deleting a middle span breaks document coherence!).
- **Bloom filters:** compact bit array of length $m$ with $k$ hash functions. Supports insert + query (*no delete*). **One-sided error:** `"no"` is definite; `"yes"` may be a false positive. The lecture quotes a false-positive rate of $f = \mathbf{10^{-15}}$ for Dolma's paragraph dedup.
- **MinHash:** represents documents as sets of $n$-grams (shingles). A random hash $h$ defines a permutation; $\min_{x \in S} h(x)$ agrees for $A, B$ iff the first element of $A \cup B$ in that order lies in $A \cap B$, so $\Pr[h(A) = h(B)] = J(A, B)$.
- **Locality-Sensitive Hashing (LSH):** arrange $n = b \cdot r$ MinHashes into **$b$ bands of $r$ rows**. Two docs become a candidate pair iff **some band matches on all $r$ hashes** (AND within band, OR across bands). Increasing $r$ sharpens the S-curve and shifts threshold **right** (stricter); increasing $b$ shifts threshold **left** (looser).

### 3.5 Data Mixing (S2026 `lecture_14.py:331–406`)
Baselines: vibes, uniform ($p(s) \propto 1$), proportional ($p(s) \propto N_s$).
- **Key trap (hidden epoching):** Putting 50% weight on a scarce 10B high-quality source in a 1T-token run silently trains **50 epochs** on it → overfitting!
- **UniMax** ([arXiv:2304.09151](https://arxiv.org/abs/2304.09151)): sample uniformly subject to a **hard cap $C$ on epochs** per source, $p(s)\,T_{\text{train}}/N_s \le C$, redistributing leftover token budget uniformly across uncapped sources.
- **Regression-based mixing (RegMix)** ([arXiv:2407.01492](https://arxiv.org/abs/2407.01492)): sample mixtures (e.g., Dirichlet), train small proxies, fit regressor (linear / GBT) to predict eval loss, optimize. Two hopes: regressor accurate at minimizer, and optimal mixture transfers from small to large scale.
- **Simulated epoching** ([arXiv:2501.11747](https://arxiv.org/pdf/2501.11747)): downsample *all* sources proportionally to the small-to-large token ratio so proxy runs experience the same epoching pressure as the full run.
- *(Not in the official lecture:)* **DoReMi** ([Xie et al., 2023](https://arxiv.org/abs/2305.10429)) uses Group DRO on excess loss over a reference model; 280M proxy weights transferred to 8B.

### 3.6 Post-Training & Synthetic Data (S2026 `lecture_14.py:409–460`)
Recipe: (1) define environments, (2) define tasks/prompts, (3) collect responses from a strong *teacher* model.
- **OpenThoughts** ([arXiv:2506.04178](https://arxiv.org/abs/2506.04178)): **1.2M examples**, **QwQ-32B** as teacher (question sources tested: 27 for code, 21 for math, 14 for science). Key findings: **16 samples/prompt** helped; **better models ≠ better teachers** (QwQ-32B beat DeepSeek-R1 as teacher!); answer filtering gave no significant gain; using only the top 1–2 question sources beat mixing in more for diversity.
- **SWE-smith** ([arXiv:2504.21798](https://arxiv.org/abs/2504.21798)): inject bugs with LM into **128 GitHub repos → 50K tasks**.
- **SWE-Zero** ([arXiv:2604.01496](https://arxiv.org/abs/2604.01496)): building thousands of Docker images is an infrastructure nightmare; strong models have an internal "world model" of code semantics and can solve many PRs *without* execution feedback. **300K** non-exec trajectories from **150K GitHub PRs** (OpenHands scaffold, future git commits removed to stop "git hacking", distilled from Qwen3-Coder-480B) + **13K** exec-required (SWE-Hero).
- **SWE-rebench** ([arXiv:2505.20411](https://arxiv.org/pdf/2505.20411)): **21K** interactive Python SWE tasks from 3.4K repos (450K PRs; Qwen 2.5-72B-Instruct installed dependencies & scored PR quality).
- **SWE-ZERO-12M-trajectories:** scaled SWE-Zero to **12M agent trajectories** on SWE-rebench-v2 (32K exec + 120K non-exec) using `mini-coder-1.7b` (50.4 `pass@100`) and `mini-swe-agent`.

---

## 4. Equations & Back-of-the-Envelope Rules

### 4.1 Bloom Filter False-Positive Rate (`lecture_14.py:481–512`)
Given $m$ bits, $k$ independent hash functions, $n$ inserted items:
$$f = \left(1 - \left(1 - \frac{1}{m}\right)^{kn}\right)^k \approx \left(1 - e^{-kn/m}\right)^k$$
Minimizing the asymptotic form over $k$ for fixed memory-per-item ratio $m/n$ sets the bit fill fraction to $1/2$:
$$k^{\star} = \frac{m}{n} \ln 2 \qquad \Longrightarrow \qquad f^{\star} \approx \left(\frac{1}{2}\right)^{k^{\star}}$$

**Worked examples:**
- **Lecture setting ($m = 1000, k = 10, n = 100$):**
  - Single-bit occupied probability: $1 - (1 - 1/1000)^{1000} = \mathbf{0.632305}$
  - False-positive rate: $f = 0.632305^{10} = \mathbf{0.010216}$ (~1.02%)
  - Optimal $k^{\star} = 10 \ln 2 = \mathbf{6.9315}$ $\implies$ $f^{\star} = 0.5^{6.9315} = \mathbf{0.008193}$ (~0.82%).
- **Dolma setting ($f = 10^{-15}$):**
  - $k^{\star} = -\log_2(10^{-15}) = \mathbf{49.83}$ ($\approx 50$ hashes)
  - $m/n = k^{\star} / \ln 2 = \mathbf{71.89}$ bits/item ($\approx 9$ bytes per paragraph!).

### 4.2 Jaccard, MinHash & LSH S-Curve (`lecture_14.py:554–652`)
$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}, \qquad \Pr[h_{\min}(A) = h_{\min}(B)] = J(A, B)$$
For $n = b \cdot r$ MinHashes split into $b$ bands of $r$ rows:
$$P_{\text{collide}}(s) = 1 - (1 - s^r)^b, \qquad s^{\star} \approx \left(\frac{1}{b}\right)^{1/r}$$

**Worked S-curve values from `lecture_14.py:630–642`:**
| $(b, r)$ | $s^{\star} = (1/b)^{1/r}$ | $s=0.70$ | $s=0.75$ | $s=0.80$ | $s=0.85$ | $s=0.90$ | $s=0.95$ | $s=0.98$ |
|---|---|---|---|---|---|---|---|---|
| $(10, 10)$ | 0.7943 | 0.2491 | 0.4399 | 0.6789 | 0.8884 | 0.9863 | 0.9999 | 1.0000 |
| $(10, 20)$ | 0.8913 | 0.0080 | 0.0313 | 0.1095 | 0.3265 | 0.7264 | 0.9882 | 1.0000 |
| $(20, 20)$ | 0.8609 | 0.0158 | 0.0615 | 0.2070 | 0.5464 | 0.9252 | 0.9999 | 1.0000 |

- Example `b=5, r=10, s=0.8`: $s^r = 0.107374$, $P_{\text{collide}} = \mathbf{0.433308}$.
- **Lee et al. (2021) setting ($n=9000$: $b=450$ bands of $r=20$ rows):**
  - $s^{\star} = (1/450)^{1/20} = \mathbf{0.7368}$
  - $P_{\text{collide}}(0.80) = 1 - (1 - 0.80^{20})^{450} = \mathbf{0.9946}$ (catches $\ge 0.8$ near-duplicates; $P_{\text{collide}}(0.50) = \mathbf{0.00043}$)
  - $P_{\text{collide}}(s^{\star}) = 1 - (1 - 1/450)^{450} = \mathbf{0.6325} \approx 1 - 1/e = \mathbf{0.6321}$.
  - *(Note: `lecture_14.py` swaps $b$ and $r$ to `b=20, r=450`, which yields $s^\star = 0.9934$ and $P_{\text{collide}}(0.80) \approx 10^{-43}$; see Section 9.)*

### 4.3 Data Mixing Epoch Calculation (S2026 `lecture_14.py:357–401`)
$$\text{epochs}(s) = \frac{p(s) \cdot T_{\text{train}}}{N_s}$$
- Given $N_{\text{low}} = 10\text{T}$, $N_{\text{high}} = 10\text{B}$, $T_{\text{train}} = 1\text{T}$, naive $p = \{0.5, 0.5\}$:
  - `low_num_epochs` $= 0.5\text{T} / 10\text{T} = \mathbf{0.05}$
  - `high_num_epochs` $= 0.5\text{T} / 10\text{B} = \mathbf{50.0}$ epochs (severe overfitting!).
- **Simulated epoching:** small run = 10B, large run = 1T $\implies$ `ratio = 0.01`; downsample both pools by 0.01 ($N_{\text{low}}' = 100\text{B}$, $N_{\text{high}}' = 100\text{M}$) so proxy optimization sees the exact same epoching pressure.

---

## 5. Code & Implementation Patterns

### 5.1 fastText Bag of Word Embeddings (`lecture_14.py:119–136`, S2025)
```python
V, H, K = 8192, 16, 64              # Vocabulary, hidden dimension, classes
W = nn.Embedding(V, H)              # Embedding parameters (V x H)
U = nn.Linear(H, K)                 # Head parameters (H x K)
y = softmax(U(W(x).mean(dim=0)))    # Output probabilities (K)
# H*(V + K) = 132,096 parameters (vs. V*K = 524,288 for bag of words)
num_bins = 8  # In practice, 10M bins
hashed_x = [mmh3.hash(bigram) % num_bins for bigram in x]
```

### 5.2 GPT-3 Stochastic Pareto Keep Rule (`lecture_14.py:298–299`, S2025; S2026 `109–110`)
```python
def keep_document(score: float) -> bool:
    return np.random.pareto(9) > 1 - score
```

### 5.3 Exact Deduplication — MapReduce Pattern (`lecture_14.py:423–429`, S2025; S2026 `198–204`)
```python
items = ["Hello!", "hello", "hello there", "hello", "hi", "bye"]
hash_items = itertools.groupby(sorted(items, key=mmh3.hash), key=mmh3.hash)
deduped_items = [next(group) for h, group in hash_items]
```

### 5.4 Bloom Filter Build & Query (`lecture_14.py:523–546`, S2025)
```python
def build_table_k(items: list[str], num_bins: int, k: int):
    table = bitarray(num_bins)
    table.setall(0)
    for item in items:
        for seed in range(k):
            h = mmh3.hash(item, seed) % num_bins
            table[h] = 1
    return table

def query_table_k(table: bitarray, item: str, num_bins: int, k: int):
    return int(all(
        table[mmh3.hash(item, seed) % num_bins]
        for seed in range(k)
    ))
```

### 5.5 MinHash & LSH Collision Probability (`lecture_14.py:574–575, 624–627`, S2025; S2026 `242–243, 292–295`)
```python
def minhash(S: set[str], seed: int):
    return min(mmh3.hash(x, seed) for x in S)

def get_prob_collision(sim, b, r):
    prob_match = sim ** r                        # All r hashes in a fixed band match
    prob_collision = 1 - (1 - prob_match) ** b   # Some band matches
    return prob_collision
```

---

## 6. Spring 2025 → Spring 2026 Delta

| Area | Spring 2025 ([`lecture_14.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py)) | Spring 2026 ([`lecture_14.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py)) |
|---|---|---|
| **Transformation** | Not a separate section | Adds **`transformation()`**: HTML→text tools + **FinePDFs** (RolmOCR / Docling) |
| **Filtering code** | Full demos: `kenlm_main()`, `fasttext_main()`, `dsir_main()`, `importance_sampling()` | Streamlined to framework summary + `lid.176`, OpenWebMath, GPT-3, LLaMA, phi-1, Dolma toxicity |
| **Scale-dependent filtering** | Not explicit | Explicit section: shorter runs want higher quality/less data; longer runs want more data |
| **Deduplication** | Exact + **Bloom filter** + MinHash + LSH | Exact + MinHash + LSH (Bloom filter removed from S2026 script) |
| **Data mixing** | Absent | Full **`data_mixing()`**: epoching trap (50×), **UniMax**, **RegMix**, **simulated epoching** |
| **Post-training / synthetic** | In L13 (Alpaca, Vicuna, etc.) | Full **`post_training_data()`** in L14: **OpenThoughts**, **SWE-smith**, **SWE-Zero**, **SWE-rebench**, **SWE-ZERO-12M** |

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **KenLM returns $\log_{10} p$, NOT $\ln p$!** S2025 `lecture_14.py:81–85` writes `math.exp(-score / num_tokens)`, which is wrong because `kenlm.Model.score()` uses base-10 log probabilities. Use `10 ** (-score / num_tokens)` or `model.perplexity(content)`. Also, `score()` and `full_scores()` add `<s>` and `</s>` by default, so adding them to the text by hand, as the demo does, counts them twice.
2. **Bloom filter FPR formula bug in demo:** S2025 `lecture_14.py:462,475` computes `num_mistakes / (len(items) + num_mistakes)` (which is `FP / (TP + FP)` = false discovery rate, not FPR!). True FPR is `num_mistakes / len(non_items)`.
3. **Past $k^{\star}$, more hash functions *hurt* a Bloom filter:** Saturating the bit array raises false positives.
4. **C4's 3-sentence exact dedup damages coherence:** Excising a span from the middle of a document leaves dangling context.
5. **Better model ≠ better synthetic teacher:** OpenThoughts found QwQ-32B beat DeepSeek-R1 as a teacher for student distillation, and simple answer filtering didn't help.
6. **Hidden epoching breaks small-scale mixing sweeps:** Always convert mixture weights $p(s)$ to realized epochs $p(s) T_{\text{train}} / N_s$.

---

## 8. Cross-Lecture Connections & Assignments

- **Unit synthesis:** [Unit 4: Evaluation & Data](../units/04-data.md).
- **Tokenization ([Lecture 01](01-overview-tokenization.md)):** Filtered and deduplicated text feeds tokenizer training and defines the realized token budgets $N_s$ used in data-mixing equations.
- **Evaluation ([Lecture 12](12-evaluation.md)):** Defines downstream quality used to validate extractors, filters, and data mixtures.
- **Data Curation ([Lecture 13](13-data-curation.md)):** Supplies the raw snapshots (Common Crawl WARC, GitHub, arXiv) and copyright constraints fed into L14's pipeline.
- **Scaling Laws ([Lecture 09](09-scaling-laws-basics.md), [Lecture 11](11-scaling-laws-details.md)):** RegMix and simulated epoching mirror scaling-law methodology—making small runs predictive of large runs.
- **Alignment & RLVR ([Lecture 15](15-alignment-sft-rlhf.md), [Lecture 16](16-alignment-rlvr.md)):** Synthetic reasoning/SWE trajectories (OpenThoughts, SWE-Zero, SWE-rebench) feed SFT and RL stages.
- **Assignment:** **[Assignment 4: Data](../assignments.md)** — implement the WARC extractor, fastText LID + heuristic filters, and MinHash + LSH deduplication engine.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Errata in the Official Materials

- S2025 [`lecture_14.py:85`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L85): KenLM's `score()` returns $\log_{10} p$, so perplexity should be `10 ** (-score / num_tokens)`, not `math.exp(...)`. The demo also adds `<s>` and `</s>` by hand, which KenLM already does by default.
- S2025 [`lecture_14.py:462`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L462) and [`:475`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L475): `num_mistakes / (len(items) + num_mistakes)` is the false *discovery* rate. The false-positive rate divides by `len(non_items)`.
- S2026 [`lecture_14.py:371`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py#L371): the UniMax cap is missing a denominator. Epochs are $p(s) \cdot \text{num\_training\_tokens} / \allowbreak \text{num\_tokens}(s) \le C$.
- S2026 [`lecture_14.py:401`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py#L401): the comment "More mass on high quality data" was carried over from the earlier example; this mixture puts 0.7 on the low-quality source.
- S2025 [`lecture_14.py:97`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L97), CCNet: the lecture sorts paragraphs and keeps the top third. In the paper, perplexity is computed per page and each language is split into three equal parts.
- S2025 [`lecture_14.py:317`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L317) and S2026 [`lecture_14.py:126`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py#L126), phi-1: the HumanEval comparison (12.19% vs. 17.68%) is for the paper's 350M-parameter models, not 1.3B.
- S2025 [`lecture_14.py:280`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L280) and S2026 [`lecture_14.py:97`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py#L97), "OpenMathText": the dataset in [2310.06786](https://arxiv.org/abs/2310.06786) is called OpenWebMath.
- S2025 [`lecture_14.py:332`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L332), Dolma `hate` classifier: the lecture writes `positive = {unlabeled, obscene}, negative = all else`, inverting the classes. In Soldaini et al. (2024), `{unlabeled, obscene}` is the negative class and the remaining five Jigsaw toxic labels (`toxic, severe_toxic, threat, insult, identity_hate`) are positive.
- S2025 [`lecture_14.py:517`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L517) and [`:525`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L525): `bitarray(num_bins)` allocates uninitialized bits in Python's `bitarray` library; call `table.setall(0)` before inserting items.
- S2025 [`lecture_14.py:644`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py#L644) and S2026 [`lecture_14.py:313`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py#L313), Lee et al. (2021) LSH setting: the lecture writes `b = 20, r = 450` (bands, rows) because Lee et al. use the opposite letter convention ($r = 450$ buckets/bands, $b = 20$ hashes per bucket). In MMDS / `lecture_14.py` notation, `b = 20, r = 450` gives $s^\star = 0.9934$ and $P_{\text{collide}}(0.8) \approx 10^{-43}$; the actual Lee et al. setting is **$b = 450$ bands of $r = 20$ rows** ($s^\star = 0.7368$, $P_{\text{collide}}(0.8) = 0.9946$).

---

## 10. Sources & References

- **Spring 2025 lecture:** [`lecture_14.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_14.py)
- **Spring 2026 lecture:** [`lecture_14.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec14.md), [Qihong Ruan, Assignment 4 guide](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/assignments/a4.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-14.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture14)
- **Companion lesson and quiz:** [Lecture 14](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=14)
- Key papers: CCNet ([1911.00359](https://arxiv.org/pdf/1911.00359)), fastText ([1607.01759](https://arxiv.org/pdf/1607.01759)), DSIR ([2302.03169](https://arxiv.org/abs/2302.03169)), Dedup Makes LMs Better ([2107.06499](https://arxiv.org/pdf/2107.06499)), OpenWebMath ([2310.06786](https://arxiv.org/pdf/2310.06786)), phi-1 ([2306.11644](https://arxiv.org/pdf/2306.11644)), UniMax ([2304.09151](https://arxiv.org/abs/2304.09151)), RegMix ([2407.01492](https://arxiv.org/abs/2407.01492)), Simulated Epoching ([2501.11747](https://arxiv.org/pdf/2501.11747)), OpenThoughts ([2506.04178](https://arxiv.org/abs/2506.04178)), SWE-smith ([2504.21798](https://arxiv.org/abs/2504.21798)), SWE-Zero ([2604.01496](https://arxiv.org/abs/2604.01496)), SWE-rebench ([2505.20411](https://arxiv.org/pdf/2505.20411)), MMDS Ch. 3, LSH ([book site](http://www.mmds.org/)).
