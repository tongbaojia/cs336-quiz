# Lecture 14 — Data II: Processing, Deduplication, Mixing & Synthetic Data

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 14 |
| **Title** | Data: Filtering, Deduplication, Mixing, Synthetic Data |
| **Unit** | [Unit 4: Evaluation & Data](../units/04-data.md) |
| **Instructor** | Percy Liang |
| **Date** | 2026-05-13 |
| **Source Type** | Executable lecture (`lecture_14.py`) |
| **Video** | [YouTube (`5sxHosTLPF8`, 1:24:46)](https://www.youtube.com/watch?v=5sxHosTLPF8&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=14) |
| **Assignments** | [Assignment 4: Data](../assignments.md) ([Qihong Ruan's assignment guide](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/assignments/a4.md)) |

---

## 2. Core Thesis & Big Picture

[Lecture 13](13-data-curation.md) surveyed *where* training data comes from; Lecture 14 follows a raw crawl through the algorithms that turn it into tokens:
1. **Transformation:** flatten two-dimensional HTML, PDFs, and code repositories into linear token streams.
2. **Filtering (unified framework):** given a small **target set** $T$ and a huge **raw pool** $R$, extract $T' \subseteq R$ resembling $T$ using a fast, generalizing scorer (KenLM, fastText, or a classifier trained on LLM-labeled prompts).
3. **Deduplication:** remove exact and near-duplicates in **linear time** via hashing (group-by hash, Bloom filters, MinHash + LSH, suffix arrays).
4. **Data Mixing:** choose source sampling weights without silently over-epoching scarce high-quality pools (UniMax, RegMix, Olmix, simulated epoching).
5. **Post-Training & Synthetic Data:** build environments, tasks, and teacher trajectories for reasoning and software engineering (OpenThoughts3, SWE-smith, SWE-rebench, SWE-Zero, SWE-ZERO-12M).

---

## 3. Key Concepts & Mechanics

### 3.1 Transformation: HTML & PDF to Text
Raw data is not plain text; it arrives as HTML pages, PDFs (drawing commands with glyph coordinates), or repository trees.
- **HTML → text:** strip boilerplate (navigation, ads, footers) and linearize main content. Rule-based tools (`resiliparse`, `trafilatura`, `jusText`, `lynx`) are fast enough to run on an entire crawl, though inherently lossy (images, nested tables). Extractor choice moves downstream accuracy. DCLM trained the same 1.4B-parameter model on each extractor's output (CORE = the 22 least noisy tasks, EXTENDED = all 53; higher is better): `trafilatura` 24.5 / 12.5, `resiliparse` 24.1 / 13.4, Common Crawl's WET files 20.7 / 12.2. DCLM chose `resiliparse` because it is ~8× faster at similar scores.
- **PDFs — FinePDFs (Hugging Face, 2025):** yielded **>3T tokens** from files making up only **~0.6%** of Common Crawl.
  1. **Refetch:** Common Crawl truncated files at 1 MB (5 MB since 2025), cutting off ~2% of HTML pages and **25.6%** of PDFs in a 2023 crawl (a truncated PDF usually cannot open). Of 303M refetch candidates, 162M downloaded and 137M were real PDFs.
  2. **Route:** a small XGBoost classifier routes scans to **RolmOCR** (VLM, ~5 pages/s on H100) and embedded-text PDFs to **Docling** (quantized CPU, ~1.4 s/page).
  3. **Clean up (cost-ordered):** boilerplate removal → language ID → cheap **exact dedup** (drops ~50% of files before the expensive model filter) → model-based quality filter → fuzzy MinHash dedup (32 bands × 10 rows, larger than FineWeb's 14 × 8 because PDFs are longer).

### 3.2 Unified Filtering Framework
Language ID, quality filtering, and toxicity filtering share one template: given target $T$ and raw pool $R$, fit a cheap scorer and keep documents by hard threshold or stochastic draw. Desiderata: **generalize** beyond $T$ (so $T'$ is much larger and more diverse) and run **extremely fast** (scoring ~100T raw tokens must cost a tiny fraction of training).

| Tool | Model | Score$(x)$ | Needs Negatives? |
|---|---|---|---|
| **KenLM** | Generative 5-gram LM of $T$ (Kneser–Ney smoothing) | $p_T(x)$, usually as perplexity | No |
| **fastText** | Linear classifier on averaged word embeddings + hashed $n$-grams (~10M bins) | $p(T \mid x)$ | Yes (random sample of $R$) |

- **KenLM perplexity:** $\mathrm{perplexity}(x) = \exp(-\ln p(x) / N_{\text{tok}})$. Low perplexity means "reads like $T$." Trap: `kenlm.Model.score()` returns $\log_{10} p$, so compute `10 ** (-score / n)`.
- **fastText:** averages word + hashed word-$n$-gram embeddings into one linear head, running fast on CPUs. For $K$ classes with hidden dim $H$, parameters are $H(V+K)$ vs. $V \cdot K$ for bag-of-words; for binary filtering ($K=2$) it is simply a fast linear classifier.
- **Heuristic vs. model-based camps:** C4, Gopher, RefinedWeb, FineWeb, and Dolma avoid trained quality classifiers to limit classifier bias; GPT-3, LLaMA, and DCLM use model-based filtering, which has become the norm.
- **Prompt-labeled target sets (`phi-1`):** instead of naming an existing corpus for $T$, prompt a strong LM to rate a sample of $R$ and train a cheap classifier to cover the rest. `phi-1` had GPT-4 rate ~100K Python samples from The Stack and StackOverflow for educational value, then trained a random forest on code-model embeddings. On HumanEval, a 350M model jumped from **12.19% @ 96K steps** (unfiltered) to **17.68% @ 36K steps** (filtered). FineWeb-Edu did the same for web text: Llama-3-70B scored 460K pages from 0 to 5, and pages a small classifier scored ≥ 3 were kept.

### 3.3 Filtering Applications & Scale-Dependent Cutoffs
- **Language ID (`lid.176.bin`):** fastText over **176 languages** (trained on Wikipedia, Tatoeba, SETimes); Dolma keeps $p(\text{English}) \ge 0.5$. Works well on long text; struggles on short text, dialects, close pairs (Malay vs. Indonesian), and code-switching.
- **Math — OpenWebMath** ([arXiv:2310.06786](https://arxiv.org/abs/2310.06786)): stacked filters from cheap to careful—LaTeX/math markup rules → ProofPile KenLM (`PPL < 15,000`) → fastText classifier (threshold **0.17** with math markup, **0.8** without) → **14.7B tokens**; 1.4B models trained on it beat models trained on 20× more general text at math.
- **Quality filters:**
  - **GPT-3:** linear word-feature classifier (pos = Wikipedia, WebText2, Books1, Books2; neg = CC) with **stochastic Pareto keep**, `np.random.pareto(9) > 1 - score`, giving $P(\text{keep}) = (2 - \text{score})^{-9}$ (score 1.0 → 1.00, 0.9 → 0.42, 0.5 → 0.026, 0.0 → 0.002).
  - **LLaMA / RedPajama:** linear classifier with positives = pages *referenced* by Wikipedia.
  - **DCLM:** fastText trained on OpenHermes-2.5 + ELI5 positives, keeping roughly the top **10%**.
- **Toxicity (Dolma):** fastText bigram classifiers trained on Wikipedia talk-page Jigsaw comments (six categories: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`), removing flagged sentences rather than whole documents.
- **No cutoff is best at every scale:** A quality classifier has no intrinsic notion of quality—the positive set *is* the definition. Moreover, optimal strictness depends on training duration. In a 157M-parameter run over 100 WARC files, DCLM-filtered text drops loss faster early, then rereads its small pool and overfits, while the full unfiltered pool finishes *lower* (the filtered run's loss turns up after about four passes). Nemotron-CC noted that FineWeb-Edu and DCLM discard ~90% of input, starving long runs: a 10B-token run over a 10B filtered subset reads it once, whereas a 200B-token run reads it 20 times (vs. 2 times over the 100B raw pool).

### 3.4 Deduplication: Exact, Bloom Filters, MinHash & LSH
**Why deduplicate** ([Lee et al., 2021](https://arxiv.org/abs/2107.06499)): (1) less wasted compute (same or better accuracy in fewer steps), (2) **~10× less verbatim memorization** (copyright/privacy), (3) less train–test leakage (**4.6%** of C4 validation docs had a near-duplicate in train). One 61-word blurb for wedding designs appears **61,036 times** in C4.

**Design space:** (1) *Item* (sentence, paragraph, document), (2) *Match rule* (exact, shared sub-item, fraction of shared sub-items), (3) *Action* (remove all vs. remove all but one). Comparing all pairs across $10^9$ docs requires $\sim 5 \times 10^{17}$ pairs, so hashing buys linear time (and runs *across* sources).
- **Hash functions:** fast non-cryptographic (`MurmurHash`/`mmh3`, `CityHash`, `DJB2`) beat slow cryptographic hashes (`SHA-256`) because a rare collision only costs one document.
- **Exact dedup:** MapReduce sort + group-by hash, keep one per bucket. Precise and scalable, misses near-duplicates (`'Hello!'` vs `'hello'`). C4 removes repeated **3-sentence spans**, which catches copied passages but can leave incoherent holes mid-article.
- **Bloom filters (streaming exact dedup):** bit array of length $m$ with $k$ hash functions; insert + query (no delete). **One-sided error:** `"no"` is guaranteed; `"yes"` can be a false positive. Each factor of 10 in $f$ costs ~4.8 bits per item. Dolma deduplicates paragraphs at $f = 10^{-6}$: ~20 hashes and ~29 bits (**3.6 bytes**) per paragraph.
- **MinHash + LSH (near-duplicates):** represent each document as a set of word $n$-grams (shingles) and measure **Jaccard similarity** $J(A, B) = |A \cap B| / |A \cup B|$. A random hash induces a random permutation, so $\Pr[\min_{x \in A} h(x) = \min_{x \in B} h(x)] = J(A, B)$. **LSH** arranges $n = b \cdot r$ MinHashes into **$b$ bands of $r$ rows** and flags a pair iff *some* band matches in *all* $r$ rows (AND within band, OR across bands). More rows $r$ steepen the S-curve and push the threshold right (stricter); more bands $b$ push it left (looser).
- **Suffix arrays:** MinHash catches whole-document similarity; for copied passages inside otherwise distinct documents, Lee et al. use a suffix array to remove exact repeats of $\ge 50$ tokens.

### 3.5 Data Mixing
Given clean sources (web, code, papers, books, Wikipedia—or cells of a topic × quality grid as in Nemotron and OLMo), training samples source $s$ with probability $p(s)$. Simple baselines: intuition, uniform ($p(s) \propto 1$), proportional ($p(s) \propto N_s$), or **temperature sampling** $p(s) \propto N_s^{1/\tau}$ interpolating between proportional ($\tau = 1$) and uniform ($\tau = \infty$).
- **Hidden epoching trap:** weights hide repetition counts, $\text{epochs}(s) = p(s)\,T_{\text{train}} / N_s$. A 50/50 split of 10T low-quality and 10B high-quality tokens over a 1T-token run reads the low pool 0.05 times and the high pool **50 times** (severe overfitting).
- **UniMax** ([arXiv:2304.09151](https://arxiv.org/abs/2304.09151)): sample uniformly subject to a hard **epoch cap $C$** per source, $p(s)\,T_{\text{train}}/N_s \le C$, redistributing leftover budget to larger sources. Up to ~4 epochs, repeated text is nearly as good as new ([Muennighoff et al., 2305.16264](https://arxiv.org/abs/2305.16264)); at $C = 4$ above, the 10B pool gets 40B tokens = 4% of the run.
- **Regression-based mixing — RegMix & Olmix:**
  1. Sample candidate mixtures (e.g., Dirichlet) and train a small proxy model on each.
  2. Fit a regressor (linear, log-linear, or boosted trees) from mixture weights to downstream eval loss.
  3. Optimize predicted loss and train the full model on the winner.
  - **RegMix** ([arXiv:2407.01492](https://arxiv.org/abs/2407.01492)): 512 proxies of 1M params on 1B tokens each (~2% of a 1B run's FLOPs). Olmix reports that the public RegMix code trains models closer to 15M.
  - **Olmix** ([arXiv:2602.12237](https://arxiv.org/abs/2602.12237), OLMo 3): found 1M proxies too small (rank correlation 0.73 with 1B models vs. **0.90** for 30M proxies); recommends at least $3(m+1)$ proxy runs for $m$ sources (~150 runs for 50 sources) and caps epochs during optimization.
  - **Failure modes:** overfitting to the eval suite, extrapolation at simplex boundaries, and scale transfer failure.
- **Simulated epoching** ([arXiv:2501.11747](https://arxiv.org/abs/2501.11747)): a 10B-token proxy at 90% high-quality reads the 10B pool 0.9× and looks great, hiding the 90× repetition a 1T run suffers. Fix: **shrink every source pool by the same ratio** as the proxy run ($10\text{B}/1\text{T} = 1/100 \implies$ 100B and 100M pools) so the proxy feels identical epoch pressure and chooses a balanced mix (~70/30). Mirrors $\mu\text{P}$'s principle of making small scale look like large scale (caveat: tiny sources can shrink too small to evaluate).

### 3.6 Post-Training & Synthetic Data
Post-training data mirrors evaluation tasks via three ingredients: **environments**, **tasks/prompts**, and **teacher responses**.
- **Reasoning — OpenThoughts3** ([arXiv:2506.04178](https://arxiv.org/abs/2506.04178)): **1.2M examples** built from ablations across 27 code, 21 math, and 14 science sources. Key findings:
  - Top 1–2 sources per domain beat mixing many (for code questions, 2 sources beat 16 by ~5 points averaged over the benchmarks).
  - Filtering questions helped: keep those an LLM rates hard (code) or answers at length (math, science).
  - Sampling **16 responses/prompt** scales cheaply (~75K prompts → 1.2M examples).
  - **Stronger model $\neq$ better teacher:** QwQ-32B taught ~2 points better than DeepSeek-R1 (code 1.9, math 2.6) although R1 scores higher on several benchmarks. The paper gives no cause.
  - Answer filtering did not beat keeping all responses.
- **Software engineering — the environment bottleneck:** installing and testing historical commits across thousands of Docker images is painful. Datasets span a spectrum of realism vs. convenience:

| Dataset | Tasks | Environment | Scale |
|---|---|---|---|
| **SWE-smith** ([2504.21798](https://arxiv.org/abs/2504.21798)) | Synthetic (LM injects bugs that break tests) | 128 repos made runnable by an agent | 50K tasks |
| **SWE-rebench** ([2505.20411](https://arxiv.org/abs/2505.20411)) | Real (~450K GitHub PRs, filtered) | Qwen2.5-72B-Instruct writes install steps & scores PRs | 21K tasks, 3.4K repos |
| **SWE-Zero** ([2604.01496](https://arxiv.org/abs/2604.01496)) | Real GitHub PRs | None (generic read/edit sandbox, future commits stripped to prevent git hacking) | 300K trajectories, 150K PRs |
| **SWE-ZERO-12M** | Real (SWE-rebench-v2: 32K exec + 120K non-exec) | None (`mini-coder-1.7b` × 100 samples, `mini-swe-agent`) | 12M trajectories, 123K PRs (112B tokens) |

- **SWE-Zero findings:** strong models resolve many issues via an internal world model without running code (MiniMax-M2.5 gets 80.2% on SWE-bench Verified with execution vs. 69.5% without). Teacher Qwen3-Coder-480B still tried executing code on 35% of trajectories (dropped). Combining non-execution pre-scale with executed fine-tuning (**SWE-Hero**, 13K trajectories) works best sequentially on a 32B model: SWE-Hero only **55.7%** vs. SWE-Zero only **57.5%** vs. SWE-Zero → SWE-Hero **62.2%** on SWE-bench Verified. SWE-ZERO-12M targets mid-training for tool use, leaving correctness to later stages.

---

## 4. Equations & Back-of-the-Envelope Rules

### 4.1 Bloom Filter False-Positive Rate
Given $m$ bits, $k$ independent hash functions, and $n$ inserted items:
$$f = \left(1 - \left(1 - \frac{1}{m}\right)^{kn}\right)^k \approx \left(1 - e^{-kn/m}\right)^k, \qquad k^{\star} = \frac{m}{n}\ln 2 \implies f^{\star} \approx 2^{-k^{\star}}$$
- At $k^{\star}$, half the bits are set; adding more hashes fills the bit array and increases false positives.
- **Dolma dedup ($f = 10^{-6}$):** $k^{\star} = -\log_2(10^{-6}) \approx 20$ hashes; $m/n = k^{\star}/\ln 2 \approx 29$ bits (~3.6 bytes per paragraph, or ~108 GB for 30B paragraphs).
- **Dolma test-set decontamination ($f = 10^{-15}$):** $k^{\star} \approx 50$ hashes; $m/n \approx 72$ bits (9 bytes).

### 4.2 Jaccard, MinHash & LSH S-Curve
$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}, \qquad \Pr[h_{\min}(A) = h_{\min}(B)] = J(A, B)$$
$$P_{\text{collide}}(s) = 1 - (1 - s^r)^b, \qquad s^{\star} \approx \left(\frac{1}{b}\right)^{1/r}$$

| $(b, r)$ | $s^{\star} = (1/b)^{1/r}$ | $s=0.70$ | $s=0.80$ | $s=0.90$ |
|---|---|---|---|---|
| $(10, 10)$ | 0.794 | 25% | 68% | 99% |
| $(10, 20)$ | 0.891 | 0.8% | 11% | 73% |
| $(20, 20)$ | 0.861 | 1.6% | 21% | 93% |

- At $s^{\star}$, $P_{\text{collide}}(s^{\star}) = 1 - (1 - 1/b)^b \approx 1 - 1/e \approx 63.2\%$.
- **Lee et al. (2021)** ($n = 9000$: $b = 450$ bands of $r = 20$ rows): $s^{\star} = 0.737$, $P_{\text{collide}}(0.80) = 99.5\%$, $P_{\text{collide}}(0.50) = 0.04\%$. *(Note: `lecture_14.py` swaps $b$ and $r$; see Section 9.)*

### 4.3 Data Mixing Epochs & Simulated Epoching
$$\text{epochs}(s) = \frac{p(s) \cdot T_{\text{train}}}{N_s}$$
- $N_{\text{low}} = 10\text{T}$, $N_{\text{high}} = 10\text{B}$, $T_{\text{train}} = 1\text{T}$, $p = (0.5, 0.5) \implies \text{low} = 0.05$ epochs, $\text{high} = 50$ epochs.
- Simulated epoching for a 10B proxy: scale factor $10\text{B}/1\text{T} = 0.01 \implies N_{\text{low}}' = 100\text{B}, N_{\text{high}}' = 100\text{M}$.

---

## 5. Code & Implementation Patterns

### 5.1 GPT-3 Stochastic Pareto Keep Rule (`lecture_14.py`)
```python
def keep_document(score: float) -> bool:
    return np.random.pareto(9) > 1 - score
# P(keep) = (2 - score) ** -9
```

### 5.2 Exact Deduplication — MapReduce Pattern (`lecture_14.py`)
```python
items = ["Hello!", "hello", "hello there", "hello", "hi", "bye"]
hash_items = itertools.groupby(sorted(items, key=mmh3.hash), key=mmh3.hash)
deduped_items = [next(group) for h, group in hash_items]
```

### 5.3 MinHash & LSH Collision Probability (`lecture_14.py`)
```python
def minhash(S: set[str], seed: int):
    return min(mmh3.hash(x, seed) for x in S)

def get_prob_collision(sim, b, r):
    prob_match = sim ** r                        # All r hashes in a fixed band match
    prob_collision = 1 - (1 - prob_match) ** b   # Some band matches
    return prob_collision
```

---

## 6. Common Pitfalls, Gotchas & Subtle Facts

1. **KenLM returns $\log_{10} p$, not $\ln p$:** compute `10 ** (-score / num_tokens)` or `model.perplexity(text)`, and do not manually prepend/append `<s>`/`</s>` when calling `score()` (added automatically).
2. **Over-filtering starves long runs:** a threshold tuned in a short experiment (e.g., keeping top 10%) causes multi-epoch overfitting in a much longer training run.
3. **Past $k^{\star}$, more hash functions hurt a Bloom filter:** saturating the bit array raises the false-positive rate.
4. **C4's 3-sentence exact dedup breaks coherence:** deleting a repeated passage mid-article leaves dangling context.
5. **Hidden epoching breaks naive mixing sweeps:** always convert mixture weights $p(s)$ into realized epochs $p(s)\,T_{\text{train}}/N_s$.
6. **Stronger model $\neq$ better synthetic teacher:** OpenThoughts3 found QwQ-32B beat DeepSeek-R1 as a teacher, and answer filtering did not beat keeping everything.

---

## 7. Cross-Lecture Connections & Assignments

- **Unit synthesis:** [Unit 4: Evaluation & Data](../units/04-data.md).
- **Tokenization ([Lecture 01](01-overview-tokenization.md)):** filtered/deduplicated corpora feed tokenizer training and determine source token budgets $N_s$.
- **Scaling Laws ([Lecture 09](09-scaling-laws-basics.md), [Lecture 11](11-scaling-laws-details.md)):** RegMix, Olmix, and simulated epoching mirror scaling-law methodology—making small proxies predictive of full-scale runs.
- **Evaluation ([Lecture 12](12-evaluation.md)):** defines downstream benchmarks that validate extractors, filters, and data mixtures.
- **Data Curation ([Lecture 13](13-data-curation.md)):** provides the raw crawls (Common Crawl, GitHub, arXiv) and copyright/ToS boundaries entering this pipeline.
- **Alignment & RLVR ([Lecture 15](15-alignment-sft-rlhf.md), [Lecture 16](16-alignment-rlvr.md)):** synthetic reasoning and SWE trajectories (OpenThoughts3, SWE-Zero, SWE-rebench) supply SFT and agentic RL data.
- **Assignment:** [Assignment 4: Data](../assignments.md) — HTML extraction, fastText language ID, heuristic and quality filters, exact line and MinHash + LSH deduplication, then training on the filtered data.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 8. Sources & References

- **Lecture script:** [`lecture_14.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py) · [Interactive trace](https://cs336.stanford.edu/lectures/?trace=lecture_14)
- **Companion lesson and quiz:** [Lecture 14](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=14)
- **Key papers:** [DCLM (2406.11794)](https://arxiv.org/abs/2406.11794), [FinePDFs](https://huggingface.co/spaces/HuggingFaceFW/FinePDFsBlog), [fastText (1607.01759)](https://arxiv.org/abs/1607.01759), [OpenWebMath (2310.06786)](https://arxiv.org/abs/2310.06786), [phi-1 (2306.11644)](https://arxiv.org/abs/2306.11644), [Dolma (2402.00159)](https://arxiv.org/abs/2402.00159), [Dedup Makes LMs Better (2107.06499)](https://arxiv.org/abs/2107.06499), [UniMax (2304.09151)](https://arxiv.org/abs/2304.09151), [RegMix (2407.01492)](https://arxiv.org/abs/2407.01492), [Olmix (2602.12237)](https://arxiv.org/abs/2602.12237), [Simulated Epoching / UtiliMax (2501.11747)](https://arxiv.org/abs/2501.11747), [OpenThoughts (2506.04178)](https://arxiv.org/abs/2506.04178), [SWE-smith (2504.21798)](https://arxiv.org/abs/2504.21798), [SWE-rebench (2505.20411)](https://arxiv.org/abs/2505.20411), [SWE-Zero (2604.01496)](https://arxiv.org/abs/2604.01496), [SWE-ZERO-12M](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories), [MMDS Ch. 3](http://www.mmds.org/).

---

## 9. Errata in the Official Materials

- `lecture_14.py:371`: the UniMax cap omits the denominator; epochs are $p(s) \cdot \text{num\_training\_tokens} / \text{num\_tokens}(s) \le C$.
- `lecture_14.py:401`: the comment "More mass on high quality data" was carried over from the earlier example; the line puts 0.7 on the low-quality source.
- `lecture_14.py:126` (`phi-1`): the HumanEval comparison (12.19% vs. 17.68%) is for the paper's **350M**-parameter models, not 1.3B.
- Dolma's Bloom rate in the 2025 version: the script gives $10^{-15}$ for paragraph dedup. Dolma's [published configs](https://github.com/allenai/dolma/tree/main/configs) use $10^{-6}$ for paragraph and document dedup and $10^{-15}$ for removing test data.
- `lecture_14.py:97` ("OpenMathText"): the dataset in [2310.06786](https://arxiv.org/abs/2310.06786) is named **OpenWebMath**.
- `lecture_14.py:313` (Lee et al. 2021 LSH): the script writes `b = 20, r = 450` (bands, rows) because Lee et al. swap the two letters ($r = 450$ bands, $b = 20$ rows/band). In MMDS notation, `b = 20, r = 450` gives $s^\star = 0.9934$ and $P_{\text{collide}}(0.8) \approx 10^{-43}$; the true Lee et al. setting is **$b = 450$ bands of $r = 20$ rows** ($s^\star = 0.7368$, $P_{\text{collide}}(0.8) = 0.9946$).
- From the 2025 version of `lecture_14.py` (for readers inspecting the older demos): `:85` called `math.exp(-score / num_tokens)` on KenLM's base-10 `score()` and double-counted `<s>`/`</s>`; `:97` described CCNet's split as per-paragraph rather than per-page; `:332` inverted Dolma's `hate` positive/negative classes (`{unlabeled, obscene}` is negative); `:462, :475` computed Bloom filter FDR instead of FPR (`num_mistakes / len(non_items)`) and `:517, :525` omitted `table.setall(0)` on `bitarray(num_bins)`.

---

## What Changed from 2025

- **Added transformation:** dedicated HTML-extraction (DCLM) and PDF-extraction (**FinePDFs**: refetching, RolmOCR vs. Docling routing) section at the start.
- **Streamlined filtering & added scale dependence:** dropped the standalone KenLM, fastText, and **DSIR** code walkthroughs in favor of the unified framework plus an explicit **scale-dependent filtering** section (strict cutoffs overfit long runs).
- **Removed Bloom filter walkthrough from the script** (kept above, because it is still the standard way to remove exact duplicates at scale). Assignment 4 counts hashed lines instead.
- **Added data mixing:** hidden epoching (50× example), **UniMax**, **RegMix**, **Olmix**, and **simulated epoching**.
- **Added post-training & synthetic data:** **OpenThoughts3**, **SWE-smith**, **SWE-rebench**, **SWE-Zero / SWE-Hero**, and **SWE-ZERO-12M** (replacing 2025's earlier post-training data coverage in Lecture 13).
