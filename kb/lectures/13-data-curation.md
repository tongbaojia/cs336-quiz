# Lecture 13 — Data I: Curation, Sources & Copyright

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 13 (`s2025-L13`) |
| **Title** | Data I — Curation (S2025) / Data: Sources and Datasets (S2026) |
| **Unit** | Unit 4: Data & Evaluation |
| **Instructor** | Percy Liang |
| **Date (S2025)** | 2025-05-13 |
| **Source Type** | Executable lecture (`lecture_13.py` in both S2025 and S2026) |
| **S2025 Video** | https://www.youtube.com/watch?v=WePxmeXU1xg |
| **S2026 Video** | https://www.youtube.com/watch?v=-qm0ln33G24&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=13 (duration `1:22:02`) |
| **S2025 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_ |
| **S2026 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignments** | [Assignment 4: Data](../assignments.md) ([Qihong Ruan's assignment guide](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/assignments/a4.md)) |

---

## 2. Core Thesis & Big Picture

**Thesis:** **Data is the highest-leverage and least-disclosed ingredient in LLM training** (`lecture_13.py:46–53`; S2026 `lecture_13.py:49–59`). Open-weight releases (e.g., Llama 3) document architectures and training procedures in detail while withholding source lists and mixing proportions for two reasons:
1. **Competitive dynamics** (data curation is the primary moat).
2. **Copyright liability** (ongoing litigation).

**Core pipeline:** *Data does not fall from the sky* (`lecture_13.py:38–39`; S2026 `lecture_13.py:41–42`):

$$\text{Live Service} \;\longrightarrow\; \text{Raw Snapshot (crawl / API / dump)} \;\longrightarrow\; \text{Processed Text (convert, filter, dedup)} \;\longrightarrow\; \text{Aggregated Dataset}$$

Unlike architecture or kernel optimizations, data curation is a **long-tail problem** that scales with domain-specific engineering and human effort.

### Stages of Training (Quantity → Quality)
1. **Pre-training:** large volumes of lower-quality raw text (web documents).
2. **Mid-training:** higher-quality data to sharpen specific capabilities (math, code, long context).
3. **Post-training:** small, decisive volumes of instruction/chat transcripts or RL.

**Terminology:** **Base model** = pre-training + mid-training; **Instruct/chat model** = after post-training. (S2026 notes that labs increasingly omit releasing base models, e.g., Qwen3.5-397B-A17B is instruct-only; S2026 `lecture_13.py:77`.)

---

## 3. Key Concepts & Mechanics

### 3.1 Why "Trained on the Entire Internet" Is Misleading (S2026 `lecture_13.py:90–148`)
You cannot train on live servers. Crawling discovers and downloads pages subject to:
- **Dynamic content / apps:** single-page apps (Discord, W&B) whose URLs don't change and require interaction.
- **Authentication / walled gardens:** login or paywalls (Facebook, X, LinkedIn, NYTimes).
- **Technical restrictions:** voluntary `robots.txt`, Cloudflare/CAPTCHA bot blocking, IP/country blocks, rate limits.
- **Legal restrictions:** Terms of Service (ToS) and copyright.
- **Decline of consent** ([Longpre et al., 2024](https://arxiv.org/abs/2407.14933)): web restrictions (`robots.txt`, ToS) for URLs in C4, RefinedWeb, and Dolma have steadily increased over time.

### 3.2 Common Crawl, WARC vs. WET & HTML→Text
[Common Crawl](https://commoncrawl.org/) (non-profit, founded 2007) runs roughly monthly crawls using **Apache Nutch**: seed hundreds of millions of URLs, dequeue and download, enqueue discovered hyperlinks.
- **Scale:** ~100 crawls from 2008–2025 (S2025); a 2016 crawl took 10–12 days on 100 machines. By S2026, **~300 billion pages** total; **April 2026 crawl** = **2.19 billion pages (372.2 TB)** (S2026 `lecture_13.py:247,251`).
- **Three crawler policies:**
  1. *Selection policy:* which pages to download.
  2. *Politeness policy:* obey `robots.txt`, don't overload servers.
  3. *Re-visit policy:* how often to check if a page changed.
- **Archive formats that matter for text** (WAT files also exist, holding metadata such as links):
  - **WARC:** raw HTTP responses (headers + original HTML), plus request and metadata records. Allows custom text extraction.
  - **WET:** pre-extracted plain text (lossy, boilerplate-heavy).
- **HTML → text tools:** `trafilatura`, `resiliparse`, `jusText` (`lynx` also noted in L14). DCLM ([arXiv:2406.11794](https://arxiv.org/abs/2406.11794)) measured that **HTML-to-text extractor choice alone moves downstream benchmark accuracy** (CORE: WET 20.7, resiliparse 24.1, trafilatura 24.5; resiliparse runs 8× faster). Pile-CC, RefinedWeb, and FineWeb had each already moved to **WARC** because WET keeps menus, ads, and other boilerplate.

### 3.3 Specialized High-Quality Sources
- **Wikipedia:** periodic dumps every few weeks (no crawling). S2025: 62M articles across 329 languages (2024); S2026: **67M articles across 361 languages** (May 2026). No original thought; notability bar; small editor core (e.g., Steven Pruitt, 5M edits). **Data poisoning risk:** attackers can inject malicious edits right before a dump and before admins revert them ([Carlini et al., 2023](https://arxiv.org/pdf/2302.10149)).
- **Books:** BooksCorpus (7K self-published Smashwords books, 985M words — taken down for ToS violation); **Project Gutenberg** (~75K public-domain books, PG-19 subset); **Books3** (196K books from shadow library Bibliotik — taken down amid lawsuits).
- **Shadow libraries:** LibGen (~4M books, 2019), Sci-Hub (~88M papers, 2022), Z-Library, Anna's Archive. Bypass paywalls and disregard copyright.
- **GitHub & Software Heritage:** Git repos (via `git` protocol) + event/PR/issue metadata (GH Archive hourly snapshots). **The Stack** (2022): cloned **137M repos, 51B files → 5B unique** by git hash (exact dedup), then filtered for permissive licenses (e.g. MIT, Apache; `go-license-detector`): 29.6 TB → **3.1 TB** in 30 languages. MinHash/Jaccard near-dedup then gives **~1.45 TB**. **Stack v2** (S2026 addition; [arXiv:2402.19173](https://arxiv.org/abs/2402.19173)): Software Heritage repos, GH Archive PRs/issues, crawled docs, malware/bot/PII filtering, linearized PRs with inline diff context, low-resource languages paired with LLVM IR.
- **arXiv:** ~3M submissions (physics, math, CS, stats; bulk S3 download, LaTeX source + PDF; CC0 metadata, per-paper CC-BY or all-rights-reserved).
- **Q&A / Forums:** StackExchange (XML dumps with votes/badges/tags metadata — shape resembles instruction tuning) and Reddit (Pushshift dumps; outbound links with ≥3 karma powered GPT-2's WebText).

### 3.4 Lineage of Pre-Training Corpora
| Corpus | Year | Source / Base | Key Processing | Reported Size | Distinguishing Move |
|---|---|---|---|---|---|
| **BERT data** | 2019 | BooksCorpus + Wikipedia | Document-level sequences (not sentences) | 985M words + Wiki | Moved beyond sentence-level 1BW |
| **WebText / OWT** | 2019 | Reddit links (≥3 karma) | fastText EN ID + near-dedup (OWT) | 8M pages, 40 GB | Social karma as quality surrogate |
| **CCNet** | 2019 | Common Crawl | Paragraph dedup, fastText LID, KenLM 5-gram (Wiki) | Tool + corpus | Automated Wiki-like filtering; beat Wiki for BERT |
| **C4 (T5)** | 2019 | April 2019 CC (1.4T tok already identified as English) | Manual rules (≥5 words, punctuation, ≥3 sents, no `{`/bad words, langdetect ≥0.99) | 806 GB in the lecture, ~750 GB in the T5 paper (**156B tok**) | Rule-cleaned CC. T5 released scripts; [Dodge et al., 2021](https://arxiv.org/abs/2104.08758) hosted the data |
| **GPT-3** | 2020 | CC + WebText2 + Books1/2 + Wiki | Quality classifier + fuzzy dedup (incl. benchmarks) | Filtered CC part: 570 GB (**400B tok**); ~499B tok in total | First major classifier-filtered CC at scale |
| **The Pile** | 2021 | 22 curated domains | Pile-CC (WARC + jusText), PubMed (5M), arXiv, Enron (500K emails), Books3, etc. | 825 GB (**~275B tok** in the lecture; ~260B at the paper's 0.29 GPT-2 tokens/byte) | Grassroots domain diversity |
| **MassiveText (Gopher)** | 2021 | MassiveWeb + C4 + Books/News/GH/Wiki | Manual rules (e.g., 80% alphabetic words), Google SafeSearch | 10.5 TB, 2.35T tok (300B trained = 12.8%) | Careful rule-based MassiveWeb description |
| **LLaMA** | 2023 | CC (CCNet) + C4 + GH + Wiki + Books + arXiv + SE | Wiki-reference classifier, permissive GH, 28 SE sites | **1.4T tok** in the paper; 1.2T in the lecture and RedPajama | Open-weight recipe (replicated by RedPajama v1; SlimPajama = 627B deduped) |
| **RefinedWeb** | 2023 | CC only (WARC + trafilatura) | Gopher-style rules + MinHash 5-grams + exact-substring dedup; **no ML quality filter** | **600B** released (of 5T) | "Web alone rivals curated"; trained Falcon |
| **FineWeb** | 2024 | 96 CC snapshots (95 in the first release and the lecture) | URL filter, LID ($p(\text{en})>0.65$), Gopher/C4/manual rules, MinHash, PII redaction | **15T tok** | Ablation-driven scaling of RefinedWeb |
| **Dolma** | 2024 | CC + Reddit + PeS2o (40M) + C4 + Gutenberg + Wiki | fastText LID, Gopher/C4 rules, Jigsaw toxicity, **Bloom filter** dedup | **3T tok** | Fully open data + toolkit (OLMo) |
| **DCLM-baseline** | 2024 | DCLM-pool (240T tok CC) | **fastText classifier** (pos: 200K OpenHermes-2.5 + ELI5; neg: 200K RefinedWeb) | **3.8T tok** | Model-based filtering beats heuristics |
| **Nemotron-CC** | 2024 | CC (WARC + jusText) | Classifier ensemble (distilled Nemotron-340B + DCLM) + **synthetic rephrasing** | **6.3T tok** = 4.4T web + 1.9T synthetic (1.1T HQ subset) | Recovers tokens lost by ~90% over-filtering |
| **CommonPile** | 2025 | Permissively licensed sources only | License tracking & curation (S2026 addition) | **8 TB** | Tests legal-only pre-training viability |

*Scale reference points (`lecture_13.py:439`; S2026 `lecture_13.py:574`):* Llama 3 trained on **15T** tokens; Qwen3 trained on **36T** tokens.

### 3.5 Copyright, Licensing, Fair Use & Lawsuits
- **Automatic protection & statutory term:** Under the US Copyright Act of 1976, copyright attaches automatically to original works of authorship *fixed* in a tangible medium—no registration or notice is required to hold copyright (registration, $65, is required before suing). Standard US term is **life of the author + 70 years** (for works made for hire: **95 years from publication or 120 years from creation, whichever is shorter**). Ideas (e.g., quicksort) and uncreative collections (phone directories) are *not* copyrightable; **expression** is. Bottom line: **almost everything on the public web is copyrighted.**
- **Two lawful paths:**
  1. **License** ("a promise not to sue"): e.g., Creative Commons (created by Lessig & Eldred, 2001), or commercial deals (Google–Reddit, OpenAI–Shutterstock, OpenAI–StackExchange).
  2. **Fair use (§107)** — four factors: (1) purpose & character (*transformative* favored), (2) nature of work (*factual* favored), (3) amount used (*snippet* favored), (4) **market effect** (displacement risk — the hardest factor for LLMs).
- **Terms of Service stack on top of copyright:** A Creative Commons YouTube video can still violate YouTube's ToS if downloaded.
- **2024–2025 Lawsuits (S2026 `lecture_13.py:219–238`):**
  - *NYT v. OpenAI (2023):* training and reproducing NYT articles.
  - *Authors (Bartz, Graeber, ...) v. Anthropic (2024):* summary judgement (2025) held **training is fair use**, **pirating copies is NOT** (even if not trained on); buying + scanning print books was also fair use; Anthropic settled the piracy claim for **$1.5B**.
  - *Authors (Kadrey, Silverman, ...) v. Meta:* summary judgement (2025) held training on books (in that instance) is fair use; torrenting allegation remained pending.
- **CommonPile subtleties (S2026 `lecture_13.py:612–616`):** *license laundering* (copyrighted text redistributed under a permissive license), *collection licenses* (Dolma's ODC-By doesn't override individual item copyrights), and unclear status of *synthetic data* generated by models trained on unlicensed data.

### 3.6 Mid-Training & Post-Training Datasets (S2025 `lecture_13.py:519–588`)
In S2025, L13 concluded with specialized post-pretraining datasets (later shifted/replaced in S2026 L14):
- **Long context:** DeepSeek v3 (128K), Claude 3.5 Sonnet (200K), Gemini 1.5 Pro (1.5M); **LongLoRA** extends Llama 2 7B from **4K → 100K** using shifted sparse attention. (The lecture says it trained on PG-19 and Proof-Pile; the paper trains on RedPajama and evaluates on those two.)
- **Task datasets:** Super-Natural Instructions (1.6K+ tasks, Tk-instruct), Flan 2022 (1.8K+ tasks, zero/few-shot + CoT).
- **Instruction/chat datasets:** Alpaca (52K self-instruct from text-davinci-003), Vicuna (70K ShareGPT), Baize (111.5K GPT-3.5 self-chat), WizardLM (Evol-Instruct), MAmmoTH2 (10M WebInstruct), OpenHermes 2.5 (1M GPT-4 examples), Llama 2 chat (**27,540** vendor-annotated examples — quality over volume), Llama-Nemotron post-training dataset (synthetic reasoning traces from Llama, Mixtral, DeepSeek-R1, Qwen).

---

## 4. Equations & Back-of-the-Envelope Rules

Lecture 13 is primarily empirical and conceptual; its key quantitative checks are scale/ratio sanity checks:

- **Token survival ratios:**
  - **C4:** $156\text{B} / 1.4\text{T} \approx \mathbf{11.1\%}$ of the English text in one April 2019 Common Crawl snapshot survives the remaining rules. The 1.4T base is already language-filtered, so the share of the full snapshot is lower.
  - **RefinedWeb:** $600\text{B} / 5\text{T} = \mathbf{12\%}$ released subset.
  - **The Stack:** $5.28\text{B} / 51.76\text{B} \approx \mathbf{10.2\%}$ of cloned GitHub files are unique (before license filtering!).
  - **DCLM-baseline:** $3.8\text{T} / 240\text{T} \approx \mathbf{1.58\%}$ of DCLM-pool survives aggressive quality filtering.
  - **Nemotron-CC:** recovers **6.3T tokens** (1.1T HQ; 1.9T of the total is synthetic) by using `jusText` (more tokens than `trafilatura`), classifier ensembling, and LLM rephrasing.
  - **FineWeb vs. C4 per-snapshot yield:** $15\text{T} / 96 \approx \mathbf{156\text{B}}$ tokens per snapshot ($\approx 100\times$ C4's total size)—matching C4's single-snapshot yield; FineWeb's scale comes primarily from crawl coverage (96 snapshots vs. 1), not looser filtering.
  - **MassiveText / Gopher:** trained on 300B of 2.35T tokens, $\approx \mathbf{12.8\%}$ (`lecture_13.py:349` says 12%).

---

## 5. Code & Implementation Patterns

Both S2025 and S2026 `lecture_13.py` are slide/trace scripts with no executable data-processing code (the actual code lives in [Lecture 14](14-data-processing.md)). A standard WARC re-extraction snippet from the [companion lesson](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=13):

```python
from warcio.archiveiterator import ArchiveIterator
import trafilatura                       # or resiliparse / jusText

for record in ArchiveIterator(open('cc.warc.gz', 'rb')):
    if record.rec_type != 'response':
        continue
    html = record.content_stream().read()
    text = trafilatura.extract(html)     # strip nav / ads / boilerplate, keep body
```

---

## 6. Spring 2025 → Spring 2026 Delta

| Area | Spring 2025 ([`lecture_13.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_13.py)) | Spring 2026 ([`lecture_13.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py)) |
|---|---|---|
| **Lecture scope** | Pre-training corpora + Copyright + **Mid/Post-training datasets** (`long_context`, `tasks`, `instruction_chat`) | **Dedicated to Sources, Corpora & Copyright.** Moves synthetic/post-training data into **L14**! |
| **Raw web & consent** | Briefly notes crawling in `common_crawl()` | Adds full **`raw_sources()`** section: live apps, auth, CAPTCHA, **Decline of Consent** ([2407.14933](https://arxiv.org/abs/2407.14933)), shadow libraries |
| **Copyright lawsuits** | Mentions lawsuits generally | Adds **NYT v. OpenAI**, **Bartz v. Anthropic** ($1.5B settlement; training=fair use, pirating≠fair use), **Kadrey v. Meta** (2025 summary judgement) |
| **Updated stats** | CC: ~100 crawls (Apr 2025); Wiki: 62M / 329 langs (2024) | CC: **~300B pages, Apr 2026 = 2.19B pages (372.2 TB)**; Wiki: **67M / 361 langs** (May 2026); GitHub: **420M+ repos** (May 2026) |
| **New datasets** | Ends at Nemotron-CC | Adds **Stack v2** (Software Heritage, LLVM IR pairing, PR linearization) and **CommonPile** (8 TB permissively licensed; license laundering) |
| **Terminology note** | Base vs. instruct model | Notes base models increasingly unreleased (e.g., Qwen3.5-397B-A17B is instruct-only) |

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Downloading is already copying:** Even if you never release or train on a file, the download is a copy and infringes unless a license or fair use covers it (`lecture_13.py:503`; S2026 `lecture_13.py:210`). That's the exact distinction in *Bartz v. Anthropic*.
2. **Copyright is about semantics and economics, not verbatim memorization:** Fictional plots/characters (e.g., Harry Potter) can be copyrighted; market displacement (factor 4) bites even without copying exact strings (`lecture_13.py:497–506`).
3. **High quality ≠ safe from poisoning:** Wikipedia's periodic dump schedule lets attackers insert vandalism just before the snapshot before admins revert it (`lecture_13.py:142–145`).
4. **C4's rule-based `{` filter kills code:** Dropping every page containing `{` removes programming text—showing how heuristic rules silently shape model capability.
5. **License laundering & collection licenses:** Open-dataset collection licenses (like Dolma's ODC-By) do not grant permissive rights to every underlying item (S2026 `lecture_13.py:613–615`).
6. **Public access ≠ permission:** YouTube ToS prohibits downloading even Creative-Commons-licensed videos.

---

## 8. Cross-Lecture Connections & Assignments

- **Unit synthesis:** [Unit 4: Evaluation & Data](../units/04-data.md).
- **Tokenization ([Lecture 01](01-overview-tokenization.md)):** Corpus size estimates and BPE training depend on the byte-to-token ratio across web, code, and multilingual sources.
- **Scaling Laws ([Lecture 09](09-scaling-laws-basics.md), [Lecture 11](11-scaling-laws-details.md)):** Source quality and unique token supply govern scaling-law intercepts and data-constrained repetition limits.
- **Evaluation ([Lecture 12](12-evaluation.md)):** Tells you *what* model behavior you want before building the corpus; DataComp-LM evaluates data-curation recipes with fixed compute.
- **Data Processing ([Lecture 14](14-data-processing.md)):** Implements the filtering (KenLM, fastText, DSIR), deduplication (Bloom filters, MinHash/LSH), mixing, and synthetic data pipelines introduced conceptually here.
- **Alignment & Post-Training ([Lecture 15](15-alignment-sft-rlhf.md), [Lecture 16](16-alignment-rlvr.md)):** Uses the instruction/chat datasets (Alpaca, Llama 2 chat, OpenHermes, Tulu), verifiable coding/math sources, and synthetic trajectories.
- **Assignment:** **[Assignment 4: Data](../assignments.md)** — build a streaming Common Crawl WARC → `trafilatura` HTML extraction → fastText LID + heuristic filtering → MinHash/LSH deduplication pipeline.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Errata in the Official Materials

- S2025 [`lecture_13.py:464`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_13.py#L464) and S2026 [`lecture_13.py:171`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L171): copyright is said to last 75 years. The standard US term is the author's life plus 70 years; for works made for hire it is 95 years from publication or 120 from creation, whichever is shorter.
- S2025 [`lecture_13.py:329`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_13.py#L329) and S2026 [`lecture_13.py:584`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L584), The Stack: 3.1 TB is given as the size after near-dedup. In the paper it is the size after the license filter; near-dedup reduces it to about 1.45 TB.
- S2025 [`lecture_13.py:380`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_13.py#L380) and S2026 [`lecture_13.py:515`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L515), FineWeb: 95 crawl dumps matches the first release. The paper uses 96 snapshots.
- S2025 [`lecture_13.py:531`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_13.py#L531), LongLoRA: PG-19 and Proof-Pile are the paper's evaluation sets. The training data is RedPajama.
- S2026 [`lecture_13.py:309`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L309): the GitHub Archive link points to an arXiv page. The right address is [gharchive.org](https://www.gharchive.org/).
- S2026 [`lecture_13.py:315`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L315): Software Heritage is reported as holding `28.8M source files` as of May 2026. The archive actually holds nearly **28.8 billion** unique source files (off by $1000\times$).

---

## 10. Sources & References

- **Spring 2025 lecture:** [`lecture_13.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_13.py)
- **Spring 2026 lecture:** [`lecture_13.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec13.md), [Qihong Ruan, Assignment 4 guide](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/assignments/a4.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-13.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture13)
- **Companion lesson and quiz:** [Lecture 13](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=13)
- Key papers: C4/T5 ([1910.10683](https://arxiv.org/pdf/1910.10683v4)), CCNet ([1911.00359](https://arxiv.org/pdf/1911.00359)), GPT-3 ([2005.14165](https://arxiv.org/pdf/2005.14165)), The Pile ([2101.00027](https://arxiv.org/pdf/2101.00027)), The Stack ([2211.15533](https://arxiv.org/pdf/2211.15533)), Stack v2 ([2402.19173](https://arxiv.org/abs/2402.19173)), LLaMA ([2302.13971](https://arxiv.org/pdf/2302.13971)), RefinedWeb ([2306.01116](https://arxiv.org/pdf/2306.01116)), Dolma ([2402.00159](https://arxiv.org/pdf/2402.00159)), DCLM ([2406.11794](https://arxiv.org/abs/2406.11794)), CommonPile ([2506.05209](https://arxiv.org/pdf/2506.05209)), Decline of Consent ([2407.14933](https://arxiv.org/abs/2407.14933)), Foundation Models & Fair Use ([2303.15715](https://arxiv.org/pdf/2303.15715)), Poisoning Web-Scale Datasets ([2302.10149](https://arxiv.org/pdf/2302.10149)).
