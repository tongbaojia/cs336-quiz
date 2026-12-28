# Lecture 13 — Data I: Sources & Datasets

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 13 |
| **Title** | Data I — Sources & Datasets |
| **Unit** | Unit 4: Data & Evaluation |
| **Instructor** | Percy Liang |
| **Source Type** | Executable lecture (`lecture_13.py`) |
| **Video** | https://www.youtube.com/watch?v=-qm0ln33G24&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=13 (duration `1:22:02`) |
| **Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignments** | [Assignment 4: Data](../assignments.md) ([Qihong Ruan's assignment guide](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/assignments/a4.md)) |

---

## 2. Core Thesis & Big Picture

**Thesis:** **Data is the most important ingredient to get right in training language models**, and also the least disclosed (`lecture_13.py:49–59`). Open-weight releases (e.g., Llama 3) document architectures and training procedures while withholding data sources and proportions for two reasons:
1. **Competitive dynamics** (data curation is the primary moat).
2. **Copyright liability** (ongoing litigation).

**Core pipeline:** *Data does not fall from the sky* (`lecture_13.py:41–42`):

$$\text{Live Service} \;\longrightarrow\; \text{Raw Snapshot (crawl / API / dump)} \;\longrightarrow\; \text{Processed Text (convert, filter, dedup)} \;\longrightarrow\; \text{Aggregated Dataset}$$

Unlike architecture or kernel optimizations, data curation is a **long-tail problem** that scales with domain-specific engineering and human effort.

### Stages of Training (Quantity → Quality)
1. **Pre-training:** large volumes of lower-quality raw text (web documents).
2. **Mid-training:** higher-quality data to strengthen capabilities (math, code, long context).
3. **Post-training:** small, decisive volumes of chat transcripts or reinforcement learning.

**Terminology:** **Base model** = pre-training + mid-training; **Instruct/chat model** = after post-training. Labs increasingly skip releasing base models (e.g., Qwen3.5-397B-A17B is instruct-only; `lecture_13.py:77`). AI2's **OLMo 2** (pre-training, Dolmino mid-training, Tülu post-training) is a prominent open counterexample.

---

## 3. Key Concepts & Mechanics

### 3.1 Why "Trained on the Entire Internet" Is Misleading (`lecture_13.py:90–148`)
You cannot train directly on live servers (`curl https://cs336.stanford.edu/`). Crawlers discover and download pages subject to:
- **Dynamic content / apps:** single-page apps (Discord, W&B) whose URLs do not change and require clicks/forms.
- **Authentication / walled gardens:** login or paywalls (Facebook, X, LinkedIn, NYTimes).
- **Technical restrictions:** voluntary `robots.txt`, Cloudflare/CAPTCHA bot blocking, IP/country blocks, rate limits.
- **Legal restrictions:** Terms of Service (ToS) and copyright.
- **Decline of consent** ([Longpre et al., 2024](https://arxiv.org/abs/2407.14933)): in about one year, up to April 2024, new `robots.txt` rules fully restricted about 5% of all C4 tokens and 28% of the tokens from its most critical, actively maintained sites. "Fully restricted" means closed to at least one of the main AI crawlers.
- **Crawler load:** impolite crawlers degrade service and raise hosting costs independent of copyright.
- **Shadow libraries:** LibGen (~4M books, 2019), Sci-Hub (~88M papers, 2022), Z-Library, Anna's Archive. They offer copyrighted works without permission. In *Bartz v. Anthropic* the court held that building a permanent library from such copies was not fair use.

### 3.2 Copyright, Licensing, Fair Use & Lawsuits (`lecture_13.py:152–238`)
- **Automatic protection and term:** US copyright attaches as soon as an original work of authorship is *fixed* in a tangible medium. No registration or notice is required; US works must be registered ($65) before suing. The term is **life of the author + 70 years** (works made for hire: **95 years from publication or 120 from creation, whichever is shorter**; see §9). Ideas (e.g., quicksort) and uncreative collections (phone directories) are *not* protected; **expression** is. Bottom line: **almost everything on the public web is copyrighted.**
- **Two lawful paths:**
  1. **License** ("a promise not to sue"): Creative Commons (Wikipedia, OpenCourseWare, Khan Academy), or commercial deals (Google–Reddit, OpenAI–Shutterstock, OpenAI–StackExchange).
  2. **Fair use (§107)**, four factors: (1) purpose and character (*transformative* favored), (2) nature of the work (*factual* favored), (3) amount used (*snippet* favored), (4) **market effect** (does the use displace sales of the original?). Downloading a work to train on is already a copy.
- **Terms of Service stack on top of copyright:** downloading even a Creative Commons YouTube video can violate YouTube's ToS.
- **What US courts have decided (as of December 2026):**
  - [*Bartz v. Anthropic*](https://storage.courtlistener.com/recap/gov.uscourts.cand.434709/gov.uscourts.cand.434709.231.0.pdf) (N.D. Cal., June 23, 2025, Judge Alsup): **training on the plaintiffs' books was fair use**, and so was scanning purchased print books. **Keeping pirated copies in a central library was not.** Before the trial on those copies Anthropic agreed to a **$1.5B** class settlement (nearly 500,000 books); final approval came in July 2026.
  - [*Kadrey v. Meta*](https://storage.courtlistener.com/recap/gov.uscourts.cand.415175/gov.uscourts.cand.415175.598.0.pdf) (N.D. Cal., June 25, 2025, Judge Chhabria): summary judgment for Meta on training, limited to 13 authors who offered no evidence of market harm. The order says it does not establish that such training is lawful in general. A claim about distributing files by torrent is still pending.
  - *Thomson Reuters v. ROSS* (3d Cir., September 2026): training a competing legal search tool on Westlaw headnotes was **not** fair use. The court left generative AI open.
  - *NYT v. OpenAI* (filed December 2023): no fair-use ruling yet.

### 3.3 Common Crawl, WARC vs. WET & HTML→Text (`lecture_13.py:241–273`)
[Common Crawl](https://commoncrawl.org/) (non-profit, founded 2007) runs roughly monthly crawls (a few billion pages each, **over 300B pages** total; [**April 2026 crawl**](https://commoncrawl.org/blog/april-2026-crawl-archive-now-available) = **2.19B pages, 379.2 TiB uncompressed**; Google index $\ge 100\text{ PB}$) using **Apache Nutch**: seed hundreds of millions of URLs, dequeue and download, enqueue discovered hyperlinks.
- **Three crawler policies:**
  1. *Selection policy:* which pages to download.
  2. *Politeness policy:* obey `robots.txt`, do not overload servers.
  3. *Re-visit policy:* how often to check if a page changed.
- **Archive formats** (WAT files also exist for link metadata):
  - **WARC:** raw HTTP responses (headers + original HTML), plus request and metadata records. Lets you run custom text extraction.
  - **WET:** pre-extracted plain text (lossy, boilerplate-heavy).
- **HTML → text tools:** `trafilatura`, `resiliparse`, `jusText`. DCLM ([arXiv:2406.11794](https://arxiv.org/abs/2406.11794)) showed that **extractor choice alone shifts downstream benchmark accuracy** (CORE: WET **20.7**, `resiliparse` **24.1**, `trafilatura` **24.5**). DCLM chose `resiliparse` because it performs about as well and runs 8× faster. Pile-CC, RefinedWeb, and FineWeb each re-extracted from **WARC**.

### 3.4 Specialized High-Quality Sources (`lecture_13.py:276–330`)
- **Wikipedia:** founded 2001; **67M articles across 361 languages** (May 2026). No original thought; notability bar; small editor core; periodic dumps every few weeks (no crawling needed). **Data poisoning risk:** attackers can plant edits right before a dump, before admins revert them; [Carlini et al., 2023](https://arxiv.org/pdf/2302.10149) estimate about 6.5% of documents could be changed this way.
- **GitHub & Software Heritage:** GitHub (2008; Microsoft 2018) hosts **420M+ repos (28M public)** as of May 2026. Download repos via `git` protocol (not HTML scraping) and metadata (issues, PRs, comments) via GitHub API / **GitHub Archive** hourly event snapshots. Heavy fork duplication; train on permissive licenses (MIT, Apache). **Software Heritage** (non-profit, 2016) archives repos across GitHub, GitLab, Bitbucket, PyPI (~**28.8 billion** source files; see §9 for the 1000× typo in the lecture script).
- **arXiv:** since 1991, **~3M submissions** (physics, math, CS, stats); bulk Amazon S3 download; CC0 metadata + PDF + optional LaTeX source (per-paper CC-BY or all-rights-reserved).
- **Books & Q&A:** BooksCorpus (7K free Smashwords e-books, 985M words — removed for ToS violation); **Project Gutenberg** (~75K public-domain books, PG-19 subset); **Books3** (196K books from shadow library Bibliotik — pulled amid lawsuits); **StackExchange** (XML dumps with votes/badges/tags); **Reddit** (Pushshift dumps; outbound links with $\ge 3$ karma built GPT-2's WebText).

### 3.5 Lineage of Pre-Training Corpora (`lecture_13.py:333–576`)
| Corpus | Year | Source / Base | Key Processing | Reported Size | Distinguishing Move |
|---|---|---|---|---|---|
| **BERT data** | 2019 | BooksCorpus + Wikipedia | Document-level sequences (not sentences) | 985M words + Wiki | Moved beyond sentence-level 1BW |
| **WebText / OWT** | 2019 | Reddit links ($\ge 3$ karma) | fastText EN ID + near-dedup (OWT) | 8M pages, 40 GB | Social karma as quality surrogate |
| **CCNet** | 2019 | Common Crawl | Paragraph dedup, fastText LID, KenLM 5-gram (Wiki) | Tool + corpus | Automated Wiki-like filtering; low-resource languages (Urdu) |
| **C4 (T5)** | 2019 | April 2019 CC (1.4T EN tok) | Manual rules ($\ge 5$ words, punctuation, $\ge 3$ sents, no `{`/bad words, langdetect $\ge 0.99$) | 806 GB in lecture (~750 GB paper; **156B tok**) | Rule-cleaned CC; [Dodge et al., 2021](https://arxiv.org/abs/2104.08758) hosted & analyzed it |
| **GPT-3** | 2020 | CC + WebText2 + Books1/2 + Wiki | Quality classifier + fuzzy dedup (incl. benchmarks) | Filtered CC: 570 GB (**400B tok**); ~499B total | First major classifier-filtered CC at scale |
| **The Pile** | 2021 | 22 curated domains | Pile-CC (WARC + jusText), PubMed (5M), arXiv, Enron (500K emails), Books3 | 825 GB (**~275B tok** in lecture) | Grassroots domain diversity |
| **MassiveText (Gopher)** | 2021 | MassiveWeb + C4 + Books/News/GH/Wiki | Manual rules (80% alphabetic words), Google SafeSearch | 10.5 TB, 2.35T tok (300B trained = 12.8%) | Careful rule-based MassiveWeb recipe |
| **LLaMA** | 2023 | CC (CCNet) + C4 + GH + Wiki + Books + arXiv + SE | Wiki-reference classifier, permissive GH, 28 SE sites | **1.4T tok** paper (1.2T lecture & RedPajama) | Open-weight recipe (RedPajama v1; SlimPajama = 627B deduped) |
| **RefinedWeb** | 2023 | CC only (WARC + trafilatura) | Gopher rules + MinHash 5-grams + exact-substring dedup; **no ML quality filter** | **600B** released (of 5T) | "Web alone rivals curated"; trained Falcon |
| **FineWeb** | 2024 | 96 CC snapshots (95 in first release & lecture) | URL filter, LID ($p(\text{en})>0.65$), Gopher/C4/manual rules, MinHash, PII redaction | **15T tok** | Ablation-driven scaling of RefinedWeb |
| **Dolma** | 2024 | CC + Reddit + PeS2o (40M) + C4 + Gutenberg + Wiki | fastText LID, Gopher/C4 rules, Jigsaw toxicity, **Bloom filter** dedup | **3T tok** | Fully open data + toolkit (OLMo) |
| **DCLM-baseline** | 2024 | DCLM-pool (240T tok CC) | **fastText classifier** (pos: 200K OpenHermes-2.5 + ELI5; neg: 200K RefinedWeb) | **3.8T tok** | Model-based filtering beats heuristics |
| **Nemotron-CC** | 2024 | CC (WARC + jusText) | Classifier ensemble (distilled Nemotron-340B + DCLM) + **synthetic rephrasing** / QA tasks | **6.3T tok** = 4.4T web + 1.9T synthetic (1.1T HQ) | Recovers tokens lost by ~90% over-filtering |

*Frontier scale references (`lecture_13.py:574`):* Llama 3 trained on **15T** tokens; Qwen3 trained on **36T** tokens.

### 3.6 Code Datasets & Permissively Licensed Training (`lecture_13.py:578–619`)
- **The Stack** ([arXiv:2211.15533](https://arxiv.org/pdf/2211.15533)): cloned **137M repos, 51.8B files → 5.28B unique** by git hash (exact dedup), filtered to permissive licenses (`go-license-detector`, MIT/Apache: 29.6 TB → **3.1 TB** in 30 languages), then MinHash/Jaccard near-dedup → **~1.45 TB**.
- **Stack v2** ([arXiv:2402.19173](https://arxiv.org/abs/2402.19173)): Software Heritage repos, GitHub Archive issues/comments/PRs, crawled docs (PyPI, npm, devdocs.io), existing math/Q&A sets; strips binaries/malware/bots/PII; pairs low-resource languages (e.g., Nim) with shared **LLVM IR**; **linearizes pull requests** with inline surrounding diff context.
- **CommonPile** ([arXiv:2506.05209](https://arxiv.org/pdf/2506.05209)): **8 TB** corpus restricted to permissively licensed sources. Surfaces three hard provenance subtleties:
  1. **License laundering:** copyrighted works redistributed under permissive tags without authority (hard to detect).
  2. **Collection vs. item licenses:** a dataset license (e.g., Dolma's ODC-By) does not extend to each individual document inside.
  3. **Synthetic data provenance:** unclear legal status of text generated by LMs trained on unlicensed data.
  - The 7B Comma models (1T and 2T tokens) roughly match Llama 1 and Llama 2 7B at similar token budgets: ahead on MMLU and code, behind on HellaSwag and PIQA. For the 2T run some sources were repeated up to 16 times, so supply is the limit.

---

## 4. Equations & Back-of-the-Envelope Rules

Key scale and survival-ratio sanity checks:
- **C4:** $156\text{B} / 1.4\text{T} \approx \mathbf{11.1\%}$ of the English text in one April 2019 Common Crawl snapshot survives the hand rules.
- **RefinedWeb:** $600\text{B} / 5\text{T} = \mathbf{12\%}$ released subset.
- **The Stack:** $5.28\text{B} / 51.76\text{B} \approx \mathbf{10.2\%}$ of cloned GitHub files are unique by git hash; license filtering cuts 29.6 TB $\to$ 3.1 TB ($\sim 10.5\%$); near-dedup cuts 3.1 TB $\to$ ~1.45 TB ($\sim 47\%$).
- **DCLM-baseline:** $3.8\text{T} / 240\text{T} \approx \mathbf{1.58\%}$ of DCLM-pool survives all steps (rules, deduplication, and a fastText classifier that keeps about the top 10%).
- **Nemotron-CC:** recovers **6.3T tokens** (4.4T web + 1.9T synthetic; 1.1T HQ) using `jusText`, classifier ensembling, and LLM rephrasing.
- **FineWeb vs. C4 per-snapshot yield:** $15\text{T} / 96 \approx \mathbf{156\text{B}}$ tokens per snapshot, the same as C4's total: scale comes from covering 96 snapshots rather than looser filtering.
- **MassiveText / Gopher:** trained on 300B of 2.35T tokens ($\approx \mathbf{12.8\%}$; lecture writes 12%).

---

## 5. Code & Implementation Patterns

`lecture_13.py` is an `edtrace` script with no runnable data-processing kernels (the algorithms and implementations live in [Lecture 14](14-data-processing.md)). A standard WARC re-extraction snippet from the [companion lesson](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=13):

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

## 6. Common Pitfalls, Gotchas & Subtle Facts

1. **Downloading is already copying:** a downloaded copy needs a license or fair use even if nothing is released (`lecture_13.py:210`). *Bartz v. Anthropic* judged the copies used for training and the pirated library copies separately.
2. **Copyright reaches beyond verbatim copying:** characters and plots (e.g., Harry Potter) can be protected, and harm to the market (factor 4) can count even when the output repeats nothing (`lecture_13.py:203–213`). Courts disagree on how far this goes for training.
3. **High quality $\neq$ safe from poisoning:** Wikipedia's predictable periodic dump schedule lets attackers plant edits right before a snapshot before admins revert them (`lecture_13.py:291–294`).
4. **C4's `{` filter kills code:** dropping every page containing `{` removes programming text, illustrating how manual heuristics silently shape capability.
5. **License laundering & collection licenses:** dataset collection licenses (like Dolma's ODC-By) do not grant permissive rights to individual enclosed works (`lecture_13.py:613–615`).
6. **Public access $\neq$ permission:** YouTube's terms prohibit downloading even Creative-Commons-licensed videos. That is a contract issue, separate from copyright.

---

## 7. Cross-Lecture Connections & Assignments

- **Unit synthesis:** [Unit 4: Evaluation & Data](../units/04-data.md).
- **Tokenization ([Lecture 01](01-overview-tokenization.md)):** Corpus token estimates depend on byte-to-token ratios across web, code, and multilingual text.
- **Scaling Laws ([Lecture 09](09-scaling-laws-basics.md), [Lecture 11](11-scaling-laws-details.md)):** Source quality and unique token supply govern scaling-law intercepts and data-constrained repetition limits.
- **Evaluation ([Lecture 12](12-evaluation.md)):** Defines desired model behavior before curating data; DataComp-LM evaluates data recipes at fixed compute.
- **Data Processing ([Lecture 14](14-data-processing.md)):** Implements the transformation, filtering (KenLM, fastText, DSIR), deduplication (Bloom filters, MinHash/LSH), mixing, and synthetic post-training data pipelines introduced here.
- **Alignment & Post-Training ([Lecture 15](15-alignment-sft-rlhf.md), [Lecture 16](16-alignment-rlvr.md)):** Consumes mid- and post-training chat, verifiable coding/math, and synthetic reasoning corpora.
- **Assignment:** **[Assignment 4: Data](../assignments.md)** — implement HTML extraction, fastText language ID, heuristic/quality filters, exact line dedup (hashed line counts), and MinHash/LSH dedup; filter English-only WET files and train on 8 B200s for 16,384 steps.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 8. What Changed from 2025

| Area | Spring 2025 | Spring 2026 |
|---|---|---|
| **Lecture scope** | Pre-training corpora + Copyright + **Mid/Post-training datasets** (`long_context`, `tasks`, `instruction_chat`: LongLoRA, Flan, Alpaca, Vicuna, Llama 2 chat 27,540, Llama-Nemotron) | **Dedicated to Sources, Corpora & Copyright.** Moves synthetic/post-training datasets into **Lecture 14** |
| **Raw web & consent** | Brief crawling note inside `common_crawl()` | Full **`raw_sources()`** section: dynamic apps, auth/paywalls, CAPTCHA, **Decline of Consent** ([2407.14933](https://arxiv.org/abs/2407.14933)), crawler load, shadow libraries |
| **Copyright lawsuits** | General mention of lawsuits | Adds **NYT v. OpenAI**, **Bartz v. Anthropic** ($1.5B settlement; training and scanning = fair use, pirated library copies $\neq$ fair use), **Kadrey v. Meta** (2025 summary judgment) |
| **Updated stats** | CC ~100 crawls (Apr 2025); Wiki 62M / 329 langs | CC **~300B pages, Apr 2026 = 2.19B pages**; Wiki **67M / 361 langs** (May 2026); GitHub **420M+ repos** (May 2026) |
| **New datasets** | Ended at Nemotron-CC (pre-training) | Adds **Stack v2** (Software Heritage, LLVM IR pairing, PR linearization) and **CommonPile** (8 TB permissively licensed; license laundering) |
| **Base-model release** | Base vs. instruct terminology | Notes base models are increasingly unreleased (e.g., Qwen3.5-397B-A17B is instruct-only) |

---

## 9. Errata in the Official Materials

- [`lecture_13.py:171`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L171) (also S2025 `:464`): copyright is said to last 75 years. The standard US statutory term is the author's life plus 70 years; for works made for hire it is 95 years from publication or 120 from creation, whichever is shorter.
- [`lecture_13.py:584`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L584) (also S2025 `:329`), The Stack: 3.1 TB is given as the size after near-dedup. In the paper it is the size after the permissive-license filter; MinHash near-dedup reduces it to about 1.45 TB.
- [`lecture_13.py:515`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L515) (also S2025 `:380`), FineWeb: 95 crawl dumps matches the first release; the paper uses 96 snapshots.
- [`lecture_13.py:309`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L309): the GitHub Archive link points to an arXiv bulk-download page; the correct address is [gharchive.org](https://www.gharchive.org/).
- [`lecture_13.py:315`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L315): Software Heritage is reported as holding `28.8M source files` as of May 2026; the archive holds nearly **28.8 billion** unique source files (off by $1000\times$).
- [`lecture_13.py:251`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py#L251): the April 2026 crawl is given as 372.2 TB; Common Crawl's announcement says 379.2 TiB uncompressed for the same 2.19 billion pages.
- Spring 2025 [`lecture_13.py:531`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_13.py#L531), LongLoRA: PG-19 and Proof-Pile are the paper's evaluation sets; the training data is RedPajama.

---

## 10. Sources & References

- **Official lecture source:** [`lecture_13.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py) (Spring 2025 archive: [`lecture_13.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_13.py))
- **Community notes:** [narain1 (Spring 2026)](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-13.md), [Qihong Ruan (Spring 2025)](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec13.md), [Qihong Ruan Assignment 4 guide](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/assignments/a4.md)
- **Companion lesson and quiz:** [Lecture 13](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=13)
- Key papers cited: C4/T5 ([1910.10683](https://arxiv.org/pdf/1910.10683v4)), CCNet ([1911.00359](https://arxiv.org/pdf/1911.00359)), GPT-3 ([2005.14165](https://arxiv.org/pdf/2005.14165)), The Pile ([2101.00027](https://arxiv.org/pdf/2101.00027)), The Stack ([2211.15533](https://arxiv.org/pdf/2211.15533)), Stack v2 ([2402.19173](https://arxiv.org/abs/2402.19173)), LLaMA ([2302.13971](https://arxiv.org/pdf/2302.13971)), RefinedWeb ([2306.01116](https://arxiv.org/pdf/2306.01116)), Dolma ([2402.00159](https://arxiv.org/pdf/2402.00159)), FineWeb ([2406.17557](https://arxiv.org/abs/2406.17557)), DCLM ([2406.11794](https://arxiv.org/abs/2406.11794)), Nemotron-CC ([2412.02595](https://arxiv.org/abs/2412.02595)), CommonPile ([2506.05209](https://arxiv.org/pdf/2506.05209)), Decline of Consent ([2407.14933](https://arxiv.org/abs/2407.14933)), Foundation Models & Fair Use ([2303.15715](https://arxiv.org/pdf/2303.15715)), Poisoning Web-Scale Datasets ([2302.10149](https://arxiv.org/pdf/2302.10149)).
