# Unit 4: Evaluation & Data — Synthesis (Lectures 12–14)

Lectures 12–14 shift CS336 from **how** to train a model to **what counts as good** and **what data produces it**. Together they form a feedback loop:

1. **[Lecture 12 — Evaluation](../lectures/12-evaluation.md):** *Given a fixed model, how good is it?* Turns an abstract capability into a concrete metric—from perplexity/BPB and exam benchmarks to preference arenas, coding/terminal agents, safety, realism, and transcript auditing.
2. **[Lecture 13 — Data I: Curation](../lectures/13-data-curation.md):** *Where does training text come from, and what may we legally use?* Traces live web services → raw snapshots (Common Crawl WARC/WET, GitHub/Software Heritage, Wikipedia, Books, arXiv, Reddit) → modern corpora (C4 through FineWeb, Dolma, DCLM, Nemotron-CC, Stack v2, CommonPile), plus copyright, fair use, ToS, and 2025–2026 litigation.
3. **[Lecture 14 — Data II: Processing](../lectures/14-data-processing.md):** *How do we turn raw dumps into high-leverage training tokens?* Covers HTML/PDF extraction, quality filtering, linear-time deduplication (exact, Bloom filters, MinHash + LSH), data mixing (hidden epoching, UniMax, RegMix, simulated epoching), and synthetic post-training data.

---

## Core Conceptual Arc: What Works Today & Why Older Pipelines Gave Way

```text
  [L12: Define "good"]            [L13: Acquire raw sources]           [L14: Process into tokens]
  Abstract construct              Live web, GitHub, PDFs               Extract (WARC HTML / PDF OCR)
    → Concrete metric      ───▶     → Raw snapshots (WARC/dumps) ───▶    → Filter (heuristics + classifiers)
    → Validity & audits             → License / fair use / ToS           → Dedup (exact / Bloom / MinHash+LSH)
                                                                         → Mix (cap/simulate epochs)
                                                                         → Synthetic post-training data
           ▲                                                                       │
           └─────────────── DataComp-LM / downstream eval feedback ────────────────┘
```

- **Evaluation evolved beyond static multiple-choice exams ([L12](../lectures/12-evaluation.md)):** Early benchmarks like MMLU saturated quickly, suffered from contamination, and varied dramatically by prompt harness (LLaMA-65B scored `63.6%` in the original harness vs. `48.8%` in Jan 2023 EleutherAI). Modern evaluation separates **method**, **model**, and **agent** ($\text{Agent} = \text{LM} + \text{Scaffold}$—on MLE-bench, GPT-4o jumps from `0.8%` with MLAB to `4.4%` with OpenHands and `8.7%` with AIDE), uses tokenizer-invariant **BPB** for pretraining, **Bradley–Terry / Elo** arenas (with length debiasing) for chat, **fresh/private** tests (**Terminal-Bench** 229 tasks / 89 in v2.0, **ARC-AGI-3**, **GDPVal**), and automated trace auditing (**Docent**) to catch broken graders and reward hacks.
- **Data curation moved from raw dumps and hand rules to model-based funnels + provenance ([L13](../lectures/13-data-curation.md), [L14](../lectures/14-data-processing.md)):**
  - *Extraction:* Common Crawl's pre-extracted WET files strip structure and hurt downstream accuracy (`20.7` CORE in DCLM). Extracting directly from raw WARC HTML with **`trafilatura`** (`24.5` CORE / `12.5` EXTENDED) or **`resiliparse`** (`24.1` CORE / `13.4` EXTENDED, **~8× faster**) yields a clean jump; FinePDFs/OCR pipelines recover math and code locked in PDFs.
  - *Filtering:* Early pipelines relied on brittle hand heuristics (C4 dropped any page containing `{`, wiping out code). Modern pipelines stack fast heuristics with **classifier/model filters** (fastText in DCLM, LLM-distilled educational classifiers in FineWeb-Edu, keeping ~10% and discarding ~90%), plus **synthetic rewrites** (Nemotron-CC) and **scale-dependent thresholds** so huge runs don't starve for unique tokens.
  - *Deduplication:* Quadratic pairwise comparison is impossible at web scale. Pipelines use linear-time **exact hashing / Bloom filters** (Dolma uses $10^{-6}$ FPR for paragraph dedup and $10^{-15}$ only for test-contamination removal) and **MinHash + LSH** for near-duplicates.
  - *Mixing & synthetic post-training:* Naive oversampling silently over-epochs tiny high-quality sources past the ~4-epoch saturation zone; **UniMax**, **RegMix**, and **simulated epoching** make small-scale mixture sweeps transfer. For reasoning and agents, targeted synthetic data (**OpenThoughts**—where `QwQ-32B` beat DeepSeek-R1 as a teacher—and **SWE-smith / SWE-Zero / SWE-rebench**) now rivals human annotation.
- **Copyright is an engineering constraint ([L13](../lectures/13-data-curation.md)):** Almost all public web text is automatically copyrighted (US term: life + 70 years; works for hire: 95 from publication / 120 from creation). Courts drew a sharp line between **training** (held fair use in *Bartz v. Anthropic* and *Kadrey v. Meta*) and **pirating shadow libraries** (not fair use—*Bartz* `$1.5B` piracy settlement received final approval July 2026; *Thomson Reuters v. ROSS* 3d Cir. Sept 2026 rejected fair use for a non-generative rival). **CommonPile** (`8 TB`) tests the permissive-only alternative, trading breadth for clean provenance.

---

## Key Equations & Scale Reference

| Concept | Equation / Key Constant | Lecture |
|---|---|---|
| Perplexity & conditional PPL | $\text{PPL}(D) = \exp\!\left(-\frac{1}{\lvert D\rvert}\sum_{i} \ln p(x_i \mid x_{1:i-1})\right) \ge \exp(H(t))$; $\text{PPL}_{\text{cond}} = p(y \mid x)^{-1/\lvert y\rvert}$ | [L12](../lectures/12-evaluation.md) |
| Bits-per-byte (tokenizer-invariant) | $\text{BPB} = \frac{1}{n_{\text{bytes}} \ln 2}\sum_i (-\ln p(x_i \mid x_{1:i-1}))$ | [L12](../lectures/12-evaluation.md) |
| Elo / Bradley–Terry win prob | $P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$ (`100` Elo $\approx 64\%$; `400` Elo $\approx 91\%$; $R \approx 173.7\,\beta$) | [L12](../lectures/12-evaluation.md) |
| Unbiased $\text{pass@}k$ (Chen 2021) | $\widehat{\text{pass@}k} = \mathbb{E}\!\left[1 - \binom{n-c}{k}/\binom{n}{k}\right]$ (compare only at matched $n$) | [L12](../lectures/12-evaluation.md) |
| Corpus scale & survival | April 2026 CC: `2.19B` pages / `379.2 TiB` uncompressed; C4 `156B/1.4T` (`11.1%`); DCLM-baseline `3.8T/240T` (`1.58%`, positives OpenHermes-2.5 + ELI5); FineWeb `15T/96`; Nemotron-CC `6.3T` (`4.4T` web + `1.9T` synth) | [L13](../lectures/13-data-curation.md), [L14](../lectures/14-data-processing.md) |
| Bloom filter FPR & Dolma config | $f \approx (1 - e^{-kn/m})^k$; $k^\star = \frac{m}{n}\ln 2$; $f^\star \approx 0.5^{k^\star}$. Dolma paragraph dedup: **$10^{-6}$** (`20` hashes, `29` bits, `3.6 B`/paragraph); test-data removal only: **$10^{-15}$** (`72` bits, `9 B`) | [L14](../lectures/14-data-processing.md) |
| Jaccard & MinHash | $J(A,B) = \frac{\lvert A \cap B\rvert}{\lvert A \cup B\rvert} = \Pr[h_{\min}(A)=h_{\min}(B)]$ | [L14](../lectures/14-data-processing.md) |
| LSH S-curve | $P_{\text{collide}}(s) = 1 - (1 - s^r)^b$, $s^\star \approx (1/b)^{1/r}$ (Lee et al. 2021: $b=450, r=20 \implies s^\star = 0.7368$, $P(0.80) = 0.9946$) | [L14](../lectures/14-data-processing.md) |
| Realized epochs & UniMax cap | $\text{epochs}(s) = \frac{p(s) \cdot T_{\text{train}}}{N_s} \le C$ (~4 epochs cost little; exact dedup halving volume applies to FinePDFs) | [L14](../lectures/14-data-processing.md) |

---

## Spring 2025 → Spring 2026 Curriculum Shift

- **L12:** Added **Terminal-Bench** (`229` tasks; `89` in v2.0), **ARC-AGI-3**, **GDPVal** (`44` occupations across `9` US GDP sectors), **Docent**, explicit **Elo** math, **AlpacaEval 2.0** length debiasing, and fixed MedHELM's arXiv URL (`2505.23802`).
- **L13:** Focused strictly on **Sources, Corpora & Copyright** — adding **Decline of Consent**, 2025–2026 court rulings (*Bartz*, *Kadrey*, *ROSS*), **Stack v2**, and **CommonPile** (`8 TB` permissively licensed). Moved post-training datasets out of L13.
- **L14:** Expanded into the full modern pipeline — adding **Transformation** (FinePDFs), **scale-dependent filtering**, **Data Mixing** (UniMax, RegMix, simulated epoching), and **Synthetic Post-Training Data** (OpenThoughts, SWE-smith/Zero/rebench); dropped the Bloom filter code demo.

---

## Errata in the Official Materials

- **[L12](../lectures/12-evaluation.md#9-errata-in-the-official-materials):** 2025 `lecture_12.py:328` linked MedHELM to Clio (`2412.13678`; fixed in 2026 to `2505.23802`); 2026 `lecture_12.py:90` omits the minus sign in conditional perplexity (should be $-1/\lvert\text{response}\rvert$).
- **[L13](../lectures/13-data-curation.md#9-errata-in-the-official-materials):** States US copyright lasts "75 years" (actual: life + 70 yrs; works for hire: 95/120); The Stack's `3.1 TB` is post-license-filter (near-dedup shrinks it to `~1.45 TB`); Software Heritage has ~`28.8 billion` unique files, not `28.8M` (2026 `:315`); April 2026 CC is `379.2 TiB` uncompressed (lecture says `372.2 TB`).
- **[L14](../lectures/14-data-processing.md#9-errata-in-the-official-materials):** 2025 `:85` applies `math.exp` to KenLM's $\log_{10} p$; 2025 `:462, :475` computes Bloom FDR instead of FPR; both 2025 `:644` & 2026 `:313` swap Lee et al. (2021) LSH to `b=20, r=450` instead of **`b=450, r=20`**; `phi-1` (`12.19% → 17.68%`) is the `350M` model (not `1.3B`, and sources include StackOverflow); 2026 `:371` omits `/ num_tokens(s)` in UniMax.

---

## Assignments & Cross-Unit Connections

- **[Assignment 4: Data](../assignments.md):** In 2026, filters **English-only Common Crawl WET** dumps, implements **exact line deduplication via hashed line counts** (not a Bloom filter) plus MinHash + LSH, and trains on **8 B200s for 16,384 steps**.
- **From Unit 1 (Basics):** [L01](../lectures/01-overview-tokenization.md) links vocabulary granularity to BPB (L12) and corpus token counts (L13–L14).
- **From Unit 3 (Scaling Laws):** [L09](../lectures/09-scaling-laws-basics.md) and [L11](../lectures/11-scaling-laws-details.md) explain how perplexity curves and repetition ceilings ($D'$) motivate DataComp-LM, RegMix, and simulated epoching.
- **To Unit 5 (Alignment & RL):** Feeds [L15](../lectures/15-alignment-sft-rlhf.md), [L16](../lectures/16-alignment-rlvr.md), and [Extra](../lectures/20-policy-gradients-2025.md) with verifiable/preference evals and synthetic reasoning/SWE trajectories.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).
