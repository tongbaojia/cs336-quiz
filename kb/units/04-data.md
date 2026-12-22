# Unit 4: Evaluation & Data (Lectures 12–14)

## Overview

Lectures 12–14 pivot CS336 from **how** to train a language model (architecture, systems, scaling laws) to **what behavior we want** and **what data produces it**. Together they form a closed loop:

1. **[Lecture 12 — Evaluation](../lectures/12-evaluation.md):** *How do we measure if a fixed model is "good"?* Frames evaluation as mapping an abstract construct to a concrete metric across perplexity/BPB, exam benchmarks, open-ended chat/judges, agents, pure reasoning, safety, realism, and validity.
2. **[Lecture 13 — Data I: Curation](../lectures/13-data-curation.md):** *Where does training text come from, and what may we legally use?* Traces live web services → raw snapshots (Common Crawl WARC/WET, Wikipedia, GitHub, arXiv, StackExchange) → landmark corpora (C4 through DCLM, Nemotron-CC, Stack v2, CommonPile), plus copyright, fair use, ToS, and active lawsuits.
3. **[Lecture 14 — Data II: Processing](../lectures/14-data-processing.md):** *What algorithms turn raw dumps into training tokens?* Covers HTML/PDF transformation, unified filtering (KenLM, fastText, DSIR), linear-time deduplication (exact, Bloom filters, MinHash + LSH), data mixing (hidden epoching, UniMax, RegMix, simulated epoching), and synthetic post-training data (OpenThoughts, SWE-smith, SWE-Zero, SWE-rebench).

---

## Core Conceptual Arc

```text
  [L12: Define "good"]            [L13: Acquire raw sources]           [L14: Process into tokens]
  Abstract construct              Live service (web, GH, Wiki)         Transform (WARC HTML / PDF OCR)
    → Concrete metric      ───▶     → Raw snapshot (WARC/dumps)  ───▶    → Filter (KenLM/fastText/DSIR)
    → Validity & rules              → License / fair use / ToS           → Dedup (Bloom / MinHash+LSH)
                                                                         → Mix (cap/simulate epochs)
                                                                         → Synthetic post-training data
           ▲                                                                       │
           └─────────────── DataComp-LM / downstream eval feedback ────────────────┘
```

- **No one true evaluation** (L12) mirrors **no one true quality filter** (L13–L14): every benchmark and every positive reference set $T$ encodes a policy choice.
- **Quantity → Quality gradient:** pre-training (trillions of noisier tokens) → mid-training (curated/high-quality math, code, long context) → post-training (thousands–millions of chat/reasoning/agent trajectories).
- **Scale & small-to-large transfer:** Perplexity (L12) gives smooth scaling curves; simulated epoching and RegMix (L14) make small-scale mixture sweeps reflect large-scale overfitting dynamics.

---

## Key Equations Reference

| Concept | Equation | Lecture |
|---|---|---|
| Perplexity | $\text{PPL}(D) = \exp\!\left(-\frac{1}{\lvert D\rvert}\sum_{i} \log p(x_i \mid x_{1:i-1})\right)$ | [L12](../lectures/12-evaluation.md) |
| Bits-per-byte | $\text{BPB} = \frac{1}{n_{\text{bytes}} \ln 2}\sum_i (-\ln p(x_i \mid x_{1:i-1}))$ | [L12](../lectures/12-evaluation.md) |
| Elo win prob | $P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$ | [L12](../lectures/12-evaluation.md) |
| Bloom filter FPR | $f = \left(1 - (1 - 1/m)^{kn}\right)^k,\; k^\star = \frac{m}{n}\ln 2,\; f^\star = 0.5^{k^\star}$ | [L14](../lectures/14-data-processing.md) |
| Jaccard & MinHash | $J(A,B) = \frac{\lvert A \cap B\rvert}{\lvert A \cup B\rvert} = \Pr[h_{\min}(A)=h_{\min}(B)]$ | [L14](../lectures/14-data-processing.md) |
| LSH S-curve | $P_{\text{collide}}(s) = 1 - (1 - s^r)^b,\; s^\star \approx (1/b)^{1/r}$ | [L14](../lectures/14-data-processing.md) |
| Realized epochs | $\text{epochs}(s) = \frac{p(s) \cdot T_{\text{train}}}{N_s}$ | [L14](../lectures/14-data-processing.md) |

---

## Spring 2025 → Spring 2026 Curriculum Shift

The biggest structural evolution in Unit 4 between S2025 and S2026:
- **L12:** Added **TerminalBench**, **ARC-AGI-3**, **GDPVal**, **Docent**, explicit **Elo** math, **fresh/private eval** routes, and fixed MedHELM's arXiv URL.
- **L13:** Became purely **Sources, Corpora & Copyright** — adding **Decline of Consent**, 2025 lawsuit outcomes (*Bartz v. Anthropic* $1.5B settlement; *Kadrey v. Meta* fair use summary judgement), **Stack v2**, and **CommonPile**. Moved post-training datasets out of L13.
- **L14:** Expanded into the full modern pipeline — adding **Transformation** (FinePDFs), **scale-dependent filtering**, **Data Mixing** (UniMax, RegMix, simulated epoching), and **Synthetic Post-Training Data** (OpenThoughts, SWE-smith, SWE-Zero, SWE-rebench, SWE-ZERO-12M).

---

## Errata in the Official Materials

1. **S2025 `lecture_12.py:328`:** MedHELM linked to Clio's arXiv ID (`2412.13678`); fixed in S2026 to `2505.23802`.
2. **S2025 `lecture_13.py:464` & S2026 `171`:** States US copyright lasts *"75 years"*; actual US statutory term is life + 70 years (works for hire: 95 from pub / 120 from creation).
3. **S2026 `lecture_13.py:309,315`:** Copy-paste arXiv URL on GitHub Archive link; Software Heritage `28.8M source files` likely unit typo.
4. **S2025 `lecture_14.py:85`:** `math.exp(-score / num_tokens)` on KenLM `.score()`, which returns $\log_{10} p$ (should be `10 ** (-score / num_tokens)`).
5. **S2025 `lecture_14.py:462,475`:** Bloom filter empirical FPR divides by `len(items) + num_mistakes` (FDR) instead of `len(non_items)`.
6. **S2026 `lecture_14.py:371`:** UniMax cap omits `/ num_tokens(s)`.

---

## Assignments & Cross-Unit Connections

- **[Assignment 4: Data](../assignments.md):** Builds the streaming Common Crawl WARC extractor, fastText + heuristic filter, and MinHash + LSH deduplication pipeline.
- **From Unit 1 (Basics):** [L01](../lectures/01-overview-tokenization.md) connects vocabulary granularity to bits-per-byte evaluation (L12) and token-count accounting for corpora/mixtures (L13–L14).
- **From Unit 3 (Scaling Laws):** [L09](../lectures/09-scaling-laws-basics.md) and [L11](../lectures/11-scaling-laws-details.md) explain how perplexity curves, data composition, and repetition limits ($D'$) motivate DataComp-LM, RegMix, and simulated epoching.
- **To Unit 5 (Alignment & RL):** Feeds [L15](../lectures/15-alignment-sft-rlhf.md), [L16](../lectures/16-alignment-rlvr.md), and [L17](../lectures/17-alignment-policy-gradients.md) via verifiable/preference evals (L12) and instruction/synthetic data pipelines (L13–L14).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).
