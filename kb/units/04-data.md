# Unit 4: Evaluation & Data — Synthesis (Lectures 12–14)

## Overview

Lectures 12–14 shift CS336 from **how** to train a language model (architecture, systems, scaling laws) to **what behavior we want** and **what data produces it**. Together they form a closed loop:

1. **[Lecture 12 — Evaluation](../lectures/12-evaluation.md):** *Given a fixed model, how good is it?* Frames evaluation as translating an abstract construct into a concrete metric across perplexity/BPB, conditional perplexity, exam benchmarks (MMLU, MMLU-Pro, GPQA, HLE), open-ended chat/judges (Arena AI, IFEval, AlpacaEval 2.0, WildBench), agents (SWE-Bench, TerminalBench, CyBench, MLEBench), pure reasoning (ARC-AGI 1–3), safety (HarmBench, AIR-Bench, GCG), realism (Clio, MedHELM, GDPVal), and contamination/validity.
2. **[Lecture 13 — Data I: Curation](../lectures/13-data-curation.md):** *Where does training text come from, and what may we legally use?* Traces live web services → raw snapshots (Common Crawl WARC/WET, Wikipedia, Books/shadow libraries, GitHub/Software Heritage, arXiv, StackExchange, Reddit) → landmark corpora (C4 through FineWeb, Dolma, DCLM-baseline, Nemotron-CC, Stack v2, CommonPile), plus copyright, fair use, ToS, and 2024–2025 litigation.
3. **[Lecture 14 — Data II: Processing](../lectures/14-data-processing.md):** *What algorithms turn raw dumps into training tokens?* Covers HTML/PDF transformation, unified filtering (KenLM, fastText, DSIR; scale-dependent thresholds), linear-time deduplication (exact, Bloom filters, MinHash + LSH), data mixing (hidden epoching, UniMax, RegMix, simulated epoching), and synthetic post-training data (OpenThoughts, SWE-smith, SWE-Zero, SWE-rebench, SWE-ZERO-12M).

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

- **No one true evaluation** (L12) mirrors **no one true quality filter** (L13–L14): every benchmark and every positive target set $T$ encodes a policy choice. Evaluating an agent ($\text{Agent} = \text{LM} + \text{Scaffold}$) scores the *system*, not the weights alone.
- **Quantity → Quality gradient:** pre-training (trillions of noisier web tokens; e.g., FineWeb `15T`, Llama 3 `15T`, Qwen3 `36T`) → mid-training (curated math, code, long context) → post-training (thousands–millions of chat/reasoning/agent trajectories).
- **Scale & small-to-large transfer:** Perplexity/BPB (L12) gives smooth scaling curves; extractor choice alone shifts downstream CORE accuracy (DCLM: WET `20.7` vs. `resiliparse` `24.1` vs. `trafilatura` `24.5`); simulated epoching and RegMix (L14) make small-scale mixture sweeps match full-scale overfitting pressure.
- **Copyright reality (L13):** Almost everything on the public web is automatically copyrighted (US term: life + 70 yrs; works for hire: 95 from publication / 120 from creation). Downloading itself is copying, and ToS stacks on top of copyright.

---

## Key Equations & Scale Reference

| Concept | Equation / Key Constant | Lecture |
|---|---|---|
| Perplexity & conditional PPL | $\text{PPL}(D) = \exp\!\left(-\frac{1}{\lvert D\rvert}\sum_{i} \ln p(x_i \mid x_{1:i-1})\right) \ge \exp(H(t))$; $\text{PPL}_{\text{cond}} = p(y \mid x)^{-1/\lvert y\rvert}$ | [L12](../lectures/12-evaluation.md) |
| Bits-per-byte (tokenizer-invariant) | $\text{BPB} = \frac{1}{n_{\text{bytes}} \ln 2}\sum_i (-\ln p(x_i \mid x_{1:i-1}))$ | [L12](../lectures/12-evaluation.md) |
| Elo / Bradley–Terry win prob | $P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$ (`100` Elo $\approx 64\%$; $R = \frac{400}{\ln 10}\beta \approx 173.7\,\beta$) | [L12](../lectures/12-evaluation.md) |
| Unbiased $\text{pass@}k$ (Chen 2021) | $\widehat{\text{pass@}k} = \mathbb{E}\!\left[1 - \binom{n-c}{k}/\binom{n}{k}\right]$ (compare only at matched $n$) | [L12](../lectures/12-evaluation.md) |
| Corpus survival ratios | C4 `156B/1.4T` (`11.1%` EN CC); DCLM-baseline `3.8T/240T` (`1.58%`); FineWeb `15T/96` (`~156B`/dump); Nemotron-CC `6.3T` (`4.4T` web + `1.9T` synth) | [L13](../lectures/13-data-curation.md) |
| Bloom filter FPR & optimum | $f = \left(1 - (1 - 1/m)^{kn}\right)^k \approx (1 - e^{-kn/m})^k$; $k^\star = \frac{m}{n}\ln 2$; $f^\star \approx 0.5^{k^\star}$ (Dolma $10^{-15} \implies k^\star \approx 50$, `~9 B`/item) | [L14](../lectures/14-data-processing.md) |
| Jaccard & MinHash | $J(A,B) = \frac{\lvert A \cap B\rvert}{\lvert A \cup B\rvert} = \Pr[h_{\min}(A)=h_{\min}(B)]$ | [L14](../lectures/14-data-processing.md) |
| LSH S-curve | $P_{\text{collide}}(s) = 1 - (1 - s^r)^b$, $s^\star \approx (1/b)^{1/r}$ (Lee et al. 2021: $b=450, r=20 \implies s^\star = 0.7368$, $P(0.80) = 0.9946$) | [L14](../lectures/14-data-processing.md) |
| Realized epochs & UniMax cap | $\text{epochs}(s) = \frac{p(s) \cdot T_{\text{train}}}{N_s} \le C$ | [L14](../lectures/14-data-processing.md) |

---

## Spring 2025 → Spring 2026 Curriculum Shift

- **L12:** Added **TerminalBench** (`229` tasks; `89` in v2.0), **ARC-AGI-3**, **GDPVal** (`44` occupations across `9` US GDP sectors), **Docent**, explicit **Elo** math, **AlpacaEval 2.0** length debiasing, **fresh/private eval** routes, and fixed MedHELM's arXiv URL (`2505.23802`).
- **L13:** Became purely **Sources, Corpora & Copyright** — adding **Decline of Consent**, 2025 lawsuit outcomes (*Bartz v. Anthropic*: training fair use, pirating not fair use, `$1.5B` piracy settlement; *Kadrey v. Meta*: training fair use summary judgement, torrenting pending), **Stack v2**, and **CommonPile** (`8 TB` permissively licensed; license laundering). Moved post-training datasets out of L13.
- **L14:** Expanded into the full modern pipeline — adding **Transformation** (FinePDFs), **scale-dependent filtering**, **Data Mixing** (UniMax, RegMix, simulated epoching), and **Synthetic Post-Training Data** (OpenThoughts — noting QwQ-32B beat DeepSeek-R1 as teacher; SWE-smith, SWE-Zero, SWE-rebench, SWE-ZERO-12M); dropped the Bloom filter code demo from the S2026 script.

---

## Errata in the Official Materials

- **[L12](../lectures/12-evaluation.md#9-errata-in-the-official-materials):** S2025 `lecture_12.py:328` linked MedHELM to Clio (`2412.13678`; fixed in S2026 to `2505.23802`); S2026 `lecture_12.py:90` omits the minus sign in conditional perplexity (should be exponent $-1/\lvert\text{response}\rvert$).
- **[L13](../lectures/13-data-curation.md#9-errata-in-the-official-materials):** S2025 `:464` & S2026 `:171` state US copyright lasts "75 years" (actual: life + 70 yrs; works for hire: 95 from pub / 120 from creation); The Stack's `3.1 TB` is post-license-filter (near-dedup shrinks it to `~1.45 TB`); FineWeb paper uses `96` snapshots (`95` in first release); LongLoRA trains on RedPajama (evaluates on PG-19/Proof-Pile); S2026 `:309, :315` has a copy-paste arXiv URL on GitHub Archive and lists Software Heritage as `28.8M` files (actual: nearly **28.8 billion**, off by 1000×).
- **[L14](../lectures/14-data-processing.md#9-errata-in-the-official-materials):** S2025 `:85` calls `math.exp(-score / num_tokens)` on KenLM `.score()`, which returns $\log_{10} p$ (should be `10 ** (-score / num_tokens)`) and double-counts `<s>`/`</s>`; S2025 `:462, :475` computes Bloom filter FDR (`num_mistakes / (len(items) + num_mistakes)`) instead of FPR (`num_mistakes / len(non_items)`) and omits `table.setall(0)`; S2025 `:644` & S2026 `:313` swap Lee et al. (2021) LSH bands/rows to `b=20, r=450` ($s^\star = 0.9934$, $P(0.8) \approx 10^{-43}$) instead of **`b=450, r=20`** ($s^\star = 0.7368$, $P(0.8) = 0.9946$); S2025 `:332` inverts Dolma `hate` classes (`{unlabeled, obscene}` is negative); `phi-1` HumanEval numbers (`12.19% → 17.68%`) are for the `350M` model (not `1.3B`), "OpenMathText" is **OpenWebMath**, CCNet splits per-page perplexity (not paragraph), and S2026 `:371` omits `/ num_tokens(s)` in UniMax.

---

## Assignments & Cross-Unit Connections

- **[Assignment 4: Data](../assignments.md):** Builds the streaming Common Crawl WARC extractor, fastText LID + heuristic filter, and MinHash + LSH deduplication pipeline.
- **From Unit 1 (Basics):** [L01](../lectures/01-overview-tokenization.md) connects vocabulary granularity to bits-per-byte evaluation (L12) and token-count accounting for corpora/mixtures (L13–L14).
- **From Unit 3 (Scaling Laws):** [L09](../lectures/09-scaling-laws-basics.md) and [L11](../lectures/11-scaling-laws-details.md) explain how perplexity curves, data composition, and repetition limits ($D'$) motivate DataComp-LM, RegMix, and simulated epoching.
- **To Unit 5 (Alignment & RL):** Feeds [L15](../lectures/15-alignment-sft-rlhf.md), [L16](../lectures/16-alignment-rlvr.md), and [L17](../lectures/17-alignment-policy-gradients.md) via verifiable/preference evals (L12) and instruction/synthetic data pipelines (L13–L14).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).
