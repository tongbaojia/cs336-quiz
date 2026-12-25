# Lecture 12 — Evaluation

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 12 (`s2025-L12`) |
| **Title** | Evaluation (S2025 & S2026) |
| **Unit** | Unit 4: Data & Evaluation |
| **Instructor** | Percy Liang |
| **Date (S2025)** | 2025-05-08 |
| **Source Type** | Executable lecture (`lecture_12.py` in both S2025 and S2026) |
| **S2025 Video** | https://www.youtube.com/watch?v=x-R5l2HsXqM |
| **S2026 Video** | https://www.youtube.com/watch?v=JpAxdTWQJxM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=12 (duration `1:18:34`) |
| **S2025 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_ |
| **S2026 Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignments** | None directly (sets the criteria used to evaluate data pipelines in [A4](../assignments.md) and post-training in [A5](../assignments.md)) |

---

## 2. Core Thesis & Big Picture

**Question:** Given a *fixed* model, how good is it?

Percy Liang's central thesis is that **there is no one true evaluation** (`lecture_12.py:24,66`; S2026 `lecture_12.py:28,373`). Evaluation is the control signal steering the field; its **core challenge** (explicit in S2026 `lecture_12.py:42`) is translating an **abstract construct** (intelligence, helpfulness, safety) into a **concrete metric** without losing validity under optimization pressure.

Four distinct goals dictate four different evaluation designs (`lecture_12.py:67–71`):
1. **Purchase decision:** choosing model A vs. B for a concrete use case (e.g., customer service chatbots).
2. **Research capability measurement:** estimating raw capabilities (e.g., reasoning, knowledge).
3. **Benefits and harms:** informing business and policy decisions.
4. **Developer feedback:** actionable signal to improve the next checkpoint.

### The Four-Part Evaluation Framework (S2025 `lecture_12.py:73–100`)
1. **Inputs:** What use cases are covered? Are difficult tail inputs represented? Are inputs adapted to the model (e.g., multi-turn)?
2. **How you call the LM:** Prompt format, chain-of-thought (CoT), tools, RAG. Are you evaluating the *language model* or an *agentic system*?
3. **How you evaluate outputs:** Error-free reference answers? Metric choice (e.g., `pass@k`)? Cost (inference + training)? Asymmetric errors (e.g., medical hallucinations)? Open-ended responses with no ground truth?
4. **How you interpret results:** Is 91% ready for deployment? How do we assess generalization under train–test overlap? Are we evaluating the *final model* or the *method*?

---

## 3. Key Concepts & Mechanics

### 3.1 Perplexity & Intrinsic Metrics
A language model defines a probability distribution $p(x)$ over sequences of tokens.
- **Classic in-distribution paradigm:** train on a dataset's train split, evaluate perplexity on its test split (Penn Treebank/WSJ, WikiText-103, One Billion Word Benchmark). Pure CNNs+LSTMs improved 1BW perplexity from **51.3 → 30.0** ([Jozefowicz et al., 2016](https://arxiv.org/abs/1602.02410); `lecture_12.py:112`).
- **GPT-2 shift (2019):** trained on WebText (40 GB text linked from Reddit) and evaluated **zero-shot** (out-of-distribution) on standard datasets. Transfer helped on small datasets (PTB), not on large ones (1BW) (`lecture_12.py:114–117`).
- **Why perplexity remains indispensable:** smoother than downstream accuracy for fitting scaling laws; universal (pays attention to every token); supports **conditional perplexity** $p(\text{response} \mid \text{prompt})^{-1/|\text{response}|}$ (the S2026 code drops the minus sign, see §9) for downstream scaling laws ([Bhagia et al., 2024](https://arxiv.org/abs/2412.04403); S2026 `lecture_12.py:90`).
- **Perplexity maximalist view:** the best possible perplexity is $\exp(H(t))$, with $H(t)$ the per-token entropy of the true distribution $t$ (the lecture says "$H(t)$" for short), attained iff $p = t$. Caveat: pushing down perplexity also spends effort on tokens irrelevant to downstream tasks (e.g., predicting *"founded"* in *"Stanford was founded in 1885"*; S2026 `lecture_12.py:88–89`).
- **"Perplexity in disguise":** **LAMBADA** (predict the final word of a passage) and **HellaSwag** (rank four candidate continuations by likelihood) are close to perplexity (`lecture_12.py:136–140`; S2026 `lecture_12.py:92–96`).
- **Tokenizer comparability:** Per-token perplexity depends on vocabulary granularity. Comparing models with different tokenizers requires normalizing by raw UTF-8 bytes (**bits-per-byte**, BPB); see also Unit 1 on tokenization.

### 3.2 Knowledge / Exam Benchmarks
| Benchmark | Structure & Construction | Key Numbers / Facts |
|---|---|---|
| **MMLU** ([Hendrycks et al., 2021](https://arxiv.org/abs/2009.03300)) | 57 subjects, 4-choice MC; tests *knowledge*, not language understanding | Collected from freely available online sources; evaluated on GPT-3 few-shot (`lecture_12.py:146–149`) |
| **MMLU-Pro** ([Wang et al., 2024](https://arxiv.org/abs/2406.01574)) | Removed noisy/trivial MMLU items; expanded **4 → 10 choices**; evaluated with CoT | Model accuracy is **16 to 33 percentage points** lower than on MMLU; average 9.47 options, so a ~10% guess floor (`lecture_12.py:155–158`) |
| **GPQA** ([Rein et al., 2023](https://arxiv.org/abs/2311.12022)) | "Google-proof" 4-choice Q&A (448 questions in the main set) written by **61 PhD contractors** from Upwork | PhD experts: **65%**; non-experts (30 min + Google): **34%**; GPT-4: **39%** (`lecture_12.py:164–168`) |
| **Humanity's Last Exam (HLE)** ([Phan et al., 2025](https://arxiv.org/abs/2501.14249)) | **2,500 questions**, multimodal, MC + short-answer | **$500K prize pool** + co-authorship; filtered by frontier LLMs (`lecture_12.py:173–176`) |

*Note on MC scoring (not in the official lecture):* Answer-letter scoring ($p(\text{'A'})$ vs. $p(\text{'B'})$) tests symbol binding and differs from cloze/answer-text likelihood (which requires length normalization by token/byte, or unconditional PMI normalization as in GPT-3). The same model on MMLU can move by several points across harnesses and shot counts. A [2023 Hugging Face analysis](https://huggingface.co/blog/open-llm-leaderboard-mmlu) found that HELM and the original MMLU code scored the answer letter while the EleutherAI harness version then in use scored the full answer text (it was later changed).

### 3.3 Instruction-Following & Chat Benchmarks (Open-Ended)
- **Chatbot Arena / Arena AI** ([Chiang et al., 2024](https://arxiv.org/abs/2403.04132)): Anonymous pairwise human votes on live internet prompts; Bradley–Terry / Elo ratings fit to pairwise outcomes. Dynamic and real-world, *but* uncontrolled user distribution, spam/bias risk, and conflates style/sycophancy with correctness (S2026 `lecture_12.py:165–182`).
- **IFEval** ([Zhou et al., 2023](https://arxiv.org/abs/2311.07911)): Synthetic, programmatically *verifiable* constraints (e.g., format/length). Automated but ignores response semantics (`lecture_12.py:198–203`).
- **AlpacaEval** ([Dubois et al., 2023/2024](https://tatsu-lab.github.io/alpaca_eval/)): **805 instructions**; win rate vs. GPT-4 Preview judged by GPT-4 Preview (potential self-preference and verbosity/length bias). **AlpacaEval 2.0** ([arXiv:2404.04475](https://arxiv.org/pdf/2404.04475)) uses regression-based length debiasing, raising Spearman correlation with Chatbot Arena from 0.94 to 0.98 (S2026 `lecture_12.py:184–192`).
- **WildBench** ([Lin et al., 2024](https://arxiv.org/pdf/2406.04770)): **1,024 examples** sourced from **1M human-chatbot conversations**; GPT-4-Turbo judge with a **checklist** (CoT for judging). Correlation with Chatbot Arena: **0.95** (`lecture_12.py:212–216`).

### 3.4 Agentic Benchmarks
$$\text{Agent} = \text{Language Model} + \text{Agent Scaffold}$$
Evaluating an agent scores the *system*, not the weights alone (`lecture_12.py:223`; S2026 `lecture_12.py:212,254`).
- **SWE-Bench** ([Jimenez et al., 2023](https://arxiv.org/abs/2310.06770)): **2,294 tasks** across **12 Python repositories**; submit a PR evaluated by unit tests.
- **TerminalBench** (S2026 addition; [arXiv:2601.11868](https://arxiv.org/abs/2601.11868)): Computer terminal environments; **229 tasks** from 93 contributors (**89 tasks** in Terminal-Bench 2.0).
- **CyBench** ([Zhang et al., 2024](https://arxiv.org/abs/2408.08926)): **40 Capture the Flag (CTF)** cybersecurity tasks; uses human first-solve time as difficulty.
- **MLEBench** ([Chan et al., 2024](https://arxiv.org/abs/2410.07095)): **75 Kaggle competitions** requiring model training and data processing.
- **Agent scaffold elements** (S2026 `lecture_12.py:244–249`): explicit planning (todo list), hierarchical sub-agent delegation (clean context), persistent file memory, and context engineering.

### 3.5 Pure Reasoning Benchmarks
- **ARC-AGI** (François Chollet, 2019): attempts to isolate reasoning from linguistic/world knowledge. Each task is unique so memorization fails (`lecture_12.py:248–260`; S2026 `lecture_12.py:262–283`):
  - **ARC-AGI-1 (2019):** grid-transformation puzzles.
  - **ARC-AGI-2 (March 2025):** harder multi-step reasoning; pretrained LMs stalled while reasoning models (o1, o3) took off.
  - **ARC-AGI-3 (March 2026):** interactive environments (S2026 addition).

### 3.6 Safety Benchmarks & Dual-Use
- **HarmBench** ([Mazeika et al., 2024](https://arxiv.org/abs/2402.04249)): **510 harmful behaviors** violating laws or norms.
- **AIR-Bench** ([Zeng et al., 2024](https://arxiv.org/abs/2407.17436)): regulatory frameworks and company policies; **314 risk categories, 5,694 prompts**.
- **Jailbreaking — GCG** (Greedy Coordinate Gradient; [Zou et al., 2023](https://arxiv.org/pdf/2307.15043)): automatically optimizes adversarial suffixes; transfers from open-weight (Llama) to closed models (GPT-4).
- **Pre-deployment testing (S2025):** voluntary US + UK AI Safety Institute testing before release.
- **Capability vs. propensity (`lecture_12.py:299–302`):** for API models, *propensity* (refusal) matters; for open-weight models, *capability* matters because safety tuning can be fine-tuned away.
- **Dual-use:** capable cyber agents (CyBench in S2025; Mythos referenced in S2026 `lecture_12.py:311`) can both defend (pentest) and attack.

### 3.7 Realism (Ecological Validity) & Validity (Contamination)
- **Quizzing vs. Asking** (`lecture_12.py:316–319`): Quizzing = user knows the answer (standardized exams). Asking = user does *not* know the answer and wants value (more realistic).
- **Real-world benchmarks:** **Clio** (Anthropic, [arXiv:2412.13678](https://arxiv.org/abs/2412.13678)), **MedHELM** (**121 clinical tasks** from **29 clinicians**, [arXiv:2505.23802](https://arxiv.org/abs/2505.23802)), and **GDPVal** (S2026 addition; OpenAI, [arXiv:2510.04374](https://arxiv.org/pdf/2510.04374): **44 occupations** across top **9 US GDP sectors**, professionals with ~14 years experience). Tension: *realism vs. privacy*.
- **Four routes against train–test overlap (contamination)** (S2026 `lecture_12.py:346–360`):
  1. *Infer overlap from the model* — e.g., exchangeability permutation test ([Oren et al., 2023](https://arxiv.org/pdf/2310.17623)).
  2. *Reporting norms* — providers disclose overlap + confidence intervals ([Zhang et al., 2024](https://arxiv.org/abs/2410.08385)).
  3. *Fresh evals* — LiveCodeBench, UncheatableEval (caveat: timestamps can still leak via copying).
  4. *Private evals* — internal codebases, personal writings (easiest for perplexity).
- **Measuring the effect:** GSM1k, a freshly written set of 1,205 problems in the style of GSM8K, showed accuracy drops of up to 8% for some model families ([arXiv:2405.00332](https://arxiv.org/abs/2405.00332); not in the lecture).
- **Dataset quality repair** (label and test errors, a separate problem from contamination): SWE-Bench Verified, **Platinum benchmarks** ([arXiv:2502.03461](https://arxiv.org/abs/2502.03461)), and **Docent** (S2026: LLM inspecting agent traces to catch insufficient test cases / reward hacking).

### 3.8 Methods vs. Models / Systems
Pre-foundation-model benchmarks evaluated **methods** on standardized train–test splits. Today we mostly evaluate **models/systems** ("anything goes" on data and compute). Rare modern method-evals:
- **nanoGPT speedrun:** fixed data, minimize compute time to reach a target validation loss.
- **DataComp-LM (DCLM):** fixed training pipeline, optimize raw data processing ([arXiv:2406.11794](https://arxiv.org/abs/2406.11794)).

---

## 4. Equations & Back-of-the-Envelope Rules

### 4.1 Perplexity & Entropy Floor
From `lecture_12.py:105,131` (S2025) and `lecture_12.py:62,83` (S2026):
$$\text{PPL}(D) = \left(\frac{1}{p(D)}\right)^{1/|D|} = \exp\!\left(-\frac{1}{|D|}\sum_{i=1}^{|D|} \ln p(x_i \mid x_{1:i-1})\right)$$
- Lower bound: $\text{PPL} \ge \exp(H(t))$ when $H(t)$ is in nats (equivalently $2^{H(t)}$ when $H(t)$ is in bits), attained iff $p = t$.
- Conditional perplexity (S2026 `lecture_12.py:90`):
$$\text{PPL}_{\text{cond}}(\text{response} \mid \text{prompt}) = p(\text{response} \mid \text{prompt})^{-1/|\text{response}|}$$

### 4.2 Bits-per-Byte (Tokenizer-Independent)
$$\text{BPB} = \frac{1}{n_{\text{bytes}} \ln 2} \sum_{i=1}^{|D|} \bigl(-\ln p(x_i \mid x_{1:i-1})\bigr)$$

**Worked example:**
Suppose a 100-byte UTF-8 passage is tokenized two ways:
- **Coarse tokenizer (25 tokens):** average NLL $= 1.6$ nats/token $\implies$ total NLL $= 40.0$ nats $= 57.7078$ bits.
  - $\text{PPL}_{\text{tok}} = e^{1.6} = \mathbf{4.9530}$
  - $\text{BPB} = 57.7078 / 100 = \mathbf{0.5771}$
- **Finer tokenizer (50 tokens), identical byte probability:** average NLL $= 0.8$ nats/token $\implies$ total NLL $= 40.0$ nats $= 57.7078$ bits.
  - $\text{PPL}_{\text{tok}} = e^{0.8} = \mathbf{2.2255}$ (looks >2× better purely due to tokenization!)
  - $\text{BPB} = 57.7078 / 100 = \mathbf{0.5771}$ (invariant).

### 4.3 Elo / Bradley–Terry Pairwise Win Probability (S2026 `lecture_12.py:172`)
$$P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$$

**Worked values:**
| Rating gap $R_A - R_B$ | $P(A \text{ beats } B)$ |
|---|---|
| 0 | 0.5000 |
| 100 | 0.6401 |
| 200 | 0.7597 |
| 400 | 0.9091 |

*Rule of thumb:* A 100-Elo gap corresponds to ~64% win rate; heavily overlapping bootstrap 95% CIs mean the board does not support ranking one model above the other. Overlap is a rough check, not a test: for a specific pair, bootstrap the rating difference.

*Link to Bradley–Terry:* with $P(A \succ B) = \sigma(\beta_A - \beta_B)$, the Elo scale is $R = \frac{400}{\ln 10}\beta \approx 173.7\,\beta$.

### 4.4 Unbiased $\text{pass@}k$ Estimator (Chen et al., 2021)
For verifiable generation (code, math), drawing $n \ge k$ independent samples per problem of which $c$ pass yields the minimum-variance unbiased estimator (the naive plug-in $1 - (1 - c/n)^k$ is biased downward by concavity):
$$\widehat{\text{pass@}k} = \mathbb{E}_{\text{problems}}\!\left[1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}\right] = \mathbb{E}_{\text{problems}}\!\left[1 - \prod_{i=n-c+1}^{n}\left(1 - \frac{k}{i}\right)\right]$$
where the product form avoids binomial overflow and evaluates to $1$ whenever $n - c < k$. Comparing $\text{pass@}k$ or majority-vote scores across models is only valid at matched sampling budget $n$.

---

## 5. Code & Implementation Patterns

Lecture 12's executable files are slide/trace scripts (`edtrace` / `execute_util` text, links, and images), with no runnable PyTorch kernels. The helpers below come from the [companion lesson](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=12), not from `lecture_12.py`:

- **BPB vs. PPL computation**:
```python
import math, torch
import torch.nn.functional as F

def bits_per_byte(logits, targets, n_bytes):
    # logits (T,V), targets (T,) token ids; n_bytes = raw UTF-8 byte count
    nll = F.cross_entropy(logits, targets, reduction='sum')   # nats (base e)
    return (nll / n_bytes) / math.log(2), nll                 # base-2, per raw byte
```
- **Multiple-choice scoring schemes**: comparing `raw`, `token_norm`, `byte_norm` (the EleutherAI harness's `acc_norm`), and `pmi` (unconditional normalization).
- **Bootstrap Elo CI**: resample pairwise battles with replacement, refit Bradley–Terry, take 2.5th and 97.5th percentiles.

---

## 6. Spring 2025 → Spring 2026 Delta

| Aspect | Spring 2025 ([`lecture_12.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_12.py)) | Spring 2026 ([`lecture_12.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_12.py)) |
|---|---|---|
| **Core framing** | 4-part framework (`inputs`, `call`, `outputs`, `interpret`) | Explicit **"abstract construct → concrete metric"** framing; moved "What are we evaluating?" to end |
| **Perplexity** | Mentions conditional perplexity briefly | Adds concrete example (*"Stanford was founded in 1885"*) & a conditional-perplexity formula (sign corrected in §4.1) |
| **Chat / Arena** | Renamed Chatbot Arena; mentions WildBench r = 0.95 | Renamed **Arena AI**; adds explicit **Elo equation** $1/(1+10^{(\text{ELO}_B-\text{ELO}_A)/400})$; notes **AlpacaEval 2.0** length debiasing |
| **Agents** | SWE-Bench, CyBench, MLEBench | Adds **TerminalBench** (229 tasks, 89 in v2.0) and **agent scaffold** breakdown (planning, delegation, persistent memory, context engineering) |
| **Reasoning** | ARC-AGI-1 & ARC-AGI-2 | Adds **ARC-AGI-3** (March 2026 interactive environments) |
| **Realism** | Clio, MedHELM | Adds **GDPVal** (OpenAI, 44 occupations / 9 sectors); fixes MedHELM arXiv link |
| **Validity** | Routes 1–2 (exchangeability, reporting norms) | Adds **Route 3 (fresh evals: LiveCodeBench, UncheatableEval)**, **Route 4 (private evals)**, and **Docent** for inspecting agent traces |
| **Safety** | HarmBench, AIR-Bench, GCG, US/UK AISI, capability vs. propensity | Trims AISI section; cites **Mythos** as dual-use cyber example |

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Perplexity leaderboards require trust:** Unlike accuracy (where you grade generated text from a black box), perplexity requires trusting that the submitted model outputs *valid probabilities summing to 1* (`lecture_12.py:125–127`).
2. **Don't confuse ARC and ARC-AGI:** AI2 Reasoning Challenge (grade-school science MC) vs. François Chollet's ARC-AGI (visual abstraction puzzles).
3. **Agent benchmark attribution:** Swapping the scaffold (planning, tool loop, file memory) moves SWE-Bench/TerminalBench scores without changing model weights (`lecture_12.py:223`; S2026 `lecture_12.py:254`).
4. **Realism vs. privacy:** The most ecologically valid evaluations (clinical records, internal codebases, real user chats) often cannot be made public (`lecture_12.py:334`).
5. **LM-judge conflicts of interest:** AlpacaEval originally judged win rate against GPT-4 Preview *using* GPT-4 Preview; verbosity bias invited leaderboard gaming until length-controlled regression (AlpacaEval 2.0).
6. **Fresh-eval timestamps aren't airtight:** Copying across the web means post-cutoff timestamps do not guarantee zero contamination (S2026 `lecture_12.py:355`).

---

## 8. Cross-Lecture Connections & Assignments

- **Unit synthesis:** [Unit 4: Evaluation & Data](../units/04-data.md).
- **Tokenization ([Lecture 01](01-overview-tokenization.md)):** Vocabulary granularity directly changes per-token perplexity, motivating bits-per-byte normalization.
- **Scaling Laws ([Lecture 09](09-scaling-laws-basics.md), [Lecture 11](11-scaling-laws-details.md)):** Perplexity is preferred over accuracy for fitting smooth scaling curves; conditional perplexity bridges to downstream tasks.
- **Data Curation & Processing ([Lecture 13](13-data-curation.md), [Lecture 14](14-data-processing.md)):** Evaluation defines *what behavior we want* before deciding what data to curate and filter; DataComp-LM turns data selection into a *method* evaluation.
- **Alignment & RL ([Lecture 15](15-alignment-sft-rlhf.md), [Lecture 16](16-alignment-rlvr.md), [Lecture 17](17-alignment-policy-gradients.md)):** Open-ended preference benchmarks (Arena, LM-as-judge) mirror reward modeling and sycophancy failure modes; verifiable tasks (unit tests, math) power RLVR.
- **Assignments:** No standalone assignment for L12; directly underpins [A4: Data](../assignments.md) and [A5: Alignment](../assignments.md).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Errata in the Official Materials

- S2025 [`lecture_12.py:328`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_12.py#L328): the MedHELM link points to a different paper (Clio). S2026 has the right one, [arXiv:2505.23802](https://arxiv.org/abs/2505.23802).
- S2026 `lecture_12.py:90`: conditional perplexity is written as `p(response | prompt)^(1/|response|)`. That is the geometric-mean *probability*; perplexity is its reciprocal, so the exponent should be $-1/|\text{response}|$.

---

## 10. Sources & References

- **Spring 2025 lecture:** [`lecture_12.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_12.py)
- **Spring 2026 lecture:** [`lecture_12.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_12.py)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec12.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-12.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture12)
- **Companion lesson and quiz:** [Lecture 12](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=12)
- Key papers cited in lectures: MMLU ([2009.03300](https://arxiv.org/abs/2009.03300)), MMLU-Pro ([2406.01574](https://arxiv.org/abs/2406.01574)), GPQA ([2311.12022](https://arxiv.org/abs/2311.12022)), HLE ([2501.14249](https://arxiv.org/abs/2501.14249)), Chatbot Arena ([2403.04132](https://arxiv.org/abs/2403.04132)), IFEval ([2311.07911](https://arxiv.org/abs/2311.07911)), LC-AlpacaEval ([2404.04475](https://arxiv.org/pdf/2404.04475)), WildBench ([2406.04770](https://arxiv.org/pdf/2406.04770)), SWE-Bench ([2310.06770](https://arxiv.org/abs/2310.06770)), TerminalBench ([2601.11868](https://arxiv.org/abs/2601.11868)), CyBench ([2408.08926](https://arxiv.org/abs/2408.08926)), MLEBench ([2410.07095](https://arxiv.org/abs/2410.07095)), HarmBench ([2402.04249](https://arxiv.org/abs/2402.04249)), AIR-Bench ([2407.17436](https://arxiv.org/abs/2407.17436)), GCG ([2307.15043](https://arxiv.org/pdf/2307.15043)), Clio ([2412.13678](https://arxiv.org/abs/2412.13678)), MedHELM ([2505.23802](https://arxiv.org/abs/2505.23802)), GDPVal ([2510.04374](https://arxiv.org/pdf/2510.04374)), Contamination Exchangeability ([2310.17623](https://arxiv.org/pdf/2310.17623)), Platinum Benchmarks ([2502.03461](https://arxiv.org/abs/2502.03461)), DataComp-LM ([2406.11794](https://arxiv.org/abs/2406.11794)).
