# Lecture 12 — Evaluation

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 12 |
| **Title** | Evaluation |
| **Unit** | Unit 4: Data & Evaluation |
| **Instructor** | Percy Liang |
| **Source Type** | Executable lecture (`lecture_12.py`) |
| **Video** | https://www.youtube.com/watch?v=JpAxdTWQJxM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=12 (duration `1:18:34`) |
| **Playlist** | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| **Assignments** | None directly (sets the criteria used to evaluate data pipelines in [A4](../assignments.md) and post-training in [A5](../assignments.md)) |

---

## 2. Core Thesis & Big Picture

**Question:** Given a model, how "good" is it?

Before choosing training data, we must decide what behavior we want. The central thesis is that **there is no one true evaluation** (`lecture_12.py:28,373`). The **core challenge** (`lecture_12.py:42`) is to turn an **abstract construct** (intelligence, helpfulness, reasoning, safety) into a **concrete metric** that still measures it once people optimize for the number.

Four distinct operational definitions of "good" yield different rankings (`lecture_12.py:44–57`):
1. **Aggregate benchmarks:** composite capability scores (Artificial Analysis Intelligence Index).
2. **Benchmark + cost:** capability plotted against inference price (Artificial Analysis cost frontier).
3. **Human preference:** blind pairwise comparisons (Arena AI, formerly Chatbot Arena).
4. **Revealed usage:** models users actually select and pay for (OpenRouter rankings).

And four distinct stakeholder goals dictate four different evaluation designs (`lecture_12.py:374–377`):
1. **Purchase decision:** choosing model A vs. B for a concrete use case (e.g., customer service chatbots).
2. **Research capability measurement:** estimating raw capabilities (e.g., reasoning, intelligence).
3. **Benefits and harms:** informing business and policy decisions.
4. **Developer feedback:** actionable signal to improve the next model.

---

## 3. Key Concepts & Mechanics

### 3.1 Perplexity & Intrinsic Metrics
A language model defines a probability distribution $p(x)$ over sequences of tokens (`lecture_12.py:61–105`).
- **Classic in-distribution paradigm:** train on a dataset's train split, evaluate perplexity on its test split (Penn Treebank/WSJ, WikiText-103, One Billion Word Benchmark). Pure CNNs+LSTMs improved 1BW perplexity from **51.3 → 30.0** ([Jozefowicz et al., 2016](https://arxiv.org/abs/1602.02410)).
- **GPT-2 shift (2019):** trained on WebText (40 GB text linked from Reddit) and evaluated **zero-shot** (out-of-distribution) on standard datasets. Transfer beat in-domain specialists on small datasets (PTB: 35.76 vs. 46.54), not on large ones (1BW: 42.16 vs. 21.8).
- **"Perplexity is all you need" (maximalist view):** expected cross-entropy decomposes as $H(t) + D_{\text{KL}}(t \| p)$, so perplexity reaches its unique floor $\exp(H(t))$ in nats (the lecture says "$H(t)$" for short) iff $p = t$, in which case $p(\text{solution} \mid \text{problem})$ solves every task.
- **"Perplexity is maybe more than you need":** in *"Stanford was founded in 1885"*, full-sequence perplexity counts every token, including ones like *"founded"* that say little about knowledge. **Conditional perplexity** scores only the response: $p(\text{response} \mid \text{prompt})^{-1/|\text{response}|}$ (sign corrected; see §9).
- **"Perplexity in disguise":** **LAMBADA** (predict the final word of a passage requiring broad context) and **HellaSwag** (multiple-choice sentence completion by likelihood).
- **Leaderboard trust warning:** a perplexity leaderboard must *trust* submitted models to output valid normalized probabilities summing to 1, whereas downstream task accuracy inspects black-box generated text.
- **Tokenizer comparability:** Per-token perplexity depends on vocabulary granularity. Comparing models with different tokenizers requires normalizing by raw UTF-8 bytes (**bits-per-byte**, BPB); see [Lecture 01](01-overview-tokenization.md).

### 3.2 Exam Benchmarks
| Benchmark | Structure & Construction | Key Numbers / Facts |
|---|---|---|
| **MMLU** ([Hendrycks et al., 2021](https://arxiv.org/abs/2009.03300)) | 57 subjects, 4-choice MC from freely available online sources; tests *knowledge*, not language understanding | Evaluated few-shot on GPT-3 (`lecture_12.py:112–116`); now saturated |
| **MMLU-Pro** ([Wang et al., 2024](https://arxiv.org/abs/2406.01574)) | Removed noisy/trivial MMLU items; expanded **4 → 10 choices**; evaluated with CoT | Drops model accuracy by **16 to 33 percentage points** relative to MMLU; ~10% guess floor (`lecture_12.py:121–125`) |
| **GPQA** ([Rein et al., 2023](https://arxiv.org/abs/2311.12022)) | "Google-proof" 4-choice Q&A (448 questions in main set) written by **61 PhD contractors** from Upwork | PhD experts: **65%**; non-experts (30 min + Google): **34%**; GPT-4: **39%** (`lecture_12.py:130–135`) |
| **Humanity's Last Exam (HLE)** ([Phan et al., 2025](https://arxiv.org/abs/2501.14249)) | **2,500 questions**, multimodal, MC + short-answer | **$500K prize pool** + co-authorship; filtered by frontier LLMs across multiple review stages (`lecture_12.py:139–144`) |

*Note on MC scoring (companion supplement):* three rules are in use. (1) Compare the probabilities of the letters A–D. (2) Compare the likelihood of each full answer text, normalized by tokens, by bytes, or by the option's unconditional likelihood (as in GPT-3). (3) Let the model generate, then parse its choice. The rule can move the score a lot: in a [2023 Hugging Face comparison](https://huggingface.co/blog/open-llm-leaderboard-mmlu), the same LLaMA-65B weights scored **63.6%** with the original MMLU code, **63.7%** with HELM, and **48.8%** with the EleutherAI harness of January 2023. The first two look for the answer letter; the third compared the likelihood of the letter plus the full answer text. The harness has been updated since.

### 3.3 Chat Benchmarks & Judges (Open-Ended)
Prompt example (`lecture_12.py:157`): *"I would like to make a beet salad with goat cheese. What kind of herbs would work well and what would not work well?"* — no single ground-truth string.
- **Arena AI (formerly Chatbot Arena)** ([Chiang et al., 2024](https://arxiv.org/abs/2403.04132)): Random internet visitor submits a real prompt, sees anonymized responses from two random models, and votes on which is better. Elo / Bradley–Terry ratings are fit by maximum likelihood (`lecture_12.py:165–182`). Dynamic and does not require every model to answer every prompt, *but* uncontrolled user population (bias/spam), conflates style with correctness, and rewards **sycophancy** when users cannot verify answers.
- **AlpacaEval** ([Dubois et al., 2024](https://arxiv.org/pdf/2404.04475)): **805 instructions**; win rate vs. GPT-4 Preview judged by GPT-4 Preview (potential self-preference bias). The judge favored longer responses, which invited gaming. The **length-controlled** win rate in AlpacaEval 2.0 fits a regression and predicts the preference with the length difference set to zero, raising Spearman correlation with Arena from 0.94 to 0.98 (`lecture_12.py:184–192`).
- **WildBench** ([Lin et al., 2024](https://arxiv.org/pdf/2406.04770)): **1,024 examples** sourced from **1M human-chatbot conversations**; GPT-4 Turbo judge with a **checklist** (CoT for judging), strongly correlated with Arena (`lecture_12.py:194–199`).
- **IFEval** ([Zhou et al., 2023](https://arxiv.org/abs/2311.07911); companion supplement): programmatic verifiable format constraints (cheap, automated, ignores semantic quality).
- **Takeaways:** Pairwise comparisons between similar answers carry higher signal than absolute ratings; rubrics/checklists improve reliability for both human and LM judges; swap-and-average cancels position bias.

### 3.4 Agentic Benchmarks & Scaffolds
$$\text{Agent} = \text{Language Model} + \text{Agent Scaffold}$$
Evaluating what LMs **do** (tool use, multi-turn iteration) always scores the model and scaffold together (`lecture_12.py:212,254`).
- **SWE-Bench** ([Jimenez et al., 2023](https://arxiv.org/abs/2310.06770)): **2,294 tasks** across **12 Python repositories**; given codebase + issue, submit a PR graded by unit tests.
- **Terminal-Bench** ([arXiv:2601.11868](https://arxiv.org/abs/2601.11868)): universal computer terminal environments; **229 tasks** crowdsourced from 93 contributors (**89 tasks** in Terminal-Bench 2.0), graded by container end-state tests. The authors estimate that an expert needs under an hour for 48.6% of the 2.0 tasks and under a day for 95.9%.
- **CyBench** ([Zhang et al., 2024](https://arxiv.org/abs/2408.08926)): **40 Capture the Flag (CTF)** cybersecurity tasks; uses human first-solve time as difficulty proxy.
- **MLE-Bench** ([Chan et al., 2024](https://arxiv.org/abs/2410.07095)): **75 Kaggle competitions** requiring data processing, model training, and experimentation. The scaffold effect is large: GPT-4o won a medal in **8.7%** of competitions with AIDE, **4.4%** with OpenHands, and **0.8%** with MLAB.
- **Four modern agent scaffold pillars** (`lecture_12.py:244–249`):
  1. **Explicit planning:** maintain a todo list that gets checked off.
  2. **Hierarchical delegation:** sub-agents run in clean, scoped contexts and return only results.
  3. **Persistent memory:** read and write state to files on disk.
  4. **Extreme context engineering:** explicit process instructions.

### 3.5 Pure Reasoning Benchmarks
- **ARC-AGI** ([arcprize.org/arc-agi](https://arcprize.org/arc-agi)): aims to disentangle reasoning from linguistic and world knowledge via unique puzzles intended to be 100% solvable by humans (`lecture_12.py:262–283`):
  - **ARC-AGI-1 (2019):** grid transformations; pretrained LMs stalled while reasoning models (o1, o3) took off.
  - **ARC-AGI-2 (March 2025):** harder multi-step reasoning.
  - **ARC-AGI-3 (March 2026):** interactive environments.
  - *Boundary:* hard to fully separate reasoning from priors, and constrained to human-solvable rather than superhuman reasoning.

### 3.6 Safety Benchmarks & Dual-Use
- **HarmBench** ([Mazeika et al., 2024](https://arxiv.org/abs/2402.04249)): **510 harmful behaviors** violating laws or norms.
- **AIR-Bench** ([Zeng et al., 2024](https://arxiv.org/abs/2407.17436)): regulatory frameworks and company policies; **314 risk categories, 5,694 prompts**.
- **Jailbreaking — GCG** (Greedy Coordinate Gradient; [Zou et al., 2023](https://arxiv.org/pdf/2307.15043)): discrete optimization of adversarial suffixes on open-weight models (Vicuna and Guanaco, both LLaMA fine-tunes) that transfer to closed APIs. GPT-4 complied with 8% of plain harmful requests and about half of those with an attack.
- **Contextual & dual-use risks:** safety varies across laws, politics, and norms and covers hallucinations, sycophancy, crime assistance, inequality, and critical-thinking erosion. Capable cybersecurity agents (e.g., **Mythos**) are **dual-use**: equally capable of offensive intrusion and defensive penetration testing (`lecture_12.py:306–311`).

### 3.7 Realism (Ecological Validity) & Validity (Contamination & Quality)
- **Ecological validity:** how well an evaluation captures real-world use (`lecture_12.py:315–335`):
  - **GDPval** (OpenAI, [arXiv:2510.04374](https://arxiv.org/pdf/2510.04374)): **44 occupations** from top **9 US GDP sectors**, authored by professionals with ~14 years experience.
  - **MedHELM** ([arXiv:2505.23802](https://arxiv.org/abs/2505.23802)): **121 clinical tasks** from **29 clinicians**, mixing public and private datasets.
  - **Clio** (Anthropic, [arXiv:2412.13678](https://arxiv.org/abs/2412.13678)): uses LMs to aggregate usage patterns from real user chats without exposing private text.
  - *Core tension:* realism and privacy directly conflict.
- **Four routes against train–test overlap (contamination)** (`lecture_12.py:346–360`):
  1. *Infer overlap from the model* — exchangeability permutation test ([Oren et al., 2023](https://arxiv.org/pdf/2310.17623)).
  2. *Reporting norms* — providers disclose overlap checks and confidence intervals ([Zhang et al., 2024](https://arxiv.org/abs/2410.08385)).
  3. *Fresh evals* — LiveCodeBench, UncheatableEval (timestamps are imperfect because new pages can copy old content).
  4. *Private evals* — internal codebases, personal writings (easiest for perplexity).
  - *Empirical check (companion supplement):* on freshly written **GSM1k** ([arXiv:2405.00332](https://arxiv.org/abs/2405.00332)), some model families dropped up to 8% relative to GSM8K while many frontier models barely moved.
- **Dataset and harness quality (`lecture_12.py:362–368`):** SWE-Bench Verified (500 tasks kept from 1,699 checked by hand; OpenAI [stopped reporting it](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) in February 2026, after finding at least 59% of 138 audited hard tasks faulty and signs that leading models had seen some of the fixes), **Platinum benchmarks** ([arXiv:2502.03461](https://arxiv.org/abs/2502.03461)), weak agent test suites letting trivial agents pass ([arXiv:2507.02825](https://arxiv.org/abs/2507.02825)), and **Docent** (LLM-assisted auditing of agent execution traces).

### 3.8 Methods vs. Models / Systems
Pre-foundation-model benchmarks evaluated **methods** on standardized train–test splits (ImageNet, SQuAD). Modern leaderboards mostly evaluate **models/systems** ("anything goes" on training data and compute). Rare modern method-evals (`lecture_12.py:379–390`):
- **nanoGPT speedrun:** fixed data, minimize wall-clock time to a target validation loss.
- **DataComp-LM (DCLM):** fixed training pipeline, optimize raw data processing ([arXiv:2406.11794](https://arxiv.org/abs/2406.11794)).

---

## 4. Equations & Back-of-the-Envelope Rules

### 4.1 Perplexity & Entropy Floor
From `lecture_12.py:62,83`:
$$\text{PPL}(D) = \left(\frac{1}{p(D)}\right)^{1/|D|} = \exp\!\left(-\frac{1}{|D|}\sum_{i=1}^{|D|} \ln p(x_i \mid x_{1:i-1})\right)$$
- Lower bound: $\text{PPL} \ge \exp(H(t))$ when $H(t)$ is in nats (equivalently $2^{H(t)}$ when $H(t)$ is in bits), attained iff $p = t$.
- Conditional perplexity:
$$\text{PPL}_{\text{cond}}(\text{response} \mid \text{prompt}) = p(\text{response} \mid \text{prompt})^{-1/|\text{response}|}$$

### 4.2 Bits-per-Byte (Tokenizer-Independent)
$$\text{BPB} = \frac{1}{n_{\text{bytes}} \ln 2} \sum_{i=1}^{|D|} \bigl(-\ln p(x_i \mid x_{1:i-1})\bigr)$$

**Worked example:**
Suppose a 100-byte UTF-8 passage has total NLL $= 40.0$ nats $= 57.7078$ bits under two models:
- **Coarse tokenizer (25 tokens):** average NLL $= 1.6$ nats/token $\implies \text{PPL}_{\text{tok}} = e^{1.6} = \mathbf{4.9530}$, $\text{BPB} = \mathbf{0.5771}$.
- **Finer tokenizer (50 tokens):** average NLL $= 0.8$ nats/token $\implies \text{PPL}_{\text{tok}} = e^{0.8} = \mathbf{2.2255}$, $\text{BPB} = \mathbf{0.5771}$ (invariant).

### 4.3 Elo / Bradley–Terry Pairwise Win Probability (`lecture_12.py:172`)
$$P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$$

| Rating gap $R_A - R_B$ | $P(A \text{ beats } B)$ |
|---|---|
| 0 | 0.5000 |
| 100 | 0.6401 |
| 200 | 0.7597 |
| 400 | 0.9091 |

With $P(A \succ B) = \sigma(\beta_A - \beta_B)$, $R = \frac{400}{\ln 10}\beta \approx 173.7\,\beta$. For close pairs, bootstrap the rating *difference* rather than relying on rough overlap of marginal 95% CIs.

### 4.4 Sampling Margin & Unbiased $\text{pass@}k$
- 95% normal-approximation accuracy margin on $n$ independent questions: $\pm 1.96\sqrt{p(1-p)/n}$.
- Unbiased $\text{pass@}k$ estimator (Chen et al., 2021) for $c$ passing samples out of $n \ge k$:
$$\widehat{\text{pass@}k} = \mathbb{E}_{\text{problems}}\!\left[1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}\right] = \mathbb{E}_{\text{problems}}\!\left[1 - \prod_{i=n-c+1}^{n}\left(1 - \frac{k}{i}\right)\right]$$
Compare $\text{pass@}k$ scores only at the same $k$, and majority-vote scores only at the same number of samples.

---

## 5. Code & Implementation Patterns

`lecture_12.py` is an `edtrace` script of text, links, and figures rather than runnable PyTorch code. The helpers below come from the [companion lesson](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=12):

```python
import math, torch
import torch.nn.functional as F

def bits_per_byte(logits, targets, n_bytes):
    # logits (T, V), targets (T,) token ids; n_bytes = raw UTF-8 byte count
    nll = F.cross_entropy(logits, targets, reduction='sum')   # nats (base e)
    return (nll / n_bytes) / math.log(2), nll                 # base-2, per raw byte
```
- **Multiple-choice scoring schemes:** compare `raw`, `token_norm`, `byte_norm` (EleutherAI `acc_norm`), and `pmi` (unconditional normalization).
- **Bootstrap Elo CI:** resample pairwise battles with replacement, refit Bradley–Terry, and take 2.5th and 97.5th percentiles (or percentiles of $r_a - r_b$ for a head-to-head test).

---

## 6. Common Pitfalls, Gotchas & Subtle Facts

1. **Perplexity leaderboards require trust:** unlike accuracy (black-box text grading), perplexity requires trusting that submitted probabilities sum to 1 (`lecture_12.py:98–101`).
2. **Do not confuse ARC and ARC-AGI:** AI2 Reasoning Challenge (grade-school science MC) vs. François Chollet's ARC-AGI (abstraction puzzles / interactive environments).
3. **Agent benchmark attribution:** swapping the scaffold (planning, delegation, file memory, context engineering) moves SWE-Bench/Terminal-Bench scores on identical model weights (`lecture_12.py:254`).
4. **Realism vs. privacy:** the most ecologically valid evaluations (clinical records, internal codebases, live chats) often cannot be published (`lecture_12.py:335`).
5. **LM-judge conflicts of interest:** AlpacaEval judges the win rate against GPT-4 Preview *with* GPT-4 Preview, and it rewarded long answers until the length-controlled win rate.
6. **Fresh-eval timestamps are not airtight:** copying across the web means post-cutoff timestamps do not guarantee zero contamination (`lecture_12.py:355`).

---

## 7. Cross-Lecture Connections & Assignments

- **Unit synthesis:** [Unit 4: Evaluation & Data](../units/04-data.md).
- **Tokenization ([Lecture 01](01-overview-tokenization.md)):** Vocabulary granularity changes per-token perplexity, motivating bits-per-byte normalization.
- **Scaling Laws ([Lecture 09](09-scaling-laws-basics.md), [Lecture 11](11-scaling-laws-details.md)):** Perplexity provides smooth scaling curves; conditional perplexity bridges to downstream tasks.
- **Data Curation & Processing ([Lecture 13](13-data-curation.md), [Lecture 14](14-data-processing.md)):** Evaluation defines desired behavior before choosing data; DataComp-LM turns data processing into a controlled *method* evaluation.
- **Alignment & RL ([Lecture 15](15-alignment-sft-rlhf.md), [Lecture 16](16-alignment-rlvr.md), [Extra lecture](20-policy-gradients-2025.md)):** Preference benchmarks (Arena, LM-as-judge) mirror reward modeling and sycophancy failure modes; verifiable tasks (unit tests, math) power RLVR.
- **Assignments:** No standalone assignment for L12; directly underpins [A4: Data](../assignments.md) and [A5: Alignment](../assignments.md).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 8. What Changed from 2025

| Aspect | Spring 2025 | Spring 2026 |
|---|---|---|
| **Core framing** | 4-part framework (`inputs`, `call`, `outputs`, `interpret`), "quizzing vs. asking" | Explicit **"abstract construct → concrete metric"** framing; moves "What are we evaluating?" to the closing synthesis |
| **Perplexity** | Brief mention of conditional perplexity | Adds *"Stanford was founded in 1885"* example and explicit conditional-perplexity formula (sign corrected in §4.1) |
| **Chat / Arena** | Chatbot Arena, IFEval, WildBench ($r = 0.95$) | Renamed **Arena AI**; adds explicit **Elo equation** and **AlpacaEval 2.0** length debiasing; drops standalone IFEval block |
| **Agents** | SWE-Bench, CyBench, MLE-Bench | Adds **Terminal-Bench** (229 tasks, 89 in v2.0) and 4-part **agent scaffold** breakdown |
| **Reasoning** | ARC-AGI-1 & ARC-AGI-2 | Adds **ARC-AGI-3** (March 2026 interactive environments) |
| **Realism** | Clio, MedHELM | Adds **GDPval** (OpenAI, 44 occupations / 9 sectors); fixes MedHELM arXiv link |
| **Validity** | Routes 1–2 (exchangeability, reporting norms) | Adds **Route 3 (fresh evals: LiveCodeBench, UncheatableEval)**, **Route 4 (private evals)**, and **Docent** for trace auditing |
| **Safety** | HarmBench, AIR-Bench, GCG, US/UK AISI, capability vs. propensity | Trims AISI section; cites **Mythos** as dual-use cybersecurity agent example |

---

## 9. Errata in the Official Materials

- Spring 2026 [`lecture_12.py:90`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_12.py#L90): conditional perplexity is written as `p(response | prompt)^(1/|response|)`. That is the geometric-mean *probability*; perplexity is its reciprocal, so the exponent should be $-1/|\text{response}|$.
- Spring 2026 [`lecture_12.py:304`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_12.py#L304): GCG is said to transfer from "Llama". The transferred suffixes in the paper were optimized on Vicuna and Guanaco, which are fine-tunes of LLaMA.
- Spring 2025 [`lecture_12.py:328`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_12.py#L328): the MedHELM link pointed to Clio (`2412.13678`); fixed in 2026 to [arXiv:2505.23802](https://arxiv.org/abs/2505.23802).

---

## 10. Sources & References

- **Official lecture source:** [`lecture_12.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_12.py) (Spring 2025 archive: [`lecture_12.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_12.py))
- **Community notes:** [narain1 (Spring 2026)](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-12.md), [Qihong Ruan (Spring 2025)](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec12.md)
- **Companion lesson and quiz:** [Lecture 12](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=12)
- Key papers cited: MMLU ([2009.03300](https://arxiv.org/abs/2009.03300)), MMLU-Pro ([2406.01574](https://arxiv.org/abs/2406.01574)), GPQA ([2311.12022](https://arxiv.org/abs/2311.12022)), HLE ([2501.14249](https://arxiv.org/abs/2501.14249)), Chatbot Arena ([2403.04132](https://arxiv.org/abs/2403.04132)), LC-AlpacaEval ([2404.04475](https://arxiv.org/pdf/2404.04475)), WildBench ([2406.04770](https://arxiv.org/pdf/2406.04770)), SWE-Bench ([2310.06770](https://arxiv.org/abs/2310.06770)), Terminal-Bench ([2601.11868](https://arxiv.org/abs/2601.11868)), CyBench ([2408.08926](https://arxiv.org/abs/2408.08926)), MLE-Bench ([2410.07095](https://arxiv.org/abs/2410.07095)), HarmBench ([2402.04249](https://arxiv.org/abs/2402.04249)), AIR-Bench ([2407.17436](https://arxiv.org/abs/2407.17436)), GCG ([2307.15043](https://arxiv.org/pdf/2307.15043)), Clio ([2412.13678](https://arxiv.org/abs/2412.13678)), MedHELM ([2505.23802](https://arxiv.org/abs/2505.23802)), GDPval ([2510.04374](https://arxiv.org/pdf/2510.04374)), Contamination Exchangeability ([2310.17623](https://arxiv.org/pdf/2310.17623)), Platinum Benchmarks ([2502.03461](https://arxiv.org/abs/2502.03461)), DataComp-LM ([2406.11794](https://arxiv.org/abs/2406.11794)).
