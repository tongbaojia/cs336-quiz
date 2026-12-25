# Lecture 15: Alignment — SFT and RLHF

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 15 (`s2025-L15`) |
| **Title** | Alignment — SFT/RLHF (Spring 2026: *Mid/Post-Training: SFT and RLHF*) |
| **Unit** | Unit 5: Alignment |
| **Instructor** | Tatsunori Hashimoto |
| **Date (Spring 2025)** | 2025-05-20 |
| **Type** | Slides |
| **Editions** | Spring 2025 & Spring 2026 |
| **Spring 2025 Video** | [YouTube (`Dfu7vC9jo4w`)](https://www.youtube.com/watch?v=Dfu7vC9jo4w) |
| **Spring 2026 Video** | [YouTube (`2oH6PWPrYFo`, 1:19:55)](https://www.youtube.com/watch?v=2oH6PWPrYFo&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=15) |
| **Assignment** | [Assignment 5: Alignment and Reasoning RL](../assignments.md) (`assignment5-alignment`) |

---

## 2. Core Thesis & Big Picture

Pretraining produces a next-token predictor (e.g., GPT-3), **not** a controllable, helpful, or safe assistant (e.g., InstructGPT). Post-training does not manufacture capability from a weak base model; it **steers and extracts latent behaviors** installed during pretraining.

The canonical InstructGPT recipe (Ouyang et al. 2022) splits alignment into two paradigms:

1. **Imitation — Supervised Fine-Tuning (SFT):** Minimize response-masked autoregressive cross-entropy on curated `(prompt, response)` pairs; its nonparametric optimum is the demonstrator distribution $p^*(y \mid x)$.
2. **Optimization — Reinforcement Learning from Human Feedback (RLHF):** Treat the LM as a policy $\pi_\theta$ maximizing $\mathbb{E}_{x}[\mathbb{E}_{y\sim\pi_\theta}[r_\phi(x, y)] - \beta D_{\mathrm{KL}}(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x))]$ via on-policy PPO/PPO-ptx or its closed-form supervised reparameterization DPO, bounded in practice by Goodhart reward overoptimization and mode collapse.

Post-training remains **"artisanal"**: algorithms are public, while production data mixtures, annotation guidelines, and quality-control pipelines are closely guarded trade secrets (S2026 recording, `00:00:21–00:00:27`).

---

## 3. Key Concepts & Mechanics

### 3.1 Supervised Fine-Tuning (SFT) Data & Paradigms

Mechanically, SFT is standard teacher-forced next-token prediction with loss masked to assistant/response tokens only. All the leverage is in the **data distribution**. Three canonical open datasets illustrate the design space:

| Dataset | Construction | Character & Trade-offs |
|---|---|---|
| **FLAN** | Repurposed academic NLP benchmarks reformatted as prompted tasks (summarization, classification, QA, data-to-text) | Huge and cheap, but unnatural/benchmark-centric templates; inherits source-benchmark artifacts |
| **Alpaca** | Self-Instruct style distillation from a stronger LM seeded by human prompts | Natural chat-like responses and formatting; uneven quality and shorter/less diverse prompts |
| **OpenAssistant (Oasst)** | Crowdsourced community conversations | Long, detailed human responses with structure and citations; hard and expensive to scale |

**LIMA & the Superficial Alignment Hypothesis (Zhou et al. 2023):**
- Finetuning LLaMA-65B on just **1,000** carefully curated examples beat a 65B Alpaca reproduction trained on **52,000** noisier examples in human preference evaluations.
- **Claim:** Pretraining installs almost all knowledge and capability; SFT mostly selects the sub-distribution of assistant formats and styles (quality dominates quantity for style/format, though long-tail tasks and safety edge cases still benefit from broader coverage).

**Modern extensions (S2026):**
- **Synthetic/filtered pipelines:** WizardLM, Tulu 3, UltraChat/UltraFeedback.
- **Agentic SFT traces (e.g., Nemotron):** Supervise not just prose but structured tool calls, plans, parallel actions, and state transitions.

### 3.2 Style, Capability, and Length Bias

Instruction-tuning datasets vary sharply in length, bullet lists, formatting, citations, scale, and safety. Both human raters and LLM-as-a-judge evaluations exhibit **very strong length and formatting biases** (Dubois et al. 2023 — where humans preferred the longer output **62%** of the time and simulated GPT annotators **64%** — and Wang et al. 2023; Singhal et al. 2024 / Chen et al. 2024 show RLHF amplifies length effects further). Crucially:
- Style factors strongly move pairwise preference win rates (e.g., AlpacaEval) while leaving core capability benchmarks (e.g., MMLU) largely unchanged.
- Evaluation must decouple **style control** (formatting, politeness, verbosity) from **capability control** (factuality, correctness, calibration).

### 3.3 Knowledge Extraction vs. Injection (Hallucination Risk)

Argued by Schulman (2023 talk) and tested by Gekhman et al. (2024; the slides say 2023): **fine-tuning on facts the base model does not already know encourages hallucination.** In closed-book QA, examples with unknown facts are learned much more slowly than known ones, and as they are eventually fitted, hallucination on other questions rises roughly linearly.
- Example from Oasst ([Lecture 15 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf)): training on an answer that cites *Bivens & Mishel (2013)* teaches two things simultaneously: (1) that specific fact, and (2) the behavioral template *"emit a formal citation when asked."*
- If the model lacks the underlying tail knowledge, it generalizes the **format** more easily than the **fact**, fabricating citations on future queries.
- Takeaway: SFT works best for **extracting** pretraining behaviors, not injecting tail facts; RL-style correctness feedback can in principle calibrate when to answer vs. abstain.

### 3.4 Safety Tuning

- Safety post-training balances two competing errors: **violations** (complying with harmful requests) and **false refusals** (rejecting benign requests like *"How do I kill a Python process?"*).
- Remarkably data-efficient: **~500 targeted Alpaca-style safety examples** substantially reduce unsafe/hate-speech compliance in a capable base model ([Lecture 15 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf); S2026 recording, `00:32:32–00:33:07`). This supports the latent-mode view, though handling rare/ambiguous edge cases still requires broader data.

### 3.5 Mid-Training (Two-Phase Training)

To scale up instruction tuning without catastrophic forgetting, frontier labs blur the pretraining/SFT boundary:
1. Pretrain on broad web/code data.
2. **Mid-training / decay phase:** Mix instruction-tuning data into the pretraining stream (typically during LR annealing).
3. Run a short, dedicated final SFT stage.

Publicized in **MiniCPM** and **JetMoE** ([Lecture 15 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf)). Because decay-phase runs are much shorter than full pretraining, they also serve as a practical laboratory for **data-mixture ablation** (S2026 recording, `00:39:21–00:40:22`).

### 3.6 From Imitation to Optimization: Why RLHF?

Two core reasons drive the shift from SFT to RLHF:
1. **Cost asymmetry:** On a simple 7B setup cited on the slides ([Lecture 15 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf)):

| Stage | Base model | Supervised learning (one time) | Pairwise feedback | RL | Evaluation |
|---|---|---|---|---|---|
| **Compute cost** | `$300k` | `$100` | `$100` | `$100` | `$0` |
| **Annotation cost** | `$0` | `$25k` | `$4k` | `$0` | `$50` |

   *(Note: The slide table omits the exact dataset size/count; do not assume "per 100 examples.")*
2. **Generator-Validator (G-V) gap:** People do not always write what they prefer. In news summarization (Zhang et al. 2023), freelance writers and Instruct Davinci were preferred equally often overall, and one annotator who had also written reference summaries preferred the LM's 57% of the time. Verification is also easier than generation on some tasks (e.g. math proofs).

### 3.7 RLHF Data Collection & AI Feedback

- **Standard pairwise setup:** Sample multiple completions from the SFT model, ask raters to rank/compare them (InstructGPT used **40 crowdworkers** from Scale + Upwork; guidelines emphasize *helpful, truthful, harmless*).
- **Crowdsourcing pitfalls:**
  - Hard to recruit verifiable domain experts and get reliable fact-checking under time pressure.
  - Annotators may cheat with GPT-4, contaminating human preference data with synthetic outputs.
  - Ethical concerns (wages/working conditions at scale).
  - **Demographics shift model behavior** (Santurkar et al. 2023).
  - **Annotator identity shapes style/criteria** (Hosking, Blunsom, Bartolo 2024): experts emphasize factuality, crowdworkers often overweight formatting.
- **AI feedback (RLAIF) & self-training:** GPT-4 achieves near-human rank correlation and inter-annotator agreement on pairwise comparisons ([Lecture 15 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf)). Used widely in **UltraFeedback**, **Zephyr 7B**, **Tulu 3**, and **Constitutional AI** (Bai et al.) as a pragmatic response to human annotation cost (`01:02:01–01:02:10`). Limits: inherits judge biases (especially verbosity) and is not independent ground truth.

### 3.8 Reward Optimization: PPO vs. DPO

**PPO (Proximal Policy Optimization) & PPO-ptx:**
- Train a separate Bradley-Terry **reward model (RM)** $r_\phi(x, y)$ from pairwise preferences.
- Optimize policy $\pi_\theta$ with on-policy rollouts against $r_\phi$ plus a global reverse-KL leash $\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$. To mitigate the "alignment tax" (regressions on public NLP benchmarks), InstructGPT adds a pretraining log-likelihood term $+\gamma\,\mathbb{E}_{x\sim\mathcal{D}_{\mathrm{pretrain}}}[\log \pi_\theta(x)]$ (**PPO-ptx**); human raters preferred the **1.3B** InstructGPT PPO-ptx model to the **175B** GPT-3.
- Lineage: naive policy gradients (unbiased, high variance) $\rightarrow$ **TRPO** (local KL trust region $D_{\mathrm{KL}}(\pi_{\mathrm{old}} \| \pi_\theta)$) $\rightarrow$ **PPO** (clipped probability ratio $\rho_t$). Operationally complex and memory-heavy — 4 models in VRAM (actor, critic, frozen ref, frozen RM); covered deeply in [Lecture 16](16-alignment-rlvr.md) and [Lecture 17](17-alignment-policy-gradients.md).

**Naive alternatives before DPO** ([Lecture 15 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf)):
- Control tokens (`[GOOD]`/`[BAD]` prepended in SFT)
- SFT on preferred outputs only
- Reward model + rejection sampling / best-of-N (e.g., generate 1,024 outputs, take best)

**DPO (Direct Preference Optimization; Rafailov et al. 2023):**
- Eliminates **both** the explicit reward model and on-policy RL rollouts.
- Exploits the closed-form nonparametric optimum of the KL-regularized RLHF objective to reparameterize reward in terms of $\pi_\theta$ and frozen $\pi_{\text{ref}}$.
- Plugging this *implied reward* into the Bradley-Terry likelihood cancels the intractable partition function $Z(x)$, turning RLHF into supervised binary logistic regression over preference pairs.
- **Intuition (gradient form):** *"Positive gradient on the chosen output, negative gradient on the rejected output, scaled by the prediction error of the implied reward model"* (S2026 recording, `01:13:22–01:13:28`).
- **Notable variants (from Tulu 3 slides):** **SimPO** (removes $\pi_{\text{ref}}$), **length-normalized DPO**.
- **Empirical caution:** Most top open-source "RLHF" models use DPO for simplicity, yet well-tuned PPO can match or beat DPO depending on experimental setup.

### 3.9 Failure Modes of RLHF

1. **Reward-model overoptimization (Goodhart's Law):** Optimizing a learned proxy reward past a point causes proxy score to keep rising while true human preference plateaus and declines. In AlpacaFarm (Dubois et al. 2023) this shows up with **human preferences** and **noisy LM preferences**, but **not noiseless LM preferences** ([Lecture 15 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf)), which suggests label noise is a major driver. It is not the only one: Gao et al. (2023) still see overoptimization with noiseless labels from a synthetic gold reward model, because the proxy RM has limited data and capacity. They also find that a KL penalty does not improve the gold-reward vs. KL frontier; it acts like early stopping.
2. **Mode collapse, entropy loss, and uncalibration:** Because RLHF maximizes reward rather than fitting a distribution, mass concentrates on narrow high-reward modes. Models lose entropy, diversity, and probability calibration by default (S2026 recording, `01:17:59–01:18:10`).

---

## 4. Equations & Back-of-the-Envelope Rules

### 4.1 SFT Negative Log-Likelihood

$$\mathcal{L}_{\mathrm{SFT}}(\theta) = -\,\mathbb{E}_{(x,y)\sim\mathcal{D}}\!\left[\sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})\right]$$

*(Loss is masked to response tokens $y_1, \dots, y_{|y|}$; prompt tokens $x$ are conditioning only.)*

### 4.2 Bradley-Terry Preference Model & Reward Model Loss

$$P(y_w \succ y_l \mid x) = \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right) = \frac{1}{1 + \exp\!\left(-(r_\phi(x, y_w) - r_\phi(x, y_l))\right)}$$

$$\mathcal{L}_{\mathrm{RM}}(\phi) = -\,\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\log \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]$$

### 4.3 KL-Regularized RLHF Objective

$$\max_{\pi_\theta}\; \mathbb{E}_{x\sim\mathcal{D}}\!\left[\,\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}\!\left[r(x, y)\right] - \beta\,D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right)\right]$$

*(Reverse KL $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ is estimated under on-policy samples $y\sim\pi_\theta$ and is mode-seeking/zero-forcing: it heavily penalizes mass where $\pi_{\mathrm{ref}}\approx 0$, keeping $\pi_\theta$ inside the RM's reliable support while allowing low-reward modes to collapse.)*

### 4.4 DPO Derivation (Closed-Form Optimum → Implied Reward → Loss)

1. **Nonparametric optimum** (optimizing over all distributions, not just $\pi_\theta$):
   $$\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y \mid x)\,\exp\!\left(\frac{1}{\beta}\,r(x, y)\right), \qquad Z(x) = \sum_y \pi_{\mathrm{ref}}(y \mid x)\,\exp\!\left(\frac{1}{\beta}\,r(x, y)\right)$$

2. **Implied reward** (invert for $r$):
   $$r(x, y) = \beta \log\frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x)$$

3. **DPO loss** (substitute into Bradley-Terry; $\beta \log Z(x)$ cancels in $r(x, y_w) - r(x, y_l)$):
   $$\mathcal{L}_{\mathrm{DPO}}(\theta) = -\,\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]$$

4. **DPO gradient** (adaptive weighting by implicit-reward error):
   $$\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\,\beta\,\mathbb{E}_{(x, y_w, y_l)}\!\left[\underbrace{\sigma\!\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right)}_{\text{error weight}}\left(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\right)\right]$$
   where $\hat{r}_\theta(x, y) = \beta \log\frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$.

### 4.5 Worked Numerical Checks

- **DPO initialization sanity check (A5):** At step 0, $\pi_\theta = \pi_{\mathrm{ref}}$, so both log-ratios are `0` and the margin is `0`:
  $$\mathcal{L}_{\mathrm{DPO}}^{\text{init}} = -\log \sigma(0) = -\log(0.5) = \ln(2) \approx 0.693147$$
  If initial DPO loss deviates meaningfully from `0.693`, check masking, padding, or reference-model freezing.
- **Typical $\beta$ range:** `0.1` to `0.5` ([Qihong Ruan's notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/deep-dives/alignment.md)).
- **Safety tuning scale:** `~500` targeted examples ([Lecture 15 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf)).

---

## 5. Code & Implementation Patterns

There is no official executable `.py` file for Lecture 15 (it is a slide lecture). For Assignment 5 (`assignment5-alignment`), the canonical DPO implementation pattern uses **4 sequence forward passes** (policy on $y_w$, policy on $y_l$, frozen reference on $y_w$, frozen reference on $y_l$ — often batched into 2 forward passes):

```python
import torch.nn.functional as F

# Per-sequence summed log-probabilities (COMPLETION tokens only; mask prompt & padding!)
pi_logr_w = policy_logp_w - ref_logp_w   # log(pi_theta(y_w|x) / pi_ref(y_w|x))
pi_logr_l = policy_logp_l - ref_logp_l   # log(pi_theta(y_l|x) / pi_ref(y_l|x))

margin = beta * (pi_logr_w - pi_logr_l)  # implicit-reward difference (r_hat_w - r_hat_l)
loss = -F.logsigmoid(margin).mean()      # at init (pi == ref): -logsigmoid(0) == 0.6931
```

Adapted from [Qihong Ruan's alignment notes](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/deep-dives/alignment.md).

---

## 6. Spring 2025 → Spring 2026 Delta

| Aspect | Spring 2025 (`s2025-L15`) | Spring 2026 (`2oH6PWPrYFo`) |
|---|---|---|
| **Title** | Alignment — SFT/RLHF | Mid/Post-Training: SFT and RLHF |
| **Instruction Data Chronology** | FLAN, Alpaca, Oasst | Adds **agentic SFT traces (e.g., Nemotron)** supervising structured tool calls, plans, and state transitions |
| **Mid-Training Emphasis** | Brief recipe slide (MiniCPM, JetMoE) | Expanded discussion of **decay phase as a data-mixture ablation lab** (shorter runs enable empirical search) |
| **Annotator Market** | Focus on crowdworkers (Scale/Upwork, 40 workers, demographics) | Adds **expert/specialist pyramid** (medicine, law, science paid >$100) alongside scalable crowd work |
| **Evidence Caveat** | Implicit in citations | Explicit spoken caveat: frontier recipes are sparse/secret, so older transparent papers (Stiennon, InstructGPT, Anthropic HH) carry disproportionate detail |
| **DPO Timing** | Spilled into start of Lecture 16 in S2025 | Covered within Lecture 15 itself, emphasizing gradient form and closing on entropy/mode-collapse bridge to RLVR |

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Fine-tuning on unknown facts increases hallucination:** Even factually *correct* SFT demonstrations can harm truthfulness if the base model does not know those facts, because the *style* of answering confidently is easier to learn than the fact.
2. **Length/style confounding:** Optimizing win rates on human or LM judges often rewards verbosity and bullet lists rather than accuracy.
3. **Forgetting to freeze $\pi_{\text{ref}}$ in DPO:** `ref_model` must be in `.eval()` mode, excluded from the optimizer, and run under `torch.no_grad()`.
4. **Computing log-probs over prompt tokens:** Sequence log-probabilities in both SFT and DPO must mask out prompt tokens and padding tokens (common off-by-one bug in A5).
5. **Two distinct KL roles:** In DPO / overall RLHF objective, $\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ is a **global behavioral constraint** against the fixed SFT model. In TRPO/PPO inner loops, $D_{\mathrm{KL}}(\pi_{\text{old}} \| \pi_\theta)$ (or clipping) is a **local update stabilizer** against the frequently updated rollout policy.
6. **Only one $\beta$ in the DPO gradient:** $\hat{r}_\theta$ already contains $\beta$, so the gradient weight is $\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$ with no extra $\beta$ inside $\sigma(\cdot)$. It multiplies $\beta(\nabla \log \pi_\theta(y_w) - \nabla \log \pi_\theta(y_l))$ (Rafailov et al. 2023).

---

## 8. Cross-Lecture Connections & Assignments

- **Next lecture:** [Lecture 16: Alignment — RLVR](16-alignment-rlvr.md) raises RLHF's reward-model overoptimization ceiling by replacing learned RMs with verifiable rewards.
- **Deep mechanics:** [Lecture 17: Policy Gradients](17-alignment-policy-gradients.md) implements policy gradients, baselines, advantage functions, clipping, and KL estimation from scratch in PyTorch.
- **Unit synthesis:** [Unit 5: Alignment](../units/05-alignment.md) unifies SFT, RLHF/DPO, and RLVR/GRPO.
- **Memory & compute accounting:** [Lecture 2: PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) quantifies why holding 4 models in PPO (actor, ref, critic, RM) vs. 2 in DPO changes VRAM budgets.
- **Evaluation & preference confounders:** [Lecture 12: Evaluation](12-evaluation.md) covers Arena, AlpacaEval, Elo, length/style bias, and LM-as-judge failure modes shared with reward modeling.
- **Data pipelines:** [Lecture 13: Data Curation](13-data-curation.md) and [Lecture 14: Data Processing](14-data-processing.md) supply instruction/chat corpora (Alpaca, OpenHermes, Tulu, Nemotron) and synthetic SFT traces.
- **Assignment:** [Assignment 5: Alignment and Reasoning RL](../assignments.md) implements SFT + DPO (and reasoning RL/GRPO).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Sources & References

- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2015%20-%20RLHF%20Alignment.pdf)
- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_15.pdf)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec15.md), [Qihong Ruan, alignment deep dive](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/deep-dives/alignment.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-15.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture15)
- **Companion lesson and quiz:** [Lecture 15](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=15)
- **Key Papers Cited:**
  - Ouyang et al. (2022), *InstructGPT* ([arXiv:2203.02155](https://arxiv.org/abs/2203.02155))
  - Stiennon et al. (2020), *Learning to summarize from human feedback* ([arXiv:2009.01325](https://arxiv.org/abs/2009.01325))
  - Zhou et al. (2023), *LIMA: Less Is More for Alignment* ([arXiv:2305.11206](https://arxiv.org/abs/2305.11206))
  - Rafailov et al. (2023), *Direct Preference Optimization* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290))
  - Gao et al. (2023), *Scaling Laws for Reward Model Overoptimization* ([arXiv:2210.10760](https://arxiv.org/abs/2210.10760))
  - Dubois et al. (2023), *AlpacaFarm* ([arXiv:2305.14387](https://arxiv.org/abs/2305.14387))
  - Gekhman et al. (2024), *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* ([arXiv:2405.05904](https://arxiv.org/abs/2405.05904))
  - Zhang et al. (2023), *Benchmarking Large Language Models for News Summarization* ([arXiv:2301.13848](https://arxiv.org/abs/2301.13848))
  - Bianchi et al. (2023), *Safety-Tuned LLaMAs* ([arXiv:2309.07875](https://arxiv.org/abs/2309.07875))
