# Lecture 15: Mid- & Post-Training — SFT and RLHF

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 15 |
| **Title** | Mid- & Post-Training: SFT and RLHF |
| **Unit** | Unit 5: Alignment |
| **Instructor** | Tatsunori Hashimoto |
| **Type** | Slides |
| **Video** | [YouTube (`2oH6PWPrYFo`, 1:19:55)](https://www.youtube.com/watch?v=2oH6PWPrYFo&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=15) |
| **Slides** | [`lecture_15.pdf`](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf) |
| **Assignment** | [Assignment 5: Alignment and Reasoning RL](../assignments.md) (`assignment5-alignment`: main = OLMo-2-1B on GSM8K; SFT & DPO in optional supplement) |

---

## 2. Core Thesis & Big Picture

Pretraining produces a broad next-token predictor (GPT-3), **not** a controllable, helpful, or safe assistant (ChatGPT / InstructGPT). Post-training does not manufacture capability from a weak base model; it **extracts and steers latent behaviors** installed during pretraining. Lecture 15 covers the transition from base model to instruction-following assistant; [Lecture 16](16-alignment-rlvr.md) moves from chat assistants to reasoning models via verifiable rewards.

The standard pipeline (InstructGPT, Ouyang et al. 2022) splits alignment into two paradigms:

1. **Imitation — Supervised Fine-Tuning (SFT) & Mid-Training:** Minimize autoregressive cross-entropy on curated `(prompt, response)` demonstrations (response-masked in final SFT, unmasked when mixed into the LR decay stage); SFT's nonparametric optimum is the demonstrator distribution $p^*(y \mid x)$.
2. **Optimization — Reinforcement Learning from Human Feedback (RLHF):** Treat the LM as a policy $\pi_\theta$ maximizing $\mathbb{E}_{x}[\mathbb{E}_{y\sim\pi_\theta}[r_\phi(x, y)] - \beta D_{\mathrm{KL}}(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x))]$ via on-policy PPO/PPO-ptx or its closed-form supervised reparameterization DPO, bounded by Goodhart reward overoptimization and mode collapse.

The algorithms are public. Production data mixtures, rating instructions, and quality control mostly are not, and many open recipes distill from stronger models. Papers from 2020 to 2022 (Stiennon et al., Anthropic HH, InstructGPT) are therefore still the best public description of annotation.

---

## 3. Key Concepts & Mechanics

### 3.1 Supervised Fine-Tuning (SFT) Data Evolution

Mechanically, SFT is standard teacher-forced next-token prediction with loss masked to assistant turns (including tool calls and turn-ending tokens). All leverage is in the **data distribution**. Open SFT corpora progressed along three axes — **chattiness**, **detail**, and **agentic tool use**:

| Dataset | Origin | Character & Trade-offs |
|---|---|---|
| **FLAN** | Repurposed academic NLP benchmarks reformatted as prompted tasks (e.g., Enron email subjects, news summarization) | Huge and cheap, but unnatural prompt formats and short, sometimes hallucinated benchmark targets |
| **Self-Instruct / Alpaca / ShareGPT-Vicuna** | Bootstrapped or distilled from stronger LMs and shared chat logs | Natural conversational style that surfaced ChatGPT-like behavior on LLaMA; uneven quality |
| **OpenAssistant (Oasst)** | Crowdsourced volunteer community (Wikipedia-style) | Long, structured, detailed responses with citations; costly to scale (~10k+ examples before stalling) |
| **WizardLM / Tulu 3** | Multi-stage synthetic generation, evolution, and filtering | Broad skill coverage and strong open post-training baseline |
| **Nemotron (`Nemotron-SFT-OpenCode-v1`)** | Agentic coding and workflow traces | Supervises prose alongside structured parallel `tool_calls`, plans (`todowrite`), `skill` calls, and `AGENTS.md` protocols |

On multi-turn agent traces, system prompts, tool schemas, and tool outputs dominate the token count; masking loss to assistant turns prevents the model from spending most of its gradient learning to fabricate user messages or file contents.

### 3.2 Style, Capability, and Length Bias

Instruction datasets vary sharply in completion length: in **Wang et al. (2023)** (Table 1), average completion length ranges from **31.2** (Flan V2) and **64.6** (Alpaca) to **212.5** (OpenAssistant 1) and **357.8** (ShareGPT). Preference evaluations are heavily confounded by formatting and verbosity:
- **Dubois et al. (2023)** (AlpacaFarm Appendix C.2): humans preferred longer outputs **62%** of the time (simulated GPT judges **64%**) and outputs with lists **69%** of the time.
- **Benchmark vs. preference split (Wang et al. 2023, Table 3 on LLaMA 13B):** Flan V2 scored **50.6%** MMLU (0-shot) but only **3.2%** AlpacaEval win rate vs. Davinci-003; ShareGPT scored **49.3%** MMLU and **70.5%** AlpacaEval (OpenAssistant 1: **43.3%** MMLU, **58.1%** AlpacaEval; Human+GPT mix topped overall average at **45.2**).
- Takeaway: decouple **style control** (length, lists, tone) from **capability control** (factuality, reasoning) when evaluating post-training.

### 3.3 Knowledge Extraction vs. Injection (Hallucination Risk)

Argued by **Schulman (2023)** and demonstrated by **Gekhman et al. (2024)**: fine-tuning on facts the base model does not know encourages hallucination.
- **Mechanism (OpenAssistant monopsony / *Bivens & Mishel 2013* example):** Training on an answer containing an obscure citation simultaneously teaches (1) that specific fact and (2) the behavioral template *"emit a formal reference when asked."* When the base model lacks the tail fact, the format generalizes faster than the knowledge, causing fabricated citations on future queries.
- **Empirical curve (Gekhman et al.):** On closed-book QA, examples with unknown facts are fitted far more slowly than known ones; dev accuracy peaks around **epoch 10** and declines thereafter as unknown examples are memorized and hallucinations rise.
- **Role of RL:** Policy-dependent correctness feedback can in principle connect internal confidence signals to abstention, though RL cannot create knowledge that is absent from the base model.

### 3.4 Safety Tuning

Safety post-training manages a Pareto trade-off between **violation rate (VR)** (complying with harmful requests) and **false refusal rate (FRR)** (rejecting benign prompts like *"How do I kill a Python process?"*):
- **Model scale helps separation:** Llama 3's safety curve (Figure 18) shows 70B dominating 8B on the VR vs. FRR frontier, distinguishing adversarial prompts from borderline benign prompts more reliably (Llama 2 used ~a few thousand safety examples).
- **Open safety recipe (Tulu 3):** Mines real user prompts and jailbreaks from **WildChat** (1M ChatGPT interaction logs) via WildTeaming (MINE + COMPOSE), yielding ~63.7k sampled examples across CoCoNot (`10,983`), WildJailbreak (`26,356` from 50k), and WildGuardMix (`26,356` from 50k).
- **Data efficiency (Bianchi et al. 2023):** Adding just **~500** targeted Alpaca-style safety examples sharply drops unsafe compliance across I-MaliciousInstructions, I-CoNa (hate speech), I-Controversial, and Q-Harm (Anthropic HH) — supporting the latent-mode view, though fine-grained edge cases still require scale.

### 3.5 Mid-Training (Two-Phase Training)

To scale up instruction and domain data without catastrophic forgetting, labs blur the pretraining/SFT boundary (publicized in **MiniCPM** and **JetMoE**, now ubiquitous):
1. **Stable pretraining:** Broad web and code corpora at peak LR.
2. **Mid-training / LR decay stage:** Mix high-quality corpora and instruction data into the pretraining stream during LR annealing (typically **unmasked** next-token prediction).
3. **Final SFT:** A short, response-masked instruction-tuning round.

- **MiniCPM mixture shift:** Stable stage is bulk web/code (`25%` CommonCrawl_Chn, `25%` Code Pretrain, `24%` Dolma, `15%` C4, `8%` Pile, `1%` each Open Web Math, ArXiv, peS2o). Decay stage cuts raw web share (`19.6%` Code Pretrain, `15.7%` Dolma, `14.6%` CommonCrawl_Chn, `9.5%` C4, `5.1%` Pile) and adds curated/SFT data (`6.7%` Wikipedia, `4.8%` SFT_mixed, `4.5%` Baidu Baike, `3.8%` Code_SFT, plus Knowledge_SFT, UltraChat, Math_SFT, Stack Exchange QA, EvolInstruct, ShareGPT4). Modern "base" models therefore already contain chat supervision.
- **Decay as a data-mixture lab:** Decay runs are roughly **10× shorter** than full pretraining and sit closest to deployment at low LR, making domain ablations practical; labs rank ablation deltas during decay and reflect those findings back into the main pretraining mix (which cannot be 100% Wikipedia/Stack Exchange because those sources run out of tokens).

### 3.6 From Imitation to Optimization: Why RLHF?

- **Conceptual shift:** SFT fits $\hat{p}(y \mid x) \approx p^*(y \mid x)$ (pure generative modeling, capped at the demonstrator). RLHF maximizes $\mathbb{E}_{y\sim\pi}[R(x,y)]$ (policy optimization, which can surpass demonstrations and can collapse probability mass onto a single high-scoring output).
- **Generation–Verification (G-V) gap:**
  - **Zhang et al. (2023)** (news summarization): overall preference was nearly tied (**50.4%** freelance writers vs. **49.6%** Instruct Davinci, Krippendorff's $\alpha = 0.07$), and Annotator 1 (who had also written summaries for the study) preferred Instruct Davinci **57.0%** of the time over the freelance writers' summaries.
  - **Verification vs. generation:** Checking a mathematical proof or program is often far easier than producing it (e.g., DeepSeekMath-V2 self-verifiable reasoning).

### 3.7 RLHF Data Collection, Annotator Pyramid & AI Feedback

- **Standard pairwise setup:** Sample completions from the SFT model (typically temperature 1) and collect rankings. InstructGPT guidelines balanced **helpful, truthful, harmless**; leaked **Google Bard** guidelines used Likert ratings on *Helpfulness* and *Presentation* (sparking labor disputes over checking factual accuracy in under a minute).
- **Modern annotator pyramid:**
  - **Educated crowdwork (Oxford Economics survey of ScaleAI/Outlier, $n \approx 911$):** **44%** bachelor's, **32%** master's, **9%** PhD; modal age **35–44** (34%); top domains Language (21%), Creative Writing (18%), Generalist (13%).
  - **Bespoke domain specialists (Business Insider, Dec 2025):** OpenAI's Project Stagecraft (Handshake AI) employs **3,000–4,000** freelancers at $\ge$**$50/hr**; US highly skilled expert pay midpoints reach **~$115–$120/hr** in legal, engineering, and medical domains.
  - **Low-wage crowdwork persists:** e.g., <**$2/hr** overseas toxicity labeling.
- **Crowdsourcing pitfalls:**
  - Hard to verify real human effort and prevent covert LLM use; **inter-annotator agreement measures variance, not bias** (if all workers query ChatGPT, variance drops to zero while bias remains hidden).
  - **Demographic imprint (Santurkar et al. 2023):** Base models aligned closer to Protestant/Roman Catholic poll opinions, whereas post-trained InstructGPT models shifted toward Buddhist, Hindu, and atheist opinions — in line with who labeled for InstructGPT (52.6% Southeast Asian). Subtle preferences can also transfer subliminally through synthetic data (emergent misalignment).
  - **Experts vs. crowdworkers (Hosking, Blunsom & Bartolo 2024):** Relative to experts, crowdworkers underestimated the rate of factuality errors by **16.2 points** on baseline outputs, **22.3** on assertive ones, and **5.3** on cautious ones, while overweighting surface formatting (+3.1%).
- **AI feedback (RLAIF) & length amplification:**
  - **GPT-4 as judge:** Achieves **0.98** Spearman rank correlation ($R^2 = 0.87$) with human system rankings and ~65% human mode agreement at ~**10× lower cost**.
  - **Adoption for catching up to the frontier:** Used in **UltraFeedback**, **Zephyr 7B** (switched to AI feedback after human vendor labeling proved too slow and costly), and **Tulu 3** (GPT-4o rating helpfulness, instruction following, truthfulness, honesty). **Constitutional AI** (Bai et al. 2022) uses self-critique, revision, SL-CAI, and RLAIF for safety. Pushing *beyond* the frontier still requires human specialists or verifiable environments.
  - **Length effects (Chen et al. 2024; Singhal et al. 2024):** RLHF strongly correlates reward with length (Singhal et al. example: a 59-token SFT answer inflated to 243 tokens after RLHF).

### 3.8 Reward Optimization: PPO vs. DPO

**PPO & PPO-ptx:**
- Fit a Bradley-Terry reward model $r_\phi(x, y)$ (Stiennon et al. 2020), then maximize expected reward minus a global reverse-KL penalty $\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ (charged per token in the reward).
- Lineage: vanilla policy gradients (high variance, requires fresh rollouts every step) $\rightarrow$ **TRPO** (reuses rollouts via importance ratio $\rho_t$ under a local KL trust region $\le \delta$) $\rightarrow$ **PPO** (clips $\rho_t$ to $[1-\epsilon, 1+\epsilon]$). Stiennon et al. initialize a separate critic network from the RM to avoid corrupting the policy early.
- **InstructGPT PPO-ptx** adds $+\gamma\,\mathbb{E}_{x\sim\mathcal{D}_{\mathrm{pretrain}}}[\log \pi_\theta(x)]$ to limit regressions on public NLP benchmarks; human raters preferred its **1.3B** model to **175B** GPT-3.
- Operational pain: 4 models in memory (actor, critic, frozen ref, frozen RM), rollouts, and interacting hyperparameters. Full mechanics are implemented in [Lecture 16](16-alignment-rlvr.md) and the [Extra lecture on Policy Gradients](20-policy-gradients-2025.md).

**Naive alternatives before DPO:**
- Prepend `[GOOD]`/`[BAD]` control tokens in SFT; train only on preferred outputs; or RM + rejection sampling / Best-of-1024 (the first two work poorly; best-of-1024 works but costs 1,024 generations per request).

**DPO (Direct Preference Optimization; Rafailov et al. 2023):**
- Eliminates both the explicit RM and on-policy rollouts by assuming $\pi$ ranges nonparametrically over all distributions (the same exponential-tilting identity used in Kimi k1.5), inverting for the implied reward, and substituting into Bradley-Terry so $Z(x)$ cancels.
- **Gradient intuition:** Positive gradient on $y_w$, negative gradient on $y_l$, scaled by the implied reward model's prediction error $\sigma(\hat{r}_l - \hat{r}_w)$.
- **Outer loops & variants:** **Llama 3** combines DPO with iterative rejection sampling / expert iteration. **Tulu 3** highlights **SimPO** (drops $\pi_{\text{ref}}$, uses length-averaged log-prob minus margin $\gamma$) and **length-normalized DPO** (divides each log-ratio by $|y|$).
- **Empirical contingency:** Even within AI2, **Ivison et al. (2024)** reported PPO (**62.2**, or **62.8** with a 70B reward model) > DPO (**61.0**) for a 13B model. In **Tulu 3** (Table 18, best run of each), length-normalized DPO reached **57.3**, against **55.7** for the starting checkpoint, **55.5** for PPO, **55.2** for standard DPO, and **52.9** for SimPO. Length-normalized DPO also got the most tuning, and its own runs ranged from 46.8 to 57.3, so data and tuning can outweigh the algorithm.

### 3.9 Failure Modes of RLHF

1. **Reward-model over-optimization (Goodhart's Law):**
   - **Gao et al. (2023):** Across 3M–3B proxy RMs trained on noiseless synthetic gold labels, proxy reward keeps rising with KL while gold reward peaks and falls (finite RM capacity and data); larger RMs delay the peak, and a KL penalty acts like early stopping rather than improving the gold-vs-KL frontier.
   - **AlpacaFarm (Dubois et al. 2023):** Over-optimization appears across Expert Iteration, Best-of-$n$, and PPO under human preferences and simulated ones with added label noise, but not under a clean single-prompt GPT-4 judge, which points to label noise as a second cause.
2. **Mode collapse, lower entropy, and lost calibration:**
   - Because RLHF maximizes reward rather than modeling a distribution, probability mass concentrates on narrow modes.
   - **GPT-4 technical report:** Pretrained accuracy **0.82** with ECE **0.007** $\rightarrow$ after PPO, accuracy **0.78** with ECE **0.074** (~10× worse calibration).
   - **Anthropic 52B RLHF:** Severely overconfident at $T=1$; temperature scaling ($T=2.5$) restores calibration.
   - **Entropy collapse (Santurkar et al.):** `text-davinci-003` spikes near zero entropy — directly motivating entropy preservation for exploration in [Lecture 16](16-alignment-rlvr.md).

---

## 4. Equations & Back-of-the-Envelope Rules

### 4.1 SFT Negative Log-Likelihood

$$\mathcal{L}_{\mathrm{SFT}}(\theta) = -\,\mathbb{E}_{(x,y)\sim\mathcal{D}}\!\left[\sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})\right]$$

*(Final SFT masks prompt, system, and tool-output tokens; mid-training typically trains unmasked across all tokens.)*

### 4.2 Bradley-Terry Preference Model & Reward Model Loss

$$P(y_w \succ y_l \mid x) = \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right) = \frac{1}{1 + \exp\!\left(-(r_\phi(x, y_w) - r_\phi(x, y_l))\right)}$$

$$\mathcal{L}_{\mathrm{RM}}(\phi) = -\,\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\log \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]$$

### 4.3 KL-Regularized RLHF Objective

$$\max_{\pi_\theta}\; \mathbb{E}_{x\sim\mathcal{D}}\!\left[\,\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}\!\left[r(x, y)\right] - \beta\,D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right)\right]$$

*(Reverse KL $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ is estimated under on-policy samples $y\sim\pi_\theta$ and is mode-seeking/zero-forcing.)*

### 4.4 DPO Derivation & Variants

1. **Nonparametric optimum:**
   $$\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y \mid x)\,\exp\!\left(\frac{1}{\beta}\,r(x, y)\right), \qquad Z(x) = \sum_y \pi_{\mathrm{ref}}(y \mid x)\,\exp\!\left(\frac{1}{\beta}\,r(x, y)\right)$$

2. **Implied reward:**
   $$r(x, y) = \beta \log\frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x)$$

3. **DPO loss** ($\beta \log Z(x)$ cancels in $r(x, y_w) - r(x, y_l)$):
   $$\mathcal{L}_{\mathrm{DPO}}(\theta) = -\,\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]$$

4. **DPO gradient:**
   $$\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\,\beta\,\mathbb{E}_{(x, y_w, y_l)}\!\left[\underbrace{\sigma\!\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right)}_{\text{error weight}}\left(\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\right)\right]$$
   where $\hat{r}_\theta(x, y) = \beta \log\frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$.

5. **Tulu 3 variants (SimPO & length-normalized DPO):**
   $$\mathcal{L}_{\mathrm{SimPO}}(\pi_\theta) = -\,\mathbb{E}\!\left[\log\sigma\!\left(\frac{\beta}{|y_w|}\log\pi_\theta(y_w\mid x) - \frac{\beta}{|y_l|}\log\pi_\theta(y_l\mid x) - \gamma\right)\right]$$
   $$\mathcal{L}_{\mathrm{DPO\text{-}norm}}(\pi_\theta) = -\,\mathbb{E}\!\left[\log\sigma\!\left(\frac{\beta}{|y_w|}\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \frac{\beta}{|y_l|}\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]$$

### 4.5 Worked Numerical Checks

- **DPO initialization sanity check (optional A5 supplement):** At step 0, $\pi_\theta = \pi_{\mathrm{ref}}$, so both log-ratios are `0` and the margin is `0`:
  $$\mathcal{L}_{\mathrm{DPO}}^{\text{init}} = -\log \sigma(0) = -\log(0.5) = \ln(2) \approx 0.693147$$
  If initial DPO loss deviates meaningfully from `0.693`, check masking, padding, or reference-model freezing.
- **Typical $\beta$ range:** `0.1` to `0.5` (DPO paper default `0.1`, summarization `0.5`; Tulu 3 length-normalized DPO uses larger $\beta \in [2, 15]$ because log-ratios are averaged per token).
- **Safety tuning scale:** `~500` targeted examples sharply cut unsafe compliance (Bianchi et al. 2023); full open safety mixes like Tulu 3 use `~64k` sampled examples.

---

## 5. Code & Implementation Patterns

Lecture 15 is a slide lecture (no official `.py` script). In the optional Assignment 5 supplement (`assignment5-alignment`), DPO computes **4 sequence forward passes** (policy on $y_w$, policy on $y_l$, frozen reference on $y_w$, frozen reference on $y_l$, typically batched into 2 forward passes):

```python
import torch.nn.functional as F

# Per-sequence summed log-probabilities (COMPLETION tokens only; mask prompt & padding!)
pi_logr_w = policy_logp_w - ref_logp_w   # log(pi_theta(y_w|x) / pi_ref(y_w|x))
pi_logr_l = policy_logp_l - ref_logp_l   # log(pi_theta(y_l|x) / pi_ref(y_l|x))

margin = beta * (pi_logr_w - pi_logr_l)  # implicit-reward difference (r_hat_w - r_hat_l)
loss = -F.logsigmoid(margin).mean()      # at init (pi == ref): -logsigmoid(0) == 0.6931
```

---

## 6. What Changed from 2025

| Aspect | Spring 2025 | Spring 2026 |
|---|---|---|
| **Title & Framing** | Alignment — SFT/RLHF | *Mid/Post-Training: SFT and RLHF*; explicit framing as artisanal and data-secretive |
| **SFT Data** | FLAN, Alpaca, Oasst + **LIMA** (1,000 examples) | Drops LIMA slide; adds **Tulu 3** safety mix (WildChat / WildTeaming) and **Nemotron agentic SFT** traces (`tool_calls`, `todowrite`) |
| **Mid-Training** | Brief MiniCPM/JetMoE recipe slide | Expands decay stage as a **~10× shorter data-mixture ablation lab** |
| **RLHF Costs & Annotators** | 7B cost table (`$300k` pretrain, `$25k` SFT, `$4k` pairwise) + crowdworkers | Drops 7B cost table; adds **Outlier/ScaleAI worker demographics** and **specialist annotator pyramid** (Project Stagecraft, $50–$120/hr) |
| **DPO Coverage** | Spilled into start of L16 | Covered in full within L15, adding **SimPO**, **length-normalized DPO**, and **Ivison vs. Tulu 3** empirical comparison |
| **Calibration & Closing** | Brief mode-collapse note | Adds **GPT-4 ECE (0.007 → 0.074)**, Anthropic 52B calibration ($T=1$ vs $T=2.5$), and entropy bridge to L16 RLVR |

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Fine-tuning on unknown facts increases hallucination:** Even factually *correct* SFT demonstrations can harm truthfulness if the base model lacks the tail fact, because the confident format generalizes faster than the knowledge.
2. **Length and style confounding:** Optimizing preference win rates rewards verbosity and bullet lists rather than accuracy; evaluate style and capability separately.
3. **Forgetting to freeze $\pi_{\text{ref}}$ in DPO:** `ref_model` must be in `.eval()` mode, excluded from the optimizer, and run under `torch.no_grad()`.
4. **Computing log-probs over prompt or tool-output tokens:** Sequence log-probabilities in final SFT and DPO must mask prompt, system, tool-output, and padding tokens (a common off-by-one bug in SFT/DPO implementations).
5. **Two distinct KL roles:** $\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ is a **global** behavioral leash to the frozen SFT model; TRPO's $D_{\mathrm{KL}}(\pi_{\mathrm{old}} \| \pi_\theta)$ (or PPO's clip $\epsilon$) is a **local** step stabilizer around the rollout policy.
6. **Only one $\beta$ in the DPO gradient:** $\hat{r}_\theta$ already contains $\beta$, so the gradient weight is $\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$ with no extra $\beta$ inside $\sigma(\cdot)$, multiplying $\beta(\nabla \log \pi_\theta(y_w) - \nabla \log \pi_\theta(y_l))$.

---

## 8. Cross-Lecture Connections & Assignments

- **Next lecture:** [Lecture 16: Alignment — RLVR](16-alignment-rlvr.md) replaces learned proxy RMs with verifiable rewards and depends on preserving policy entropy.
- **Deep mechanics:** [Extra lecture: Policy Gradients](20-policy-gradients-2025.md) implements policy gradients, baselines, PPO clipping, and $k_3$ KL estimation from scratch in PyTorch.
- **Unit synthesis:** [Unit 5: Alignment](../units/05-alignment.md) unifies mid-training/SFT, RLHF/DPO, and RLVR/GRPO.
- **Memory & compute accounting:** [Lecture 2: PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) quantifies holding 4 models in PPO (actor, ref, critic, RM) vs. 2 in DPO.
- **Evaluation & preference confounders:** [Lecture 12: Evaluation](12-evaluation.md) covers Arena, AlpacaEval, Elo, length/style bias, and LM-as-judge failure modes shared with reward modeling.
- **Data pipelines:** [Lecture 13: Data Curation](13-data-curation.md) and [Lecture 14: Data Processing](14-data-processing.md) supply pretraining, mid-training, and synthetic SFT corpora.
- **Assignment:** [Assignment 5: Alignment and Reasoning RL](../assignments.md) focuses its main track on reasoning RL / GRPO (OLMo-2-1B on GSM8K; [Lecture 16](16-alignment-rlvr.md)), with SFT and DPO in the optional supplement only.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Sources & References

- **Official lecture:** [Spring 2026 slides (`lecture_15.pdf`)](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf) · [Video (`2oH6PWPrYFo`)](https://www.youtube.com/watch?v=2oH6PWPrYFo)
- **Community notes:** [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-15.md) · [Qihong Ruan, alignment deep dive](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/deep-dives/alignment.md)
- **Companion lesson and quiz:** [Lecture 15](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=15)
- **Key Papers Cited:**
  - Ouyang et al. (2022), *InstructGPT* ([arXiv:2203.02155](https://arxiv.org/abs/2203.02155))
  - Stiennon et al. (2020), *Learning to summarize from human feedback* ([arXiv:2009.01325](https://arxiv.org/abs/2009.01325))
  - Wang et al. (2023), *How Far Can Camels Go?* ([arXiv:2306.04751](https://arxiv.org/abs/2306.04751))
  - Lambert et al. (2024), *Tülu 3* ([arXiv:2411.15124](https://arxiv.org/abs/2411.15124))
  - Hu et al. (2024), *MiniCPM* ([arXiv:2404.06395](https://arxiv.org/abs/2404.06395))
  - Gekhman et al. (2024), *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* ([arXiv:2405.05904](https://arxiv.org/abs/2405.05904))
  - Bianchi et al. (2023), *Safety-Tuned LLaMAs* ([arXiv:2309.07875](https://arxiv.org/abs/2309.07875))
  - Zhang et al. (2023), *Benchmarking LLMs for News Summarization* ([arXiv:2301.13848](https://arxiv.org/abs/2301.13848))
  - Santurkar et al. (2023), *Whose Opinions Do Language Models Reflect?* ([arXiv:2303.17548](https://arxiv.org/abs/2303.17548))
  - Hosking, Blunsom & Bartolo (2024), *Human Feedback Is Not Gold Standard* ([arXiv:2309.16349](https://arxiv.org/abs/2309.16349))
  - Rafailov et al. (2023), *Direct Preference Optimization* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290))
  - Ivison et al. (2024), *Unpacking DPO and PPO* ([arXiv:2406.09279](https://arxiv.org/abs/2406.09279))
  - Gao et al. (2023), *Scaling Laws for Reward Model Overoptimization* ([arXiv:2210.10760](https://arxiv.org/abs/2210.10760))
  - Dubois et al. (2023), *AlpacaFarm* ([arXiv:2305.14387](https://arxiv.org/abs/2305.14387))
  - Singhal et al. (2024), *Investigating Length Correlations in RLHF* ([arXiv:2310.03716](https://arxiv.org/abs/2310.03716))
