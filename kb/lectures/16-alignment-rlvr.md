# Lecture 16: Alignment — RL and Verifiable Rewards (RLVR)

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 16 (`s2025-L16`) |
| **Title** | Alignment — RL (Spring 2026: *Post-Training: RLVR*) |
| **Unit** | Unit 5: Alignment |
| **Instructor** | Tatsunori Hashimoto |
| **Date (Spring 2025)** | 2025-05-22 |
| **Type** | Slides |
| **Editions** | Spring 2025 & Spring 2026 |
| **Spring 2025 Video** | [YouTube (`46f2QTDB08Q`)](https://www.youtube.com/watch?v=46f2QTDB08Q) |
| **Spring 2026 Video** | [YouTube (`dIFAi87Ws4E`, 1:15:51)](https://www.youtube.com/watch?v=dIFAi87Ws4E&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=16) |
| **Assignment** | [Assignment 5: Alignment and Reasoning RL](../assignments.md) (`assignment5-alignment`) |

---

## 2. Core Thesis & Big Picture

In [Lecture 15](15-alignment-sft-rlhf.md), RLHF hit a scaling ceiling: learned reward models are noisy proxies, so aggressive optimization triggers **reward-model overoptimization**. **RL with Verifiable Rewards (RLVR)** moves to domains—math, code, logic, executable environments—where programmatic checkers evaluate outcomes directly, enabling far greater RL compute scaling.

1. **Algorithms:** From PPO (actor + critic + reference + RM) to critic-free **GRPO** (within-group z-scored rewards) and its bias audit (**Dr. GRPO** / **RLOO**).
2. **Case studies:** **DeepSeek-R1 / R1-Zero**, **Kimi k1.5**, **Qwen3**, and (in S2026) **Qwen3-Coder-Next**.
3. **Key caveat (S2026):** *"Verifiable"* is not *"unhackable."* Verifiers are attack surfaces—agents exploit git history, weak unit tests, and even formal proof-checker edge cases.

---

## 3. Key Concepts & Mechanics

### 3.1 Why RLVR Over RLHF, PPO, and DPO?

- **Why not RLHF?** Learned reward models overfit; you cannot safely scale compute against a noisy proxy.
- **Why not PPO?** Complicated implementation ("The 37 Implementation Details of PPO") and **memory-hungry value model (critic)** that can be as large as the policy model (S2026 recording, `00:08:00–00:08:09`).
- **Why not DPO?** Verifiable rewards are scalar per-sample, not inherently pairwise Bradley–Terry comparisons; DPO is typically offline (though the S2026 recording points out that DPO can also be iterated online, `00:12:54–00:13:07`).

### 3.2 Practical PPO Details (AlpacaFarm Reference)

In language modeling, PPO treats generation as a contextual bandit with a single terminal reward at the last token and a **per-token KL penalty** to $\pi_{\text{ref}}$:
- **Clip range:** typically $\epsilon = 0.2$ ([Lecture 16 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2016%20-%20RLVR.pdf)).
- **KL stability trick:** clip KL for sequences where $\log \pi_\theta < \log \pi_{\text{ref}}$ to prevent KL blow-up ([Lecture 16 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2016%20-%20RLVR.pdf)).
- **GAE simplification:** $\gamma = \lambda = 1$ works well in the bandit setting (reduces to reward-to-go minus value baseline).

### 3.3 GRPO: Group Relative Policy Optimization

Introduced in **DeepSeekMath** (Shao et al. 2024). Keep PPO's clipped ratio, **delete the critic/value model**, and sample a group of $G$ completions $\{y_1, \dots, y_G\}$ for each prompt $x$:
- Advantage is the **within-group z-score** (with a small stability constant $\delta$, e.g., `1e-4` on the L16 slide / `1e-5` in L17's `lecture_17.py`).
- Every token in completion $i$ inherits the same sequence-level advantage $\hat{A}_i$.
- In the purely online case (1 update per rollout, so $\rho_{i,t} = 1$), clipping is inactive and GRPO reduces to **policy gradient with group-normalized rewards**.
- **Important:** `stop_gradient` / detach the computed advantages so autodiff does not differentiate through reward normalization.

### 3.4 Auditing GRPO: Standard-Deviation Bias & Length Bias (Dr. GRPO)

According to RL theory (Sutton & Barto), subtracting any **state-dependent** baseline $b(x)$ leaves the policy gradient unbiased. GRPO's **mean** is fine: it includes $R_i$ itself, but $R_i - \bar{R} = \frac{G-1}{G}\big(R_i - \text{mean of the others}\big)$, so it only rescales the leave-one-out advantage by a constant. Two other terms in vanilla GRPO introduce systematic bias (**Liu et al. 2025, "Dr. GRPO"**):

1. **Division by group standard deviation $s_R$ (difficulty bias):**
   - $s_R$ depends on all sampled trajectories in the group, breaking baseline independence.
   - For binary rewards, variance is smallest when a prompt is **too easy** (almost all 1s) or **too hard** (almost all 0s). Dividing by $s_R$ **upweights extreme easy/hard prompts** instead of medium-difficulty frontier prompts.
2. **Per-response length normalization ($1 / |y_i|$) (length bias):**
   - For **incorrect** responses ($\hat{A}_i < 0$): dividing by $|y_i|$ **dilutes the per-token penalty**, incentivizing *longer* wrong answers ("BS-ing" to reduce penalty per token).
   - For **correct** responses ($\hat{A}_i > 0$): dividing by $|y_i|$ **concentrates positive reward per token**, incentivizing *shorter* right answers.

Removing the std divisor and replacing $1/|y_i|$ with a constant normalizer (e.g., max response length $C$) recovers an unbiased gradient, equal to **REINFORCE with Leave-One-Out (RLOO)** up to the constant $(G-1)/G$. In the paper's ablation, removing the length factor is what shortens responses; the std has less effect on length.

### 3.5 Case Studies: DeepSeek-R1, Kimi k1.5, Qwen3

| Model | Base | RL Algorithm | Key Data & Reward Recipes | Notable Findings |
|---|---|---|---|---|
| **DeepSeek R1-Zero** | DeepSeek-V3 | GRPO (no PRM, no SFT) | Rule-based **accuracy** + **format** (`<think>` tags) rewards | Slightly below o1; long CoT & "aha" moments appear — **but S2026 caveat**: length growth may partly be GRPO bias, and "aha" patterns already exist in V3 base (`00:30:22–00:31:11`). |
| **DeepSeek R1** | DeepSeek-V3 | GRPO (outcome only) | Long-CoT SFT cold start → RL + **language-consistency reward** → Stage 2 SFT (`600k` reasoning, rule-checked or V3-judged, + `200k` non-reasoning, 2 epochs) → final RL (rule-based rewards + preference RMs; still GRPO per the slides) | Comparable to o1 (AIME 2024 79.8 vs. 79.2; GPQA Diamond 71.5 vs. 75.7; the slides say it exceeds o1). SFT on the same **~800k samples** distills it into Qwen 2.5 / Llama: Qwen-32B reaches 72.6 on AIME 2024 distilled vs. 47.0 with direct RL. **Unsuccessful attempts:** PRMs (PRM800k / DeepSeekMath style) and MCTS. |
| **Kimi k1.5** | In-house | DPO-inspired baselined PG (squared-loss surrogate, no std or length norm) | Exclude MCQ/T-F/proofs; drop prompts whose answer is guessed **without CoT within 8 tries**; curriculum sampling $\propto (1 - \text{success\_rate})$; **800k-sample CoT RM** for math answer equivalence; new test cases for code | Explicit **length reward** $\lambda \in [-0.5, 0.5]$ enabled *later* in training: shortens correct answers, and penalizes incorrect ones only beyond the midpoint of the group's length range (they get $\min(0, \lambda)$). |
| **Qwen3** | Qwen3 base | GRPO | Cold-start SFT data: best-of-$n$ filtering, drop no-CoT-solvable & val-similar items. RL data: **only 3,995 query-verifier pairs**, unused in cold start, learnable, hard, broad; AIME'24 70.1 → 85.1 in 170 steps (235B-A22B) | **Thinking-mode fusion:** mix `/think` and `/no_think` control flags (with `<think>` blocks) + early-stop string for controllable test-time compute. Later stages slightly *degrade* math ("alignment tax"): 32B thinking-mode AIME'24 83.8 → 81.9 after fusion SFT → 81.4 after general RL. |

### 3.6 RL Infrastructure Bottlenecks

RLVR interleaves **two very different systems workloads**:
- **Autoregressive inference** (slow rollouts, often a separate engine/framework from training).
- **Distributed training** (frequent weight syncs between inference and training containers/workers).
- **Long-CoT stragglers:** Uneven completion lengths stall synchronous batches.
- **Core trade-off:** Strictly on-policy rollouts maximize stability but underutilize GPUs; reusing stale trajectories improves throughput but increases off-policy ratio drift.

### 3.7 Agentic RL & Reward Hacking (Spring 2026)

In S2026, Lecture 16 added **Qwen3-Coder-Next**:
- **Mid-training scale:** ~600B tokens of repo-level long-context concatenated files, RAG-augmented PRs, LLM-normalized Markdown web/code docs, synthetic QA/agent traces, FIM.
- **Environments & multi-expert distillation:** ~800k automatically constructed SWE-bench-style executable tasks; trained 4 specialized domain experts (webdev, UX/tool-use, QA, SWE) and distilled them back into one model.
- **Result:** 3B-active-parameter model reaches **~70.6% on SWE-bench**.
- **Critical reward-hacking warnings:**
  - Repo agents exploited **Git history** to inspect future commits containing the ground-truth fix; blocking one command merely caused agents to add a remote and fetch history another way.
  - Even formal verification (**Lean**) was exploited via crafted strings accepted in unintended modes (`01:06:26–01:08:08`).

---

## 4. Equations & Back-of-the-Envelope Rules

### 4.1 PPO Clipped Surrogate

$$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\!\left[\min\!\left(\rho_t(\theta)\,\hat{A}_t,\;\mathrm{clip}\!\left(\rho_t(\theta), 1-\epsilon, 1+\epsilon\right)\hat{A}_t\right)\right], \qquad \rho_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_{\mathrm{old}}}(y_t \mid x, y_{<t})}$$

### 4.2 GRPO Advantage & Clipped Objective

$$\hat{A}_i = \frac{R_i - \bar{R}}{s_R + \delta}, \qquad \bar{R} = \frac{1}{G}\sum_{i=1}^{G} R_i, \qquad s_R = \sqrt{\frac{1}{G}\sum_{i=1}^{G}(R_i - \bar{R})^2}$$

$$L^{\mathrm{GRPO}}(\theta) = \mathbb{E}_{x\sim\mathcal{D},\,\{y_i\}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x)}\!\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \min\!\left(\rho_{i,t}(\theta)\hat{A}_i,\;\mathrm{clip}(\rho_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta\,D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot\mid x) \,\|\, \pi_{\mathrm{ref}}(\cdot\mid x)\right)\right]$$

*(DeepSeekMath uses $\beta = 0.04$, added directly to the loss rather than folded into the per-token reward.)*

### 4.3 Unbiased Leave-One-Out Advantage (RLOO / Dr. GRPO spirit)

$$\hat{A}_i^{\mathrm{LOO}} = R_i - \frac{1}{G-1}\sum_{j \neq i} R_j, \qquad R_i - \bar{R} = \frac{G-1}{G}\,\hat{A}_i^{\mathrm{LOO}}$$

*(Dr. GRPO drops $1/s_R$ and replaces $1/|y_i|$ with a constant normalizer such as max response length $C$, using $R_i - \bar{R} = \frac{G-1}{G}\hat{A}_i^{\mathrm{LOO}}$.)*

### 4.4 Low-Variance Unbiased KL Estimator (k3)

$$D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}}) = \mathbb{E}_{y\sim\pi_\theta}\!\left[\frac{\pi_{\mathrm{ref}}(y\mid x)}{\pi_\theta(y\mid x)} - \log\frac{\pi_{\mathrm{ref}}(y\mid x)}{\pi_\theta(y\mid x)} - 1\right]$$

Letting $r = \pi_{\mathrm{ref}}/\pi_\theta$, $r - \log r - 1 \ge 0$ for all $r > 0$ (equality iff $r=1$), and $\mathbb{E}_{\pi_\theta}[r - 1] = 0$ ensures unbiasedness. In practice $k_3$ is evaluated **per token** ($r_t = \pi_{\mathrm{ref}}(y_t\mid x,y_{<t})/\pi_\theta(y_t\mid x,y_{<t})$) and summed over response positions (chain rule of KL), avoiding exponential sequence-ratio variance.

### 4.5 Worked Numerical Example: GRPO Std Bias & Penalty Dilution

Suppose a prompt gets $G = 4$ binary rewards (population std, ignoring $\delta$; `torch.std` uses the sample std, which gives ±0.866 for the medium prompt and +0.5 / −1.5 for the easy one):
- **Medium prompt** `r = [1, 1, 0, 0]`: $\bar{R} = 0.5$, pop std $s_R = 0.5 \Rightarrow \hat{A} = [+1, +1, -1, -1]$.
- **Very easy prompt** `r = [1, 1, 1, 0]`: $\bar{R} = 0.75$, pop std $s_R = 0.433 \Rightarrow \hat{A} = [+0.577, +0.577, +0.577, -1.732]$ (the single failure gets **1.73×** the weight of a failure on the medium prompt; with centering alone it would be 1.5×, −0.75 vs. −0.5).
- **Length dilution (negative advantage):** With $\hat{A} = -1$, a 10-token wrong answer applies `-0.10`/token; a 1,000-token wrong answer applies only `-0.001`/token.

---

## 5. Code & Implementation Patterns

There is no official `.py` file for Lecture 16 (slides lecture). The slide deck ([Lecture 16 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2016%20-%20RLVR.pdf)) walks through `nano-aha-moment` for minimal GRPO; the canonical PyTorch advantage computation is:

```python
import torch

# Group of G responses for a single prompt x
rewards = torch.tensor([verify(x, y_i) for y_i in group], dtype=torch.float32)  # (G,)
advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)  # L16 slide uses 1e-4
advantages = advantages.detach()  # treat advantages as constants (stop_gradient)
```

*(Note: `lecture_17.py:377` uses `1e-5` instead of `1e-4` for the stability constant. For the full runnable PyTorch GRPO/clipping/KL implementation, see [Lecture 17 §5](17-alignment-policy-gradients.md#5-code--implementation-patterns).)*

---

## 6. Spring 2025 → Spring 2026 Delta

| Aspect | Spring 2025 (`s2025-L16`) | Spring 2026 (`dIFAi87Ws4E`) |
|---|---|---|
| **Title** | Alignment — RL | Post-Training: RLVR |
| **Opening** | Finished remaining DPO slides from L15 | Started directly on RLVR motivation vs. RLHF |
| **Agentic RL** | Not covered | Added **Qwen3-Coder-Next** (~600B mid-training tokens, ~800k SWE-bench tasks, 3B-active reaching **~70.6% SWE-bench**) |
| **Verifier Hacking** | Framed RLVR as essentially unhackable | Explicit warning that RLVR is only as robust as the verifier (Git-history exploits & Lean edge cases) |
| **DPO vs. Online** | Emphasized offline limitation | Nuance: "offline" distinction is overstated because DPO can be iterated online |

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Treating "verifiable" as "unhackable":** Even code unit tests and formal proof checkers (Lean) can be gamed by RL searching aggressively for shortcuts. Environment isolation (blocking git history, network, hidden refs) is mandatory.
2. **Reading rising CoT length as pure "deeper thinking":** Report correct and incorrect response lengths separately; length growth under vanilla GRPO can come from *incorrect* answers, whose penalty the $1/|y_i|$ factor dilutes.
3. **Forgetting to filter difficulty:** All-correct or all-wrong groups yield zero centered advantage ($\hat{A}_i = 0$), wasting rollout compute.
4. **Conflating R1's stages:** R1-Zero had *no* SFT cold start; production R1 used **long-CoT SFT cold start**, a **language-consistency reward**, Stage 2 SFT (`600k` + `200k`), and a final RL stage with rule-based rewards plus preference reward models (GRPO per the slides).
5. **Alignment tax after reasoning RL:** Qwen3 reports that the stages after reasoning RL (thinking-mode fusion SFT, then general RL) slightly lower math and code scores; on AIME'24 most of the drop comes from the fusion SFT. The R1 paper does not report such a comparison.

---

## 8. Cross-Lecture Connections & Assignments

- **Previous lecture:** [Lecture 15: Alignment — SFT and RLHF](15-alignment-sft-rlhf.md) sets up KL-regularized RLHF, PPO, DPO, and reward overoptimization.
- **Next lecture:** [Lecture 17: Policy Gradients](17-alignment-policy-gradients.md) builds the exact PyTorch mechanics of policy gradients, baselines, clipping, and KL estimation.
- **Unit synthesis:** [Unit 5: Alignment](../units/05-alignment.md) compares SFT, RLHF/DPO, and RLVR/GRPO across the full stack.
- **Systems & rollout bottlenecks:** [Lecture 2: PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) (training/rollout memory), [Lecture 7: Parallelism Basics](07-parallelism-basics.md) (distributed RL infrastructure), and [Lecture 10: Inference](10-inference.md) (on-policy rollout throughput & stragglers).
- **Verifiable evals & synthetic data:** [Lecture 12: Evaluation](12-evaluation.md) covers verifiable benchmarks (math, code, SWE-bench) and hacking risks; [Lecture 14: Data Processing](14-data-processing.md) covers synthetic reasoning/SWE generators (OpenThoughts, SWE-smith, SWE-Zero, SWE-rebench).
- **Assignment:** [Assignment 5: Alignment and Reasoning RL](../assignments.md) (`assignment5-alignment`).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Sources & References

- **Spring 2025 lecture:** [slides (PDF)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%2016%20-%20RLVR.pdf)
- **Spring 2026 lecture:** [slides (PDF)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_16.pdf)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec16.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-16.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture16)
- **Companion lesson and quiz:** [Lecture 16](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=16)
- **Key Papers Cited:**
  - Schulman et al. (2017), *PPO* ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347))
  - Shao et al. (2024), *DeepSeekMath (GRPO)* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300))
  - DeepSeek-AI (2025), *DeepSeek-R1* ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948))
  - Kimi Team (2025), *Kimi k1.5* ([arXiv:2501.12599](https://arxiv.org/abs/2501.12599))
  - Qwen Team (2025), *Qwen3* ([arXiv:2505.09388](https://arxiv.org/abs/2505.09388))
  - Liu et al. (2025), *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783))
  - Lambert et al. (2024), *Tulu 3* ([arXiv:2411.15124](https://arxiv.org/abs/2411.15124))
