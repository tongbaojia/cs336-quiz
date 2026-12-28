# Extra Lecture: Policy Gradients from Scratch (Spring 2025)

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | Extra (Spring 2025 Lecture 17; kept alongside Lecture 16 and Assignment 5) |
| **Title** | Policy Gradients from Scratch |
| **Unit** | Unit 5: Alignment |
| **Instructor** | Percy Liang |
| **Date** | 2025-05-27 (Spring 2025) |
| **Type** | Executable Python (`lecture_17.py`) |
| **Video** | [YouTube (`JdGFdViaOJk`)](https://www.youtube.com/watch?v=JdGFdViaOJk) |
| **Assignment** | [Assignment 5: Alignment and Reasoning RL](../assignments.md) (`assignment5-alignment`; Spring 2026 required: prompting + GRPO for OLMo-2-1B on GSM8K; SFT and DPO in optional supplement) |

---

## 2. Core Thesis & Big Picture

> *"If you can measure it, you can optimize it."* — Percy Liang (`lecture_17.py:27`)

Following [Lecture 16](16-alignment-rlvr.md)'s overview of RLVR, this extra lecture (Spring 2025 `lecture_17.py`) builds **policy gradients and GRPO from scratch in PyTorch** on a minimal sorting task:
- Formulate autoregressive LM generation as a deterministic-transition MDP with terminal outcome rewards.
- Derive REINFORCE via the score-function identity $\nabla_\theta\pi_\theta = \pi_\theta\nabla_\theta\log\pi_\theta$.
- Prove why state-dependent baselines reduce variance without bias, and separate the variance-optimal baseline $b^*(s)$ from the practical heuristic $V(s)$.
- Implement and ablate GRPO (`compute_reward`, `compute_deltas`, `compute_log_probs`, `compute_loss`, `freezing_parameters`, `compute_kl_penalty`, `run_policy_gradient`), including one-sided PPO clipping and Schulman's $k_3$ KL estimator.

---

## 3. Key Concepts & Mechanics

### 3.1 RL Setup for Language Models (`lecture_17.py:36–55`)

- **State $s$:** Prompt + generated response so far (*"States are really made up"*, unlike physical robotics).
- **Action $a$:** Next token (or entire response when outcome-reward notation is used).
- **Transition $T(s' \mid s, a)$:** Deterministic, $s' = s + a$. Enables planning / test-time compute.
- **Policy $\pi_\theta(a \mid s)$:** Just a (fine-tuned) language model.
- **Reward $R(s, a)$:** Outcome rewards (score whole response), verifiable (deterministic checker). Discounting and bootstrapping are less applicable here.
- **Objective:** Maximize expected reward $\mathbb{E}_{s, a \sim \pi_\theta}[R(s, a)]$.

### 3.2 Policy Gradient / REINFORCE (`lecture_17.py:57–79`)

- With binary verifiable rewards $R(s, a) \in \{0, 1\}$, naive policy gradient **only updates on correct responses**—it looks like SFT on the model's own successes, except the dataset shifts on-policy as $\pi_\theta$ evolves.
- **Main challenge:** Sparse rewards produce very high noise/variance (most samples get `0`, rare samples get `1`), unlike continuous learned RLHF reward models.

### 3.3 Baselines & Advantage Functions (`lecture_17.py:80–125`)

- Subtracting any state-only baseline $b(s)$ keeps the gradient unbiased because $\mathbb{E}_a[\nabla \log \pi(a \mid s)] = 0$.
- **Why baselines matter (2-state example):**
  - State $s_1$: action $a_1 \to 11$, action $a_2 \to 9$.
  - State $s_2$: action $a_1 \to 0$, action $a_2 \to 2$.
  - Raw rewards push harder on $s_1 \to a_2$ (`9`) than $s_2 \to a_2$ (`2`), even though $a_2$ is **worse** in $s_1$ and **better** in $s_2$!
  - Setting $b(s_1) = 10, b(s_2) = 1$ flips the weights to `[+1, -1, -1, +1]`.
- **Advantage function:** $A(s, a) = Q(s, a) - V(s)$. With outcome rewards ($Q = R$) and $b(s) = V(s) = \mathbb{E}[R \mid s]$, the baselined reward equals the advantage.
- **Group mean as baseline:** GRPO's mean includes the response's own reward, so it is not strictly action-independent. Without dividing by the group std, $R_i - \bar{R} = \frac{G-1}{G}(R_i - \bar{R}_{-i})$, which only rescales the unbiased leave-one-out (**RLOO**) advantage by $(G-1)/G$; dividing by the group std breaks this equivalence and adds a prompt-difficulty bias.
- General update weight $\delta$: `rewards`, `centered_rewards`, `normalized_rewards`, or `max_rewards`.

### 3.4 Toy Sorting Walkthrough & Experiments (`lecture_17.py:144–559`)

- **Task:** Sort $n$ numbers (e.g., prompt `[1, 0, 2]`, target `[0, 1, 2]`).
- **Two reward designs:**
  - `sort_distance_reward`: count matching positions with `sorted(prompt)` (sparser).
  - `sort_inclusion_ordering_reward`: 1 point per prompt token appearing in response + 1 point per adjacent pair in sorted order (denser partial credit).
- **Non-autoregressive toy model (`Model`):** Shared `nn.Embedding`, per-position `encode_weights` and `decode_weights`, decodes each response position independently using `einops.einsum`.
- **Three experiments (`num_epochs=100, num_steps_per_epoch=10, num_responses=10, lr=1e-3`):**
  1. `deltas_mode="rewards"` (raw): struggles to learn sorting well even on the training set.
  2. `deltas_mode="centered_rewards"`: helps—suboptimal responses get negative gradients, and identical-reward groups produce zero update—but still gets stuck in local optima.
  3. `deltas_mode="normalized_rewards"` (divides by std + `1e-5`): little difference here. The lecture attributes this to all toy responses having the same length, but equal length only neutralizes the $1/|y_i|$ factor; the std affects how prompts are weighted against each other (see [errata](#9-errata-in-the-official-materials)).

### 3.5 Critical Implementation Mechanic: Freezing $\pi_{\text{old}}$ (`lecture_17.py:218–236`)

In PPO/GRPO importance ratios $\rho = \pi_\theta(a \mid s) / \pi_{\theta_{\text{old}}}(a \mid s)$, the denominator **must** be detached/frozen (`with torch.no_grad():`). If gradients flow through both numerator and denominator when $\pi_\theta = \pi_{\theta_{\text{old}}}$, the gradient cancels to **zero**!

### 3.6 Summary Takeaways (`lecture_17.py:25–29`)

- RL is the key to surpassing human abilities.
- **If** you can measure it, you can optimize it.
- Policy gradients are conceptually clear; just need baselines to reduce variance.
- RL systems are much more complex than pretraining (inference workloads, multiple models in memory: policy, old policy, reference model, and critic for PPO).

---

## 4. Equations & Back-of-the-Envelope Rules

### 4.1 Policy Gradient Theorem (Log-Derivative Trick)

$$\nabla_\theta \mathbb{E}[R] = \int p(s)\,\nabla_\theta \pi_\theta(a \mid s)\,R(s, a) = \int p(s)\,\pi_\theta(a \mid s)\,\nabla_\theta \log \pi_\theta(a \mid s)\,R(s, a) = \mathbb{E}\!\left[\nabla_\theta \log \pi_\theta(a \mid s)\,R(s, a)\right]$$

### 4.2 Baselined Policy Gradient, Optimal Baseline & RLOO Equivalence

$$\nabla_\theta \mathbb{E}[R] = \mathbb{E}\!\left[\nabla_\theta \log \pi_\theta(a \mid s)\,\big(R(s, a) - b(s)\big)\right]$$

$$b^*(s) = \frac{\mathbb{E}\!\left[\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2\,R(s, a) \mid s\right]}{\mathbb{E}\!\left[\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2 \mid s\right]}, \qquad \text{heuristic: } b(s) = \mathbb{E}[R \mid s] = V(s)$$

*(Note: `lecture_17.py:102` omits `log` inside the gradient—it writes `(∇ π(a|s))^2` instead of `(∇ log π(a|s))^2`. See [errata](#9-errata-in-the-official-materials). $V(s) = b^*(s)$ only when $\|\nabla_\theta\log\pi_\theta\|^2$ is uncorrelated with $R$ given $s$.)*

**Exact $(G-1)/G$ equivalence between mean-centered GRPO and RLOO:** For $G$ i.i.d. rollouts $y_1, \dots, y_G \sim \pi_\theta(\cdot\mid x)$,

$$R_i - \bar{R} = R_i - \frac{1}{G}\sum_{j=1}^G R_j = \frac{G-1}{G}\!\left(R_i - \frac{1}{G-1}\sum_{j\neq i} R_j\right) = \frac{G-1}{G}\,\hat{A}_i^{\mathrm{RLOO}}$$

Because the leave-one-out mean depends only on $\{y_j\}_{j\neq i}$ (independent of $y_i$ given $x$), mean-centered GRPO (without $1/s_R$ or $1/|y_i|$) is unbiased up to the constant factor $(G-1)/G$.

### 4.3 PPO Clipped Surrogate ($\hat{A} > 0$ vs. $\hat{A} < 0$)

$$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\!\left[\min\!\left(r_t(\theta)\hat{A}_t,\;\mathrm{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right], \qquad r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t \mid s_t)}$$

| Advantage sign | Favorable drift (clipped, zero gradient) | Unfavorable drift (unclipped, full penalty gradient) |
|---|---|---|
| $\hat{A}_t > 0$ | $r_t > 1+\epsilon \implies (1+\epsilon)\hat{A}_t$ | $r_t < 1-\epsilon \implies r_t\hat{A}_t$ (pushes $r_t$ back up) |
| $\hat{A}_t < 0$ | $r_t < 1-\epsilon \implies (1-\epsilon)\hat{A}_t$ | $r_t > 1+\epsilon \implies r_t\hat{A}_t$ (pushes $r_t$ back down) |

### 4.4 Schulman KL Estimators ($k_1, k_2, k_3$)

For estimating $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}}) = \mathbb{E}_{y\sim\pi_\theta}[\log(\pi_\theta/\pi_{\mathrm{ref}})]$ with $r = \pi_{\mathrm{ref}}(y)/\pi_\theta(y)$ and samples $y \sim \pi_\theta$:

| Estimator | Formula | Unbiased? | Always $\ge 0$? | Variance / Notes |
|---|---|---|---|---|
| **$k_1$** (naive) | $-\log r = \log(\pi_\theta/\pi_{\mathrm{ref}})$ | Yes | No (negative if $r > 1$) | High variance |
| **$k_2$** | $\frac{1}{2}(\log r)^2$ | No | Yes | Low variance; matches $D_{\mathrm{KL}}$ to 2nd order near $r=1$ |
| **$k_3$** (GRPO) | $(r - 1) - \log r$ | Yes ($\mathbb{E}_{\pi_\theta}[r-1]=0$) | Yes ($e^u \ge 1+u \Rightarrow r - 1 - \log r \ge 0$) | Low variance while $\pi_\theta$ stays close to $\pi_{\mathrm{ref}}$ (control variate $r-1$ cancels 1st-order term; for $r \gg 1$, $k_3$ grows linearly with $r$) |

Evaluating $k_3$ **per token** and summing over response positions (`sum(dim=-1)` in `compute_kl_penalty`) is unbiased for sequence KL by the chain rule and avoids exponential variance in sequence length. Differentiating $k_3$ directly w.r.t. $\theta$ (treating samples $y\sim\pi_\theta$ as fixed) satisfies $\mathbb{E}_{\pi_\theta}[\nabla_\theta k_3] = \nabla_\theta D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \| \pi_\theta)$, pulling $\pi_\theta$ cleanly toward $\pi_{\mathrm{ref}}$.

### 4.5 Worked Numerical Examples

1. **Two-state baseline variance reduction (`lecture_17.py:97–100`):**
   - Raw `[11, 9, 0, 2]` vs. baselined `[1, -1, -1, 1]`
   - **Sample std (`ddof=1`, `torch.std`):** `5.3229` → **`1.1547`** *(prints "5.323 to 1.155")*
   - **Sample var (`ddof=1`, `torch.var`):** `28.3333` → **`1.3333`**
   - **Pop std (`ddof=0`):** `4.6098` → `1.0000`
2. **Toy reward functions (`lecture_17.py:155–162`):**
   - `prompt = [3, 1, 0, 2]` (`ground_truth = [0, 1, 2, 3]`):
     - `response = [0, 1, 2, 3]`: `sort_distance_reward = 4`, `sort_inclusion_ordering_reward = 4 + 3 = 7`
     - `response = [7, 2, 2, 5]`: `sort_distance_reward = 1` (position 2 matches `2`), `sort_inclusion_ordering_reward = 1 + 2 = 3`
     - `response = [0, 3, 1, 2]`: `sort_distance_reward = 1`, `sort_inclusion_ordering_reward = 4 + 2 = 6`
3. **GRPO group normalization (4 samples `[1, 1, 0, 0]`):**
   - Group mean `0.5`, sample std (`torch.std`) `0.577` (`≈ 0.58`), normalized advantages `+0.87` for correct responses and `−0.87` for wrong ones.
4. **k3 KL estimator (`lecture_17.py:206–209, 414–416`):**
   - $D_{\mathrm{KL}}(p \| q) = \mathbb{E}_{x\sim p}\!\left[\frac{q(x)}{p(x)} - \log\frac{q(x)}{p(x)} - 1\right]$
   - At $q/p = 0.5$: $k_1 = -\ln(0.5) = 0.693147$, $k_3 = 0.5 - \ln(0.5) - 1 = 0.193147 \ge 0$
   - At $q/p = 2.0$: $k_1 = -\ln(2.0) = -0.693147$, $k_3 = 2.0 - \ln(2.0) - 1 = 0.306853 \ge 0$

---

## 5. Code & Implementation Patterns

All snippets below are copied from [`lecture_17.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_17.py). Code excerpts from the Spring 2025 course repo are © 2025 Stanford University, used under the [MIT License](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/LICENSE).

### 5.1 Freezing $\pi_{\text{old}}$ (`lecture_17.py:218–236`)

```python
    w = torch.tensor(2., requires_grad=True)
    p = torch.nn.Sigmoid()(w)
    p_old = torch.nn.Sigmoid()(w)
    ratio = p / p_old
    ratio.backward()
    grad = w.grad  # @inspect grad  (evaluates to 0!)

    w = torch.tensor(2., requires_grad=True)
    p = torch.nn.Sigmoid()(w)
    with torch.no_grad():  # Important: treat p_old as a constant!
        p_old = torch.nn.Sigmoid()(w)
    ratio = p / p_old
    ratio.backward()
    grad = w.grad  # @inspect grad  (non-zero!)
```

### 5.2 Computing Deltas / Advantages (`lecture_17.py:357–386`)

```python
def compute_deltas(rewards: torch.Tensor, mode: str) -> torch.Tensor:  # @inspect rewards
    if mode == "rewards":
        return rewards

    if mode == "centered_rewards":
        mean_rewards = rewards.mean(dim=-1, keepdim=True)  # @inspect mean_rewards
        centered_rewards = rewards - mean_rewards  # @inspect centered_rewards
        return centered_rewards

    if mode == "normalized_rewards":
        mean_rewards = rewards.mean(dim=-1, keepdim=True)  # @inspect mean_rewards
        std_rewards = rewards.std(dim=-1, keepdim=True)  # @inspect std_rewards
        centered_rewards = rewards - mean_rewards  # @inspect centered_rewards
        normalized_rewards = centered_rewards / (std_rewards + 1e-5)  # @inspect normalized_rewards
        return normalized_rewards

    if mode == "max_rewards":
        max_rewards = rewards.max(dim=-1, keepdim=True)[0]
        max_rewards = torch.where(rewards == max_rewards, rewards, torch.zeros_like(rewards))
        return max_rewards

    raise ValueError(f"Unknown mode: {mode}")
```

### 5.3 Policy Gradient / Unclipped / Clipped Loss (`lecture_17.py:389–406`)

```python
def compute_loss(log_probs: torch.Tensor, deltas: torch.Tensor, mode: str, old_log_probs: torch.Tensor | None = None) -> torch.Tensor:
    if mode == "naive":
        return -einsum(log_probs, deltas, "batch trial pos, batch trial -> batch trial pos").mean()

    if mode == "unclipped":
        ratios = torch.exp(log_probs - old_log_probs)  # [batch trial]
        return -einsum(ratios, deltas, "batch trial pos, batch trial -> batch trial pos").mean()

    if mode == "clipped":
        epsilon = 0.01
        unclipped_ratios = torch.exp(log_probs - old_log_probs)  # [batch trial]
        unclipped = einsum(unclipped_ratios, deltas, "batch trial pos, batch trial -> batch trial pos")

        clipped_ratios = torch.clamp(unclipped_ratios, min=1 - epsilon, max=1 + epsilon)
        clipped = einsum(clipped_ratios, deltas, "batch trial pos, batch trial -> batch trial pos")
        return -torch.minimum(unclipped, clipped).mean()

    raise ValueError(f"Unknown mode: {mode}")
```

### 5.4 k3 KL Penalty (`lecture_17.py:408–416`)

```python
def compute_kl_penalty(log_probs: torch.Tensor, ref_log_probs: torch.Tensor) -> torch.Tensor:
    """
    Compute an estimate of KL(model | ref_model), where the models are given by:
        log_probs [batch trial pos vocab]
        ref_log_probs [batch trial pos vocab]
    Use the estimate:
        KL(p || q) = E_p[q/p - log(q/p) - 1]
    """
    return (torch.exp(ref_log_probs - log_probs) - (ref_log_probs - log_probs) - 1).sum(dim=-1).mean()
```

---

## 6. What Changed from 2025

In Spring 2026, the Lecture 17 slot moved to [Lecture 17: Multimodal Models](17-multimodal.md) (CLIP, SigLIP, LLaVA, Qwen2/3-VL, Chameleon), while policy-gradient fundamentals remain essential for [Lecture 16](16-alignment-rlvr.md) and Assignment 5 (whose required 2026 part is prompting and GRPO for OLMo-2-1B on GSM8K, with SFT and DPO in the optional supplement). This note preserves the Spring 2025 policy-gradients walkthrough (`lecture_17.py`) as an unnumbered extra lecture; the companion guide (`lecture.html?id=20`) also pairs it with a DPO derivation and DPO vs. PPO/GRPO comparison linking to [Lecture 15](15-alignment-sft-rlhf.md).

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

1. **Forgetting `torch.no_grad()` on `old_log_probs` or `ref_log_probs`:** Causes ratio gradients to cancel to `0` at $\pi_\theta = \pi_{\theta_{\text{old}}}$.
2. **Toy `epsilon = 0.01` vs. production `epsilon = 0.2`:** `lecture_17.py:398` uses a very tight `0.01` clip; production PPO/GRPO typically uses `0.1–0.3` (AlpacaFarm in L16 uses `0.2`).
3. **Confusing `std` vs. `variance` in `lecture_17.py:97–100`:** The code prints `"Variance reduced from 5.323 to 1.155"`, but computes `torch.std` (actual sample variance is `28.333` → `1.333`).
4. **Shape docstring bug in `lecture_17.py:411–412`:** `compute_kl_penalty` docstring says `[batch trial pos vocab]`, but callers (`lines 473, 481`) pass `[batch trial pos]` (per-token log-probs of the *sampled* tokens).
5. **Misleading loss curves in RL:** Because the rollout distribution changes every epoch, a decreasing loss does not necessarily mean the policy is improving—track **mean reward** and **held-out accuracy**.
6. **Mixing up GRPO's two biases:** dividing by the group std causes a *difficulty* bias (very easy and very hard prompts are overweighted); the per-response $1/|y_i|$ factor causes the *length* bias (longer wrong answers, shorter right ones). See [Lecture 16 §3.4](16-alignment-rlvr.md#34-auditing-grpo-standard-deviation-bias--length-bias-dr-grpo).

---

## 8. Cross-Lecture Connections & Assignments

- **Previous lectures:** [Lecture 15: SFT & RLHF](15-alignment-sft-rlhf.md) (DPO, Bradley-Terry) and [Lecture 16: RLVR](16-alignment-rlvr.md) (GRPO, Dr. GRPO, R1/Kimi/Qwen3).
- **Unit synthesis:** [Unit 5: Alignment](../units/05-alignment.md).
- **PyTorch & systems underpinnings:** [Lecture 2: PyTorch & Resource Accounting](02-pytorch-resource-accounting.md) (tensor memory, autograd & `no_grad` freezing); [Lecture 10: Inference](10-inference.md) (on-policy rollout generation cost).
- **Evaluation & data pipelines:** [Lecture 12: Evaluation](12-evaluation.md) (reward/metric tracking & verifiable checks) and [Lecture 14: Data Processing](14-data-processing.md) (prompt & synthetic reasoning datasets).
- **Current Lecture 17:** [Lecture 17: Multimodal Models](17-multimodal.md) (see also [2025 vs. 2026](../editions-2025-vs-2026.md)).
- **Assignment:** [Assignment 5: Alignment and Reasoning RL](../assignments.md) (`assignment5-alignment`).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md).

---

## 9. Errata in the Official Materials

- S2025 [`lecture_17.py:97-100`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_17.py#L97-L100): the drop from 5.323 to 1.155 is in standard deviation (`torch.std`), not variance. The variances are 28.333 and 1.333.
- S2025 [`lecture_17.py:102`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_17.py#L102): the optimal baseline should use $(\nabla \log \pi(a \mid s))^2$; the `log` is missing.
- S2025 [`lecture_17.py:411-412`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_17.py#L411-L412): the docstring gives the shape as `[batch trial pos vocab]`, but the tensors passed in are `[batch trial pos]`.
- S2025 [`lecture_17.py:555`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_17.py#L555): the text says Dr. GRPO drops the std normalization to avoid length bias. In the paper, the std causes a question-level *difficulty* bias; the length bias comes from the per-response $1/|y_i|$ factor. Dr. GRPO drops both.

---

## 10. Sources & References

- **Official script (Spring 2025):** [`lecture_17.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_17.py) · [Video (`JdGFdViaOJk`)](https://www.youtube.com/watch?v=JdGFdViaOJk)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec17.md)
- **Companion lesson and quiz:** [Extra lecture: Policy Gradients](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=20)
- **CS224R Reference linked in script:** [Policy Gradients Slides](https://cs224r.stanford.edu/spring_2025/slides/03_cs224r_policy_gradients_2025.pdf)
- **Key Papers Cited:** PPO ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)), GRPO / DeepSeekMath ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)), Dr. GRPO ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783))
