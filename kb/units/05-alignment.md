# Unit 5: Alignment & Multimodality — SFT, RLHF, RLVR, Multimodal & Policy Gradients (Lectures 15–17 + Extra)

Unit 5 turns a capable pretrained next-token predictor into a controllable, helpful, safe, reasoning-capable, and multimodal assistant. It spans **Lectures 15–17** in Spring 2026 plus the unnumbered **Extra lecture on Policy Gradients** (kept from Spring 2025 L17), and pairs with **[Assignment 5: Alignment and Reasoning RL](../assignments.md)**.

## Lectures in This Unit

| # | Lecture | Instructor | Type | Core Contribution |
|---:|---|---|---|---|
| 15 | [Mid- & Post-Training: SFT and RLHF](../lectures/15-alignment-sft-rlhf.md) | Tatsunori Hashimoto | Slides | Mid-training decay, SFT data/hallucination hazards, Bradley–Terry RM, reverse-KL RLHF, PPO/PPO-ptx vs. DPO, RM overoptimization |
| 16 | [RL with Verifiable Rewards (RLVR)](../lectures/16-alignment-rlvr.md) | Tatsunori Hashimoto | Slides | Verifiable rewards, PPO→GRPO, Dr. GRPO/RLOO bias audit, DeepSeek-R1, Kimi k1.5, Qwen3, Qwen3-Coder-Next & verifier hacking |
| 17 | [Multimodal Models](../lectures/17-multimodal.md) | Percy Liang | Exec (`.py`) | ViT patch tokenization, CLIP vs. SigLIP, LLaVA / AnyRes, Qwen-VL native resolution & M-RoPE, Chameleon discrete tokens vs. Transfusion continuous diffusion |
| Extra | [Policy Gradients from Scratch (2025)](../lectures/20-policy-gradients-2025.md) | Percy Liang | Exec (`.py`) | From-scratch PyTorch REINFORCE, baselines/advantages, PPO clipping, `no_grad` freezing, GRPO & $k_3$ KL *(kept from 2025 L17)* |

---

## The Unifying Progression

```text
Pretrained Base LM (GPT-3 / DeepSeek-V3 / Qwen3 Base)
        │
        ▼
  Stage 1: SFT & Mid-Training (L15)
  "Imitation" — extract latent instruction/format/safety modes (LIMA: 1k curated > 52k Alpaca; safety: ~500 ex.)
  Hazard: fitting unknown tail facts teaches confident style faster than facts → hallucination (Gekhman 2024)
        │
        ├──► Stage 2a: RLHF (L15) — Open-ended human/AI preferences
        │       • Bradley–Terry RM + PPO / PPO-ptx (on-policy, 4 models in VRAM; 1.3B InstructGPT > 175B GPT-3)
        │       • OR DPO (offline or iterated online; closed-form implicit reward cancels Z(x); 2 models in VRAM)
        │       • Ceiling: RM overoptimization (Goodhart — Dubois 2023 noisy prefs & Gao 2023 finite RM capacity)
        │         and mode collapse / uncalibration
        │
        ├──► Stage 2b: RLVR (L16 + Extra) — Verifiable domains (math, code, SWE-bench)
                • Critic-free GRPO (within-group z-score + per-token k3 KL in loss)
                • Outcome rewards beat PRMs/MCTS in DeepSeek-R1; distillation (800k → Qwen-32B: 72.6 vs 47.0 AIME'24)
                • Bias audit (Dr. GRPO): 1/s_R = difficulty bias; 1/|y_i| = length bias; mean-only = (G-1)/G * RLOO
                • Caveat: verifiers are attack surfaces (Git-history & Lean exploits), not unhackable oracles
        │
        └──► Stage 3: Multimodality (L17) — Vision-language & unified omni models
                • ViT patchification + CLIP / SigLIP contrastive alignment (b = −10 init)
                • LLaVA projector + AnyRes vs. Qwen-VL native resolution, 2×2 patch merging & interleaved M-RoPE
                • Early fusion: Chameleon discrete VQ-VAE tokens vs. Transfusion continuous diffusion loss
```

---

## Algorithm Comparison Matrix

| Method | Supervision Signal | Reward Model? | Critic ($V$)? | On-Policy Rollouts? | Reference $\pi_{\text{ref}}$ Role | Main Failure Mode |
|---|---|---|---|---|---|---|
| **SFT** | Gold demonstrations $(x, y)$ | No | No | No | N/A | Hallucinating unknown tail facts; capped at demonstrator |
| **RLHF (PPO)** | Pairwise preferences $(y_w, y_l)$ | Yes (learned BT RM) | Yes (~actor size) | Yes | Reverse-KL leash + per-token penalty | RM overoptimization; 4-model VRAM & tuning complexity |
| **DPO** | Pairwise preferences $(y_w, y_l)$ | No (implicit) | No | Offline *(can iterate online)* | Baked into log-ratio | Off-policy drift; implicit-reward margin blow-up |
| **GRPO** | Scalar verifiable reward $R(x, y)$ | No (checker/verifier) | No (group z-score) | Yes ($G$ samples/prompt) | Explicit per-token $k_3$ KL in loss | Std difficulty bias & $1/\lvert y_i\rvert$ length bias; verifier hacking; rollout stragglers |
| **Dr. GRPO / RLOO** | Scalar verifiable reward $R(x, y)$ | No (checker/verifier) | No (mean / LOO) | Yes ($G$ samples/prompt) | Optional $k_3$ KL | Rollout stragglers; zero-gradient batches if difficulty unfiltered |

---

## Two Roles & Directions of KL Divergence (L15–L16, Extra)

| Role | Formula / Direction | Reference Policy | Timescale | Purpose & Behavior |
|---|---|---|---|---|
| **Global behavioral constraint** | $-\beta\,D_{\mathrm{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}})$ (**reverse KL**; or DPO log-ratio) | Fixed SFT model ($\pi_{\text{ref}}$) | Entire run | Mode-seeking / zero-forcing under on-policy samples $y \sim \pi_\theta$; keeps $\pi_\theta$ inside RM support and acts like early stopping against overoptimization, while permitting mode collapse. |
| **Local update stabilizer** | TRPO: $D_{\mathrm{KL}}(\pi_{\text{old}} \,\Vert\, \pi_\theta)$ (**forward KL**); PPO: one-sided clip of $\rho_t = \pi_\theta / \pi_{\text{old}}$ to $[1-\epsilon, 1+\epsilon]$ | Rollout snapshot ($\pi_{\text{old}}$, frozen via `no_grad`) | Per batch / inner epoch | Bounds importance-sampling step size; PPO clips *favorable* drift (zero grad) while leaving *unfavorable* drift unclipped. |

---

## Key Equations & Frontier RLVR Reference

| Concept | Formula / Concrete Fact | Lecture |
|---|---|---|
| Bradley–Terry RM loss | $\mathcal{L}_{\mathrm{RM}} = -\mathbb{E}[\log\sigma(r_\phi(x, y_w) - r_\phi(x, y_l))]$ | [L15](../lectures/15-alignment-sft-rlhf.md) |
| DPO loss & gradient | $\mathcal{L}_{\mathrm{DPO}} = -\mathbb{E}[\log\sigma(\hat{r}_\theta(x,y_w) - \hat{r}_\theta(x,y_l))]$, $\hat{r}_\theta = \beta\log(\pi_\theta/\pi_{\mathrm{ref}})$; grad weight $\sigma(\hat{r}_l - \hat{r}_w)$ has **no extra $\beta$** inside $\sigma$; init loss $= \ln 2 \approx 0.6931$ | [L15](../lectures/15-alignment-sft-rlhf.md) |
| GRPO advantage & Dr. GRPO / RLOO | GRPO: $\hat{A}_i = (R_i - \bar{R})/(s_R + \delta)$ (`1e-4` L16 / `1e-5` L17), token-normalized by $1/\lvert y_i\rvert$. Centered mean obeys **$R_i - \bar{R} = \frac{G-1}{G}\hat{A}_i^{\mathrm{RLOO}}$**; Dr. GRPO drops $1/s_R$ (difficulty bias) and replaces $1/\lvert y_i\rvert$ (length bias) with constant $C$. | [L16](../lectures/16-alignment-rlvr.md), [Extra](../lectures/20-policy-gradients-2025.md) |
| Optimal baseline vs. $V(s)$ | $b^*(s) = \frac{\mathbb{E}[\lVert\nabla_\theta\log\pi_\theta\rVert^2 R \mid s]}{\mathbb{E}[\lVert\nabla_\theta\log\pi_\theta\rVert^2 \mid s]}$; heuristic $b(s) = V(s) = \mathbb{E}[R \mid s]$ is unbiased but equals $b^*(s)$ only if $\lVert\nabla\log\pi\rVert^2 \perp R \mid s$. | [Extra](../lectures/20-policy-gradients-2025.md) |
| Schulman $k_3$ KL estimator | $(r - 1) - \log r \ge 0$ with $r = \pi_{\mathrm{ref}}/\pi_\theta$, evaluated **per token** & summed (unbiased, low-variance; differentiating at fixed $y\sim\pi_\theta$ gives $\nabla_\theta D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \,\Vert\, \pi_\theta)$). DeepSeekMath uses $\beta = 0.04$. | [L16](../lectures/16-alignment-rlvr.md), [Extra](../lectures/20-policy-gradients-2025.md) |
| DeepSeek-R1 | R1-Zero: pure GRPO on V3 base (S2026 caveat: length growth partly GRPO bias, "aha" already in V3). R1: cold-start SFT → RL + lang consistency → Stage 2 SFT (`600k` reasoning + `200k` non-reasoning) → final RL. AIME'24 `79.8` (o1 `79.2`), GPQA `71.5` (o1 `75.7`). PRMs & MCTS failed. | [L16](../lectures/16-alignment-rlvr.md) |
| Kimi k1.5 & Qwen3 | **Kimi k1.5:** squared-loss baselined PG (no std/length norm), drops items guessed without CoT in 8 tries, `800k` CoT RM, late length reward $\lambda \in [-0.5, 0.5]$ ($\min(0,\lambda)$ if wrong). **Qwen3:** only `3,995` RL pairs (235B-A22B AIME'24 `70.1 → 85.1` in 170 steps); `/think`–`/no_think` fusion with small math alignment tax (`32B`: `83.8 → 81.9 → 81.4`). | [L16](../lectures/16-alignment-rlvr.md) |

---

## Five Core Principles to Remember

1. **Pretraining supplies capability; post-training steers it.** SFT extracts latent modes and can *induce* hallucination on unknown tail facts. RL surpasses demonstrators where verification is easier than generation (generator–validator gap).
2. **Data, filtering, and difficulty dominate optimizer tweaks.** Annotation demographics, length/formatting confounders (humans pick longer ~62%, GPT judges ~64% in AlpacaFarm), and difficulty curricula (Kimi k1.5 best-of-8 filtering; Qwen3 `3,995` RL pairs) drive outcomes.
3. **Baseline and normalization choices are not neutral.** Mean subtraction $R_i - \bar{R} = \frac{G-1}{G}\hat{A}_i^{\mathrm{RLOO}}$ is unbiased; dividing by $s_R$ biases toward extreme easy/hard prompts, and $1/\lvert y_i\rvert$ dilutes negative penalties on long wrong answers while rewarding shorter right answers (Dr. GRPO).
4. **Verifier ≠ oracle.** RLVR pushes far past learned-RM Goodhart limits, yet S2026 Qwen3-Coder-Next proves agents will exploit Git history and Lean proof-checker edge cases unless environments are strictly isolated.
5. **Implementation bugs silently break RL.** Freeze `old_log_probs` / `ref_log_probs` under `torch.no_grad()` (else $\rho$ gradients cancel to `0` at $\pi_\theta = \pi_{\text{old}}$), mask prompt & padding tokens, verify initial DPO loss $= \ln(2) \approx 0.6931$, and monitor **reward** rather than loss curves.

---

## Spring 2025 → Spring 2026 Delta & Official Errata

- **L15:** Added agentic SFT traces (Nemotron), decay-phase data-mixture ablation lab, and specialist annotator pyramid (`>$100` domain experts).
- **L16:** Added **Qwen3-Coder-Next** (`~600B` mid-training tokens, `~800k` SWE-bench tasks, 4 domain experts distilled into 1 model, 3B-active reaching **`~70.6%` SWE-bench**) and explicitly reframed verifiers as attack surfaces (Git-history & Lean exploits); noted DPO can also be iterated online.
- **L17:** Spring 2026 replaced the Policy Gradients walkthrough with **Multimodal Models** (CLIP, SigLIP, LLaVA, LLaVA-OneVision, Qwen-VL/2-VL/3-VL, Chameleon).
- **Errata in S2025 `lecture_17.py` ([Extra §9](../lectures/20-policy-gradients-2025.md#9-errata-in-the-official-materials)):** `:97–100` labels `torch.std` (`5.323 → 1.155`) as variance (actual variances `28.333 → 1.333`); `:102` omits `log` in $b^*(s)$; `:411–412` docstring lists 4-D `[batch trial pos vocab]` instead of 3-D `[batch trial pos]`; `:555` attributes Dr. GRPO's length bias to std normalization (std causes *difficulty* bias; $1/\lvert y_i\rvert$ causes *length* bias).

## Related Assignment & Cross-Unit Connections

- **[Assignment 5: Alignment and Reasoning RL](../assignments.md)** — Implement SFT + DPO (dual models, completion-only log-probs, $\ln(2)$ init check, $\beta \in [0.1, 0.5]$ tuning) and reasoning RL / GRPO on math problems.
- **From Unit 1 (Basics):** [L02](../lectures/02-pytorch-resource-accounting.md) frames memory accounting for 4 models in PPO vs. 2 in DPO and `torch.no_grad()` rollout freezing.
- **From Unit 2 (Systems):** [L08](../lectures/08-parallelism-at-scale.md) underpins distributed RL training; [L10](../lectures/10-inference.md) explains why decode-bound rollouts and long-CoT stragglers dominate RLVR wall-clock time.
- **From Unit 4 (Evaluation & Data):** [L12](../lectures/12-evaluation.md) supplies preference/verifiable evals (and length/sycophancy caveats); [L13](../lectures/13-data-curation.md) and [L14](../lectures/14-data-processing.md) supply instruction/chat corpora and synthetic reasoning/SWE trajectories.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).
