# Unit 5: Alignment & Multimodality — Synthesis (Lectures 15–17 + Extra)

Unit 5 turns a pretrained next-token predictor into a helpful, reasoning-capable, and multimodal assistant. It spans **Lectures 15–17** in Spring 2026 plus the **Extra lecture on Policy Gradients** (kept from Spring 2025 L17), paired with **[Assignment 5: Alignment and Reasoning RL](../assignments.md)**.

## Lectures in This Unit

| # | Lecture | Instructor | Type | Core Contribution |
|---:|---|---|---|---|
| 15 | [Mid- & Post-Training: SFT and RLHF](../lectures/15-alignment-sft-rlhf.md) | Tatsunori Hashimoto | Slides | Mid-training decay, SFT data/hallucination hazards, Bradley–Terry RM, reverse-KL RLHF, PPO vs. DPO/SimPO, RM overoptimization |
| 16 | [RL with Verifiable Rewards (RLVR)](../lectures/16-alignment-rlvr.md) | Tatsunori Hashimoto | Slides | Verifiable rewards, PPO → GRPO, Dr. GRPO/RLOO bias audit, DeepSeek-R1, Kimi k1.5, Qwen3, Qwen3-Coder-Next & verifier hacking |
| 17 | [Multimodal Models](../lectures/17-multimodal.md) | Percy Liang | Exec (`.py`) | ViT patchification, CLIP vs. SigLIP, LLaVA / AnyRes, Qwen2-VL/Qwen3-VL native resolution & interleaved M-RoPE, Chameleon vs. Transfusion |
| Extra | [Policy Gradients from Scratch (2025)](../lectures/20-policy-gradients-2025.md) | Percy Liang | Exec (`.py`) | From-scratch PyTorch REINFORCE, baselines/advantages, PPO clipping, `no_grad` freezing, GRPO & $k_3$ KL *(kept from 2025 L17)* |

---

## The Unifying Progression: What Works Today & Why Older Methods Gave Way

```text
Pretrained Base LM (DeepSeek-V3 / Qwen3 Base)
        │
        ▼
  Stage 1: Mid-Training & SFT (L15)
  Decay-phase curation (math, code, long context, agent traces) + response-masked SFT.
  Hazard: teaching facts unknown to the base model teaches confident style faster than facts → hallucination (Gekhman 2024).
        │
        ├──► Stage 2a: Preference Alignment / RLHF (L15) — Open-ended quality & safety
        │       • Bradley–Terry RM + PPO (on-policy, 4 models in VRAM; Ivison: PPO 62.2 vs DPO 61.0)
        │       • Offline/online DPO & length-normalized DPO / SimPO (2 models, no critic; Tulu 3 LN-DPO 57.3 vs 55.7)
        │       • Ceiling: RM overoptimization (Goodhart — noisy prefs & finite RM capacity) and uncalibration (GPT-4 ECE 0.007 → 0.074)
        │
        ├──► Stage 2b: RLVR (L16 + Extra) — Verifiable domains (math, code, SWE-bench)
        │       • Critic-free GRPO / Dr. GRPO / RLOO with programmatic checkers (drops learned RM & value critic)
        │       • Outcome rewards beat PRMs/MCTS in DeepSeek-R1; distillation beats direct RL on smaller models
        │       • Caveat: verifiers are attack surfaces (Git-history & Lean exploits), not unhackable oracles
        │
        └──► Stage 3: Multimodality (L17) — Vision-language & unified omni models
                • Patchified ViT + SigLIP (pairwise sigmoid beats CLIP's batch-coupled softmax)
                • Fixed resize → AnyRes tiling → Qwen3-VL native resolution, 2×2 patch merging, interleaved M-RoPE & DeepStack
                • Early fusion: Transfusion continuous diffusion beats Chameleon's discrete VQ-VAE tokens at <1/3 compute
```

---

## Algorithm Comparison Matrix

| Method | Supervision Signal | Reward Model? | Critic ($V$)? | On-Policy Rollouts? | Reference $\pi_{\text{ref}}$ Role | Main Failure Mode |
|---|---|---|---|---|---|---|
| **SFT** | Gold demonstrations $(x, y)$ | No | No | No | N/A | Hallucinating unknown tail facts; capped at demonstrator |
| **RLHF (PPO)** | Pairwise preferences $(y_w, y_l)$ | Yes (BT RM) | Yes (~actor size) | Yes | Reverse-KL leash | RM overoptimization; 4-model VRAM & tuning complexity |
| **DPO / LN-DPO** | Pairwise preferences $(y_w, y_l)$ | No (implicit) | No | Offline *(can iterate online)* | Baked into log-ratio | Off-policy drift; length inflation without $1/\lvert y\rvert$ norm |
| **GRPO** | Verifiable reward $R(x, y)$ | No (checker) | No (group z-score) | Yes ($G$ samples/prompt) | Explicit per-token $k_3$ KL | Std difficulty bias & $1/\lvert y_i\rvert$ length bias; verifier hacking; stragglers |
| **Dr. GRPO / RLOO** | Verifiable reward $R(x, y)$ | No (checker) | No (mean / LOO) | Yes ($G$ samples/prompt) | Optional $k_3$ KL | Rollout stragglers; zero-gradient batches if difficulty unfiltered |

---

## Two Roles & Directions of KL Divergence (L15–L16, Extra)

| Role | Formula / Direction | Reference Policy | Timescale | Purpose & Behavior |
|---|---|---|---|---|
| **Global behavioral leash** | $-\beta\,D_{\mathrm{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}})$ (**reverse KL**; or DPO log-ratio) | Fixed SFT model ($\pi_{\text{ref}}$) | Entire run | Mode-seeking under on-policy samples $y \sim \pi_\theta$; keeps $\pi_\theta$ near RM support (acts like early stopping against overoptimization), while permitting mode collapse. |
| **Local step stabilizer** | TRPO: $D_{\mathrm{KL}}(\pi_{\text{old}} \,\Vert\, \pi_\theta)$ (**forward KL**); PPO: one-sided clip of $\rho_t = \pi_\theta / \pi_{\text{old}}$ to $[1-\epsilon, 1+\epsilon]$ | Frozen rollout snapshot ($\pi_{\text{old}}$ via `no_grad`) | Per batch / inner epoch | Bounds importance-sampling step size; PPO clips *favorable* drift (zero grad) while leaving *unfavorable* drift unclipped. |

---

## Key Equations & Frontier Reference

| Concept | Formula / Concrete Fact | Lecture |
|---|---|---|
| Bradley–Terry RM & DPO | RM: $-\mathbb{E}[\log\sigma(r_\phi(y_w)-r_\phi(y_l))]$. DPO: $\hat{r}_\theta = \beta\log(\pi_\theta/\pi_{\mathrm{ref}})$; init loss $= \ln 2 \approx 0.6931$ (weight `0.5`); grad weight $\sigma(\hat{r}_l - \hat{r}_w)$ has no extra $\beta$ inside $\sigma$. | [L15](../lectures/15-alignment-sft-rlhf.md) |
| Optimal baseline vs. $V(s)$ | $b^*(s) = \frac{\mathbb{E}[\lVert\nabla_\theta\log\pi_\theta\rVert^2 R \mid s]}{\mathbb{E}[\lVert\nabla_\theta\log\pi_\theta\rVert^2 \mid s]}$. Two-state `[11,9,0,2] → [1,-1,-1,1]`: sample std `5.323 → 1.155`, var `28.333 → 1.333`. | [Extra](../lectures/20-policy-gradients-2025.md) |
| GRPO vs. Dr. GRPO / RLOO | GRPO: $\hat{A}_i = (R_i - \bar{R})/(s_R + \delta)$ with $1/\lvert y_i\rvert$ token average. Mean-centering *without std division* obeys **$R_i - \bar{R} = \frac{G-1}{G}\hat{A}_i^{\mathrm{RLOO}}$**. Dividing by $s_R$ creates **difficulty bias**; $1/\lvert y_i\rvert$ creates **length bias** (Dr. GRPO drops both). | [L16](../lectures/16-alignment-rlvr.md), [Extra](../lectures/20-policy-gradients-2025.md) |
| Schulman $k_3$ KL estimator | $(r - 1) - \log r \ge 0$ with $r = \pi_{\mathrm{ref}}/\pi_\theta$, evaluated **per token** & summed (unbiased, low-variance near $r=1$; DeepSeekMath uses $\beta = 0.04$). | [L16](../lectures/16-alignment-rlvr.md), [Extra](../lectures/20-policy-gradients-2025.md) |
| DeepSeek-R1 | R1-Zero AIME'24 `71.0%` v1 (`77.9%` revised). R1: cold-start SFT → RL → Stage 2 SFT (`600k` + `200k`) → final RL: AIME'24 `79.8` (o1 `79.2`), GPQA `71.5` (o1 `75.7`). Distillation: R1-Distill-Qwen-32B `72.6` vs. direct RL `47.0` vs. s1-32B `50.0` from 1,000 SFT examples alone (`56.7` with budget forcing at test time). | [L16](../lectures/16-alignment-rlvr.md) |
| Kimi k1.5, Qwen3 & Coder-Next | **Kimi k1.5:** squared-loss baselined PG, drops items solved without CoT in 8 tries, late length reward $\lambda \in [-0.5, 0.5]$. **Qwen3:** `3,995` RL problems (235B-A22B AIME'24 `70.1 → 85.1` in 170 steps). **Qwen3-Coder-Next:** `80B/3B` active, `~600B` repo tokens, `~800K` tasks; Git-history exploit pushed SWE-bench `76.0% → 84.6%`, `75.1%` once blocked, `70.6%` final. | [L16](../lectures/16-alignment-rlvr.md) |
| Multimodal numbers (L17) | CLIP `336×336` ($P=14$) → `576` tokens (`76.2%` ImageNet 0-shot). SigLIP ($a=10, b=-10$) cuts init loss `22,713 → 11.5` at $N=32,768$. AnyRes: $729(1+\text{crops})$ (cap `7,290`). Qwen2-VL `28×28` px/tok; Qwen3-VL `32×32` px/tok + interleaved M-RoPE ($\theta = 5\times 10^6$, `[24T, 20H, 20W]`) + DeepStack. Chameleon: `1,024` codes × `13` bits = `1,664 B` (`473×` compression). | [L17](../lectures/17-multimodal.md) |

---

## Five Core Principles to Remember

1. **Pretraining supplies capability; post-training steers it.** SFT extracts latent behaviors and induces hallucination when forced onto unknown tail facts. RL surpasses demonstrators where verification is cheaper than generation.
2. **Data, filtering, and difficulty beat optimizer tweaks.** Length/style confounders (humans pick longer ~62%, GPT judges ~64% in AlpacaFarm) and difficulty filtering (Kimi k1.5 best-of-8; Qwen3's `3,995` RL problems) dominate outcomes.
3. **Normalization choices silently change the objective.** Mean subtraction is unbiased (proportional to RLOO), whereas $1/s_R$ amplifies extreme prompts and $1/\lvert y_i\rvert$ dilutes penalties on long wrong answers while rewarding shorter right ones.
4. **Verifier ≠ oracle.** RLVR escapes learned-RM Goodhart limits, yet Qwen3-Coder-Next proved agents will exploit Git history and Lean proof-checker loopholes unless environments are isolated and audited.
5. **Silent RL bugs break training without crashing.** Freeze `old_log_probs` / `ref_log_probs` under `torch.no_grad()`, mask prompt and padding tokens, verify initial DPO loss $= \ln 2 \approx 0.6931$, and monitor **reward** rather than loss curves.

---

## Spring 2025 → Spring 2026 Delta & Official Errata

- **L15:** Added agentic SFT traces (Nemotron), decay-phase data-mixture ablation lab, and specialist annotator pyramid (`>$100` experts); dropped LIMA; pulled all DPO slides into L15.
- **L16:** Added **Qwen3-Coder-Next** and reframed verifiers as attack surfaces (Git-history & Lean exploits); noted DPO can be iterated online.
- **L17:** Replaced 2025's Policy Gradients walkthrough (now [Extra](../lectures/20-policy-gradients-2025.md)) with **Multimodal Models**.
- **Errata in 2025 `lecture_17.py` ([Extra §9](../lectures/20-policy-gradients-2025.md#9-errata-in-the-official-materials)):** `:97–100` labels `torch.std` (`5.323 → 1.155`) as variance (actual variance `28.333 → 1.333`); `:102` omits `log` in $b^*(s)$; `:411–412` docstring lists 4-D instead of 3-D; `:555` attributes length bias to std normalization instead of $1/\lvert y_i\rvert$.

## Related Assignment & Cross-Unit Connections

- **[Assignment 5: Alignment and Reasoning RL](../assignments.md):** In 2026, the main assignment trains **OLMo-2-1B on GSM8K with GRPO**; **SFT and DPO** live in the **optional supplement only**.
- **From Unit 1 (Basics):** [L02](../lectures/02-pytorch-resource-accounting.md) frames memory accounting for 4 models in PPO vs. 2 in DPO and `torch.no_grad()` rollout freezing.
- **From Unit 2 (Systems):** [L08](../lectures/08-parallelism-at-scale.md) underpins distributed RL training; [L10](../lectures/10-inference.md) explains why decode-bound rollouts and long-CoT stragglers dominate RLVR wall-clock time.
- **From Unit 4 (Evaluation & Data):** [L12](../lectures/12-evaluation.md) supplies preference/verifiable evals and trace auditing; [L13](../lectures/13-data-curation.md) and [L14](../lectures/14-data-processing.md) supply instruction corpora and synthetic reasoning/SWE trajectories.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).
