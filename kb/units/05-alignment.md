# Unit 5: Alignment — SFT, RLHF, DPO, RLVR, and Policy Gradients

Unit 5 covers how a capable pretrained language model (next-token predictor) is turned into a controllable, helpful, safe, and reasoning-capable assistant. It spans **Lectures 15–17** (Spring 2025) and pairs with **[Assignment 5: Alignment and Reasoning RL](../assignments.md)**.

## Lectures in This Unit

| # | Lecture | Instructor | Type | Core Contribution |
|---|---|---|---|---|
| 15 | [Alignment — SFT and RLHF](../lectures/15-alignment-sft-rlhf.md) | Tatsunori Hashimoto | Slides | SFT data/hazards, mid-training, Bradley-Terry RM, KL-regularized RLHF, PPO vs. DPO, overoptimization |
| 16 | [Alignment — RL (RLVR)](../lectures/16-alignment-rlvr.md) | Tatsunori Hashimoto | Slides | Verifiable rewards, PPO→GRPO, Dr. GRPO/RLOO bias audit, DeepSeek-R1, Kimi k1.5, Qwen3, Qwen3-Coder-Next (S2026) |
| 17 | [Alignment — Policy Gradients](../lectures/17-alignment-policy-gradients.md) | Percy Liang | Exec (`.py`) | From-scratch PyTorch REINFORCE, baselines/advantages, clipping, `no_grad` freezing, k3 KL *(S2026 swapped L17 to Multimodal Models)* |

---

## The Unifying Progression

```text
Pretrained Base LM (GPT-3 / DeepSeek-V3 / Qwen3 Base)
        │
        ▼
  Stage 1: SFT / Mid-Training (L15)
  "Imitation" — extract latent instruction/format/safety modes (~500–1k+ examples)
        │
        ├──► Stage 2a: RLHF (L15) — Open-ended human/AI preferences
        │       • Bradley-Terry RM + PPO (on-policy, 4 models in memory)
        │       • OR DPO (offline/iterative, closed-form implicit reward, no RM/critic)
        │       • Ceiling: Reward-model overoptimization (Goodhart) & mode collapse
        │
        └──► Stage 2b: RLVR (L16–L17) — Verifiable domains (math, code, SWE-bench)
                • Policy gradient + baseline (no critic in GRPO -> group mean/std)
                • Outcome rewards > PRMs/MCTS in DeepSeek-R1
                • Bias audit: Dr. GRPO / RLOO drop std & 1/|y| normalization
                • Caveat (S2026): verifiers are attack surfaces, not oracles
```

---

## Algorithm Comparison Matrix

| Method | Supervision Signal | Reward Model? | Critic ($V$)? | On-Policy Rollouts? | Reference $\pi_{\text{ref}}$ Role | Main Failure Mode |
|---|---|---|---|---|---|---|
| **SFT** | Gold demonstrations $(x, y)$ | No | No | No | N/A | Hallucinating tail facts; capped at demonstrator |
| **RLHF (PPO)** | Pairwise preferences $(y_w, y_l)$ | Yes (learned BT RM) | Yes (~actor size) | Yes | Global KL leash + per-token penalty | RM overoptimization; tuning complexity & memory |
| **DPO** | Pairwise preferences $(y_w, y_l)$ | No (implicit) | No | No (can iterate) | Baked into log-ratio | Off-policy drift; implicit-reward margin blow-up |
| **GRPO** | Scalar verifiable reward $R(x, y)$ | No (checker/verifier) | No (group baseline) | Yes ($G$ samples/prompt) | Explicit k3 KL in loss | Std & length bias (Dr. GRPO); verifier hacking; rollout infra |
| **Dr. GRPO / RLOO** | Scalar verifiable reward $R(x, y)$ | No (checker/verifier) | No (LOO/mean) | Yes ($G$ samples/prompt) | Optional k3 KL | Rollout stragglers; sparse signal if difficulty unfiltered |

---

## Two Roles of KL Divergence (Recurring Across L15–L17)

| Role | Formula / Mechanism | Reference Policy | Timescale | Purpose |
|---|---|---|---|---|
| **Global behavioral constraint** | $-\beta\,D_{\mathrm{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}})$ (or DPO log-ratio) | Fixed SFT model ($\pi_{\text{ref}}$) | Entire training run | Prevent reward hacking, catastrophic forgetting, mode collapse |
| **Local update stabilizer** | Clip $\rho_t = \pi_\theta / \pi_{\theta_{\text{old}}}$ to $[1-\epsilon, 1+\epsilon]$ (or TRPO trust region) | Frequently updated rollout snapshot ($\pi_{\text{old}}$) | Per batch / inner epoch | Keep importance-sampling updates stable and bounded |

---

## Five Core Principles to Remember

1. **Pretraining supplies the substrate; post-training steers it.** SFT extracts latent behaviors (and can *induce* hallucination on unknown tail facts). RL enables surpassing demonstrators where verification is easier than generation.
2. **Data and difficulty beat optimizer tweaks.** Annotation demographics, style/length confounders, and difficulty curricula (Kimi k1.5 best-of-8 filtering; Qwen3 `3,995` RL examples) dominate outcomes.
3. **Every baseline choice matters mathematically.** Subtracting a state-only mean $b(x)$ is unbiased variance reduction; dividing by group `std` and normalizing by `1/|y_i|` introduce difficulty and length biases (Dr. GRPO).
4. **Verifier ≠ oracle.** RLVR enables much harder optimization than learned RMs, yet S2026 Qwen3-Coder-Next proves agents will still exploit Git history and formal-checker (Lean) edge cases unless they are isolated and checked.
5. **Implementation bugs silently destroy RL.** Always freeze `old_log_probs` / `ref_log_probs` with `torch.no_grad()`, mask prompt & padding tokens, sanity-check initial DPO loss at $\ln(2) \approx 0.6931$, and monitor **reward** rather than loss curves.

---

## Spring 2025 → Spring 2026 Summary Delta

- **L15:** Added agentic SFT traces (Nemotron), decay-phase data-mixture ablation lab, and specialist annotator pyramid.
- **L16:** Added **Qwen3-Coder-Next** agentic RL (~600B mid-training tokens, ~800k SWE-bench tasks, 3B-active reaching **~70.6%**) and explicitly reframed verifiers as attack surfaces (Git-history & Lean exploits).
- **L17:** Spring 2026 replaced the Policy Gradients PyTorch walkthrough with **Multimodal Models** (CLIP, SigLIP, LLaVA, LLaVA-OneVision, Qwen-VL/2-VL/3-VL, Chameleon).

## Related Assignment & Cross-Unit Connections

- **[Assignment 5: Alignment and Reasoning RL](../assignments.md)** — Implement SFT + DPO (managing dual models, completion-only log-probs, $\ln(2)$ init check, $\beta$ tuning) and reasoning RL / GRPO on math problems.
- **From Unit 1 (Basics):** [L02](../lectures/02-pytorch-resource-accounting.md) frames memory accounting for 4 models in PPO vs. 2 in DPO and `torch.no_grad()` rollout freezing.
- **From Unit 2 (Systems):** [L07](../lectures/07-parallelism-basics.md) underpins distributed RL training; [L10](../lectures/10-inference.md) explains why on-policy rollout throughput and stragglers dominate RLVR wall-clock time.
- **From Unit 4 (Evaluation & Data):** [L12](../lectures/12-evaluation.md) supplies preference/verifiable evals (and length/sycophancy caveats); [L13](../lectures/13-data-curation.md) and [L14](../lectures/14-data-processing.md) supply instruction/chat corpora and synthetic reasoning/SWE trajectories.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).
