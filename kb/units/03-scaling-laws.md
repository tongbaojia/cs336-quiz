# Unit 3: Scaling Laws

Unit 3 turns the irreversible, multi-million-dollar decision of *how to train a frontier language model* into an empirical engineering discipline. It spans two slide-based lectures and one hands-on replication assignment:

- **[Lecture 9: Scaling Laws — Basics](../lectures/09-scaling-laws-basics.md)** — Power laws, historical roots, data composition/repetition, the Kaplan $\to$ Chinchilla correction, and the three Chinchilla estimation methods.
- **[Lecture 11: Scaling Laws — Details & Practice](../lectures/11-scaling-laws-details.md)** — Real-world scaling recipes (Cerebras-GPT, MiniCPM, DeepSeek, Llama 3, Hunyuan-Large, MiniMax-01), $\mu$P hyperparameter transfer, WSD schedules, data-constrained scaling, inference-aware over-training, and (S2026) Muon/StepFun optimizer scaling.
- **Hands-on:** **[Assignment 3: Scaling](../assignments.md)** — Small-scale Chinchilla Method 2 (IsoFLOP) replication.

*(Note: Lecture 10: Inference sits chronologically between L09 and L11 in the syllabus, and is indexed under [Unit 2: Systems](../units/02-systems.md). Its economic takeaway — lifetime serving compute dominates one-time training — directly motivates Unit 3's over-training paradigm.)*

---

## Core Mental Model: From Small Runs to Big Decisions

1. **Predictability:** Loss follows a power law with an irreducible floor: $L(X) = L_\infty + (X_0/X)^\alpha$. Always fit $L_\infty$ and check log–log linearity across multiple decades of scale.
2. **Compute allocation ($C \approx 6ND$):** Fix a compute budget $C$ and sweep $N$ (with $D = C/6N$) to locate the U-shaped minimum (**IsoFLOP / Method 2**). Equal exponents $a \approx b \approx 0.5$ yield Chinchilla's scale-invariant training optimum of $D^* \approx 20N^*$.
3. **Hyperparameter transfer ($\mu$P vs. empirical fitting):** Either enforce width-invariant optimal LR via $\mu$P (init std $\Theta(\frac{1}{\sqrt{n_{l-1}}}\min(1, \sqrt{n_l/n_{l-1}}))$, Adam LR $\Theta(1/n_{l-1})$) or fit $B^*(C), \eta^*(C)$ directly on small grids.
4. **Affordable sweeps (WSD):** Replace horizon-locked cosine runs with warmup–stable–decay so one stable backbone spawns many decayed scaling points.
5. **Production reality:** Chinchilla ignores **repetition** (swap in effective data $D'$ past ~4 epochs), **downstream metrics** (which need not track perplexity), and **inference cost** ($C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$ pushes production models like Llama 3 8B to **1,875 tokens/param**).

---

## Quick Comparison Matrix

| Question | Answer / Rule | Lecture |
|---|---|---|
| Why did Kaplan (2020) and Chinchilla (2022) disagree? | LR schedule truncation (S2025) + parameter counting, warmup, fixed batch size (Porian et al. 2024, S2026) | [L09](../lectures/09-scaling-laws-basics.md) |
| Most robust Chinchilla fitting method? | **Method 2: IsoFLOP profiles** (Method 3 parametric fits are numerically fragile; Besiroglu et al. 2024) | [L09](../lectures/09-scaling-laws-basics.md) |
| How to avoid $O(n^2)$ sweep cost? | **WSD schedule** — branch short (~10%) decay tails from one stable-phase trunk | [L11](../lectures/11-scaling-laws-details.md) |
| When does $\mu$P break? | **RMSNorm learnable gains**, **sign-based optimizers (Lion)**, and **strong weight decay (0.1)** | [L11](../lectures/11-scaling-laws-details.md) |
| When does repetition stop paying off? | ~4 epochs $\approx$ fresh tokens; saturates at $D' \le U_D(1 + R_D^*)$ with $R_D^* \approx 15$ | [L11](../lectures/11-scaling-laws-details.md) |
| Train-optimal vs. deployment-optimal? | Train-optimal $\approx 20\text{:}1$; deployment-optimal over-trains smaller models (e.g., Llama 3 70B: 215:1, Llama 3 8B: 1,875:1) | [L09](../lectures/09-scaling-laws-basics.md), [L10](../lectures/10-inference.md), [L11](../lectures/11-scaling-laws-details.md) |

---

## Cross-Unit Connections

- **From Unit 1 (Basics):** [L02](../lectures/02-pytorch-resource-accounting.md) establishes $C \approx 6ND$ and parameter counting; [L03](../lectures/03-architectures-hyperparameters.md) covers architecture and LR schedules; [L04](../lectures/04-mixture-of-experts.md) decouples total vs. active parameters (key for Hunyuan-Large's 96:1 active ratio and Kimi K2's $s=48$).
- **To Unit 2 (Systems):** [L10](../lectures/10-inference.md) (and S2026 guest [L18](../lectures/18-guest-dan-fu-inference-2026.md)) quantifies why inference is memory-bound and dominates lifetime cost, motivating over-training in [L11](../lectures/11-scaling-laws-details.md).
- **To Unit 4 (Data):** [L12](../lectures/12-evaluation.md) explains why perplexity/BPB tracks scaling more smoothly than accuracy; data composition shifts scaling-law intercepts and repetition saturates $D'$ — motivating adaptive, scale-aware filtering in [L13](../lectures/13-data-curation.md) and [L14](../lectures/14-data-processing.md).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Assignments](../assignments.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).
