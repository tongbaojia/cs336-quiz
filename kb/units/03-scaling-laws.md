# Unit 3: Scaling Laws — Synthesis (Lectures 09 & 11)

Unit 3 turns the irreversible, multi-million-dollar allocation of frontier training compute into an empirical engineering discipline. It spans two slide-based lectures and one hands-on replication assignment:

- **[Lecture 09: Scaling Laws — Basics](../lectures/09-scaling-laws-basics.md)** — Power laws with irreducible floors, historical lineage (Cortes 1993 → Hestness 2017), data composition/repetition, the Kaplan $\to$ Chinchilla correction (and Porian et al. 2024), critical batch size, and Chinchilla's three fitting methods.
- **[Lecture 11: Scaling Laws — Details & Practice](../lectures/11-scaling-laws-details.md)** — Production scaling recipes (Cerebras-GPT, MiniCPM, DeepSeek, Llama 3, Hunyuan-Large, MiniMax-01), $\mu$P hyperparameter transfer, WSD schedules, data-constrained repetition, inference-aware over-training, and (S2026) Muon/StepFun optimizer and HP scaling.
- **Hands-on:** **[Assignment 3: Scaling](../assignments.md)** — Small-scale Chinchilla Method 2 (IsoFLOP) replication via a training API.

*(Note: [Lecture 10: Inference](../lectures/10-inference.md) sits chronologically between L09 and L11 and is indexed under [Unit 2: Systems](02-systems.md). Its economic takeaway—lifetime serving compute exceeds one-time training—directly motivates Unit 3's over-training paradigm.)*

---

## Core Mental Model: From Small Runs to Big Decisions

1. **Predictability with an irreducible floor:** Loss follows $L(X) = L_\infty + (X_0/X)^\alpha$. Always fit $L_\infty$ (omitting it biases the local log–log slope $-\alpha(L - L_\infty)/L$), exclude embedding parameters from $L(N)$ when comparing dense blocks, and validate on held-out scale across multiple decades.
2. **Compute allocation ($C \approx 6ND$):** Fix several compute budgets $C_k$ and sweep $N$ (with $D = C_k/6N$) to fit the U-shaped minimum (**IsoFLOP / Method 2**). Under $L(N,D) = E + AN^{-\alpha} + BD^{-\beta}$, optimal exponents satisfy $a = \beta/(\alpha+\beta)$ and $b = \alpha/(\alpha+\beta)$; $a \approx b \approx 0.5$ yields Chinchilla's scale-invariant training optimum of $D^* \approx 20N^*$.
3. **Hyperparameter transfer ($\mu$P vs. empirical fitting):** Either enforce width-invariant base LR via $\mu$P (init std $\Theta(\frac{1}{\sqrt{n_{l-1}}}\min(1, \sqrt{n_l/n_{l-1}}))$, SGD LR $\Theta(n_l/n_{l-1})$, Adam LR $\Theta(1/n_{l-1})$—stabilizing base LR, *not* critical batch size $B_{\text{crit}}$) or fit $B^*(C), \eta^*(C)$ empirically on small grids (DeepSeek LLM, StepFun Step Law).
4. **Affordable sweeps (WSD):** Replace horizon-locked cosine runs with warmup–stable–decay so one stable trunk branches short (~10%) decay tails at multiple token budgets—cutting sweep compute from $O(n^2)$ toward $O(n)$ and providing a natural high-quality annealing slot.
5. **Production reality:** Standard Chinchilla assumes single-epoch fresh data, perplexity loss, and zero serving cost. Real deployments account for **repetition saturation** ($D'$ past ~4 epochs), **downstream metric divergence** (Tay et al. 2023), and **lifetime inference cost** ($C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$), driving models like Llama 3 8B to **1,875 tokens/param**.

---

## Quick Comparison & Equations Matrix

| Question / Law | Formula, Value, or Rule | Lecture |
|---|---|---|
| Why did Kaplan (2020) ($a \approx 0.73$) and Chinchilla (2022) ($a \approx 0.50$) disagree? | **Porian et al. (2024):** LR decay moves $a$ only `0.602 → 0.571`; the real causes were excluding output/embedding layers from FLOPs (`0.835 → 0.706`), overlong fixed warmup at small scale, and fixed batch/LR across sizes (fixing all three gives $a \approx 0.497$ even without decay). **Pearce & Song (2024):** total params give $a = 0.51$ vs. non-embedding $0.78$. | [L09](../lectures/09-scaling-laws-basics.md) |
| Most robust Chinchilla fitting method? | **Method 2: IsoFLOP profiles** ($a=0.49, b=0.51$). Method 3 parametric fits are numerically fragile: Besiroglu et al. (2024) showed Chinchilla's published fit ($a \approx 0.45$) stopped early on averaged Huber loss; refitting gives $\alpha \approx 0.35, \beta \approx 0.37 \implies a \approx 0.51, b \approx 0.49$. | [L09](../lectures/09-scaling-laws-basics.md) |
| Critical batch size (McCandlish 2018) | $(S/S_{\min}-1)(E/E_{\min}-1)=1$, $B_{\text{crit}} = E_{\min}/S_{\min} \approx \mathrm{tr}(\mathrm{Cov}[g])/\lVert\mathbb{E}[g]\rVert_2^2$; $B_{\text{crit}}$ **grows** as target loss falls. | [L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md) |
| Empirical HP laws (DeepSeek / StepFun) | DeepSeek: $\eta_{\text{opt}} = 0.3118\,C^{-0.1250}$, $B_{\text{opt}} = 0.2920\,C^{0.3271}$. S2026 Step Law: $B^*(D) = 0.58\,D^{0.571}$, $\eta^*(N,D) = 1.79\,N^{-0.713}D^{0.307}$ (positive $D$ exponent holds along optimal $B^*(D)$). | [L11](../lectures/11-scaling-laws-details.md) |
| When does $\mu$P break? (Lingle 2024) | **RMSNorm learnable gains**, **sign-based optimizers** (Lion failed single-seed transfer; 3-seed avg recovered it), and **strong decoupled weight decay (`0.1`)** ("maybe the only significant $\mu$P failure"). | [L11](../lectures/11-scaling-laws-details.md) |
| Data-constrained repetition (Muennighoff 2023) | $D' = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})$, $R_D^* \approx 15.4$ (ceiling $\approx 16.4\,U_D$). ~4 epochs (`3.73 U_D`, 93%) $\approx$ fresh; by 40 epochs marginal value drops to ~8%. | [L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md) |
| Train-optimal vs. deployment-optimal $D/N$ | Even train-optimal ratios vary: Chinchilla `20:1`, Llama 3 IsoFLOP `39:1`, Hunyuan-Large MoE `96:1` (active), MiniCPM `192:1`. Deployment over-training ($C_{\text{total}} = 6ND + 2ND_{\text{inf}}$, Sardana & Frankle 2023): Mistral 7B `110:1`, Llama 3 70B `~214–215:1`, Llama 3 8B `1,875:1`. | [L09](../lectures/09-scaling-laws-basics.md), [L10](../lectures/10-inference.md), [L11](../lectures/11-scaling-laws-details.md) |

---

## Spring 2025 → Spring 2026 Unit Evolution *(see [Editions 2025 vs 2026](../editions-2025-vs-2026.md))*

- **L09:** Updated motivating cluster (`10,000 H100s` → `10,000 B200s` for a month); adopted **Porian et al. (2024)** (`0.835 → 0.497`) and **Pearce & Song (2024)** (`0.51` total vs. `0.78` non-embedding) on Kaplan vs. Chinchilla; contrasted **Data Mixing Laws** (Ye et al. 2024) with **DataDecide** (Magnusson et al. 2025); added **Kim et al.** (*Pre-training under infinite compute*), **Goyal et al. (2024)** adaptive filtering, and **MoE IsoFLOPs** (Abnar et al. 2025).
- **L11:** Added **Muon** optimizer scaling (momentum orthogonalization $B_t = USV^\top \mapsto UV^\top$ via ~5 Newton–Schulz iterations on 2-D hidden weights, compared against Shampoo/SOAP/AdamW across both $C$ and $D/N$; Wen et al. show speedup decays ~1.4× at 130M → ~1.1× at 1.2B), **Kimi K2** MoE sparsity ($s = E/k = 48$, 8/384 active) + MuonClip, **StepFun Step Law** ($B^*(D)=0.58\,D^{0.571}$, $\eta^*(N,D)=1.79\,N^{-0.713}D^{0.307}$), and the **Marin/Delphi** ($10^{23}$-FLOP Cautious AdamC → AdamH) sudden blow-up warning; noted the lack of a unified pretrain+SFT+RLVR scaling law.

---

## Cross-Unit Connections

- **From Unit 1 (Basics):** [L02](../lectures/02-pytorch-resource-accounting.md) establishes $C \approx 6ND$ and parameter counting; [L03](../lectures/03-architectures-hyperparameters.md) covers architecture ratios and LR schedules; [L04](../lectures/04-attention-alternatives-moe.md) decouples total vs. active parameters (key for Hunyuan-Large's `96:1` active ratio and Kimi K2's $s=48$).
- **To Unit 2 (Systems):** [L10](../lectures/10-inference.md) (and S2026 guest [L18](../lectures/18-guest-dan-fu-inference-2026.md), which adds recurrence $T$ as a third scaling axis in Parcae) quantifies why memory-bound inference dominates lifetime cost and drives over-training in [L11](../lectures/11-scaling-laws-details.md).
- **To Unit 4 (Data):** [L12](../lectures/12-evaluation.md) explains why perplexity/BPB tracks scaling more smoothly than downstream accuracy; data composition shifts scaling-law intercepts and repetition saturates $D'$—motivating scale-aware filtering, RegMix, and simulated epoching in [L13](../lectures/13-data-curation.md) and [L14](../lectures/14-data-processing.md).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Assignments](../assignments.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).
