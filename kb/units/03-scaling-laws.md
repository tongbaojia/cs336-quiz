# Unit 3: Scaling Laws — Synthesis (Lectures 09 & 11)

Unit 3 turns multi-million-dollar training-budget decisions into empirical engineering: using cheap small runs to predict the optimal model size, token count, batch size, learning rate, and optimizer before launching a frontier run.

- **[Lecture 09: Scaling Laws — Basics](../lectures/09-scaling-laws-basics.md)** — Power laws with irreducible floors, Kaplan → Chinchilla (and why Porian et al. 2024 resolved the discrepancy), critical batch size, data repetition, and Chinchilla's three fitting methods.
- **[Lecture 11: Scaling Laws — Details & Practice](../lectures/11-scaling-laws-details.md)** — Production recipes (Cerebras-GPT, MiniCPM, DeepSeek, Llama 3, Hunyuan-Large, Kimi K2), $\mu$P transfer vs. empirical HP laws (Step Law), WSD schedules, Muon vs. AdamW, data-constrained scaling, and inference-aware over-training.
- **Hands-on:** **[Assignment 3: Scaling](../assignments.md)** — Small-scale IsoFLOP replication using live training jobs (2026: 12 B200-hours to experiment toward a 48-hour target run).

*(Note: [Lecture 10: Inference](../lectures/10-inference.md) sits chronologically between L09 and L11 and is indexed under [Unit 2: Systems](02-systems.md). Its takeaway—lifetime serving compute outweighs one-time training—drives Unit 3's over-training paradigm.)*

---

## Core Mental Model: What Works Today & Why Older Methods Gave Way

1. **Power laws with a floor ([L09](../lectures/09-scaling-laws-basics.md)):** Loss follows $L(X) = L_\infty + (X_0/X)^\alpha$. Dropping the irreducible floor $L_\infty$ biases log–log slopes, and comparing dense blocks cleanly requires consistent parameter accounting (including embeddings/output layers in FLOPs).
2. **How to split compute between $N$ and $D$ ([L09](../lectures/09-scaling-laws-basics.md)):** Under $C \approx 6ND$ and $L(N,D) = E + AN^{-\alpha} + BD^{-\beta}$, optimal exponents satisfy $a = \beta/(\alpha+\beta)$ and $b = \alpha/(\alpha+\beta)$.
   - *Why Kaplan (2020, $a \approx 0.73$) disagreed with Chinchilla (2022, $a \approx 0.50$):* **Porian et al. (2024)** (up to $5.88\times 10^{23}$ FLOPs) showed cosine LR decay was only a small factor (`0.602 → 0.571`). The real confounders were excluding embedding/output layers from FLOPs (`0.835 → 0.706`), overlong fixed warmup at small scale, and fixed batch/LR across model sizes—fixing all three gives $a \approx 0.497$ even without decay. **Pearce & Song (2024)** likewise found $a = 0.51$ on total parameters vs. $0.78$ on non-embedding parameters.
   - *Which fitting method wins today:* **Method 2 (IsoFLOP profiles)**—fix several compute budgets $C_k$, sweep $N$ (with $D = C_k/6N$), and fit the U-shaped minimums—is the standard choice. Method 3 (joint parametric fit) is numerically fragile: Besiroglu et al. (2024) showed Chinchilla's published Method-3 misfit (~70 tok/param instead of ~20) came mostly from rounding $\beta$ (`0.2849 → 0.28`) alongside early-stopped Huber optimization.
3. **Affordable sweeps via WSD ([L11](../lectures/11-scaling-laws-details.md)):** Standard cosine decay locks each run to one token horizon, forcing $O(n^2)$ sweep compute. **Warmup–Stable–Decay (WSD)** keeps one long constant-LR trunk and branches short (~10%) decay tails (exponential in MiniCPM, cosine in Kimi K2) at multiple checkpoints—cutting sweep cost toward $O(n)$ and giving a natural high-quality mid-training/annealing slot. Cheaper sweeps do not make it the better final schedule: Kimi K3 and GLM-4.5 both train with cosine, and K3 reports cosine winning once each schedule's LR is tuned separately.
4. **Hyperparameter transfer: $\mu$P vs. Empirical Laws ([L11](../lectures/11-scaling-laws-details.md)):**
   - **$\mu$P** (Yang et al. 2022; spectral view Yang, Simon, Bernstein 2023) rescales init std and layerwise LRs with width so base LR transfers zero-shot from a small proxy (e.g., Cerebras-GPT `111M–2.7B`). It does *not* transfer critical batch size $B_{\text{crit}}$, and Lingle (2024) flagged caveats: RMSNorm learnable gains and single-seed Lion failed transfer, and strong decoupled weight decay (`0.1`) shifted the smallest proxy's optimum.
   - **Empirical HP laws** (DeepSeek LLM; StepFun **Step Law**) fit $B^*$ and $\eta^*$ directly across small grids—costlier to fit upfront, but immune to architectural edge cases that disturb $\mu$P.
5. **Optimizers beyond AdamW ([L11](../lectures/11-scaling-laws-details.md)):** **Muon** orthogonalizes 2-D momentum matrices ($B_t = USV^\top \mapsto UV^\top$) via ~5 Newton–Schulz iterations (keeping AdamW for 1-D/embedding/output weights) and scaled to frontier size in **Kimi K2** (with MuonClip). Keep expectations grounded: Wen et al. (2025) benchmarked 11 optimizers (including AdamW) and found Muon/SOAP's gain shrinks with scale (~1.4× at 130M down to ~1.1× at 1.2B, where tuned NAdamW matches them), and Marin/Delphi's $10^{23}$-FLOP Cautious AdamC blow-up warns that small-scale optimizer wins can fail suddenly at scale.
6. **Production reality: repetition & over-training ([L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md)):** Chinchilla's `20:1` assumes single-epoch fresh data, perplexity loss, and zero inference cost. In practice:
   - **Data repetition** (Muennighoff et al. 2023): up to **~4 epochs** is nearly as good as fresh data (`93%` effective); by **~40 epochs**, extra passes add almost nothing (ceiling $\approx 16.4\,U_D$).
   - **Downstream metrics** can diverge from pretraining perplexity (**Tay et al. 2021**, *Scale Efficiently*).
   - **Serving economics** ($C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$, Sardana & Frankle 2023) push deployment models far smaller and more over-trained than `20:1` (Llama 3 70B at `214:1`, Llama 3 8B at `1,875:1`).

---

## Quick Comparison & Equations Matrix

| Question / Law | Formula, Value, or Rule | Lecture |
|---|---|---|
| Kaplan vs. Chinchilla resolution | **Porian et al. (2024)** (`5.88e23` FLOPs): embedding/output FLOPs `0.835 → 0.706`; LR decay `0.602 → 0.571`; fixing all three confounders gives $a \approx 0.497$. **Pearce & Song (2024):** $a = 0.51$ total vs. $0.78$ non-embedding. | [L09](../lectures/09-scaling-laws-basics.md) |
| Best fitting method | **IsoFLOP (Method 2)** ($a=0.49, b=0.51$). Method 3 refit (Besiroglu et al. 2024): $\alpha \approx 0.35, \beta \approx 0.37 \implies a \approx 0.51, b \approx 0.49$ (~20 tok/param vs. ~70 from rounded $\beta$). | [L09](../lectures/09-scaling-laws-basics.md) |
| Critical batch size | McCandlish (2018): $(S/S_{\min}-1)(E/E_{\min}-1)=1$, $B_{\text{crit}} = E_{\min}/S_{\min}$ (grows as loss falls); power-law fit $B_{\text{crit}}(L)$ is **Kaplan's**. | [L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md) |
| Empirical HP laws | DeepSeek: $\eta_{\text{opt}} = 0.3118\,C^{-0.1250}$, $B_{\text{opt}} = 0.2920\,C^{0.3271}$. Step Law: $B^*(D) = 0.58\,D^{0.571}$, $\eta^*(N,D) = 1.79\,N^{-0.713}D^{0.307}$ (along $B^*(D)$; Zhou et al. 2026 gives $D^{-0.35}$ at fixed batch size). | [L11](../lectures/11-scaling-laws-details.md) |
| $\mu$P scaling & caveats | Init std $\Theta(\frac{1}{\sqrt{n_{l-1}}}\min(1, \sqrt{n_l/n_{l-1}}))$, SGD LR $\Theta(n_l/n_{l-1})$, Adam LR $\Theta(1/n_{l-1})$. Lingle (2024): watch RMSNorm gains, single-seed Lion, and WD `0.1` shifting the smallest proxy's optimum. | [L11](../lectures/11-scaling-laws-details.md) |
| Data-constrained repetition | $D' = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})$, $R_D^* \approx 15.4$ (ceiling $\approx 16.4\,U_D$). 4 epochs $\approx 3.73\,U_D$ (`93%`); ~40 epochs add almost nothing. | [L09](../lectures/09-scaling-laws-basics.md), [L11](../lectures/11-scaling-laws-details.md) |
| Train-optimal vs. deployed $D/N$ | Train-optimal: Chinchilla `20`, Llama 3 IsoFLOP `39`, Hunyuan-Large `96` (active), MiniCPM `192`. Deployed ($6ND + 2ND_{\text{inf}}$): Llama 2 70B `29`, Mistral 7B `110`, Llama 3 70B `214` (L09 slide rounds to `215`), Llama 3 8B `1,875`. | [L09](../lectures/09-scaling-laws-basics.md), [L10](../lectures/10-inference.md), [L11](../lectures/11-scaling-laws-details.md) |

---

## Spring 2025 → Spring 2026 Unit Evolution *(see [Editions 2025 vs 2026](../editions-2025-vs-2026.md))*

- **L09:** Updated motivating cluster (`10,000 H100s` → `10,000 B200s` for a month); adopted **Porian et al. (2024)** and **Pearce & Song (2024)**; contrasted Data Mixing Laws (Ye et al. 2024) with **DataDecide** (Magnusson et al. 2025); added Kim et al. (*Pre-training under infinite compute*), Goyal et al. (2024) adaptive filtering, and **MoE IsoFLOPs** (Abnar et al. 2025).
- **L11:** Added **Muon** vs. AdamW/Shampoo/SOAP (with Wen et al. 2025 scale decay), **Kimi K2** MoE sparsity ($s = E/k = 48$, 8/384 active) + MuonClip, **StepFun Step Law**, and the **Marin/Delphi** Cautious AdamC blow-up warning; noted the lack of a unified pretrain+SFT+RLVR scaling law.

---

## Cross-Unit Connections

- **From Unit 1 (Basics):** [L02](../lectures/02-pytorch-resource-accounting.md) establishes $C \approx 6ND$; [L03](../lectures/03-architectures-hyperparameters.md) covers architecture ratios and schedules; [L04](../lectures/04-attention-alternatives-moe.md) decouples total vs. active parameters.
- **To Unit 2 (Systems):** [L10](../lectures/10-inference.md) (and [L18](../lectures/18-guest-dan-fu-inference-2026.md), which adds recurrence $T$ in Parcae) shows why serving dominates lifetime compute and drives over-training.
- **To Unit 4 (Data):** [L12](../lectures/12-evaluation.md) explains why perplexity/BPB scales smoothly; data mixing and repetition ceilings motivate scale-aware filtering, RegMix, and simulated epoching in [L13](../lectures/13-data-curation.md) and [L14](../lectures/14-data-processing.md).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [Assignments](../assignments.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).
