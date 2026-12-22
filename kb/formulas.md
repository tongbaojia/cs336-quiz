# CS336 Master Formulas & Numbers Cheat Sheet

Equations, hardware constants and back-of-the-envelope rules by unit, with links to the lecture notes and errata in the official materials.

---

## Unit 1: Basics ([Overview](units/01-basics.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Course objective | $\text{accuracy} = \text{efficiency} \times \text{resources}$ | `44×` ImageNet efficiency gain | [L01](lectures/01-overview-tokenization.md) |
| Compression ratio | $\text{UTF-8 bytes} / \text{num\_tokens}$ | Byte-level = `1.0`; typical BPE ≈ `4` | [L01](lectures/01-overview-tokenization.md) |
| Tensor memory | $\text{bytes} = \text{numel} \times \text{elem\_size}$ | `fp32`=4B, `bf16/fp16`=2B, `fp8/int8`=1B, `nvfp4/fp4`=0.5B | [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md) |
| Training / Inference FLOPs | $C_{\text{train}} \approx 6ND$; $C_{\text{infer}} \approx 2N$/token | 70B × 15T = $6.30\times 10^{24}$ FLOPs → **143.93 days** on 1024 H100s @ MFU 0.5 | [L02](lectures/02-pytorch-resource-accounting.md) |
| AdamW static memory | **16 B/param** (S2025) vs **12 B/param** (S2026) | `16 B`: 4p+4g+4m+4v (or 2p+2g+4master+4m+4v); `12 B`: 2p+2g+4master+2m+2v. On 8×H100 (640 GB): `40B` (`16 B`) vs `53.3B` (`12 B`) | [L02](lectures/02-pytorch-resource-accounting.md), [L07](lectures/07-parallelism-basics.md) |
| H100 SXM BF16 dense ridge | $I_{\text{ridge}} = P_{\max} / B$ | `989.5 / 3.35 = 295.37 FLOP/B` (L02) · `989 / 3.35 = 295.22 FLOP/B` (L10) | [L02](lectures/02-pytorch-resource-accounting.md), [L10](lectures/10-inference.md) |
| Arithmetic intensity (BF16) | $\text{FLOPs} / \text{bytes}$ | ReLU `0.25`, GeLU `5.0`, dot `0.50`, mat-vec `1.00`, sq matmul `n=1024` → `341.17` | [L02](lectures/02-pytorch-resource-accounting.md) |
| SwiGLU width (param-matched) | $d_{ff} = \frac{8}{3} d_{\text{model}} \approx 2.67 d_{\text{model}}$ | Holds params equal to dense `4d` MLP | [L03](lectures/03-architectures-hyperparameters.md) |
| KV-cache bytes (general) | $2 \cdot b \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot T \cdot \text{elem\_bytes}$ | GQA cuts cache by $H/G\times$ | [L03](lectures/03-architectures-hyperparameters.md) |
| Switch MoE aux loss | $\mathcal{L}_{\text{aux}} = \alpha N \sum_{i=1}^N f_i P_i$ | Gradient flows through soft routing prob $P_i$ | [L04](lectures/04-mixture-of-experts.md) |
| Aux-loss-free MoE bias | $\mathcal{T}(x) = \mathrm{TopK}_k(s(x) + b)$; $b_i \leftarrow b_i + \gamma\,\mathrm{sign}(\bar c - c_i)$ | DeepSeek-V3 balances selection scores without polluting gate weights $g_i \propto s_i(x)$ | [L04](lectures/04-mixture-of-experts.md) |

> **Errata in the official Unit 1 materials:**
> - S2025 `lecture_02.py:415` omits `* 2` in "8 H100s for 2 weeks" (`4.79e21` vs. fixed S2026 `9.58e21`).
> - S2025 `lecture_02.py:123` comments GPT-3 FFN matrix in FP32 as `# 2.3 GB` (exact: `2304 MiB` = `2.25 GiB` ≈ `2.42 GB` decimal).
> - [Lecture 3 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%203%20-%20architecture.pdf) has PaLM head dim typo `258` (should be `256`).
> - [Lecture 4 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%204%20-%20MoEs.pdf) has a DeepSeek-V3 summary slide that says `V2` and `258` experts (the table earlier in the deck correctly says `256`).

---

## Unit 2: Systems ([Overview](units/02-systems.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Roofline ceiling | $\text{FLOP/s} \le \min(P_{\max}, B \cdot I)$ | A100 BF16 ridge `~156 FLOP/B`; H100 `~295 FLOP/B` | [L05](lectures/05-gpus.md) |
| ReLU / Matmul intensity | ReLU: `8 B/FLOP` (FP32), `4 B/FLOP` (FP16); matmul: $n/3$ (BF16) | Matmul crosses H100 ridge around $n \gtrsim 900$ | [L05](lectures/05-gpus.md) |
| Wave quantization | $\lceil N / T_M \rceil \cdot \lceil N / T_N \rceil$ tiles vs. `#SMs` | A100 (108 SMs), `256×128`: `1792 → 98` (1 wave), `1793 → 120` (2 waves) | [L05](lectures/05-gpus.md) |
| Online softmax recurrence | $m' = \max(m, \max s_j)$; $\ell' = e^{m-m'}\ell + \sum e^{s_j-m'}$ | $o' = e^{m-m'}o + \sum e^{s_j-m'}V_{t,j}$; $O = o/\ell$ | [L05](lectures/05-gpus.md) |
| FlashAttention complexity | Memory: **$O(N)$** · HBM IO: **$O(N^2 d^2 / M)$** | Avoids materializing $N\times N$ attention matrices in HBM | [L05](lectures/05-gpus.md) |
| Softmax HBM traffic ($M\times N$) | Naive: `5MN+M` R, `3MN+2M` W · Fused: `MN` R, `MN` W | **~4×** traffic reduction | [L06](lectures/06-kernels-triton.md) |
| Register-limited occupancy | $\lfloor R_{\text{SM}} / (T \cdot R) \rfloor \cdot (T/32) / W_{\max}$ | `65536 / (128×160) = 3` blocks → `12/64 = 18.75%` | [L06](lectures/06-kernels-triton.md) |
| Ring All-Reduce (α–β) | $T \approx 2(N-1)\alpha + 2\frac{N-1}{N}\frac{P}{\beta}$ | Large $N$: $2P/\beta$ · Identity: $\mathrm{AR}=\mathrm{AG}(\mathrm{RS})$ | [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md) |
| ZeRO static memory / param | Z1: $4 + K/D$ · Z2: $2 + (2+K)/D$ · Z3: $(4+K)/D$ | 8×A100 (`12 B/param`): DDP `6.67B`, Z1 `16B`, Z2 `24.62B`, Z3 `53.33B` | [L07](lectures/07-parallelism-basics.md) |
| Pipeline bubble fraction | $T_{\text{bubble}}/T_{\text{useful}} = (p - 1) / m$ | $p=4, m=4 \implies 57\%$ util; $m=32 \implies 91\%$ util | [L07](lectures/07-parallelism-basics.md) |
| Activation memory / layer | $sbh(34 + 5as/h)$ → TP+SP+FA: $sbh(34/t)$ | Replicated under TP alone: `10 sbh` | [L07](lectures/07-parallelism-basics.md) |
| Effective collective BW | AR: $\frac{2(p-1)}{p}\frac{S}{T}$ · RS: $\frac{p-1}{p}\frac{D}{T}$ | S2025 AR `272–278 GB/s`; S2026 AR `366–426`, RS `450–490 GB/s` | [L08](lectures/08-parallelism-implementation.md) |
| Attention intensity (FA) | $I_{\text{attn}} = \dfrac{ST}{S + T}$ | Prefill ($T=S$): $S/2$ · Decode ($T=1$): $S/(S+1) < 1$ | [L10](lectures/10-inference.md) |
| Inference memory & latency | $M(B) = 2P + B\cdot 4SKHL$; $\text{lat} = M(B)/\text{BW}$ | Llama 2 13B (`S=1024, K=40, B=64`): `79.72 GB`, `23.80 ms`, `2,689.48 tok/s` | [L10](lectures/10-inference.md) |
| Parcae recurrent stability | $h_{t+1} = Ah_t + Bx + R(h_t,x)$; $\rho(A) = \max_j\lvert\lambda_j(A)\rvert < 1$ | Recurrence axis $T$: $C_{\text{train}} \propto NDT$; frees HBM for KV cache | [L18](lectures/18-guest-dan-fu-inference-2026.md) |

> **Errata in the official Unit 2 materials:**
> - S2025 `lecture_08_stdout.txt:76–83` undercounts `reduce_scatter` bandwidth 4× (`72–75` vs. true `~306 GB/s`; fixed in S2026).

---

## Unit 3: Scaling Laws ([Overview](units/03-scaling-laws.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Power law with floor | $L(X) = L_\infty + (X_0 / X)^\alpha$ | Fit $L_\infty$; check log–log linearity across decades | [L09](lectures/09-scaling-laws-basics.md) |
| Chinchilla optimum | $N_{\text{opt}} \propto C^a,\; D_{\text{opt}} \propto C^b$ ($a \approx b \approx 0.5$) | Train-optimal rule: **$D^* \approx 20 N^*$** | [L09](lectures/09-scaling-laws-basics.md) |
| Data-constrained scaling | $D' \le U_D(1 + R_D^*)$ | ~4 epochs ≈ fresh; saturates with $R_D^* \approx 15$ | [L11](lectures/11-scaling-laws-details.md) |
| Total lifecycle compute | $C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$ | Llama 3 70B `215:1`; Llama 3 8B `1,875:1` tok/param | [L09](lectures/09-scaling-laws-basics.md), [L11](lectures/11-scaling-laws-details.md) |
| $\mu$P transfer scaling | Init std $\Theta(\frac{1}{\sqrt{n_{l-1}}}\min(1, \sqrt{n_l/n_{l-1}}))$; Adam LR $\Theta(1/n_{l-1})$ | Breaks with RMSNorm gains, Lion, or strong WD (`0.1`) | [L11](lectures/11-scaling-laws-details.md) |
| S2026 HP laws & Muon | $B^*(D) \approx k_B D^{1/2}$; $\eta^*(N,D) \approx k_\eta D^p N^{-q}$; Muon $B_t = USV^\top \to UV^\top$ | StepFun empirical HP scaling; Muon uses 5 Newton–Schulz iterations on 2D weights | [L11](lectures/11-scaling-laws-details.md) |

---

## Unit 4: Evaluation & Data ([Overview](units/04-data.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Perplexity (PPL) | $\exp\!\left(-\frac{1}{\lvert D\rvert}\sum_i \log p(x_i \mid x_{1:i-1})\right)$ | Not comparable across tokenizers | [L12](lectures/12-evaluation.md) |
| Bits-per-byte (BPB) | $\frac{1}{n_{\text{bytes}} \ln 2}\sum_i (-\ln p(x_i \mid x_{1:i-1}))$ | Tokenizer-invariant compression metric | [L12](lectures/12-evaluation.md) |
| Elo win probability | $P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}}$ | $\Delta=100 \to 0.6401$; $\Delta=400 \to 0.9091$ | [L12](lectures/12-evaluation.md) |
| Bloom filter FPR | $f = (1 - (1 - 1/m)^{kn})^k$; $k^\star = \frac{m}{n}\ln 2$; $f^\star = 0.5^{k^\star}$ | `m=1000,k=10,n=100`: `f=0.010216`; Dolma `1e-15`: `k*=49.83`, `71.89 bits/item` | [L14](lectures/14-data-processing.md) |
| Jaccard & MinHash | $J(A,B) = \frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert} = \Pr[h_{\min}(A) = h_{\min}(B)]$ | Unbiased estimator using random hashes | [L14](lectures/14-data-processing.md) |
| LSH S-curve | $P_{\text{collide}}(s) = 1 - (1 - s^r)^b$; $s^\star \approx (1/b)^{1/r}$ | Lee+ 2021 (`b=20,r=450`): `s*=0.993365`, `P=0.641514` | [L14](lectures/14-data-processing.md) |
| Realized domain epochs | $\text{epochs}(s) = \frac{p(s)\cdot T_{\text{train}}}{N_s}$ | Prevents hidden overfitting of small domains | [L14](lectures/14-data-processing.md) |

> **Errata in the official Unit 4 materials:**
> - S2025 `lecture_14.py:85` calls `math.exp(-score / num_tokens)` on KenLM `.score()`, which returns $\log_{10} p$ (must use `10 ** (-score / num_tokens)`).
> - S2025 `lecture_14.py:462,475`: Bloom filter empirical FPR divides by `TP + FP` (actually FDR) instead of `len(non_items)`.
> - S2026 `lecture_14.py:371`: UniMax cap omits `/ num_tokens(s)`.
> - S2025 `lecture_12.py:328`: MedHELM linked to Clio's arXiv ID (`2412.13678`; fixed in S2026 to `2505.23802`).
> - S2025 `lecture_13.py:464`, S2026 `171`: US copyright term stated as "75 years" (statutory: life + 70 yrs; works for hire 95/120).

---

## Unit 5: Alignment ([Overview](units/05-alignment.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Bradley-Terry preference | $P(y_w \succ y_l \mid x) = \sigma\!\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)$ | Trained with negative log-likelihood | [L15](lectures/15-alignment-sft-rlhf.md) |
| DPO loss | $-\mathbb{E}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right]$ | Init sanity check ($\pi_\theta=\pi_{\text{ref}}$): $-\log\sigma(0) = \ln 2 \approx 0.6931$ | [L15](lectures/15-alignment-sft-rlhf.md), [Assignments](assignments.md) |
| PPO clipped surrogate | $\min\!\big(\rho_t A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_t\big)$, $\rho_t = \frac{\pi_\theta}{\pi_{\theta_{\text{old}}}}$ | Keeps importance-sampling step inside trust region | [L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md) |
| REINFORCE + baseline | $\nabla_\theta J = \mathbb{E}\!\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,(R - b)\right]$ | Example `[11,9,0,2] → [1,-1,-1,1]`: sample std `5.3229 → 1.1547` | [L17](lectures/17-alignment-policy-gradients.md) |
| GRPO advantage | $A_i = \dfrac{r_i - \mathrm{mean}(\mathbf{r})}{\mathrm{std}(\mathbf{r}) + \epsilon}$ *(Dr. GRPO drops std & $1/\lvert y_i\rvert$)* | Stability $\epsilon$: `1e-4` (L16 slide) vs `1e-5` (`lecture_17.py`) | [L16](lectures/16-alignment-rlvr.md), [L17](lectures/17-alignment-policy-gradients.md) |
| k3 KL estimator | $r - \log r - 1$, where $r = \pi_{\text{ref}} / \pi_\theta$ | Always $\ge 0$: `0.193147` at $r=0.5$, `0.306853` at $r=2.0$ | [L17](lectures/17-alignment-policy-gradients.md) |

> **Errata in the official Unit 5 materials:**
> - `lecture_17.py:97–100` labels `torch.std` (`5.323 → 1.155`) as "variance" (true sample variance: `28.3333 → 1.3333`).
> - `lecture_17.py:102` omits `log` in `b*(s)`, and lines `411–412` docstring says `[batch trial pos vocab]` instead of `[batch trial pos]`.
