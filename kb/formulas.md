# CS336 Master Formulas & Numbers Cheat Sheet

Equations, hardware constants, and worked numerical sanity checks by unit, cross-checked against the verified lecture notes and official course materials.

---

## Unit 1: Basics ([Overview](units/01-basics.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Course objective | $\text{accuracy} = \text{efficiency} \times \text{resources}$ | `44×` less compute to reach AlexNet ImageNet accuracy (2012→2019) | [L01](lectures/01-overview-tokenization.md) |
| Compression ratio | $\text{UTF-8 bytes} / \text{num\_tokens}$ | Byte-level = `1.0`; typical BPE ≈ `4` B/tok (`1000 B → ~250 tok`) | [L01](lectures/01-overview-tokenization.md) |
| Tensor memory | $\text{bytes} = \text{numel} \times \text{elem\_size}$ | `fp32`=4B, `bf16/fp16`=2B, `fp8/int8`=1B, `nvfp4`=`4.5` bits/val incl. block scale | [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md) |
| Training / Inference FLOPs | $C_{\text{train}} \approx 6ND$ (`2ND` fwd + `4ND` bwd); $C_{\text{infer}} \approx 2N$/tok | 70B × 15T = $6.30\times 10^{24}$ FLOPs → **143.93 days** on 1024 H100s @ 989.5 TFLOP/s & MFU 0.5 *(full checkpointing → `~8ND`)* | [L02](lectures/02-pytorch-resource-accounting.md) |
| AdamW static memory | **16 B/param** vs **12 B/param** (excludes activations) | `16 B`: `4p+4g+4m+4v` (FP32) or `2p+2g+4master+4m+4v` (mixed prec.); `12 B`: `2p+2g+4m+4v` (S2026 L02, no master) or `2p+2g+4master+2m+2v` (L08, BF16 moments). On 8×H100 (640 GB sharded): `40.0B` (`16 B`) vs `53.33B` (`12 B`) | [L02](lectures/02-pytorch-resource-accounting.md), [L08](lectures/08-parallelism-at-scale.md) |
| H100 SXM BF16 dense ridge | $I_{\text{ridge}} = P_{\max} / B$ | `989.5 / 3.35 = 295.37 FLOP/B` (L02) · `989 / 3.35 = 295.22 FLOP/B` (L10) *(dense = half of `1979` 2:4 sparse headline)* | [L02](lectures/02-pytorch-resource-accounting.md), [L10](lectures/10-inference.md) |
| Arithmetic intensity (BF16) | $I = \text{FLOPs} / \text{bytes}$ | ReLU `0.25`, dot `0.50`, mat-vec `1.00`, GeLU `5.0`, sq matmul `n=1024` → `341.17` (exact) / `341.33` ($n/3$) | [L02](lectures/02-pytorch-resource-accounting.md) |
| SwiGLU width (param-matched) | $d_{ff} = \frac{8}{3} d_{\text{model}} \approx 2.67 d_{\text{model}}$ | Matches 3-matrix GLU ($3 d_{\text{model}} d'_{ff}$) to 2-matrix dense $4d_{\text{model}}$ MLP ($8 d_{\text{model}}^2$) | [L03](lectures/03-architectures-hyperparameters.md) |
| RoPE 2D rotation | $R_{i,k} = \begin{pmatrix}\cos i\theta_k & -\sin i\theta_k \\ \sin i\theta_k & \cos i\theta_k\end{pmatrix}$; $(R_i q)^\top(R_j k) = q^\top R_{j-i} k$ | Applied to $Q, K$ at **every** attention layer; inner product depends only on relative offset $j - i$ | [L03](lectures/03-architectures-hyperparameters.md) |
| KV-cache bytes (general) | $2 \cdot B \cdot n_{\text{layers}} \cdot n_{kv} \cdot d_{\text{head}} \cdot S \cdot \text{elem\_bytes}$ | GQA cuts cache by $H/G\times$; LLaMA-2 70B (`L=80, n_kv=8, d_h=128, B=1, S=4096`, BF16): **`1.34 GB`** vs `10.74 GB` MHA | [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md) |
| Switch MoE aux loss | $\mathcal{L}_{\text{bal}} = \alpha N \sum_{i=1}^N f_i P_i$ | $f_i$ = routed fraction (argmax), $P_i$ = mean soft prob; $\frac{\partial \mathcal{L}_{\text{bal}}}{\partial p_i(x)} = \frac{\alpha N}{T} f_i$ flows through $P_i$; equals $\alpha$ (uniform) to $\alpha N$ (collapse) | [L04](lectures/04-attention-alternatives-moe.md) |
| Linear attention cost | $n^2(d_k+d_v) \to 2 n d_k d_v$ MACs ($4 n d_k d_v$ FLOPs) | $n/d$ speedup; causal version uses chunkwise parallel / recurrent $S_t$ duality | [L04](lectures/04-attention-alternatives-moe.md) |
| Aux-loss-free MoE bias | $\mathcal{T}(x) = \mathrm{TopK}_k(s(x) + b)$; $b_i \leftarrow b_i + \gamma\,\mathrm{sign}(\bar c - c_i)$ | DeepSeek-V3 ($\gamma = 0.001$) balances top-$k$ selection without polluting sigmoid gate weights *(paired with seq-wise $\alpha = 0.0001$)* | [L04](lectures/04-attention-alternatives-moe.md) |

> **Errata in the official Unit 1 materials:**
> - S2025 `lecture_02.py:415` omits `* 2` in "8 H100s for 2 weeks" (`4.79e21` vs. fixed S2026 `9.58e21`).
> - S2025 `lecture_02.py:123` comments GPT-3 FFN matrix in FP32 as `# 2.3 GB` (exact: `2304 MiB` = `2.25 GiB` ≈ `2.42 GB` decimal).
> - [Lecture 3 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%203%20-%20architecture.pdf): PaLM head dim typo `258` (should be `256`), inverted ratio `1.48` (should be `0.67`), and LayerNorm w/o bias (not RMSNorm); Phi-3 uses SwiGLU (not GeGLU); GPT-1 vocab `40,478` (not `40,257`); T5-11B aspect `42.7` (not `33`); RMSNorm formula omits $1/d$ inside the square root.
> - [Lecture 4 slides](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/nonexecutable/2025%20Lecture%204%20-%20MoEs.pdf): DeepSeek-V3 summary slide says `V2` and `258` experts (earlier table correctly says `256`); gating uses sigmoid normalized over top-$k$ (no softmax).

---

## Unit 2: Systems ([Overview](units/02-systems.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Roofline ceiling | $\text{FLOP/s} \le \min(P_{\max},\; B \cdot I)$, $I_{\text{ridge}} = P_{\max}/B$ | A100 BF16 dense ridge `312/2.0 = 156 FLOP/B`; H100 `989.5/3.35 = 295.37 FLOP/B` | [L05](lectures/05-gpus.md) |
| ReLU / Matmul intensity | ReLU: `8 B/FLOP` (FP32), `4 B/FLOP` (BF16); ideal sq matmul: $n/3$ (BF16) | Ideal BF16 matmul crosses H100 ridge (`295.4`) at $n \approx 886$ (`~900`); tiled reuse gives $I \approx T/2$ | [L05](lectures/05-gpus.md) |
| Wave quantization | $\lceil N / T_M \rceil \cdot \lceil N / T_N \rceil$ tiles vs. `#SMs` | A100 (108 SMs), `256×128`: `1792 → 98` (1 wave), `1793 → 120` (2 waves; 96 SMs idle in wave 2) | [L05](lectures/05-gpus.md) |
| Online softmax recurrence | $m' = \max(m, \max_j s_j)$; $\ell' = e^{m-m'}\ell + \sum_j e^{s_j-m'}$ | $o' = e^{m-m'}o + \sum_j e^{s_j-m'}V_{t,j}$; final $O = o/\ell$ | [L05](lectures/05-gpus.md) |
| FlashAttention complexity | HBM memory: **$O(N)$** · HBM IO: **$\Theta(N^2 d^2 / M)$** | Never materializes $N\times N$ matrices $S, P$ in HBM; $M$ = SRAM capacity | [L05](lectures/05-gpus.md) |
| Fused softmax & tiled matmul IO | Softmax: naive `5MN+2M` R, `3MN+2M` W · Fused: `MN` R, `MN` W · Tiled matmul reads: $MKN(\frac{1}{\text{BLOCK\_N}} + \frac{1}{\text{BLOCK\_M}})$ | **~4×** softmax traffic cut (`~8MN → 2MN`); tiling reuses each loaded element across the tile | [L06](lectures/06-kernels-triton.md) |
| Register-limited occupancy | $\lfloor R_{\text{SM}} / (T \cdot R) \rfloor \cdot (T/32) / W_{\max}$ | `65536 / (128×160) = 3` blocks → `12/64 = 18.75%` | [L06](lectures/06-kernels-triton.md) |
| Ring All-Reduce ($\alpha$–$\beta$) | $T \approx 2(P-1)\alpha + 2\frac{P-1}{P}\frac{S}{\beta}$ ($P$ ranks, $S$ bytes/rank) | Large $P$: $2S/\beta$ · Identity: $\mathrm{AR}=\mathrm{AG}(\mathrm{RS})$ | [L08](lectures/08-parallelism-at-scale.md), [L07](lectures/07-parallelism-in-code.md) |
| Effective collective BW | AR: $\frac{2(P-1)}{P}\frac{S}{T}$ · RS: $\frac{P-1}{P}\frac{D}{T}$ ($D = P\cdot S$) | S2025 (`4 GPUs`, GiB/s): AR `272–278`, RS true `289–299`; S2026: AR `366–426`, RS `450–490` | [L07](lectures/07-parallelism-in-code.md) |
| ZeRO static memory / param | Z1: $4 + K/D$ · Z2: $2 + (2+K)/D$ · Z3: $(4+K)/D$ | 8×80 GB (`12 B/param`, $K=8$): DDP `6.67B`, Z1 `16.00B`, Z2 `24.62B`, Z3 `53.33B` *(does not shard activations)* | [L08](lectures/08-parallelism-at-scale.md) |
| Pipeline bubble & utilization | Ratio $T_{\text{bubble}}/T_{\text{useful}} = \frac{p-1}{m}$; idle $= \frac{p-1}{m+p-1}$; $U = \frac{m}{m+p-1}$ | $p=4, m=4 \implies U = 4/7 = 57.1\%$; $m=32 \implies U = 32/35 = 91.4\%$ *(interleaved $v$: ratio $\frac{p-1}{vm}$)* | [L08](lectures/08-parallelism-at-scale.md) |
| Activation memory / layer (bytes) | Full: $sbh(34 + \frac{5as}{h})$ · TP: $sbh(10 + \frac{24}{t} + \frac{5as}{ht})$ · TP+SP+FA: $\frac{34\,sbh}{t}$ | BF16 activations (2 B) + 1 B dropout masks; TP alone leaves `10 sbh` bytes replicated | [L08](lectures/08-parallelism-at-scale.md) |
| Attention intensity (FA, MHA) | $I_{\text{attn}} = \dfrac{ST}{S + T}$ *(unmasked $4BSTD / (4BSD+4BTD)$)* | Prefill ($T=S$): $S/2$ *(causal: $S/4$)* · Decode ($T=1$): $S/(S+1) < 1$ *(GQA group $G$: $S/(1+S/G) < G \ll 295$)* | [L10](lectures/10-inference.md) |
| Inference memory & latency | $M(B) = 2P + B\cdot 4SKHL$ (BF16); $\text{lat} = M(B)/\text{BW}$; $\text{tput} = B/\text{lat}$ | Llama 2 13B (`S=1024, K=40, B=64`): `79.72 GB` (`53.69 GB` / `50.00 GiB` KV), `23.80 ms`, `2,689.48 tok/s` | [L10](lectures/10-inference.md) |
| Affine quantization | $x_q = \mathrm{round}(x/s) + z$, $\hat{x} = s(x_q - z)$ | Demo (`x=5.2342, s=0.1, z=4`): $x_q = 56 \to \hat{x} = 5.2$ | [L10](lectures/10-inference.md) |
| Parcae recurrent stability | $h_{t+1} = Ah_t + Bx + R(h_t,x)$; $\rho(A) = \max_j\lvert\lambda_j(A)\rvert < 1$ | Linearized $h_T = A^T h_0 + \sum_{i=0}^{T-1} A^i B x$; $C_{\text{train}} \propto NDT$; fewer unique params free HBM for KV cache | [L18](lectures/18-guest-dan-fu-inference-2026.md) |

> **Errata in the official Unit 2 materials:**
> - S2025 `lecture_06.py:697–718` comments naive softmax reads as `5MN + M` (omits the $M$ reads of the denominator in the final division; exact is `5MN + 2M`).
> - S2025 `lecture_08_stdout.txt:76–83` undercounts `reduce_scatter` bandwidth 4× (`72–75` vs. true `289–299 GiB/s` from logged durations `3.92–4.06 ms`; fixed in S2026).
> - S2025 `lecture_08.py:102` cites `3.9 TB/s` HBM bandwidth (that is H100 NVL; H100 SXM5 is `3.35 TB/s`).

---

## Unit 3: Scaling Laws ([Overview](units/03-scaling-laws.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Power law with floor | $L(X) = L_\infty + (X_0 / X)^\alpha$ | Fit $L_\infty$; $\alpha = 0.1$ → `10×` resource cuts excess loss $L - L_\infty$ by `~20.6%` ($10^{-0.1} \approx 0.794$) | [L09](lectures/09-scaling-laws-basics.md) |
| Chinchilla optimum | $L(N,D) = E + AN^{-\alpha} + BD^{-\beta}$; $N^* \propto C^a,\; D^* \propto C^b$ | $a = \frac{\beta}{\alpha+\beta} \approx 0.5,\; b = \frac{\alpha}{\alpha+\beta} \approx 0.5$; train-optimal fit **$D^* \approx 20N^*$** *(Besiroglu+ 2024: Method-3 misfit of ~70 tok/param came mostly from rounding $\beta$ `0.2849 → 0.28`; refit $\alpha \approx 0.35, \beta \approx 0.37 \implies a \approx 0.51, b \approx 0.49$, ~20 tok/param)* | [L09](lectures/09-scaling-laws-basics.md) |
| Critical batch size | $(S/S_{\min} - 1)(E/E_{\min} - 1) = 1$; $B_{\text{crit}} = E_{\min}/S_{\min} \approx 2.1\times 10^8\,L^{-4.8}$ tok (Kaplan's fit); $C_{\min}(C) = C/(1 + B/B_{\text{crit}}(L))$ | At $B = B_{\text{crit}}$, both steps $S$ and examples $E$ are $2\times$ their minimum; $B_{\text{crit}}$ grows as target loss falls | [L09](lectures/09-scaling-laws-basics.md), [L11](lectures/11-scaling-laws-details.md) |
| Data-constrained scaling (Muennighoff) | $D' = U_D + U_D R_D^*\!\left(1 - e^{-R_D / R_D^*}\right)$, $R_D = \text{epochs} - 1$ | $R_D^* \approx 15.4$: 4 epochs ($R_D=3$) → $D' \approx 3.73\,U_D$ (`93%` of fresh); ~40 epochs add almost nothing; ceiling $\approx 16.4\,U_D$ | [L11](lectures/11-scaling-laws-details.md) |
| Total lifecycle compute | $C_{\text{total}} \approx 6ND + 2ND_{\text{inf}}$ | Inference volume shifts optimum to smaller $N$, larger $D$: Llama 2 70B `29:1`, Llama 3 70B `214:1` (L09 slide `215:1`), Llama 3 8B `1,875:1` tok/param | [L09](lectures/09-scaling-laws-basics.md), [L11](lectures/11-scaling-laws-details.md) |
| $\mu$P transfer scaling | Init std $\Theta\!\big(\frac{1}{\sqrt{n_{l-1}}}\min(1, \sqrt{\frac{n_l}{n_{l-1}}})\big)$; SGD LR $\Theta(\frac{n_l}{n_{l-1}})$; Adam LR $\Theta(\frac{1}{n_{l-1}})$ | Yang et al. (2022); attn $QK^\top/d_{\text{head}}$ if $d_{\text{head}}$ scales; RMSNorm gains & single-seed Lion fail transfer, WD `0.1` shifts smallest proxy's optimum (Lingle 2024) | [L11](lectures/11-scaling-laws-details.md) |
| S2026 Step Law & Muon | $B^*(D) = 0.58\,D^{0.571}$; $\eta^*(N,D) = 1.79\,N^{-0.713}\,D^{0.307}$; Muon $B_t = USV^\top \to UV^\top$ | Positive $D$ exponent in $\eta^*$ holds along $B^*(D)$ (Zhou et al. 2026: $D^{-0.35}$ at fixed batch size); Muon orthogonalizes 2D weights via ~5 Newton–Schulz iterations | [L11](lectures/11-scaling-laws-details.md) |

---

## Unit 4: Evaluation & Data ([Overview](units/04-data.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Perplexity (PPL) | $\exp\!\left(-\frac{1}{\lvert D\rvert}\sum_i \ln p(x_i \mid x_{1:i-1})\right)$ | Bounded below by $\exp(H(t))$; **not comparable** across tokenizers; conditional PPL uses exponent $-1/\lvert\text{response}\rvert$ | [L12](lectures/12-evaluation.md) |
| Bits-per-byte (BPB) | $\dfrac{1}{n_{\text{bytes}} \ln 2}\sum_i \bigl(-\ln p(x_i \mid x_{1:i-1})\bigr)$ | Tokenizer-invariant: 100 B passage with 40.0 nats NLL → `BPB = 0.5771` whether 25 tok (`PPL=4.953`) or 50 tok (`PPL=2.226`) | [L12](lectures/12-evaluation.md) |
| Elo win probability | $P(A \succ B) = \dfrac{1}{1 + 10^{(R_B - R_A)/400}}$ | $\Delta=100 \to 0.6401$; $\Delta=200 \to 0.7597$; $\Delta=400 \to 0.9091$ *(Bradley–Terry scale $R \approx 173.7\beta$)* | [L12](lectures/12-evaluation.md) |
| Unbiased $\text{pass@}k$ | $\mathbb{E}\!\left[1 - \dfrac{\binom{n-c}{k}}{\binom{n}{k}}\right] = \mathbb{E}\!\left[1 - \prod_{i=n-c+1}^{n}\left(1 - \frac{k}{i}\right)\right]$ | $n \ge k$ samples, $c$ pass; compare across models only at matched sampling budget $n$ | [L12](lectures/12-evaluation.md) |
| Bloom filter FPR | $f = \left(1 - (1 - 1/m)^{kn}\right)^k \approx (1 - e^{-kn/m})^k$; $k^\star = \frac{m}{n}\ln 2$; $f^\star \approx 0.5^{k^\star}$ | `m=1000,k=10,n=100`: `f=0.010216` (`k*=6.93 → f*=0.00819`); Dolma paragraph dedup: **`1e-6`** (`20` hashes, `29` bits, `3.6 B`/item); test-data removal only: **`1e-15`** (`72` bits, `9 B`) | [L14](lectures/14-data-processing.md) |
| Jaccard & MinHash | $J(A,B) = \dfrac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert} = \Pr[h_{\min}(A) = h_{\min}(B)]$ | Unbiased similarity estimator over shingle sets via random hashes | [L14](lectures/14-data-processing.md) |
| LSH S-curve ($b$ bands, $r$ rows) | $P_{\text{collide}}(s) = 1 - (1 - s^r)^b$; $s^\star \approx (1/b)^{1/r}$ | Lee et al. 2021 (`b=450, r=20`): **`s*=0.7368`**, **`P(0.80)=0.9946`**, `P(s*)=0.6325` *(see errata below for `lecture_14.py` swap)* | [L14](lectures/14-data-processing.md) |
| Realized domain epochs | $\text{epochs}(s) = \dfrac{p(s)\cdot T_{\text{train}}}{N_s}$ | UniMax cap $\text{epochs}(s) \le C$; prevents hidden overfitting of scarce high-quality domains | [L14](lectures/14-data-processing.md) |

> **Errata in the official Unit 4 materials:**
> - S2025 `lecture_12.py:328`: MedHELM linked to Clio's arXiv ID (`2412.13678`; fixed in S2026 to `2505.23802`). S2026 `lecture_12.py:90` omits the minus sign in conditional perplexity (`^(1/|response|)` instead of `^(-1/|response|)`).
> - S2025 `lecture_13.py:464`, S2026 `:171`: US copyright term stated as "75 years" (statutory: life + 70 yrs; works for hire 95/120). S2026 `lecture_13.py:315`: Software Heritage has ~`28.8B` unique source files, not `28.8M`.
> - S2025 `lecture_14.py:85`: calls `math.exp(-score / num_tokens)` on KenLM `.score()`, which returns $\log_{10} p$ (must use `10 ** (-score / num_tokens)`).
> - S2025 `lecture_14.py:462,475`: Bloom filter empirical FPR divides by `TP + FP` (FDR) instead of `len(non_items)`.
> - S2025 `lecture_14.py:644`, S2026 `:313`: swaps Lee et al. (2021) LSH parameters to `b=20, r=450` ($s^\star = 0.9934$, $P(0.80) \approx 10^{-43}$); the paper uses **$b=450$ bands of $r=20$ rows** ($s^\star = 0.7368$, $P(0.80) = 0.9946$).
> - S2026 `lecture_14.py:371`: UniMax cap omits `/ num_tokens(s)`.

---

## Unit 5: Alignment ([Overview](units/05-alignment.md))

| Concept | Equation / Rule | Worked Check / Constant | Source |
|---|---|---|---|
| Bradley-Terry preference | $P(y_w \succ y_l \mid x) = \sigma\!\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)$ | RM loss: $-\mathbb{E}[\log\sigma(r_\phi(x,y_w) - r_\phi(x,y_l))]$ | [L15](lectures/15-alignment-sft-rlhf.md) |
| DPO loss & gradient | $-\mathbb{E}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right]$ | Init check ($\pi_\theta=\pi_{\text{ref}}$): $-\log\sigma(0) = \ln 2 \approx \mathbf{0.6931}$; gradient weight $\sigma(\hat{r}_\theta(x,y_l)-\hat{r}_\theta(x,y_w))$ (no extra $\beta$ inside $\sigma$); mask prompt/pad tokens | [L15](lectures/15-alignment-sft-rlhf.md), [Assignments](assignments.md) |
| Length-normalized DPO & SimPO | LN-DPO divides each log-ratio by $\lvert y\rvert$; SimPO: $-\log\sigma\!\left(\frac{\beta}{\lvert y_w\rvert}\log\pi_\theta(y_w\mid x) - \frac{\beta}{\lvert y_l\rvert}\log\pi_\theta(y_l\mid x) - \gamma\right)$ | Drops $\pi_{\text{ref}}$ (SimPO) and adds target margin $\gamma$ to curb length inflation (Tulu 3 / Meng et al. 2024) | [L15](lectures/15-alignment-sft-rlhf.md) |
| PPO clipped surrogate | $\mathbb{E}_t\!\left[\min\!\big(\rho_t \hat{A}_t,\; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) \hat{A}_t\big)\right]$, $\rho_t = \frac{\pi_\theta}{\pi_{\theta_{\text{old}}}}$ | Freeze $\pi_{\theta_{\text{old}}}$ (`torch.no_grad()`), else ratio grad cancels to `0` at $\pi_\theta=\pi_{\theta_{\text{old}}}$; typical $\epsilon = 0.2$ (L16) / `0.01` toy (Extra, 2025 L17) | [L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md), [Extra](lectures/20-policy-gradients-2025.md) |
| REINFORCE + baseline | $\nabla_\theta J = \mathbb{E}\!\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,(R - b(s))\right]$ | Optimal $b^*(s) = \frac{\mathbb{E}[\lVert\nabla_\theta\log\pi_\theta\rVert^2 R \mid s]}{\mathbb{E}[\lVert\nabla_\theta\log\pi_\theta\rVert^2 \mid s]}$; `[11,9,0,2] → [1,-1,-1,1]`: sample std `5.3229 → 1.1547` (var `28.3333 → 1.3333`) | [Extra](lectures/20-policy-gradients-2025.md) |
| GRPO advantage & biases | $\hat{A}_i = \dfrac{R_i - \bar{R}}{s_R + \delta}$ with $1/\lvert y_i\rvert$ token average | Stability $\delta$: `1e-4` (L16 slide) vs `1e-5` (`lecture_17.py`); $1/s_R$ creates **difficulty bias**; $1/\lvert y_i\rvert$ creates **length bias** (longer wrong answers, shorter right ones) | [L16](lectures/16-alignment-rlvr.md), [Extra](lectures/20-policy-gradients-2025.md) |
| RLOO & Dr. GRPO | $\hat{A}_i^{\text{LOO}} = R_i - \frac{1}{G-1}\sum_{j\neq i} R_j$; $R_i - \bar{R} = \frac{G-1}{G}\hat{A}_i^{\text{LOO}}$ | Mean-centering *without std division* matches $\frac{G-1}{G}\cdot\text{RLOO}$; Dr. GRPO drops $1/s_R$ and replaces $1/\lvert y_i\rvert$ with constant normalizer $C$ | [L16](lectures/16-alignment-rlvr.md), [Extra](lectures/20-policy-gradients-2025.md) |
| Schulman KL ($k_1, k_2, k_3$) | $r = \frac{\pi_{\text{ref}}}{\pi_\theta}$ ($y\sim\pi_\theta$): $k_1 = -\log r$ · $k_2 = \frac{1}{2}(\log r)^2$ · $k_3 = (r - 1) - \log r$ | $k_1$: unbiased, can be $<0$, high var; $k_2$: biased, $\ge 0$, low var; **$k_3$** (GRPO): unbiased, **always $\ge 0$**, low var (`0.193147` at $r=0.5$, `0.306853` at $r=2.0$); summed per token | [L16](lectures/16-alignment-rlvr.md), [Extra](lectures/20-policy-gradients-2025.md) |
| ViT patch count & vision tokens | Patches $= (H/P)(W/P)$; AnyRes $= 729(1+\text{crops})$; Qwen3-VL native $= \mathrm{round}(H/Pm)\cdot\mathrm{round}(W/Pm) + 2$ ($P=16, m=2$) | `336×336` @ $P=14 \to 576$ tok; `1920×1080` Qwen3-VL $\to 60\times 34 + 2 = 2,042$ tok (vs `8,100` unmerged) | [L17](lectures/17-multimodal.md) |
| SigLIP pairwise loss | $-\frac{1}{N}\sum_{i,j}\log\sigma\!\big(z_{ij}(t\,x_i^\top y_j + b)\big)$, $z_{ij} \in \{+1,-1\}$ | Independent across pairs (no global softmax); init $b = -10$ suppresses $N^2-N$ negatives (`22,713 → 11.5`) | [L17](lectures/17-multimodal.md) |
| M-RoPE frequencies & Chameleon bits | Pair $k$ wavelength $2\pi\theta^{k/64}$; Chameleon `1,024` codes $\times \log_2(8192)$ bits | Interleaving `[T,H,W]` spreads fast & slow bands across all 3 axes; Chameleon `512×512` $\le$ `1,664 B` (`473×` smaller than raw RGB) | [L17](lectures/17-multimodal.md) |

> **Errata in the official Unit 5 materials:**
> - `lecture_17.py:97–100` labels `torch.std` (`5.323 → 1.155`) as "variance" (true sample variance: `28.3333 → 1.3333`).
> - `lecture_17.py:102` omits `log` in $b^*(s)$, and lines `411–412` docstring says `[batch trial pos vocab]` instead of `[batch trial pos]`.
> - `lecture_17.py:555` attributes length bias to std normalization; in Dr. GRPO, std causes question-level **difficulty bias** while $1/\lvert y_i\rvert$ causes **length bias** (Dr. GRPO removes both).
