# Lecture 10: Inference

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 10 (`s2025-L10`) |
| **Title** | Inference |
| **Unit** | [Unit 2: Systems](../units/02-systems.md) |
| **Instructor** | Percy Liang |
| **Editions** | Spring 2025 (2025-05-01, executable `lecture_10.py`) · Spring 2026 (1:25:30, updated `lecture_10.py`) |
| **Type** | Executable Python lecture |
| **Videos** | [Spring 2025](https://www.youtube.com/watch?v=fcgPYo3OtV0) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)) · [Spring 2026](https://www.youtube.com/watch?v=EfM546A79aM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=10) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)) |
| **Official Source** | [`lecture_10.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_10.py) (556 lines) · [`lecture_10.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_10.py) · [S2025 trace viewer](https://stanford-cs336.github.io/spring2025-lectures/?trace=var/traces/lecture_10.json) |
| **Related Assignments** | None directly (connects conceptually to [Assignment 2: Systems](../assignments.md) and serving RL rollouts in Assignment 5) |

---

## 2. Core Thesis & Big Picture

**Inference** is token generation from a *fixed* model. Training is paid once; inference is paid on every user request, benchmark evaluation, reasoning trace, and RL rollout. For heavily used models, cumulative inference compute overtakes training compute: S2026 contrasts OpenAI's ~8.6T tokens/day with DeepSeek-V4's 32T training tokens — ~3.7 days of raw token volume, or ~11 days of compute once training's ~3× FLOPs/token from the backward pass ($6N$ vs. $2N$) is included. With agentic loops, generated tokens — and thus inference spend — grow unbounded.

One structural asymmetry governs the entire lecture:
- **Prefill / training** processes all tokens in parallel (high arithmetic intensity, **compute-bound**).
- **Autoregressive decode** emits one token per step ($T=1$), streaming weights and the KV cache from HBM every step (low arithmetic intensity, **memory-bandwidth-bound**).

Every optimization targets this bottleneck via one of three levers:
1. **Lossy compression:** Shrink bytes transferred per step (KV-cache compression, quantization, structured pruning/distillation, or sub-quadratic architectures).
2. **Lossless verification:** Exploit the check-vs.-generate asymmetry (**speculative sampling**).
3. **Dynamic-workload systems:** Maximize batch utilization and HBM efficiency under ragged live traffic (**continuous batching**, **selective batching**, **PagedAttention**).

---

## 3. Key Concepts & Mechanics

### 3.1 Workload Metrics
- **Time-to-first-token (TTFT):** Delay until the first generated token appears (dominated by prompt **prefill**; interactive UX).
- **Latency (seconds/token):** Inter-token generation time for a single user (interactive UX).
- **Throughput (tokens/second):** Aggregate tokens/s across all concurrent requests (batch jobs, serving cost/token).

Raising batch size $B$ amortizes shared model weights and boosts throughput, but increases per-token latency because each step reads a larger KV cache.

### 3.2 Prefill vs. Decode & Arithmetic Intensity
Naive autoregressive generation re-feeds the entire history on every step, costing $O(T^3)$ FLOPs to generate $T$ tokens (since one forward pass is $O(T^2)$). Storing past keys and values in a **KV cache** eliminates redundant recompute and splits inference into two opposite phases:

| Phase | Tokens / Step ($T$) | MLP Intensity ($B \cdot T \ll D, F$) | Attention Intensity (FlashAttention) | Typical Regime | Primary Metric |
|---|---|---|---|---|---|
| **Prefill** | $T = S$ (prompt length) | $B \cdot S$ (high) | $S / 2$ (above the ridge point for $S \gtrsim 590$) | Compute-bound | TTFT |
| **Decode** | $T = 1$ (sequential) | $B$ (needs high concurrency) | $S / (S+1) < 1$ (independent of $B$) | Memory-bound | Latency & throughput |

**Why batching helps MLPs but NOT decode attention:**
- Every sequence in a batch multiplies by the **same** MLP weights ($W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$), so batching reuses each weight read $B$ times.
- Every sequence owns its **own** KV cache ($Q, K, V$ all depend on $B$), so $B$ cancels completely in attention's arithmetic intensity.

### 3.3 Lossy Shortcuts: Shrinking the KV Cache & Weights
- **Grouped-Query Attention (GQA; Ainslie et al. 2023):** $N$ query heads share $K$ key/value heads ($1 < K < N$; MHA has $K=N$, MQA has $K=1$). Cuts KV cache by $N/K$.
- **Multi-Head Latent Attention (MLA; DeepSeek-V2 2024):** Projects $K$ and $V$ jointly into a compact low-rank latent vector $c_t^{KV}$ of dimension $C$ (e.g., $NH=16{,}384 \to C=512$). Because RoPE acts directly on keys/queries, an extra shared decoupled RoPE key (+64 dims $\implies 576$ total) is cached: 576 values per token per layer instead of $2 \cdot 16{,}384$ (~57× smaller). At decode time, the up-projection matrices $W^{UK}, W^{UV}$ can be absorbed into $W^{UQ}$ and $W^O$, so attention runs directly on the compressed latent without materializing full $K, V$. DeepSeek-V2 reports quality on par with or slightly above MHA (Table 9).
- **Cross-Layer Attention (CLA; Brandon et al. 2024):** Shares KV caches across *layers* (analogous to GQA sharing across heads).
- **Local / Sliding-Window & Hybrid Attention:** Restricts attention to a fixed window $w$ so KV cache becomes independent of sequence length $S$ (Longformer, Mistral 7B). Because pure local attention hurts long-range recall, production models interleave global layers (e.g., Character.ai: 1 global per 6 layers, combined with CLA).
- **Alternatives beyond the Transformer (S2025 `lecture_10.py`):** SSMs (S4 $\to$ Mamba), hybrids (Jamba 1:7 Transformer:Mamba, BASED linear+local, MiniMax-01 linear+full), and text diffusion LMs (Inception Labs Mercury Coder). SSM and linear-attention layers replace the $O(S)$ KV cache with an $O(1)$ recurrent state; the hybrids' remaining full-attention layers still need a KV cache. Diffusion LMs replace token-by-token decoding with parallel iterative refinement.
- **Quantization:** Lower precision reduces bytes moved from HBM.
  - `fp32` (4 B): training master weights/optimizer states.
  - `bf16` (2 B): default inference baseline.
  - `fp8` e4m3 (1 B): inference or careful training. The lecture lists the range as $[-240, 240]$; the E4M3 format used on H100 reaches $\pm 448$ ([Micikevicius et al. 2022](https://arxiv.org/abs/2209.05433)), and $\pm 240$ is what an IEEE-style variant would give.
  - `int8` (1 B, $[-128, 127]$) and `int4` (0.5 B, $[-8, 7]$): inference-only.
  - **QAT** simulates quantization during training (expensive). **PTQ** calibrates scale/zero-point post-training (cheap; e.g., **GPTQ** uses Hessian info to compensate errors).
  - **Outlier handling:** **LLM.int8()** (Dettmers et al. 2022) extracts emergent outlier feature channels (~0.1%) into `fp16` (~15–23% slower than `fp16`). **AWQ** (Lin et al. 2023) identifies the ~1% of weight channels seeing the largest activations. While the lecture describes keeping them in high precision and quotes `fp16 -> int3`, 4× lower memory, 3.2× speedup, in the paper mixed-precision fp16 is only the motivating ablation: the deployed algorithm multiplies salient weight channels by a per-channel scale $s > 1$ and divides the corresponding input activations by $s$ — preserving $(W \cdot s)(s^{-1} X) = W X$ while reducing relative quantization error so all weights remain uniform low-bit — and the ~4× memory reduction and 3.2–3.3× speedup are for **int4** (int3 would be $16/3 \approx 5.3\times$).
- **Structured pruning + distillation ("rip out, then fix up"):** NVIDIA Minitron (2024) ranks importance of layers/heads/hidden dims on 1,024 calibration samples, removes low-importance components, and distills the original teacher back into the smaller student.

### 3.4 Lossless Shortcut: Speculative Sampling
Exploits the fact that **checking $k$ tokens in one parallel pass (weights read once) is much cheaper than generating $k$ tokens sequentially (weights read $k$ times)** (Leviathan et al. 2022; Chen et al. 2023):
1. A cheap **draft model** $p$ autoregressively proposes $k$ tokens (e.g., $k=4$).
2. The **target model** $q$ scores all $k$ tokens in a single parallel forward pass.
3. Scan left to right: accept proposed token $x$ with probability $\min(1, q(x)/p(x))$.
4. On the first rejection, emit a token from the normalized residual $\max(q-p, 0)$ and stop. (If all $k$ are accepted, emit one bonus token from $q$.)

This modified rejection sampling is **mathematically exact**: $P[\text{emit } x] = q(x)$. Typical pairs: 70B target / 8B draft, or 8B target / 1B draft. The lecture's notation is $p$ = draft, $q$ = target; Leviathan et al. use the reverse. **Extensions** replace the independent draft model: **Medusa** trains extra parallel decoding heads; **EAGLE** trains a small draft module on the target model's hidden features. EAGLE keeps the exact acceptance rule; Medusa's optional "typical acceptance" is faster but no longer guarantees the target distribution.

### 3.5 Handling Dynamic Workloads
Live serving faces ragged traffic (varying arrival times, varying lengths, shared prefixes):
- **Continuous batching (Orca, OSDI 2022):** Iteration-level scheduling re-forms the batch *every decode step*, evicting finished sequences and admitting new arrivals immediately.
- **Selective batching:** Computes ragged attention **per sequence**, then concatenates non-attention token activations (e.g., lengths 3, 9, 5 $\to$ `[17, H]`) for a single dense MLP matmul.
- **PagedAttention (vLLM, Kwon et al. 2023):** Borrows OS virtual-memory paging to divide each sequence's KV cache into non-contiguous fixed-size blocks mapped via a block table. Eliminates external fragmentation, limits internal fragmentation to the last block of each sequence, and enables **prefix sharing** (system prompts, parallel samples) with **copy-on-write** at block granularity. Complementary vLLM optimizations: fused block-read + attention kernels, FlashAttention/FlashDecoding, and CUDA graphs to cut launch overhead.

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Arithmetic intensity & H100 roofline ridge point** (`lecture_10.py:98–134`):
   - Matmul $X(B\times D) \cdot W(D\times F)$ in BF16 (2 B/element):
     $$I_{\text{matmul}} = \frac{2BDF}{2BD + 2DF + 2BF} \xrightarrow{B \ll D,F} B$$
   - H100 SXM BF16 ridge point:
     $$I_{\text{H100}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ B/s}} \approx 295\text{ FLOPs/byte}$$
   - Compute-bound iff $B \gtrsim 295$. At $B=1$, intensity is $1$ (severely memory-bound).

2. **MLP & Attention arithmetic intensity** (`lecture_10.py:162–221`):
   - SwiGLU/gated MLP (up, gate, down): $\text{FLOPs} = 6BTDF$, $\text{bytes} = 4BTD + 4BTF + 6DF \implies I_{\text{MLP}} \approx BT$ (for $BT \ll D,F$).
   - FlashAttention (MHA, $K=N$): $\text{FLOPs} = 4BSTD$, $\text{bytes} = 4BSD + 4BTD \implies I_{\text{attn}} = \dfrac{ST}{S+T}$.
     - Prefill ($T=S$): $S/2$ (note: causal masking halves FLOPs to $2BS^2D$, giving $S/4$, though the lecture uses the unmasked $4BSTD$ form). Decode ($T=1$): $S/(S+1) < 1$. Under GQA with group size $G = N/K$, KV bytes drop by $G$ and decode intensity rises to $S/(1 + S/G) < G$ — still far below the 295 ridge point.

3. **Transformer memory, latency, throughput** (`lecture_10.py:233–260`):
   $$P = 2VD + 3DFL + (2DNH + 2DKH)L, \qquad M_{\text{KV,seq}} = 4 \cdot S \cdot K \cdot H \cdot L \text{ bytes (BF16)}$$
   $$M(B) = 2P + B \cdot M_{\text{KV,seq}}, \qquad \text{latency}(B) = \frac{M(B)}{\text{BW}}, \qquad \text{throughput}(B) = \frac{B}{\text{latency}(B)}$$

4. **Worked example — Llama 2 13B on 1× H100** (`S=1024, D=5120, F=13824, N=40, H=128, L=40, V=32000, BW=3.35e12`):

   | Config | Params (BF16) | KV Cache (total) | Total Memory | Latency | Throughput |
   |---|---:|---:|---:|---:|---:|
   | MHA ($K=40$), $B=1$ | 13.015B (26.03 GB) | 0.84 GB | 26.87 GB | 8.02 ms | 124.68 tok/s |
   | MHA ($K=40$), $B=64$ | 13.015B (26.03 GB) | 53.69 GB (50.00 GiB) | 79.72 GB | 23.80 ms | 2,689.48 tok/s |
   | MHA ($K=40$), $B=256$ | 13.015B (26.03 GB) | 214.75 GB | 240.78 GB (OOM) | 71.87 ms | 3,561.77 tok/s |
   | GQA ($K=8$), $B=64$ | 11.338B (22.68 GB) | 10.74 GB | 33.41 GB | 9.97 ms | 6,416.69 tok/s |
   | GQA ($K=8$), $B=256$ | 11.338B (22.68 GB) | 42.95 GB | 65.63 GB | 19.59 ms | 13,068.16 tok/s |

5. **Exactness proof for speculative sampling** (`lecture_10.py:469–477`, generalized to arbitrary vocabulary $\mathcal{V}$):
   With draft $p$, target $q$, acceptance probability $\min(1, q(x)/p(x))$, and rejection probability $\beta = 1 - \sum_{y} \min(p(y), q(y)) = \sum_y \max(q(y)-p(y), 0)$:
   $$P[\text{emit } x] = p(x)\min\!\left(1, \frac{q(x)}{p(x)}\right) + \beta \cdot \frac{\max(q(x)-p(x), 0)}{\sum_y \max(q(y)-p(y), 0)} = \min(p(x), q(x)) + \max(q(x)-p(x), 0) = q(x)$$
   *2-token specialization ($\{A, B\}$ with $p(A) > q(A),\, p(B) < q(B)$):* Residual $\text{norm}(\max(q-p, 0)) = [0, 1]$; $A$ is rejected with prob $1 - q(A)/p(A)$ and $B$ with prob $0$:
   $$P[\text{emit } A] = p(A)\frac{q(A)}{p(A)} + 0 = q(A), \qquad P[\text{emit } B] = p(B)\cdot 1 + p(A)\!\left(1 - \frac{q(A)}{p(A)}\right)\cdot 1 = q(B)$$

---

## 5. Code & Implementation Patterns

Code excerpts from the Spring 2025 course repo are © 2025 Stanford University, used under the [MIT License](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/LICENSE).

Exact symbolic accounting model from [`lecture_10.py:233–264`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_10.py#L233-L264) (S2025):

```python
def compute_transformer_stats(config):  # @inspect config
    """Return symbols corresponding to various statistics of a Transformer."""
    num_params = 2*V*D + D*F*3*L + (2*D*N*H + 2*D*K*H)*L
    parameter_size = num_params * 2  # 2 for bf16

    kv_cache_size = S * (K*H) * L * 2 * 2  # 2 for key + value, 2 for bf16

    memory = B * kv_cache_size + parameter_size
    latency = memory / memory_bandwidth
    throughput = B / latency

    num_params = num_params.subs(config).simplify()  # @inspect num_params
    memory = memory.subs(config).simplify()  # @inspect memory
    latency = latency.subs(config).simplify()  # @inspect latency
    throughput = throughput.subs(config).simplify()  # @inspect throughput

    return num_params, memory, latency, throughput

def llama2_13b_config(args={}):
    return {S: 1024, D: 5120, F: 13824, N: 40, K: 40, H: 128, L: 40, V: 32000, memory_bandwidth: 3.35e12, **args}
```

And the arithmetic-intensity check for FlashAttention from [`lecture_10.py:210–221`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_10.py#L210-L221):

```python
    assert flops == 4*B*S*T*D
    assert bytes_transferred == 4*B*S*D + 4*B*T*D
    intensity = (flops / bytes_transferred).simplify()  # @inspect intensity
    assert intensity == S*T / (S + T)

    prefill_intensity = intensity.subs(T, S).simplify()  # @inspect prefill_intensity
    assert prefill_intensity == S/2  # Good!
    generate_intensity = intensity.subs(T, 1).simplify()  # @inspect generate_intensity
    assert generate_intensity < 1  # Bad!
```

---

## 6. Spring 2025 -> Spring 2026 Delta

Comparing the S2025 and S2026 `lecture_10.py`, plus [narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-10.md):
- **Updated scale & serving stack:** S2025 cited OpenAI ~100B words/day & Cursor ~1B lines/day; S2026 cites OpenAI **~8.6T tokens/day** vs. DeepSeek-V4 trained on **32T tokens** (~3.7 days of tokens, ~11 days of compute at 3× FLOPs/token), adds **agents** ("number of tokens generated can grow unbounded"), and updates the open-source serving list to **vLLM**, **SGLang** (RadixAttention for agentic prefix reuse), **TensorRT-LLM**, and **llama.cpp**.
- **Architecture section reorganized:** S2025 had a standalone `alternatives_to_the_transformer()` function (SSMs, Mamba, Jamba, BASED, MiniMax-01, Diffusion LMs). S2026 removes that standalone function from `lecture_10.py` and adds **DeepSeek-V4** sparse/compressed attention coverage in the KV-cache discussion (and moves attention alternatives into S2026 L04).
- **Quantization refreshed:** S2026 adds an affine quantization demo ($x = 5.2342, s = 0.1, z = 4 \implies x_q = 56, \hat{x} = 5.2$) and **GPTQ** (Hessian-based PTQ), while replacing the separate `LLM.int8()` subsection with a sharper QAT vs. PTQ vs. AWQ framing.
- **Framework rename:** `execute_util` $\to$ `edtrace`. Terminology shifts from "memory-limited" / "speculative decoding" to "memory-bound" / "speculative sampling."

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

- **Thinking batching solves decode bottlenecks:** Batching raises MLP arithmetic intensity ($I \approx B$), but leaves decode attention intensity stuck at $S/(S+1) < 1$.
- **Decimal GB vs. binary GiB confusion:** For Llama 2 13B at $B=64, S=1024$, KV cache is **53.69 GB** (decimal, $10^9$) = **50.00 GiB** (binary, $2^{30}$). Total memory is 79.72 GB (74.24 GiB) — barely fitting an 80 GB H100 *without* activation/runtime overhead.
- **Theoretical upper bound vs. reality:** The `memory / bandwidth` formula assumes perfect overlap and zero overhead (no kernel launch, sampling, fragmentation, or sync cost). In this model $B=1 \to 64$ gives 21.6x throughput at 3.0x latency, not 64x.
- **Confusing GQA parameter count:** Dropping KV heads from $K=40$ to $K=8$ on Llama 2 13B also shrinks the parameter count by ~13% (13.015B $\to$ 11.338B), not just the KV cache.
- **LLM.int8() speed trap:** Preserving outlier channels in `fp16` preserves accuracy, but mixed-precision dispatch makes `LLM.int8()` **15–23% slower** than `fp16` (`lecture_10.py:427`).
- **Forgetting MLA's RoPE caveat:** Vanilla MLA cannot apply RoPE to the compressed latent $c$, so DeepSeek-V2 stores an extra 64 RoPE dims ($512 + 64 = 576$).

---

## 8. Cross-Lecture Connections & Assignments

- **Unit home:** [Unit 2: Systems](../units/02-systems.md).
- **Tokenization & sequence lengths:** [Lecture 1: Overview & Tokenization](01-overview-tokenization.md) sets the token-per-byte ratio that determines decode steps and KV-cache growth per character.
- **Arithmetic intensity & GPU hardware:** [Lecture 5: GPUs](05-gpus.md) and [Lecture 6: Kernels & Triton](06-kernels-triton.md) (FlashAttention).
- **Serving parallelism at scale:** [Lecture 7: Parallelism Basics](07-parallelism-basics.md) and [Lecture 8: Parallelism Implementation](08-parallelism-implementation.md) (tensor/pipeline/expert parallelism & collectives for multi-GPU serving).
- **Why KV reduction connects to architecture:** [Lecture 3: Architectures & Hyperparameters](03-architectures-hyperparameters.md) and [Lecture 4: Mixture of Experts](04-mixture-of-experts.md).
- **Why inference drives training design:** [Lecture 9: Scaling Laws — Basics](09-scaling-laws-basics.md) and [Lecture 11: Scaling Laws — Details](11-scaling-laws-details.md) (inference-aware over-training).
- **RL rollouts depend on inference:** [Lecture 16: RLVR](16-alignment-rlvr.md) & [Assignment 5](../assignments.md).
- **S2026 Guest Lecture companion:** [Lecture 18: Full-Stack Innovation for Language-Model Inference (S2026)](18-guest-dan-fu-inference-2026.md) (Dan Fu, `s2026-L18`).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 9. Sources & References

- **Spring 2025 lecture:** [`lecture_10.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_10.py)
- **Spring 2026 lecture:** [`lecture_10.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_10.py)
- **Community notes:** [Qihong Ruan, Spring 2025](https://github.com/QihongRuan/stanford-cs336-notes/blob/main/notes/lec10.md), [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-10.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture10)
- **Companion lesson and quiz:** [Lecture 10](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=10)
- **Key Papers & Resources:**
  - *The Scaling Book*: [Transformers](https://jax-ml.github.io/scaling-book/transformers/) · [Inference](https://jax-ml.github.io/scaling-book/inference/)
  - Ainslie et al. (2023) — *GQA* ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245))
  - DeepSeek-AI (2024) — *DeepSeek-V2 (MLA)* ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434))
  - Brandon et al. (2024) — *Cross-Layer Attention* ([arXiv:2405.12981](https://arxiv.org/abs/2405.12981))
  - Dettmers et al. (2022) — *LLM.int8()* ([arXiv:2208.07339](https://arxiv.org/abs/2208.07339))
  - Frantar et al. (2022) — *GPTQ* ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323))
  - Lin et al. (2023) — *AWQ* ([arXiv:2306.00978](https://arxiv.org/abs/2306.00978))
  - Muralidharan et al. (2024) — *NVIDIA Minitron pruning+distillation* ([arXiv:2407.14679](https://arxiv.org/abs/2407.14679))
  - Leviathan et al. (2022) — *Speculative Decoding* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192))
  - Chen et al. (2023) — *Speculative Sampling* ([arXiv:2302.01318](https://arxiv.org/abs/2302.01318))
  - Cai et al. (2024) — *Medusa* ([arXiv:2401.10774](https://arxiv.org/abs/2401.10774))
  - Li et al. (2024) — *EAGLE* ([arXiv:2401.15077](https://arxiv.org/abs/2401.15077))
  - Yu et al. (2022) — *Orca* ([OSDI 2022 PDF](https://www.usenix.org/system/files/osdi22-yu.pdf))
  - Kwon et al. (2023) — *vLLM / PagedAttention* ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180))
