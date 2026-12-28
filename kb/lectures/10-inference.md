# Lecture 10: Inference

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture** | 10 (`s2026-L10`) |
| **Title** | Inference |
| **Unit** | [Unit 2: Systems](../units/02-systems.md) |
| **Instructor** | Percy Liang |
| **Duration / Format** | 1:25:30 · Executable Python lecture (`lecture_10.py`, 611 lines) |
| **Video** | [Spring 2026](https://www.youtube.com/watch?v=EfM546A79aM&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV&index=10) ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)) |
| **Official Source** | [`lecture_10.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_10.py) |
| **Related Assignments** | None directly (connects conceptually to [Assignment 2: Systems](../assignments.md) and RL rollout serving in Assignment 5) |

---

## 2. Core Thesis & Big Picture

**Inference** is token generation from a *fixed* model. Training is paid once; inference is paid on every user request, benchmark evaluation, agent step, and RL rollout. For a heavily used model, inference compute soon passes training compute. For a sense of scale (two different companies), OpenAI's API processed ~8.6T tokens/day in late 2025 (6B per minute, ChatGPT not included), and DeepSeek-V4 Flash was trained on 32T tokens. That is ~3.7 days of token volume, or ~11 days of compute, since a training token costs ~3× a served one ($6N$ vs. $2N$ FLOPs, because of the backward pass). In chatbots, human reading speed caps output length; in **agents** (`query → internal trace → output for human`), nothing does.

One structural asymmetry governs the entire lecture:
- **Prefill / training** processes all tokens in parallel (high arithmetic intensity, **compute-bound**).
- **Autoregressive decode (generation)** emits one token per step ($T=1$), streaming weights and the KV cache from HBM every step (low arithmetic intensity, **memory-bound**).

Every optimization targets this bottleneck through one of three levers:
1. **Lossy shortcuts:** Shrink bytes transferred per step (smaller KV cache, quantization, structured pruning + distillation).
2. **Lossless shortcuts:** Exploit the check-vs.-generate asymmetry (**speculative sampling**).
3. **Dynamic-workload systems:** Maximize batch utilization and HBM efficiency under ragged live traffic (**continuous batching**, **selective batching**, **PagedAttention**, prefix reuse, separate prefill and decode GPUs).

---

## 3. Key Concepts & Mechanics

### 3.1 Ecosystem & Workload Metrics
- **Who serves models:** closed-model companies (OpenAI, Anthropic, Google) and hosts of open-weight models (Together, Fireworks, and others).
- **Open-source engines:**
  - **vLLM** (Berkeley): introduced PagedAttention; popular default.
  - **SGLang** (Stanford and Berkeley): introduced RadixAttention; strong when many calls share a prefix, as agents do.
  - **TensorRT-LLM** (NVIDIA): highly optimized for GPUs.
  - **llama.cpp**: C++ only, supports local CPU inference.
- **Metrics:**
  - **Time-to-first-token (TTFT):** Delay until the first generated token appears (dominated by prompt **prefill**; interactive UX).
  - **Latency (seconds/token):** Inter-token generation time for *one* query (interactive UX).
  - **Throughput (tokens/second):** Aggregate tokens/s across *many* queries (batch jobs, cost/token).

Raising batch size $B$ amortizes shared weight reads and raises throughput, while increasing per-token latency because each step reads a larger KV cache.

### 3.2 Transformer Notation, Prefill vs. Decode & Arithmetic Intensity
Using the Scaling Book's einops-style dimensions: $B$ (batch), $S$ (context length), $T$ (tokens processed in the current step), $D$ (model dim), $F \approx 4D$ (MLP hidden dim), $N$ (query heads), $K$ (KV heads/groups), $H$ (head dim), $L$ (layers), $V$ (vocabulary), with $D = NH$ and $N = KG$ (GQA group size $G$).

Naive autoregressive generation re-feeds the full history every step, costing $O(T^3)$ FLOPs to generate $T$ tokens (each pass is $O(T^2)$). Caching past keys and values in HBM (**KV cache**: $B \times S \times L \times K \times H$ for each of $K$ and $V$) removes redundant recompute and splits inference into two phases:

| Phase | Tokens / Step ($T$) | MLP Intensity ($B \cdot T \ll D, F$) | Attention Intensity (FlashAttention) | Typical Regime | Primary Metric |
|---|---|---|---|---|---|
| **Prefill** | $T = S$ (prompt length) | $B \cdot S$ (high) | $S / 2$ (clears ridge point at $S \gtrsim 590$; about 1,180 with causal masking, §4) | Compute-bound | TTFT |
| **Decode** | $T = 1$ (sequential) | $B$ (needs high concurrency) | $S / (S+1) < 1$ (independent of $B$) | Memory-bound | Latency & throughput |

**Why batching helps MLPs but not decode attention:**
- Every sequence in a batch multiplies by the **same** MLP weights ($W_{\text{up}}, W_{\text{gate}}, W_{\text{down}}$), so batching reuses each weight read $B$ times.
- Every sequence owns its **own** KV cache ($Q, K, V$ all depend on $B$), so $B$ cancels completely in attention's arithmetic intensity.

### 3.3 Lossy Shortcuts: Shrinking the KV Cache
- **Grouped-Query Attention (GQA; Ainslie et al. 2023):** $N$ query heads share $K$ KV heads ($1 < K < N$; MHA has $K=N$, MQA has $K=1$), cutting KV cache by $N/K$. On Llama 2 13B at $B=64$, $K=40 \to K=8$ cuts memory from 79.72 GB to 33.41 GB, latency from 23.80 ms to 9.97 ms, and raises throughput from 2,689 to 6,417 tok/s, while allowing $B=256$ to fit in 65.63 GB at 13,068 tok/s. *(Note: `lecture_10.py:397` has a copy-paste comment saying "Worse latency" for `k8_b64`, whereas latency actually drops from 23.80 ms to 9.97 ms.)* Ainslie et al. show GQA-8 nearly matching MHA on their tasks, though DeepSeek-V2 Table 8 shows a clear gap (7B, MMLU: MHA 45.2, GQA-8 41.2, MQA 37.9).
- **Multi-Head Latent Attention (MLA; DeepSeek-V2 2024):** Projects $h$ into a compact low-rank latent $c = W_c h$ of dimension $C$ (e.g., $NH=16{,}384 \to C=512$). Because RoPE acts directly on keys/queries, an extra 64 decoupled RoPE dims are cached ($512 + 64 = 576$ values per token per layer vs. $2 \cdot 16{,}384 = 32{,}768$, ~57× smaller). At decode time, $W^{UK}, W^{UV}$ absorb into $W^{UQ}$ and $W^O$ so full $K, V$ are never materialized. DeepSeek-V2 Table 9 reports MLA matching or slightly beating MHA.
- **Cross-Layer Attention (CLA; Brandon et al. 2024):** Shares KV caches across *layers* (just as GQA shares across heads), for another 2× reduction on top of MQA at nearly the same accuracy.
- **Local (Sliding-Window) & Hybrid Attention:** Restricts attention to a recent window $w$ (Longformer, Sparse Transformer, Mistral 7B), making KV cache independent of sequence length $S$ while effective context grows linearly with layers. Interleaving global layers among local layers preserves long-range recall.
- **DeepSeek-V4 Attention (1M context):** alternates two layer types, both of which also keep the last 128 tokens uncompressed ([report](https://arxiv.org/abs/2606.19348)):
  - **Compressed Sparse Attention (CSA):** merges the KV of every $m=4$ tokens into one entry, then applies **DeepSeek Sparse Attention (DSA)** to the merged entries: a small indexer scores them and each query attends only to the top $k$ (512 in Flash, 1,024 in Pro).
  - **Heavily Compressed Attention (HCA):** merges every 128 tokens into one entry and attends to all of them.
  - At 1M tokens of context, V4-Pro needs 27% of the FLOPs per token and 10% of the KV cache of V3.2.
- **Beyond standard attention:** Linear attention / SSMs (Mamba 2, GatedDeltaNet) replace the $O(S)$ KV cache with an $O(1)$ recurrent state, and diffusion LMs generate tokens in parallel; see [Lecture 4](04-attention-alternatives-moe.md) for architectural details.

### 3.4 Lossy Shortcuts: Quantization, Pruning & Distillation
- **Affine integer quantization:**
  $$x_q = \mathrm{round}\!\left(\frac{x}{s}\right) + z, \qquad \hat{x} = (x_q - z)s$$
  Lecture demo (`lecture_10.py:454–459`): $x = 5.2342,\; s = 0.1,\; z = 4 \implies x_q = 56 \implies \hat{x} = 5.2$.
- **Formats:**
  - `fp32` (4 B): training master weights and optimizer states.
  - `bf16` (2 B): default inference baseline.
  - `fp8` e4m3 (1 B): inference or careful training. The lecture lists $[-240, 240]$; the E4M3 format on H100 reaches $\pm 448$ ([Micikevicius et al. 2022](https://arxiv.org/abs/2209.05433)), while $\pm 240$ is an IEEE-style variant.
  - `int8` (1 B, $[-128, 127]$) and `int4` (0.5 B, $[-8, 7]$): inference-only, cheaper and less accurate.
- **Why direct INT8 broke (`LLM.int8()`; Dettmers et al. 2022):** from ~6.7B parameters up, ~0.1% of activation features take very large values and stretch the quantization range for everything else. `LLM.int8()` computes those features in FP16 and the rest in INT8. Accuracy recovers, but models up to 6.7B ran slower than in FP16, and BLOOM-176B ran slightly slower end to end.
- **QAT vs. PTQ vs. GPTQ:** **QAT** simulates quantize-dequantize during training (weights adapt, but requires expensive large-scale training). **PTQ** calibrates scales and zero points post-training on sample data; **GPTQ** (Frantar et al. 2022) uses second-order Hessian information to update remaining unquantized weights and compensate rounding error.
- **Activation-Aware Weight Quantization (AWQ; Lin et al. 2023):** Some activation channels have large magnitude, so the ~0.1–1% of weights hitting them matter disproportionately. While the lecture describes keeping those 0.1–1% in high precision and quotes `fp16 -> int3`, 4× lower memory, 3.2× speedup, in the paper mixed-precision fp16 is only the motivating ablation: the deployed method multiplies salient weight channels by a per-channel scale $s > 1$ and divides corresponding input activations by $s$ — preserving $(W \cdot s)(s^{-1}X) = WX$ while keeping all weights uniform low-bit (avoiding slow mixed-precision kernels) — and the ~4× memory saving and ~3.2× speedup are for **int4** vs. fp16 (int3 would be $16/3 \approx 5.3\times$). The speedup compares the authors' TinyChat engine with a Hugging Face FP16 baseline, so part of it comes from the engine.
- **Structured pruning + distillation ("rip out, then fix up"):** NVIDIA Minitron (2024) runs a small calibration set (1,024 samples) to rank importance of layers, heads, and hidden dimensions, removes low-importance structure, and distills the original teacher into the pruned student.
- **Two general recipes:** *From-scratch* (define faster architecture → train) vs. *distillation* (define faster architecture → initialize from original model → repair via distillation).

### 3.5 Lossless Shortcut: Speculative Sampling
Exploits the fact that **checking $k$ tokens in one parallel pass (weights read once) is much cheaper than generating $k$ tokens sequentially (weights read $k$ times)** (Leviathan et al. 2022; Chen et al. 2023):
1. A cheap **draft model** $p$ autoregressively proposes $k$ tokens (e.g., $k=4$).
2. The **target model** $q$ scores all $k$ tokens in a single parallel forward pass.
3. Scan left to right: accept proposed token $x$ with probability $\min(1, q(x)/p(x))$.
4. On the first rejection, emit a token from the normalized residual $\max(q-p, 0)$ and stop. (If all $k$ are accepted, emit one bonus token from $q$.)

Modified rejection sampling always emits at least one token (unlike plain rejection sampling, which loops) and is **mathematically exact**: $P[\text{emit } x] = q(x)$. Typical pairs: 70B/8B or 8B/1B, with the draft distilled toward the target. The lecture uses $p$ = draft, $q$ = target; Leviathan et al. swap them. **Extensions** improve drafting without a standalone model: **Medusa** adds extra parallel decoding heads; **EAGLE** feeds the target's high-level hidden features into a small draft module. EAGLE keeps the exact acceptance rule; Medusa's optional "typical acceptance" raises acceptance rate at the cost of no longer guaranteeing exact samples from $q$.

### 3.6 Handling Dynamic Workloads
Live traffic breaks static rectangular batching in three ways: asynchronous arrivals/completions, shared prefixes, and varying sequence lengths.
- **Continuous batching (Orca, OSDI 2022):** Static batching waits for the longest request. Orca re-forms the batch *every decode step*: finished sequences leave and waiting requests enter.
- **Selective batching:** Computes ragged attention **per sequence**, then concatenates non-attention token activations (e.g., lengths 3, 9, 5 $\to$ `[17, H]`) into one dense MLP matmul.
- **PagedAttention (vLLM, Kwon et al. 2023):** Reserving a contiguous KV buffer at maximum length causes **internal fragmentation** (reserved slots never filled) and **external fragmentation** (gaps between allocations); the authors measured that only 20.4–38.2% of KV memory held actual tokens. PagedAttention borrows OS paging: small fixed-size blocks, allocated on demand and located through a block table. Only the last block of each sequence is partly empty, and blocks can be shared between sequences (system prompts, parallel sampling) with **copy-on-write**. Throughput rises 2–4× at the same latency. The price is a 20–26% slower attention kernel, because of the block lookups.
- **RadixAttention (SGLang, Zheng et al. 2024):** Keeps finished caches in a tree of shared prefixes with least-recently-used eviction, so a later call skips prefill for the part it shares. The router must send the call to the machine that holds the prefix.
- **Prefill/decode disaggregation (Splitwise, DistServe; 2024):** Under continuous batching, a long prefill delays every other user's next token; splitting prefills into chunks only softens this. Disaggregation runs each phase on its own GPUs. In DistServe's 13B example, two prefill GPUs and one decode GPU serve 2.1× more requests per GPU than colocation. The price is moving each request's KV cache between GPUs. [Lecture 18](18-guest-dan-fu-inference-2026.md) continues from here.

---

## 4. Equations & Back-of-the-Envelope Rules

1. **Arithmetic intensity & H100 roofline ridge point** (`lecture_10.py:124–160`):
   - BF16 matmul $X(B\times D) \cdot W(D\times F)$:
     $$I_{\text{matmul}} = \frac{2BDF}{2BD + 2DF + 2BF} \xrightarrow{B \ll D,F} B$$
   - H100 SXM BF16 ridge point:
     $$I_{\text{H100}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ B/s}} \approx 295\text{ FLOPs/byte}$$
   - Compute-bound iff $B \gtrsim 295$. At $B=1$, intensity is $1$ (severely memory-bound).

2. **MLP & Attention arithmetic intensity** (`lecture_10.py:162–248`):
   - Gated MLP (`Wup`, `Wgate`, `Wdown`): $\text{FLOPs} = 6BTDF$, $\text{bytes} = 4BTD + 4BTF + 6DF \implies I_{\text{MLP}} \approx BT$ (for $BT \ll D,F$).
   - FlashAttention (MHA, $K=N$): $\text{FLOPs} = 4BSTD$, $\text{bytes} = 4BSD + 4BTD \implies I_{\text{attn}} = \dfrac{ST}{S+T}$.
     - Prefill ($T=S$): $S/2$ (causal masking halves FLOPs to $2BS^2D$, giving $S/4$; the lecture uses the unmasked $4BSTD$ form).
     - Decode ($T=1$): $S/(S+1) < 1$. Under GQA with group size $G = N/K$, decode attention intensity rises to $S/(1 + S/G) < G$, still far below 295.

3. **Transformer memory, latency, throughput** (`lecture_10.py:287–306`):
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

5. **Exactness proof for speculative sampling** (`lecture_10.py:523–532`, generalized to arbitrary vocabulary $\mathcal{V}$):
   With draft $p$, target $q$, acceptance probability $\min(1, q(x)/p(x))$, and rejection probability $\beta = 1 - \sum_{y} \min(p(y), q(y)) = \sum_y \max(q(y)-p(y), 0)$:
   $$P[\text{emit } x] = p(x)\min\!\left(1, \frac{q(x)}{p(x)}\right) + \beta \cdot \frac{\max(q(x)-p(x), 0)}{\sum_y \max(q(y)-p(y), 0)} = \min(p(x), q(x)) + \max(q(x)-p(x), 0) = q(x)$$
   *2-token specialization ($\{A, B\}$ with $p(A) > q(A),\, p(B) < q(B)$):* Residual $\text{norm}(\max(q-p, 0)) = [0, 1]$; $A$ is rejected with prob $1 - q(A)/p(A)$ and $B$ with prob $0$:
   $$P[\text{emit } A] = p(A)\frac{q(A)}{p(A)} + 0 = q(A), \qquad P[\text{emit } B] = p(B)\cdot 1 + p(A)\!\left(1 - \frac{q(A)}{p(A)}\right)\cdot 1 = q(B)$$

---

## 5. Code & Implementation Patterns

Code excerpts from the Spring 2026 course repo (`lecture_10.py`) are © Stanford University (MIT License).

Symbolic accounting model from [`lecture_10.py:287–329`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_10.py#L287-L329):

```python
def compute_transformer_performance_stats(config) -> TransformerPerformanceStats:
    num_params = 2*V*D + D*F*3*L + (2*D*N*H + 2*D*K*H)*L
    parameter_size = 2*num_params  # 2 for bf16
    kv_cache_size_per_seq = S * (K*H) * L * 2 * 2  # 2 for K+V, 2 for bf16

    memory = B * kv_cache_size_per_seq + parameter_size
    latency = memory / memory_bandwidth
    throughput = B / latency

    return TransformerPerformanceStats(
        num_params.subs(config).simplify(),
        memory.subs(config).simplify(),
        latency.subs(config).simplify(),
        throughput.subs(config).simplify(),
    )

def llama2_13b_config(args={}):
    return {
        S: 1024, D: 5120, F: 13824, N: 40, K: 40, H: 128, L: 40, V: 32000,
        memory_bandwidth: 3.35e12, **args
    }
```

FlashAttention arithmetic-intensity check (`lecture_10.py:235–248`) and affine quantization demo (`lecture_10.py:454–459`):

```python
assert flops == 4*B*S*T*D
assert bytes_transferred == 4*B*S*D + 4*B*T*D
intensity = (flops / bytes_transferred).simplify()
assert intensity == S*T / (S + T)
assert intensity.subs(T, S).simplify() == S/2  # Prefill
assert intensity.subs(T, 1).simplify() < 1     # Decode

# Affine quantization
x, scale, zero_point = 5.2342, 0.1, 4
x_quant = round(x / scale) + zero_point        # 56
x_approx = (x_quant - zero_point) * scale      # 5.2
```

---

## 6. Common Pitfalls, Gotchas & Subtle Facts

- **Assuming batching fixes decode attention:** Batching raises MLP arithmetic intensity ($I \approx B$), but leaves MHA decode attention pinned at $S/(S+1) < 1$ because each sequence owns its KV cache.
- **Decimal GB vs. binary GiB:** On Llama 2 13B at $B=64, S=1024$, KV cache is **53.69 GB** (decimal, $10^9$) = **50.00 GiB** (binary, $2^{30}$). Total memory is 79.72 GB (74.24 GiB) — barely fitting an 80 GB H100 *without* activation or runtime overhead.
- **Upper-bound model vs. real serving:** `memory / bandwidth` ignores kernel launches, sampling, fragmentation, and sync costs. Even in this ideal model, $B=1 \to 64$ yields 21.6× throughput at 3.0× latency, not 64×.
- **GQA shrinks parameters too:** Dropping KV heads from $K=40$ to $K=8$ on Llama 2 13B trims parameter count by ~13% (13.015B $\to$ 11.338B), not just the KV cache.
- **AWQ avoids mixed precision:** Keeping ~0.1–1% salient weights in fp16 is only the motivating ablation in Lin et al. (2023); the shipped algorithm rescales salient channels so all weights stay uniform low-bit.
- **MLA's RoPE caveat:** RoPE cannot be folded through the compressed latent $c$, so DeepSeek-V2 stores 64 extra decoupled RoPE dims ($512 + 64 = 576$).
- **Lecture source errata:** `lecture_10.py` lists `fp8 e4m3` range as $[-240, 240]$ (H100 E4M3 reaches $\pm 448$), cites `fp16 -> int3` for AWQ's 4×/3.2× numbers (the paper's numbers are for int4), and has a comment at line 397 saying "Worse latency" for GQA `k8_b64` when latency actually improves from 23.80 ms to 9.97 ms.

---

## 7. Cross-Lecture Connections & Assignments

- **Unit home:** [Unit 2: Systems](../units/02-systems.md).
- **Tokenization & sequence lengths:** [Lecture 1: Overview & Tokenization](01-overview-tokenization.md) sets the token-per-byte ratio that determines decode steps and KV-cache growth per character.
- **Attention alternatives & MoE:** [Lecture 3: Architectures & Hyperparameters](03-architectures-hyperparameters.md) and [Lecture 4: Attention Alternatives & Mixture of Experts](04-attention-alternatives-moe.md) (Mamba-2, GatedDeltaNet, sparse attention).
- **Arithmetic intensity & kernels:** [Lecture 5: GPUs & TPUs](05-gpus.md) and [Lecture 6: Kernels & Triton](06-kernels-triton.md) (FlashAttention).
- **Multi-GPU serving parallelism:** [Lecture 7: Parallelism in Code](07-parallelism-in-code.md) and [Lecture 8: Parallelism at Scale](08-parallelism-at-scale.md) (tensor/pipeline/expert parallelism and collectives).
- **Inference-aware training:** [Lecture 9: Scaling Laws — Basics](09-scaling-laws-basics.md) and [Lecture 11: Scaling Laws — Details](11-scaling-laws-details.md) (over-training smaller models to cut serving cost).
- **RL rollouts depend on inference:** [Lecture 16: RLVR](16-alignment-rlvr.md) & [Assignment 5](../assignments.md).
- **Guest lecture companion:** [Lecture 18: Full-Stack Innovation for Language-Model Inference](18-guest-dan-fu-inference-2026.md) (Dan Fu).
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md) · [2025 vs. 2026](../editions-2025-vs-2026.md).

---

## 8. Sources & References

- **Official Spring 2026 lecture:** [`lecture_10.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_10.py) · [YouTube recording](https://www.youtube.com/watch?v=EfM546A79aM)
- **Community notes:** [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-10.md)
- **Companion lesson and quiz:** [Lecture 10](https://tongbaojia.github.io/cs336-quiz/lecture.html?id=10)
- **Key Papers & Resources:**
  - *The Scaling Book*: [Transformers](https://jax-ml.github.io/scaling-book/transformers/) · [Inference](https://jax-ml.github.io/scaling-book/inference/)
  - Ainslie et al. (2023) — *GQA* ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245))
  - DeepSeek-AI (2024) — *DeepSeek-V2 (MLA)* ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434))
  - DeepSeek-AI (2026) — *DeepSeek-V4* ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348))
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
  - Zheng et al. (2024) — *SGLang / RadixAttention* ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104))
  - Patel et al. (2024) — *Splitwise* ([arXiv:2311.18677](https://arxiv.org/abs/2311.18677))
  - Zhong et al. (2024) — *DistServe* ([arXiv:2401.09670](https://arxiv.org/abs/2401.09670))

---

## 9. What Changed from 2025

- **Scale, agents, and serving stack:** Replaced 2025's OpenAI ~100B words/day and Cursor ~1B lines/day figures with OpenAI ~8.6T tokens/day vs. DeepSeek-V4's 32T training tokens; added agentic internal traces ("unbounded tokens") and updated the open-source stack to vLLM, SGLang (RadixAttention), TensorRT-LLM, and llama.cpp.
- **Attention coverage:** Dropped the standalone `alternatives_to_the_transformer()` section (Mamba, Jamba, BASED, MiniMax-01, Mercury Coder — attention alternatives moved to Lecture 4) and added **DeepSeek-V4** 1M-context attention (CSA, which includes DSA, and HCA).
- **Quantization:** Added the worked affine quantization demo ($x = 5.2342, s = 0.1, z = 4 \implies x_q = 56, \hat{x} = 5.2$) and GPTQ, dropping the separate `LLM.int8()` subsection in favor of a tighter QAT / PTQ / GPTQ / AWQ framing.
- **Code & terminology:** Migrated from `execute_util` to `edtrace`, wrapped performance outputs in `TransformerPerformanceStats`, and standardized wording to "memory-bound" and "speculative sampling."
