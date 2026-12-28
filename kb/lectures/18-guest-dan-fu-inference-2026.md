# Lecture 18 (Spring 2026 Guest Lecture): Full-Stack Innovation for Language-Model Inference

## 1. Header & Metadata

| Field | Value |
|---|---|
| **Lecture #** | 18 in the Spring 2026 playlist; listed as Lecture 19 on the [course schedule](https://cs336.stanford.edu/) |
| **Title** | Full-Stack Innovation for Language-Model Inference |
| **Unit** | [Unit 2: Systems](../units/02-systems.md) (Guest Lecture: Inference Systems, Kernels & Recurrent Architectures) |
| **Instructor / Speaker** | Dan Fu (UCSD & Together AI) |
| **Edition** | Spring 2026 (June 3, 2026; uploaded June 5, 2026) |
| **Duration** | `1:11:40` |
| **Channel** | Stanford Online |
| **Official Video** | [https://www.youtube.com/watch?v=9EEm4iMAF5s](https://www.youtube.com/watch?v=9EEm4iMAF5s) |
| **Playlist** | [Spring 2026 (`PLoROMvodv4rMqXOcazWaTUHhq-yembLCV`)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) — index 18 |
| **Official Repo Materials** | None (`stanford-cs336/lectures` ends at `lecture_17.py`; no `.py` or `.pdf` for L18) |

> **Sources:** No official slides or code were published. Quotes, timestamps, and numbers are grounded in the auto-captioned [transcript](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture18), cross-checked against [narain1's notes](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-18.md). Dan Fu notes that his high-level systems slides were AI-generated (Nano Banana Pro, adapted from his student Austin's deck) and are reliable only at a high level, not in fine diagram text (`00:07:34--00:08:10`).

---

## 2. Core Thesis & Big Picture

Training produces a fixed set of weights; **inference** is the live system that runs them for users:

> "You can think of inference as the engine that turns electricity into intelligence." — Dan Fu, `00:05:07--00:05:18` ([05:07](https://www.youtube.com/watch?v=9EEm4iMAF5s&t=307s))

Fu's thesis is **full-stack co-design**: improving one layer moves the bottleneck to another, so cluster routing, GPU kernels, and model architecture have to be designed together. The talk develops this in three acts:

1. **Production inference systems & traffic structure** — token lifetime, workload distributions, prefill/decode disaggregation, the HBM→DRAM→SSD KV hierarchy, production-only failure modes, and cache-aware prefill routing.
2. **Decode megakernels** — fusing across operators into a persistent CUDA/ThunderKittens kernel that treats a GPU's SMs as a distributed scheduler and overlaps HBM loads with compute.
3. **Parcae (stable looped transformers)** — adding recurrence $T$ as a third scaling axis alongside parameters $N$ and data $D$, stabilized via spectral-radius control ($\rho(A) < 1$) to cut weight memory.

---

## 3. Key Concepts & Mechanics

### 3.1 Lifetime of a Token & Workload Shape
Live serving runs a continuous scheduling–execution–sampling loop rather than a uniform forward pass (`00:07:34--00:09:38`, `00:13:49--00:16:21`):
1. **Tokenization** of incoming text.
2. **Routing & scheduling** onto worker pools (often split across disaggregated prefill and decode nodes).
3. **Prefix / KV-cache lookup** to separate cached prefixes from novel suffixes.
4. **Prefill** of uncached prompt tokens.
5. **Autoregressive decode** across model shards (tensor, expert, or context parallelism as model size and context demand).
6. **Sampling, stop/tool-call handling, safety checks**, and streaming detokenization.

Serving design starts from the **workload distribution**, not an imaginary average request (`00:09:38--00:13:45`): input length, output length (including hidden reasoning tokens), turns per session, inter-turn delay (voice chat vs. async coding agents vs. week-long chats), prefix-hit fraction, and concurrency. SLA metrics capture orthogonal bottlenecks:
- **TTFT (Time to First Token):** queueing + prefill of uncached prompt tokens.
- **TBT / TPOT / ITL (Time Between Tokens / Time Per Output Token / Inter-Token Latency):** per-step autoregressive decode latency.
- **Throughput (tokens/s):** aggregate system capacity; larger batches amortize weight loads but raise per-token latency and KV-memory pressure.

### 3.2 Prefill vs. Decode Asymmetry, Disaggregation & Hardware Topology
- **Prefill** (`00:14:20--00:14:57`): processes all unseen prompt tokens in parallel (e.g., 10,000 tokens in, 1 token out)—identical to a training forward pass without backward. High arithmetic intensity; **compute-bound**.
- **Decode** (`00:14:57--00:15:40`, `00:20:14--00:20:25`): generates 1 token/step sequentially (or ~3–4 tokens/step under speculative decoding). Small-batch decode performs minimal arithmetic while streaming full weights and KV state from HBM; **memory-bandwidth-bound**.
- **Prefill/decode disaggregation** (`00:19:58--00:21:52`): placing prefill and decode on separate worker pools prevents long prefills from stalling interactive decode and enables heterogeneous hardware specialization (Fu's example is NVIDIA planning to pair its GPUs for prefill with Groq LPU chips for decode; Fu says NVIDIA "bought" Groq, while the December 2025 deal was [reported](https://www.cnbc.com/2025/12/24/nvidia-buying-ai-chip-startup-groq-for-about-20-billion-biggest-deal.html) as a technology license plus hiring. Fu also mentions OpenAI–Cerebras and SambaNova).
- **Large-scale sharding & fault tolerance** (`00:19:03--00:19:58`, `00:29:56--00:31:29`): trillion-parameter models on 280 GB-class GPUs require tensor parallelism (TP) or MoE expert parallelism (EP); 72-GPU Grace Blackwell **NVL72** domains and million-token contexts (context parallelism) make single-GPU and NVLink cable failures a first-order reliability problem.

### 3.3 Continuous Batching, Prefix Reuse & the KV Memory Hierarchy
- **Continuous batching** (`00:16:23--00:18:02`): schedules at iteration granularity, retiring completed sequences and admitting arrivals whenever both compute and KV-cache memory permit.
- **Prefix caching** (`00:18:02--00:19:03`): indexes shared prefixes (system prompts, multi-turn histories, reused documents) in a radix tree/trie to skip redundant prefill compute.
- **KV cache as an OS memory hierarchy** (`00:25:33--00:29:54`): hot blocks live in **GPU HBM**, warm blocks in **CPU DRAM**, and cold blocks on **SSD / global storage**. Host-side bottlenecks matter directly: an underpowered CPU or slow host DRAM link can bottleneck an expensive GPU node during KV offload/reload (`00:26:12--00:26:52`). Because optimal eviction requires future access knowledge, serving stacks pair LRU-like heuristics with application-level predictive prefetching (e.g., promoting a chat's KV blocks when a user opens an old thread).

### 3.4 Production-Only Failures & Observability
At trillions of tokens/day, defects occurring at $\le 0.001\%$ surface reliably and get amplified by autoregressive conditioning (`00:22:03--00:25:33`):
- **Rare kernel NaNs in logits** → sampling collapses into repeated tokens (`"hi hi hi..."`) or punctuation loops (`00:22:40--00:23:15`).
- **Broken tool-call termination** → missed stop/return transitions trap models in tens-of-thousands-of-tokens retry loops (`00:23:15--00:24:11`).
- **Off-by-one GPU memory read** (`00:24:11--00:25:33`): reading uninitialized GPU memory into attention emits a single stray Chinese character, after which the model coherently switches language (initially misattributed to quantization or Chinese fine-tuning across multiple providers):
  > "there was just an off by one error in one of the kernels and it would be a very subtle bug. So sometimes um you would read in some extra uninitialized memory space um in from your GPU run it through attention then at the end of that whole process you get a random Chinese character" — `00:24:46--00:25:08`
- **Takeaway:** production observability must monitor token repetition, completion-length shifts, language distributions, NaN rates, and replayable request traces—not just crashes.

### 3.5 Cache-Aware Prefill Routing
In multi-turn traffic (e.g., ~10 turns/conversation $\implies$ ~10% fresh cold prompts with thousands of uncached tokens vs. ~90% warm follow-ups), co-scheduling cold misses and warm turns on the same prefill pool creates head-of-line interference (`00:31:31--00:33:37`). A ~2-line router splitting low-cache-hit cold prefills and high-cache-hit warm prefills across separate prefill pools yields **up to 40% faster serving** in the talk. Together's post on the method, [cache-aware prefill–decode disaggregation](https://www.together.ai/blog/cache-aware-disaggregated-inference), reports up to 35–40% more sustainable requests per second than ordinary disaggregation, on B200 GPUs with a synthetic coding-agent workload:

> "send it to one set of GPUs so that those can all process things together and then send all my other warm requests to another set of prefill nodes. Turns out if you do this you can get up to 40% faster serving" — `00:33:01--00:33:26`

### 3.6 Megakernels for Decode
Operator-per-kernel execution leaves SMs idle due to kernel launch/teardown gaps, HBM round-trips for intermediates, dependency bubbles, and **tail effects** across the GPU's many SMs:
> "on a H100 there's 132 of these. On the B200 there's I think 148 etc." — `00:36:15--00:36:30`

A **megakernel** (Stanford + Together collaboration; demonstrated on a **Llama-1B** layer/model, `00:34:25--00:34:32`, `00:38:30--00:38:42`) treats the GPU as a distributed system of SMs: one persistent kernel runs a sequence of sub-operator instructions, planned ahead of time, and overlaps memory loads with compute (`00:38:42--00:40:40`; [blog post](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)):
1. Start loading the KV cache while Q/K/V projection and RoPE are still executing.
2. Prefetch output-projection ($W_O$) weights before attention finishes.
3. Begin reductions as soon as partial dependencies complete.

Implemented with **ThunderKittens** (`00:40:42--00:40:56`), Fu reports:
- **30–70% speedups** on an attention inference kernel (`00:38:25--00:38:30`).
- **72% H100 HBM bandwidth utilization** on the shown decode benchmark (`00:41:11--00:41:32`). The May 2025 blog post reports 78% for Llama-3.2-1B with a single sequence, where vLLM and SGLang reach at most 50%.

**Limits & engineering tradeoffs** (Q&A):
- **Extreme labor cost** (`01:03:42--01:04:44`): one skilled kernel engineer over a full year covers roughly **1 hardware target, 2–3 models, and batch sizes 1–16** ("You go batch size 17, you're like, nope, start over."). Automated compilers remain an open challenge.
- **Multi-GPU communication** (`01:10:27--01:11:28`): NCCL collectives *can* be fused into a megakernel, but collective latency still frequently bounds execution. Targeted block-level megakernels—such as DeepSeek's fused **MoE inference layer**—are often more practical than whole-model megakernels.

### 3.7 Parcae: Stable Looped Transformers
**Parcae** (UCSD lab: Hayden, Zachary, Taylor; `00:42:01--00:42:12`) reuses a shared transformer block $R_\theta$ for $T$ loop iterations, decoupling FLOPs and effective depth from unique parameter count.

**Why naive looping fails (`00:45:38--00:46:32`, `00:52:26--00:53:15`):** Prior looped models (e.g., Recurrent Depth from Tom Goldstein's group at UMD) diverge in ~9/10 learning-rate sweeps, producing NaNs and loss spikes unless pinned to a narrow LR (e.g., `2e-4`) or patched with per-layer norms. Simply adding post-hoc norms does not fix the root cause: the model pushes activation norms upward for representational separation while normalization forces them back to 1, generating opposing pressures that trigger loss spikes even when state norms appear bounded.

**Residual dynamical-system stabilization (`00:46:38--00:52:37`):** Observing that per-step residual deltas are empirically small, Parcae isolates transformer nonlinearities (attention, FFN, activations) into $R(h_t, x)$ and analyzes the linearized pathway $h_{t+1} = Ah_t + Bx + R(h_t, x)$. Dropping $R$ gives $h_T = A^T h_0 + \sum_{i=0}^{T-1} A^i B x$, whose stability is governed by the **spectral radius** $\rho(A) = \max_j \lvert\lambda_j(A)\rvert$:
- Prior designs chose $A = I$ (marginally stable) or unconstrained learnable $A$ (unstable).
- Drawing on SSM theory, Parcae parameterizes $A$ as "effectively a negative diagonal matrix" (`00:51:29--00:51:40`—i.e., negative continuous-time eigenvalues that discretize inside the unit disk so $\rho(A) < 1$ and $A^T \to 0$; the [paper](https://arxiv.org/abs/2604.12946) uses $A = \mathrm{diag}(-\exp(a))$ with learned $a$ and $\bar{A} = \exp(\Delta A)$, so every eigenvalue lies in $(0,1)$ by construction) and applies a simple linear norm to $B$ (applied once per input injection, not exponentiated).
- **Result (`00:51:55--00:54:13`):** stable loss curves even at **`lr = 6e-4`** (where the unconstrained baseline's state norm blows up to **$10^{19}$**), outperforming prior Recurrent Depth models and a strong fixed-depth NanoChat-style baseline. The paper reports up to 6.3% lower validation perplexity than earlier looped models, and a 770M Parcae roughly matching a 1.3B Transformer trained on the same data (25.07 vs. 25.45 on the CORE benchmark). The stability guarantee covers only the linear part; at 1.3B the authors still hit late loss spikes, fixed by one extra normalization before the loop.

**Recurrence scaling & inference benefits:**
- **Scaling laws (`00:54:13--00:59:30`):** Holding $N$ fixed across IsoFLOP curves, optimal loop count $T$ shifts **upward** with training data $D$ ("down and to the right" power law). At fixed $N$ and equal training FLOPs, allocating compute to more loop iterations yields lower validation loss than fixed depth. Preliminary 3D $(N, D, T)$ fits suggest scaling all three jointly, though practical allocation depends on deployment constraints (`01:06:35--01:07:54`).
- **Inference gains (`01:02:09--01:03:25`):** Fewer unique parameters free HBM for KV cache, cut required GPU count and cross-GPU communication, and could eventually cross hardware capacity thresholds—keeping a compact loop resident in a megakernel or on-chip SRAM (e.g., ~250 MB LPUs; the newer [Groq 3 LPU](https://www.nvidia.com/en-us/data-center/lpx/) has 500 MB; still a hope, as blocks are not yet small enough). Two catches the talk does not cover. Until the loop fits on the chip, every iteration reads its weights from HBM again, so looping saves capacity but not bandwidth. And each iteration normally keeps its own KV cache, so the cache grows with $T$ unless iterations share it, as the same lab's later paper [BeNice!](https://arxiv.org/abs/2610.31633) proposes.
- **Post-hoc looping caveat (`01:00:46--01:01:58`):** Repeating 2–3 layers of a pretrained Qwen model improved math benchmarks without retraining, but Fu explicitly stressed the mechanism is unexplained and under investigation.

### 3.8 Hardware–Model–Workload Co-Design
- **Hardware-first order (`01:04:47--01:06:14`):** Size the model for **memory capacity and KV headroom** first (e.g., fitting on a Cerebras wafer or target HBM with KV slack), then align with native quantization formats—e.g., **NVFP4** (NVIDIA-proprietary, used in Nemotron) vs. **MXFP4** (AMD / OCP standard)—and accelerator software stacks.
- **Workload-driven architecture (`01:07:56--01:09:59`):** Multi-turn agentic workloads treat hot KV cache as a core asset (favoring DeepSeek **MLA**, GQA, and FP8/FP4 KV compression). One-shot batch processing (translation, search embeddings) cares less about KV persistence and can drop causal decoding for bidirectional encoders (**BERT**) or encoder–decoder hybrids (**T5**).

---

## 4. Equations & Back-of-the-Envelope Rules

*(The lecture presents these relations conceptually; the standard formulations below match the core lectures and transcript dynamics.)*

| Equation | Meaning & Variables |
|---|---|
| $p(x_{S+1:S+T}\mid x_{1:S}) = \prod_{t=1}^{T} p(x_{S+t}\mid x_{1:S+t-1})$ | Autoregressive decode over $T$ generated tokens given prompt length $S$. |
| $I = F / M$ vs. $I_{\text{device}} = P / B_{\text{mem}}$ | Arithmetic intensity (FLOPs/byte) vs. hardware roofline ridge point (peak FLOP/s divided by HBM bandwidth; ~295 FLOP/B on H100 BF16). When $I < I_{\text{device}}$, the kernel is memory-bandwidth-bound. |
| $M_{\text{KV}} \approx 2 B S L n_{\text{kv}} d_h q$ | KV-cache bytes for $B$ active sequences, length $S$, $L$ layers, $n_{\text{kv}}$ KV heads, head dim $d_h$, $q$ bytes/element. |
| $\mathrm{route}(r) = \begin{cases}\text{cold pool}, & \mathrm{hit}(r) < \tau \\ \text{warm pool}, & \mathrm{hit}(r) \ge \tau\end{cases}$ | Conceptual cache-aware prefill router separating low-hit cold misses from high-hit warm follow-ups. |
| $h_{t+1} = A h_t + B x + R(h_t, x)$ | Residual dynamical-system decomposition used in Parcae's stability analysis. |
| $h_T = A^T h_0 + \sum_{i=0}^{T-1} A^i B x$ | Closed-form linearized trajectory ($R=0$), showing $A^T$ governs stability while $B$ enters linearly. |
| $\rho(A) = \max_j \lvert\lambda_j(A)\rvert < 1$ | Discrete spectral-radius stability condition so powers $A^T \to 0$ instead of exploding exponentially. |
| $C_{\text{train}} \propto N D T$ | Not from the talk: approximate training-FLOP scaling when most parameters $N$ reside inside a block looped $T$ times over $D$ tokens. |

**Worked numerical example (stability, from the talk at `00:50:39--00:50:49`):** For a scalar $A = 2$ looped $T = 16$ times, $A^{16} = 2^{16} = 65{,}536$—showing why even modest eigenvalues above 1 cause hidden states and losses to explode over repeated iterations.

---

## 5. Code & Implementation Patterns

There are **no official code files** for Spring 2026 Lecture 18 in `stanford-cs336/lectures`. Related CS336 implementations referenced conceptually in this talk live in:
- Core inference & KV-cache mechanics: [`lecture_10.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_10.py) (S2025) and [`lecture_10.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_10.py) (S2026)
- Triton / GPU kernel fundamentals: [`lecture_06.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_06.py) and [`lecture_06.py`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_06.py)
- External CUDA kernel library cited in talk (`00:40:42--00:40:56`): **ThunderKittens** (low-level shared-memory / tile primitive library used to build the decode megakernel)

---

## 6. Spring 2025 → Spring 2026 Delta

**New guest lecture in Spring 2026.** Spring 2025 featured two different unrecorded guest lectures (L18 Junyang Lin / Qwen and L19 Mike Lewis / Llama; see [19-guests-without-recordings.md](19-guests-without-recordings.md)). The Spring 2026 schedule lists two guest lectures—Daniel Selsam (L18, not in the public playlist) and Dan Fu (L19, published as video 18 in the Spring 2026 playlist, hence numbered L18 here).

---

## 7. Common Pitfalls, Gotchas & Subtle Facts

- **Optimizing a single aggregate metric (`tokens/s`):** masks TTFT spikes, tail latency, and cold-vs.-warm traffic interference.
- **Confusing spectral radius with a matrix norm:** Fu informally says *"basically like another word for norm"* (`00:50:13`), which captures the asymptotic decay intuition for $\rho(A) < 1$, but strictly $\rho(A)$ governs $\lim_{T\to\infty} \|A^T\|^{1/T}$ (non-normal matrices can exhibit transient growth even when $\rho(A) < 1$).
- **Confusing continuous-time negative diagonal with discrete stability:** Fu's "negative diagonal matrix" (`00:51:29`) reflects SSM continuous-time convention ($A_{\text{cont}} = \mathrm{diag}(-d_i)$ with $d_i, \Delta > 0 \implies \bar{A} = \exp(\Delta A_{\text{cont}}) = \mathrm{diag}(e^{-\Delta d_i})$, whose eigenvalues lie in $(0,1)$ so $\rho(\bar{A}) < 1$); an undiscretized discrete entry $<-1$ would diverge in magnitude.
- **Assuming post-hoc LayerNorm/RMSNorm cures loop instability:** clamping exploding states creates opposing expansion-vs.-normalization gradients that still produce loss spikes (`00:52:37--00:53:15`).
- **Assuming megakernels are strictly optimal:** they trade generality for speed—~1 engineer-year covers one hardware generation, 2–3 models, and batch sizes 1–16 (`01:03:42--01:04:11`).
- **Assuming fusion removes multi-GPU latency:** fusing NCCL collectives into a megakernel cannot eliminate collective network latency (`01:10:27--01:11:02`).
- **Auto-caption transcription traps:** YouTube captions render **Parcae** as `"parse"`, `"parse a"`, `"parade"`, or `"PERS"` (and Whisper notes render `"Per Se"`), `"kernel"` as `"corner"` (`00:38:25`), `"NCCL"` as `"nickel"` (`01:10:38`), `"NVL72"` as `"NVL sendme 2"` (`00:29:56`), and `"B matrix"` as `"speed matrix"` (`00:51:40`).

---

## 8. Cross-Lecture Connections & Assignments

- **Unit home:** [Unit 2: Systems](../units/02-systems.md).
- **Inference foundations:** [Lecture 10 — Inference](10-inference.md) (KV caching, prefill/decode intensity, speculative decoding, continuous batching, PagedAttention)
- **Architectures & MoE:** [Lecture 03 — Architectures & Hyperparameters](03-architectures-hyperparameters.md) (GQA/MLA, attention variants & KV reduction) and [Lecture 04 — Mixture of Experts](04-attention-alternatives-moe.md) (active vs. total params, routing & expert serving)
- **GPU hardware & rooflines:** [Lecture 05 — GPUs & TPUs](05-gpus.md) (H100/B200 SMs, HBM bandwidth, arithmetic intensity)
- **Kernels & fusion:** [Lecture 06 — Kernels & Triton](06-kernels-triton.md) (FlashAttention tiling, SRAM vs. HBM, kernel fusion)
- **Parallelism & collectives:** [Lecture 07 — Parallelism in Code](07-parallelism-in-code.md) & [Lecture 08 — Parallelism at Scale](08-parallelism-at-scale.md) (TP, EP, context parallelism, NCCL latency)
- **Scaling laws:** [Lecture 09](09-scaling-laws-basics.md) & [Lecture 11](11-scaling-laws-details.md) (extending $(N, D)$ scaling with recurrence $T$)
- **Edition & companion guest lecture:** [2025 vs. 2026](../editions-2025-vs-2026.md) · [Lecture 19 (S2025 Guest Status)](19-guests-without-recordings.md).
- **Assignments:** [Assignments Guide](../assignments.md) — connects directly to **Assignment 2 (Systems: profiling & Triton FlashAttention-2)** and **Assignment 3 (Scaling laws)**.
- **Course maps & references:** [Big Picture](../big-picture.md) · [Dependency Graph](../dependency-graph.md) · [Concepts](../concepts.md) · [Formulas](../formulas.md).

---

## 9. Sources & References

- **Community notes:** [narain1, Spring 2026](https://github.com/narain1/stanford-cs336-2026-notes/blob/main/lecture-18.md)
- **Spring 2026 transcript:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes/tree/main/cs336-2026/lecture18)
- **Companion essay:** [Chapter 18](https://tongbaojia.github.io/cs336-quiz/book.html#l-18)
- **Together AI:** [Cache-aware prefill–decode disaggregation](https://www.together.ai/blog/cache-aware-disaggregated-inference) · [Parcae](https://www.together.ai/blog/parcae)
- **Hazy Research (Stanford):** [Look Ma, No Bubbles!](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) (the Llama-1B megakernel)
- **Paper:** [Parcae, arXiv:2604.12946](https://arxiv.org/abs/2604.12946)
- **Video:** [Dan Fu, Spring 2026 guest lecture](https://www.youtube.com/watch?v=9EEm4iMAF5s)
