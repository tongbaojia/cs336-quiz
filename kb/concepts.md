# CS336 Concepts Glossary (A–Z)

Consolidated glossary of **100 high-signal CS336 terms** (Spring 2025 + Spring 2026) with crisp 1–2 sentence definitions and relative links to their primary lecture pages.

## A

- **Activation Checkpointing (Recomputation):** Discarding intermediate activations during the forward pass and recomputing them during backward to trade cheap FLOPs for scarce HBM memory ($O(\sqrt{L})$ activation memory for $L$ layers). Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md).
- **Activation Memory:** Non-static GPU memory storing intermediate layer tensors needed for backpropagation, scaling as $sbh(34 + 5as/h)$ per Transformer layer without parallelism or recomputation. Primary: [L07](lectures/07-parallelism-basics.md).
- **AdamW:** Adaptive optimizer maintaining first ($m$) and second ($v$) gradient moments with **decoupled** weight decay (separate from gradient scaling). In mixed precision it drives static training memory to `16 B/param` (with FP32 master + FP32 moments) or `12 B/param` (BF16 moments). Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L07](lectures/07-parallelism-basics.md), [Assignments](assignments.md).
- **All-Gather:** Collective where every rank shares a shard and receives the concatenated full tensor from all ranks. Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **All-Reduce:** Collective summing/reducing tensors across all ranks so every rank holds the full result; decomposes bandwidth-optimally as $\mathrm{AllGather}(\mathrm{ReduceScatter}(x))$. Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **All-to-All:** Collective where each rank sends a distinct slice to every other rank, forming the communication backbone of Expert Parallelism in MoE models. Primary: [L04](lectures/04-mixture-of-experts.md), [L07](lectures/07-parallelism-basics.md).
- **Arithmetic Intensity ($I$):** Ratio of compute performed to bytes moved ($\text{FLOPs}/\text{byte}$). Comparing $I$ to a GPU's ridge point ($P_{\max}/B$) determines whether a kernel is compute-bound or memory-bound. Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md).
- **Auxiliary-Loss-Free Balancing:** DeepSeek-V3's MoE load-balancing method that adds an online-updated per-expert bias $b_i$ only to top-$k$ routing selection scores (not final gate weights), balancing load without interfering with LM gradients (still paired with a light sequence-wise auxiliary loss). Primary: [L04](lectures/04-mixture-of-experts.md).
- **AWQ (Activation-Aware Weight Quantization):** Post-training quantization method that protects the `0.1–1%` salient weights identified by activation magnitude in higher precision (`fp16 -> int3`: ~4× memory cut, 3.2× speedup). Primary: [L10](lectures/10-inference.md).

## B

- **Bank Conflict:** Serialization inside GPU **shared memory (SRAM)** when multiple threads in a warp access distinct addresses mapping to the same one of 32 memory banks; resolved via swizzling. Primary: [L06](lectures/06-kernels-triton.md).
- **Bloom Filter:** Space-efficient probabilistic set structure using a bit array of length $m$ and $k$ hash functions for exact deduplication; zero false negatives and tunable false-positive rate $f = (1-(1-1/m)^{kn})^k$. Primary: [L14](lectures/14-data-processing.md).
- **BPB (Bits-Per-Byte):** Tokenizer-invariant cross-entropy metric measuring average negative log-likelihood in bits per raw UTF-8 byte rather than per token. Primary: [L12](lectures/12-evaluation.md).
- **BPE (Byte-Pair Encoding):** Greedy subword tokenization algorithm that iteratively merges the most frequent adjacent byte pair into a new token, trading vocabulary size for shorter sequences (~4 bytes/token). Primary: [L01](lectures/01-overview-tokenization.md).
- **Bradley-Terry Model:** Probabilistic pairwise preference model defining $P(y_w \succ y_l \mid x) = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$, used to train RLHF reward models. Primary: [L15](lectures/15-alignment-sft-rlhf.md).

## C

- **Cache-Aware Prefill Routing:** Cluster-level serving strategy that sends cold low-prefix-hit requests and warm high-hit follow-ups to separate prefill worker pools to eliminate head-of-line interference (reportedly up to `40%` faster serving in Dan Fu's Spring 2026 talk). Primary: [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Chinchilla Scaling Laws:** Empirical compute-optimal scaling result (Hoffmann et al. 2022) showing equal model and token scaling exponents ($a \approx b \approx 0.5$), giving the rule of thumb $D^* \approx 20 N^*$ tokens per parameter. Primary: [L09](lectures/09-scaling-laws-basics.md).
- **CLA (Cross-Layer Attention):** KV-cache compression technique that shares key/value caches across consecutive Transformer layers, analogous to GQA sharing across heads. Primary: [L10](lectures/10-inference.md).
- **Common Crawl (WARC/WET):** Public web archive providing raw HTTP responses/HTML (**WARC**) and pre-extracted plain text (**WET**); custom extraction from WARC yields cleaner pretraining data than WET. Primary: [L13](lectures/13-data-curation.md), [L14](lectures/14-data-processing.md).
- **Compute-Bound vs. Memory-Bound:** A kernel is **compute-bound** when its arithmetic intensity exceeds the hardware ridge point ($I > P_{\max}/B$), and **memory-bound** when bandwidth limits execution ($I < P_{\max}/B$). Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md).
- **Continuous Batching (Orca):** Iteration-level inference scheduler that re-forms batches every decode step—evicting finished requests and admitting new ones immediately. Primary: [L10](lectures/10-inference.md).
- **Control Divergence:** Warp-level slowdown where threads inside a single 32-thread warp take different `if/else` branches and must execute both paths sequentially with masked lanes. Primary: [L05](lectures/05-gpus.md).

## D

- **Data-Constrained Scaling:** Scaling law regime where unique tokens $U_D$ run out and repetition induces diminishing returns, flattening past ~4 epochs (modeled with effective data $D' \le U_D(1 + R_D^*)$). Primary: [L11](lectures/11-scaling-laws-details.md).
- **DDP (Distributed Data Parallel):** Replicates the full model, gradients, and optimizer state across every rank, splitting batches and averaging gradients via `all_reduce` (with gradient bucketing in production). Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **Deduplication (Exact vs. Near):** Removing identical (hash/Bloom filter) or near-identical (**MinHash + LSH**) documents to prevent memorization, overfitting, and wasted FLOPs. Primary: [L14](lectures/14-data-processing.md).
- **DeepSeek Sparse Attention (DSA):** Sub-quadratic attention mechanism covered in Spring 2026 L04 where a cheap low-dimensional indexer selects top-$k$ past tokens before running exact softmax attention over that bounded subset (used in DeepSeek-V3.2 and GLM-5). Primary: [L04](lectures/04-mixture-of-experts.md).
- **DPO (Direct Preference Optimization):** Offline alignment algorithm eliminating the explicit reward model and critic by optimizing a closed-form logistic loss directly on policy-to-reference log-probability ratios. Primary: [L15](lectures/15-alignment-sft-rlhf.md), [Assignments](assignments.md).
- **Dr. GRPO:** Unbiased GRPO variant that removes group standard-deviation scaling and per-response `1/|y_i|` length normalization to fix difficulty and length biases. Primary: [L16](lectures/16-alignment-rlvr.md), [L17](lectures/17-alignment-policy-gradients.md).
- **DSIR (Data Selection via Importance Resampling):** Data filtering method weighting raw documents by the likelihood ratio $p_T(x)/p_D(x)$ against a high-quality target distribution using hashed n-gram features. Primary: [L14](lectures/14-data-processing.md).

## E

- **einops:** Expressive tensor-rearrangement library (`rearrange`, `einsum`, `reduce`) emphasized in Spring 2026 L02 to make shape transformations self-documenting and prevent silent broadcasting bugs. Primary: [L02](lectures/02-pytorch-resource-accounting.md).
- **Elo Rating:** Pairwise ranking scale for open-ended model arenas (e.g., Chatbot Arena) where expected win probability is $1/(1 + 10^{(R_B - R_A)/400})$. Primary: [L12](lectures/12-evaluation.md).
- **Expert Parallelism (EP):** Distributing distinct MoE experts across devices and routing tokens between ranks using `all-to-all` collectives. Primary: [L04](lectures/04-mixture-of-experts.md), [L07](lectures/07-parallelism-basics.md).

## F

- **fastText:** Shallow bag-of-ngrams linear classifier widely used for fast language identification (LID) and quality filtering (e.g., distinguishing web text from Wikipedia/books). Primary: [L14](lectures/14-data-processing.md).
- **FlashAttention:** Exact, IO-aware attention algorithm combining SRAM tiling, fusion, online softmax, and backward recomputation to cut memory from $O(N^2)$ to **$O(N)$** and HBM IO to **$O(N^2 d^2 / M)$**. Primary: [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md).
- **FSDP (Fully Sharded Data Parallel / ZeRO-3):** Shards parameters, gradients, and optimizer states across ranks, issuing `all_gather` before forward/backward and `reduce_scatter` for gradients (3× param comm volume). Primary: [L07](lectures/07-parallelism-basics.md), [Assignments](assignments.md).

## G

- **Gated DeltaNet / Mamba-2 / Linear Attention:** Sub-quadratic sequence-mixing alternatives covered in Spring 2026 L04 that compress history into fixed-size recurrent state, often interleaved with full softmax attention in hybrid models. Primary: [L04](lectures/04-mixture-of-experts.md).
- **GeLU:** Smooth Gaussian Error Linear Unit activation widely approximated with $\tanh$ in CUDA/Triton kernel benchmarks. Primary: [L06](lectures/06-kernels-triton.md).
- **GPTQ:** Post-training weight quantization method using approximate second-order Hessian information to compensate rounding error layer by layer. Primary: [L10](lectures/10-inference.md).
- **GQA (Grouped-Query Attention):** Attention variant where $N$ query heads share $K$ KV heads ($1 < K < N$), shrinking KV-cache size and decode bandwidth by $N/K$. Primary: [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md).
- **Gradient Accumulation:** Summing gradients across $k$ microbatches before calling `optimizer.step()` to simulate larger effective batch sizes under limited GPU memory. Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L07](lectures/07-parallelism-basics.md).
- **GRPO (Group Relative Policy Optimization):** Critic-free RL algorithm that samples a group of $G$ completions per prompt and uses the group mean (and originally std) as the advantage baseline. Primary: [L16](lectures/16-alignment-rlvr.md), [L17](lectures/17-alignment-policy-gradients.md).

## H

- **HBM (High-Bandwidth Memory):** Off-chip stacked DRAM on GPUs (e.g., 80 GB @ 3.35 TB/s on H100 SXM5; 192 GB @ 8 TB/s on B200) — high capacity relative to SRAM, but the primary bandwidth bottleneck. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).

## I

- **IsoFLOP Profile (Chinchilla Method 2):** Fixing total compute $C \approx 6ND$ and sweeping model size $N$ (with $D = C/6N$) across independent runs to locate the U-shaped loss minimum $N_{\text{opt}}(C)$. Primary: [L09](lectures/09-scaling-laws-basics.md), [Assignments](assignments.md).

## J–K

- **Jaccard Similarity:** Overlap measure between two sets of shingles, $J(A, B) = |A \cap B| / |A \cup B|$, unbiasedly estimated by MinHash collisions. Primary: [L14](lectures/14-data-processing.md).
- **k3 KL Estimator:** Non-negative, low-variance Schulman estimator of $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\text{ref}})$ using ratio $r = \pi_{\text{ref}}/\pi_\theta$: $r - \log r - 1$. Primary: [L17](lectures/17-alignment-policy-gradients.md).
- **KenLM:** Fast n-gram language model returning $\log_{10} p$ scores; used in CCNet/filtering to keep low-perplexity text resembling high-quality reference corpora. Primary: [L14](lectures/14-data-processing.md).
- **KV Cache:** Cached past key and value tensors during autoregressive inference that eliminate $O(T^3)$ recomputation, turning decode into a memory-bound bandwidth problem. Primary: [L03](lectures/03-architectures-hyperparameters.md), [L10](lectures/10-inference.md).

## L

- **LLM.int8():** Quantization method isolating emergent outlier channels in FP16 while computing the rest in INT8 (preserves quality, but `15–23%` slower than FP16 due to mixed-precision dispatch). Primary: [L10](lectures/10-inference.md).
- **Load Balancing Loss (Switch Aux Loss):** Auxiliary loss $\alpha N \sum_i f_i P_i$ encouraging uniform MoE expert routing (gradients flow through soft probabilities $P_i$). DeepSeek-V3 replaces it with an aux-loss-free bias term. Primary: [L04](lectures/04-mixture-of-experts.md).
- **LSH (Locality-Sensitive Hashing):** Banding technique grouping $k = b \cdot r$ MinHash values into $b$ bands of $r$ rows so documents collide as candidates with S-curve probability $1 - (1 - s^r)^b$ in sub-quadratic time. Primary: [L14](lectures/14-data-processing.md).

## M

- **Megakernel:** Single persistent GPU kernel (built e.g. with **ThunderKittens**) that fuses an entire Transformer decode step across SMs to overlap KV loads with compute, reaching `72%` H100 bandwidth utilization and `30–70%` attention speedups at steep engineering cost (`~1 yr` for 1 GPU, 2–3 models, `B=1–16`). Primary: [L06](lectures/06-kernels-triton.md), [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Memory Coalescing:** Arranging warp memory accesses so consecutive threads read consecutive addresses within the same 128-byte DRAM burst/cache line. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **MFU (Model FLOPs Utilization):** Ratio of achieved model FLOP/s (from $6ND/\text{time}$) to the hardware's peak dense FLOP/s (e.g., ~0.5 is strong on H100 training). Primary: [L02](lectures/02-pytorch-resource-accounting.md).
- **Mid-Training:** Transitional stage between pretraining and post-training emphasizing curated high-quality math, code, agent traces, and long-context data during learning-rate decay. Primary: [L14](lectures/14-data-processing.md), [L15](lectures/15-alignment-sft-rlhf.md).
- **MinHash:** Compact signature technique where random hash minima satisfy $\Pr[h_{\min}(A) = h_{\min}(B)] = J(A, B)$. Primary: [L14](lectures/14-data-processing.md).
- **MLA (Multi-Head Latent Attention):** DeepSeek-V2/V3 KV-cache compression projecting keys and values into a low-rank latent vector (e.g., `16384 -> 512`) plus a decoupled RoPE key (`+64 = 576`). Primary: [L04](lectures/04-mixture-of-experts.md), [L10](lectures/10-inference.md).
- **MoE (Mixture of Experts):** Sparse architecture replacing dense FFNs with $N$ experts and routing each token to top-$k \ll N$ experts, decoupling total capacity from active FLOPs (e.g., DeepSeek-V3: `671B` total / `37B` active). Primary: [L04](lectures/04-mixture-of-experts.md).
- **Muon (MomentUm Orthogonalized by Newton–Schulz):** Matrix optimizer introduced in Spring 2026 L11 that orthogonalizes 2D momentum updates ($B_t = USV^\top \to UV^\top$) via 5 Newton–Schulz iterations on tensor cores (using AdamW for 1D/vector params); validated at frontier scale in Kimi K2. Primary: [L11](lectures/11-scaling-laws-details.md).
- **MXFP4 / MXFP8 / FP8 (Microscaling Formats):** Low-precision formats covered in Spring 2026 L05 combining FP8 (`E4M3` precision / `E5M2` range) or FP4 values with shared block scales (`MXFP8`: `E8M0` scale per 32 elements; `MXFP4`: `E4M3` scale per 16 elements) for faster tensor-core throughput (~20–30% FP8 training savings); transposing invalidates block scale groupings. Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md).
- **$\mu$P (Maximal Update Parametrization):** Scaling recipe adjusting init std and layerwise learning rates with width so optimal hyperparameters transfer from small proxy models to large models. Primary: [L11](lectures/11-scaling-laws-details.md).

## N–O

- **NCCL:** NVIDIA Collective Communications Library executing topology-aware GPU collectives (`all_reduce`, `reduce_scatter`, `all_gather`, `all_to_all`) over NVLink/InfiniBand. Primary: [L08](lectures/08-parallelism-implementation.md).
- **Occupancy:** Ratio of resident warps on an SM to the SM's maximum supported warps, bounded by registers/thread and shared memory/block; lower occupancy can still be faster when tiles reuse data better. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **Online Softmax:** Streaming recurrence tracking running max $m$ and normalizer $\ell$ across tiles so exact softmax runs in a single pass without materializing the full row. Primary: [L05](lectures/05-gpus.md).
- **OpenThoughts:** Large-scale synthetic reasoning dataset (`1.2M` examples across `27` sources) covered in Spring 2026 L14, distilled from `QwQ-32B`—demonstrating that `16` samples/prompt helps and that stronger models are not automatically better teachers (`QwQ-32B` beat DeepSeek-R1). Primary: [L14](lectures/14-data-processing.md), [L16](lectures/16-alignment-rlvr.md).
- **Operator Fusion:** Combining consecutive pointwise or reduction kernels into one kernel so intermediates stay in registers/SRAM instead of round-tripping through HBM. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **Over-Training (Inference-Aware Scaling):** Training smaller models far past Chinchilla's `20:1` ratio (e.g., Llama 3 8B at `1,875 tok/param`) to minimize lifetime inference cost $6ND + 2ND_{\text{inf}}$. Primary: [L09](lectures/09-scaling-laws-basics.md), [L10](lectures/10-inference.md), [L11](lectures/11-scaling-laws-details.md).

## P

- **PagedAttention (vLLM):** Virtual-memory-style paging splitting each sequence's KV cache into non-contiguous fixed-size blocks via a block table, eliminating fragmentation and enabling prefix sharing. Primary: [L10](lectures/10-inference.md).
- **Parcae:** Stable looped transformer architecture ($h_{t+1} = Ah_t + Bx + R(h_t, x)$, stabilized via spectral radius $\rho(A) < 1$) presented by Dan Fu in Spring 2026 L18, introducing recurrence $T$ as a third scaling axis alongside $N$ and $D$ so fewer unique parameters free HBM for larger KV caches *(note: auto-captions misrender it as "parse" and Whisper notes as "Per Se")*. Primary: [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Perplexity (PPL):** Exponentiated average negative log-likelihood per token, $\exp(-\frac{1}{|D|}\sum \log p(x_i \mid x_{<i}))$; smooth for scaling laws, but not directly comparable across tokenizers (use BPB instead). Primary: [L12](lectures/12-evaluation.md).
- **Pipeline Parallelism (PP):** Shards layers across $p$ stages and passes activations point-to-point between stages; microbatching shrinks the pipeline bubble fraction $(p-1)/m$. Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **PPO (Proximal Policy Optimization):** On-policy RL algorithm stabilizing policy updates via clipped probability ratios $\rho_t = \pi_\theta / \pi_{\theta_{\text{old}}} \in [1-\epsilon, 1+\epsilon]$ alongside a learned value critic. Primary: [L15](lectures/15-alignment-sft-rlhf.md), [L16](lectures/16-alignment-rlvr.md).
- **Prefill vs. Decode:** **Prefill** processes the prompt in parallel ($T=S$, compute-bound, sets TTFT); **Decode** emits one token per step ($T=1$, memory-bound, sets inter-token latency & throughput). Primary: [L10](lectures/10-inference.md).
- **Prefill/Decode Disaggregation:** Separating compute-bound prompt prefill and memory-bandwidth-bound autoregressive decode onto dedicated worker pools so long prefills cannot stall interactive decode steps and each pool can specialize hardware and parallelism. Primary: [L10](lectures/10-inference.md), [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Pre-Norm:** Placing normalization before attention/FFN blocks so the residual stream forms an unimpeded gradient highway—universal in modern decoders. Primary: [L03](lectures/03-architectures-hyperparameters.md).
- **PTX:** NVIDIA's intermediate virtual GPU instruction set emitted by CUDA/Triton compilers; inspecting PTX verifies vector loads, predication, and thread coarsening. Primary: [L06](lectures/06-kernels-triton.md).

## R

- **Reduce-Scatter:** Collective reducing tensors across ranks and leaving each rank with its own disjoint shard—used in ZeRO/FSDP and bandwidth-optimal `all_reduce`. Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **RegMix / UniMax:** Principled data-mixing methods that cap repeated epochs per domain (UniMax) or fit small-scale regression models over domain mixtures to predict large-scale loss (RegMix). Primary: [L14](lectures/14-data-processing.md).
- **REINFORCE:** Monte Carlo policy gradient estimator $\nabla_\theta J = \mathbb{E}[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)(R - b)]$, where subtracting a state-only baseline $b$ cuts variance without adding bias. Primary: [L17](lectures/17-alignment-policy-gradients.md).
- **Reward Overoptimization (Goodhart's Law):** Phenomenon where optimizing too hard against an imperfect learned reward model raises proxy reward while degrading true human preference quality. Primary: [L15](lectures/15-alignment-sft-rlhf.md).
- **RLVR (Reinforcement Learning with Verifiable Rewards):** Post-training with programmatic checkers (math answers, unit tests, SWE-bench) instead of learned reward models; powerful, yet verifiers remain attack surfaces. Primary: [L16](lectures/16-alignment-rlvr.md).
- **RMSNorm:** Normalization dropping mean-centering to reduce memory-bound movement while preserving quality relative to LayerNorm. Primary: [L03](lectures/03-architectures-hyperparameters.md).
- **Roofline Model:** Performance bound $\text{FLOP/s} \le \min(P_{\max}, B \cdot I)$ separating memory-bound (sloped) from compute-bound (flat) execution at ridge point $I_{\text{ridge}} = P_{\max}/B$. Primary: [L02](lectures/02-pytorch-resource-accounting.md), [L05](lectures/05-gpus.md), [L10](lectures/10-inference.md).
- **RoPE (Rotary Positional Embedding):** Rotates query and key vectors in 2D pairs at each layer so dot products depend strictly on relative token offset $j - i$. Primary: [L03](lectures/03-architectures-hyperparameters.md).

## S–T

- **Selective Batching:** Inference batching strategy running ragged attention per sequence while concatenating non-attention token vectors into one dense MLP matmul. Primary: [L10](lectures/10-inference.md).
- **Sequence Parallelism (SP):** Shards pointwise-along-sequence ops (LayerNorm, Dropout, residual inputs = `10 sbh`) across TP ranks using `all_gather` and `reduce_scatter` so activations scale linearly with $t$. Primary: [L07](lectures/07-parallelism-basics.md).
- **SFT (Supervised Fine-Tuning):** Imitation-learning post-training stage on curated prompt–response demonstrations that unlocks instruction following and establishes $\pi_{\text{ref}}$. Primary: [L15](lectures/15-alignment-sft-rlhf.md).
- **SIMT (Single Instruction, Multiple Threads):** GPU execution model grouping 32 consecutive threads into a **warp** that executes one instruction in lockstep across data lanes. Primary: [L05](lectures/05-gpus.md).
- **Speculative Sampling:** Lossless decoding speedup where a cheap draft model proposes $k$ tokens and the target model verifies all $k$ in one parallel forward pass using exact rejection sampling. Primary: [L10](lectures/10-inference.md).
- **SWE-smith / SWE-Zero / SWE-rebench:** Spring 2026 synthetic software-engineering datasets for agent post-training—spanning LM-injected repo bugs (`SWE-smith`: 50K tasks across 128 repos), executable Python PR tasks (`SWE-rebench`: 21K tasks), and non-execution PR trajectory distillation (`SWE-Zero`: 300K trajectories, scaling to 12M). Primary: [L14](lectures/14-data-processing.md), [L16](lectures/16-alignment-rlvr.md).
- **SwiGLU:** Gated linear unit FFN using SiLU gating; matches dense MLP parameter count by shrinking hidden width from $4d$ to $\frac{8}{3}d$. Primary: [L03](lectures/03-architectures-hyperparameters.md).
- **Tensor Parallelism (TP):** Splits dense matmul weights by columns and rows across GPUs (Megatron-LM) with critical-path per-layer all-reduces; kept intra-node (`TP <= 8` on NVLink). Primary: [L07](lectures/07-parallelism-basics.md), [L08](lectures/08-parallelism-implementation.md).
- **Thread Coarsening:** Assigning multiple data elements per physical thread (e.g., 128 threads × 8 elems = 1024-element block) to increase instruction-level reuse and vector loads. Primary: [L06](lectures/06-kernels-triton.md).
- **ThunderKittens:** CUDA/shared-memory kernel programming library used in Dan Fu's Spring 2026 L18 talk to build persistent decode megakernels (`30–70%` attention speedups, `72%` H100 bandwidth utilization). Primary: [L06](lectures/06-kernels-triton.md), [L18](lectures/18-guest-dan-fu-inference-2026.md).
- **Tiling:** Partitioning matrices into SRAM-resident blocks so each loaded element is reused $T$ times before eviction, cutting HBM reads by $T\times$. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **TPU (MXU) & XLA:** Systolic-array accelerator (`Matrix Multiply Unit`, on-core `VMEM`, tile-level execution without warps) and its optimizing graph compiler (`XLA`), added in Spring 2026 L05–L06 alongside NVIDIA GPUs and Triton. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **Triton:** Python block-level GPU DSL that automates memory coalescing, SRAM management, and intra-SM scheduling while exposing grid shape, `BLOCK_SIZE`, and masking to the author. Primary: [L06](lectures/06-kernels-triton.md).

## V–Z

- **Verifier Hacking (RLVR Exploits):** Spring 2026 alignment warning that programmatic RLVR checkers are attack surfaces rather than ungameable oracles—e.g., repo agents inspecting future Git commits or exploiting formal proof-checker (`Lean`) edge cases. Primary: [L16](lectures/16-alignment-rlvr.md).

- **Warp vs. Wave:** A **warp** is 32 lockstep threads inside an SM; a **wave** is a full batch of thread blocks concurrently resident across all SMs of the GPU. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **Wave Quantization:** Throughput sawtooth drop when the number of tiles/blocks slightly exceeds a multiple of the GPU's SM count, leaving most SMs idle during the trailing wave. Primary: [L05](lectures/05-gpus.md), [L06](lectures/06-kernels-triton.md).
- **WSD Schedule (Warmup–Stable–Decay):** Learning-rate schedule allowing multiple short (~10%) decay branches from a single stable trunk to run scaling experiments without $O(n^2)$ cost. Primary: [L11](lectures/11-scaling-laws-details.md).
- **ZeRO (Zero Redundancy Optimizer, Stages 1–3):** Memory-sharding family splitting optimizer states (Z1), + gradients (Z2), + parameters (Z3/FSDP) across $D$ data-parallel ranks; does **not** shard activations. Primary: [L07](lectures/07-parallelism-basics.md).
