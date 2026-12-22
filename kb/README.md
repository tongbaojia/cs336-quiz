# CS336 Knowledge Base

Study notes for **Stanford CS336: Language Modeling from Scratch**, covering **Spring 2025** and **Spring 2026**. They are written from the official lecture code and slides, the public recordings and two sets of community notes. This is an unofficial companion, not affiliated with the course staff.

Read them in the [Knowledge Base explorer](https://tongbaojia.github.io/cs336-quiz/kb.html), or as plain Markdown here. The same site has [lessons and quizzes](https://tongbaojia.github.io/cs336-quiz/index.html) and [*The Why*](https://tongbaojia.github.io/cs336-quiz/book.html), a set of short essays in English and 中文.

---

## Start Here

- **[Big Picture](big-picture.md):** the whole stack in one diagram, with the themes that run across units
- **[Dependency Graph](dependency-graph.md):** what each lecture and assignment builds on
- **[Concepts](concepts.md):** A–Z glossary
- **[Formulas](formulas.md):** equations and hardware numbers by unit
- **[Assignments](assignments.md):** what each assignment asks for, and common pitfalls
- **[2025 vs. 2026](editions-2025-vs-2026.md):** what changed between the two editions

---

## Reading Paths

- **Researcher / Scientist:** Start with [Unit 1](units/01-basics.md) (architectural efficiency & MoE) → [Unit 3](units/03-scaling-laws.md) (Chinchilla, IsoFLOP, $\mu$P, WSD, over-training) → [Unit 4](units/04-data.md) (BPB, Elo, data filtering & synthetic traces) → [Unit 5](units/05-alignment.md) (SFT, Bradley-Terry, DPO, RLVR/GRPO, Dr. GRPO). Check [editions-2025-vs-2026.md](editions-2025-vs-2026.md) for new 2026 topics (Attention Alternatives, Muon, Synthetic Data, Mid-Training, Multimodality).
- **Systems / ML Infra Engineer:** Start with [L02 Resource Accounting](lectures/02-pytorch-resource-accounting.md) → [Unit 2: Systems](units/02-systems.md) (L05 GPUs/TPUs → L06 Kernels/Triton/XLA → L07/L08 Parallelism → L10 Inference) → [L18 Guest: Dan Fu (Full-Stack Inference)](lectures/18-guest-dan-fu-inference-2026.md) → [Assignment 2](assignments.md). Keep [formulas.md](formulas.md) open for roofline, ZeRO, and KV-cache math.
- **Quiz-Prep / Fast Review:** Read the 5 unit syntheses ([01](units/01-basics.md), [02](units/02-systems.md), [03](units/03-scaling-laws.md), [04](units/04-data.md), [05](units/05-alignment.md)) → skim [formulas.md](formulas.md) → drill terms in [concepts.md](concepts.md) → check assignment pitfalls in [assignments.md](assignments.md).

---

## Complete Catalog: 5 Units & 19 Lectures

### Unit Syntheses
| Unit | Scope | File |
|---|---|---|
| **Unit 1: Basics** | L01–L04 | [units/01-basics.md](units/01-basics.md) |
| **Unit 2: Systems** | L05–L08, L10 (+ L18) | [units/02-systems.md](units/02-systems.md) |
| **Unit 3: Scaling Laws** | L09, L11 | [units/03-scaling-laws.md](units/03-scaling-laws.md) |
| **Unit 4: Evaluation & Data** | L12–L14 | [units/04-data.md](units/04-data.md) |
| **Unit 5: Alignment** | L15–L17 | [units/05-alignment.md](units/05-alignment.md) |

### Lecture Pages
| # | Lecture | Unit | Instructor (S2025) | Edition Notes |
|---:|---|---|---|---|
| 01 | [Overview, Tokenization](lectures/01-overview-tokenization.md) | Basics | Percy Liang | S2026: Modal/B200, `o200k_base`, `AGENTS.md` |
| 02 | [PyTorch & Resource Accounting](lectures/02-pytorch-resource-accounting.md) | Basics | Percy Liang | S2026: `einops`, roofline, grad accum, `nvfp4` |
| 03 | [Architectures & Hyperparameters](lectures/03-architectures-hyperparameters.md) | Basics | Tatsunori Hashimoto | Stable across S2025/S2026 |
| 04 | [Mixture of Experts](lectures/04-mixture-of-experts.md) | Basics | Tatsunori Hashimoto | S2026: + Attention Alternatives (Mamba-2, Gated DeltaNet, DSA) |
| 05 | [GPUs](lectures/05-gpus.md) | Systems | Tatsunori Hashimoto | S2026: + TPUs, FP8/MXFP8/MXFP4 |
| 06 | [Kernels & Triton](lectures/06-kernels-triton.md) | Systems | Tatsunori Hashimoto | S2026: + XLA, B200, bank conflicts, CUDA Events |
| 07 | [Parallelism (Basics)](lectures/07-parallelism-basics.md) | Systems | Tatsunori Hashimoto | **S2025 slides ↔ S2026 executable `.py`** |
| 08 | [Parallelism (Implementation)](lectures/08-parallelism-implementation.md) | Systems | Percy Liang | **S2025 executable `.py` ↔ S2026 slides** |
| 09 | [Scaling Laws (Basics)](lectures/09-scaling-laws-basics.md) | Scaling Laws | Tatsunori Hashimoto | S2026: Porian et al. (2024), DataDecide |
| 10 | [Inference](lectures/10-inference.md) | Systems | Percy Liang | S2026: DeepSeek-V4, GPTQ, ~8.6T tok/day |
| 11 | [Scaling Laws (Details)](lectures/11-scaling-laws-details.md) | Scaling Laws | Tatsunori Hashimoto | S2026: Muon, StepFun HP laws, Kimi K2 |
| 12 | [Evaluation](lectures/12-evaluation.md) | Data | Percy Liang | S2026: TerminalBench, ARC-AGI-3, GDPVal, Elo math |
| 13 | [Data I: Curation](lectures/13-data-curation.md) | Data | Percy Liang | S2026: Decline of Consent, 2025 lawsuits, Stack v2, CommonPile |
| 14 | [Data II: Processing](lectures/14-data-processing.md) | Data | Percy Liang | S2026: FinePDFs, UniMax/RegMix, synthetic post-training data |
| 15 | [Alignment — SFT & RLHF](lectures/15-alignment-sft-rlhf.md) | Alignment | Tatsunori Hashimoto | S2026: Mid-training, Nemotron agentic SFT, decay ablation |
| 16 | [Alignment — RL (RLVR)](lectures/16-alignment-rlvr.md) | Alignment | Tatsunori Hashimoto | S2026: Qwen3-Coder-Next (~70.6% SWE-bench), verifier exploits |
| 17 | [Alignment — Policy Gradients](lectures/17-alignment-policy-gradients.md) | Alignment | Percy Liang | **S2026 replaces L17 with Multimodal Models** |
| 18 | [Guest: Dan Fu — Full-Stack Inference](lectures/18-guest-dan-fu-inference-2026.md) | Guest (S2026) | Dan Fu | From the recording; no official slides or code |
| 19 | [Guests: Qwen & Llama](lectures/19-guest-qwen-llama-status.md) | Guest (S2025) | Junyang Lin / Mike Lewis | No public materials |

---

## How to Read the Citations

- **S2025** and **S2026** are the Spring 2025 and Spring 2026 editions.
- `lecture_08.py:90` means line 90 of that file in the official repo for the edition being discussed. Links are pinned to one commit of each repo ([2025](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/README.md), [2026](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/README.md)), so line numbers stay correct.
- Times such as `00:21:10` refer to the lecture recording.
- Where the official materials contain a mistake, the lecture page has an **Errata in the Official Materials** section.

---

## Editing

After changing a note, run `python3 scripts/build_kb.py` from the repo root. It checks the links between notes and rebuilds [index.json](index.json), [graph.json](graph.json) and the data file the site loads.

---

## Credits & License

- **Course materials:** [Stanford CS336](https://cs336.stanford.edu/), taught by Percy Liang and Tatsunori Hashimoto. Code excerpts from the [Spring 2025 lectures repo](https://github.com/stanford-cs336/spring2025-lectures) are used under the MIT License, reproduced below.
- **Community notes:** [Qihong Ruan](https://github.com/QihongRuan/stanford-cs336-notes) (Spring 2025) and [narain1](https://github.com/narain1/stanford-cs336-2026-notes) (Spring 2026)
- **Spring 2026 transcripts:** [hqhq1025/ai-course-notes](https://github.com/hqhq1025/ai-course-notes)

```text
Copyright 2025 Stanford University

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
