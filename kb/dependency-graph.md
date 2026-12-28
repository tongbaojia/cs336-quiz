# What to Read Before What

You can read the lectures in order and ignore this page. Use it when you want to jump to one topic and need the shortest path to it. For what the lectures say as a whole, see the [Big Picture](big-picture.md).

An arrow means "read this first". Only direct prerequisites are drawn: L05 needs L02 and L03, and L02 already brings L01 with it.

---

## 1. The map

```mermaid
flowchart TD
  subgraph U1["Unit 1: Basics"]
    L01["L01: Overview & Tokenization"] --> L02["L02: Resource Accounting"]
    L01 --> L03["L03: Architectures"]
    L02 --> L03
    L03 --> L04["L04: MoE & Attention Alternatives"]
  end

  subgraph U2["Unit 2: Systems"]
    L05["L05: GPUs & TPUs"] --> L06["L06: Kernels"]
    L05 --> L07["L07: Parallelism in Code"]
    L06 --> L07
    L05 --> L08["L08: Parallelism at Scale"]
    L07 --> L08
    L05 --> L10["L10: Inference"]
  end

  subgraph U3["Unit 3: Scaling Laws"]
    L09["L09: Scaling Laws I"] --> L11["L11: Scaling Laws II"]
  end

  subgraph U4["Unit 4: Evaluation & Data"]
    L12["L12: Evaluation"] --> L13["L13: Data I"]
    L12 --> L14["L14: Data II"]
    L13 --> L14
  end

  subgraph U5["Unit 5: Alignment & Multimodality"]
    L15["L15: Mid- & Post-Training"] --> L16["L16: RLVR"]
    L15 --> EXTRA["Extra: Policy Gradients (2025)"]
    L16 --> EXTRA
    L15 --> L17["L17: Multimodal Models"]
  end

  L18["L18: Guest, Dan Fu (Full-Stack Inference)"]

  L02 --> L05
  L03 --> L05
  L02 --> L07
  L04 --> L08
  L02 --> L09
  L03 --> L09
  L03 --> L10
  L04 --> L10
  L03 --> L11
  L10 --> L11
  L01 --> L12
  L11 --> L14
  L12 --> L15
  L14 --> L15
  L10 --> L16
  L14 --> L16
  L01 --> L17
  L03 --> L17
  L04 --> L18
  L06 --> L18
  L08 --> L18
  L10 --> L18
  L11 --> L18
```

---

## 2. Lecture by lecture

| Lecture | Read first | Leads to | Practice | What you take from it into later lectures |
|---|---|---|---|---|
| **[L01](lectures/01-overview-tokenization.md)** Overview & Tokenization | nothing | L02, L03, L12, L17 | [A1](assignments.md#assignment-1-basics) | Text becomes a sequence of tokens, and everything after is about spending compute on them well |
| **[L02](lectures/02-pytorch-resource-accounting.md)** Resource Accounting | L01 | L03, L05, L07, L09 | [A1](assignments.md#assignment-1-basics) | How to count memory and FLOPs, and the $6ND$ estimate for a training run |
| **[L03](lectures/03-architectures-hyperparameters.md)** Architectures | L01, L02 | L04, L05, L09, L10, L11, L17 | [A1](assignments.md#assignment-1-basics) | The standard Transformer block, and why each part looks the way it does |
| **[L04](lectures/04-attention-alternatives-moe.md)** MoE & Attention Alternatives | L03 | L08, L10, L18 | none | Paying for only part of the network, or only part of the context, on each token |
| **[L05](lectures/05-gpus.md)** GPUs & TPUs | L02, L03 | L06, L07, L08, L10 | [A2](assignments.md#assignment-2-systems) | The roofline: is a computation limited by arithmetic or by moving data? |
| **[L06](lectures/06-kernels-triton.md)** Kernels | L05 | L07, L18 | [A2](assignments.md#assignment-2-systems) | Fusing and tiling a kernel, and how to time it honestly |
| **[L07](lectures/07-parallelism-in-code.md)** Parallelism in Code | L02, L05, L06 | L08 | [A2](assignments.md#assignment-2-systems) | Collectives, and the three ways to split a model written as short programs |
| **[L08](lectures/08-parallelism-at-scale.md)** Parallelism at Scale | L04, L05, L07 | L18 | [A2](assignments.md#assignment-2-systems) | How real runs combine those splits, and what each costs in memory and bandwidth |
| **[L09](lectures/09-scaling-laws-basics.md)** Scaling Laws I | L02, L03 | L11 | [A3](assignments.md#assignment-3-scaling) | Fitting small runs to predict a large one, and splitting a budget between model size and data |
| **[L10](lectures/10-inference.md)** Inference | L03, L04, L05 | L11, L16, L18 | none | Why generating one token at a time is limited by memory, and what gets around it |
| **[L11](lectures/11-scaling-laws-details.md)** Scaling Laws II | L03, L09, L10 | L14, L18 | [A3](assignments.md#assignment-3-scaling) | What changes in the recipe when serving cost, limited data and hyperparameters count too |
| **[L12](lectures/12-evaluation.md)** Evaluation | L01 | L13, L14, L15 | none | What a score does and doesn't tell you |
| **[L13](lectures/13-data-curation.md)** Data I | L12 | L14 | [A4](assignments.md#assignment-4-data) | Where the text comes from, and who may use it |
| **[L14](lectures/14-data-processing.md)** Data II | L11, L12, L13 | L15, L16 | [A4](assignments.md#assignment-4-data) | Filtering, removing duplicates, mixing and synthesizing data |
| **[L15](lectures/15-alignment-sft-rlhf.md)** Mid- & Post-Training | L12, L14 | L16, L17, Extra | [A5](assignments.md#assignment-5-alignment-reasoning-rl) | Turning a text predictor into an assistant with examples and preferences |
| **[L16](lectures/16-alignment-rlvr.md)** RL with Verifiable Rewards | L10, L14, L15 | Extra | [A5](assignments.md#assignment-5-alignment-reasoning-rl) | Training on answers a program can check |
| **[L17](lectures/17-multimodal.md)** Multimodal Models | L01, L03, L15 | end | none | Turning images into tokens the same Transformer can read |
| **[Extra](lectures/20-policy-gradients-2025.md)** Policy Gradients (2025) | L15, L16 | end | [A5](assignments.md#assignment-5-alignment-reasoning-rl) | The RL math behind L16, derived and coded step by step |
| **[L18](lectures/18-guest-dan-fu-inference-2026.md)** Guest: Dan Fu | L04, L06, L08, L10, L11 | end | none | What a serving company optimizes, from the kernel to the architecture |

The [guest lectures without a recording](lectures/19-guests-without-recordings.md) have no public material, so they are not on the map.

---

## 3. Three short paths

- **"I want to serve a model."** L01 → L02 → L03 → L05 → L10 → L18. Read L04 before L10 if the model is a mixture of experts.
- **"I want to understand reasoning models."** L01 → L12 → L15 → L16 → Extra. Add L10 to see why sampling dominates the cost.
- **"I want to plan a training run."** L01 → L02 → L03 → L09 → L11, then L07 → L08 once it no longer fits on one GPU.

---

## 4. Assignments

| Assignment | Read first |
|---|---|
| **[A1: Basics](assignments.md#assignment-1-basics)** | L01, L02, L03 |
| **[A2: Systems](assignments.md#assignment-2-systems)** | L05, L06, L07, L08, and your A1 code |
| **[A3: Scaling](assignments.md#assignment-3-scaling)** | L09, L11 |
| **[A4: Data](assignments.md#assignment-4-data)** | L13, L14 |
| **[A5: Alignment](assignments.md#assignment-5-alignment-reasoning-rl)** | L15, L16, and the Extra lecture for the math |

---

## Related maps
- [Big Picture](big-picture.md) · [Assignments](assignments.md) · [Editions 2025 vs. 2026](editions-2025-vs-2026.md) · [Formulas & Constants](formulas.md) · [Concepts A–Z](concepts.md)
