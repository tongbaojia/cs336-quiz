/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 11,
  "estMinutes": 23,
  "topics": [
    "WSD",
    "Step Law",
    "Muon",
    "μP",
    "data-constrained",
    "over-training"
  ],
  "overview": "Chinchilla says how to split compute between model size and data. How do you set the learning rate, batch size, and optimizer for a run too expensive to repeat? This lecture covers what labs published next: <strong>WSD</strong> schedules that make sweeps cheap, fitted hyperparameter laws (DeepSeek, <strong>Step Law</strong>), <strong>Muon</strong> and how optimizer gains change with scale, and <strong>μP</strong>. It then returns to two limits on Chinchilla from Lecture 9: repeated data and the cost of serving.",
  "sections": [
    {
      "id": "practice",
      "title": "Scaling in the wild: public recipes",
      "blocks": [
        {
          "p": "Chinchilla (2022) tells you how to split a compute budget between parameters \\(N\\) and tokens \\(D\\). A lab planning a large run still has three problems:"
        },
        {
          "list": [
            "<strong>Architecture hyperparameters:</strong> width, depth, and, for mixture-of-experts (MoE) models, sparsity at the target size.",
            "<strong>Optimizer hyperparameters:</strong> learning rate (LR), batch size, and weight decay. The best values move as the model grows, and the full-size run is too expensive to repeat.",
            "<strong>The cost of the sweep:</strong> with a cosine schedule, every token budget needs its own run from scratch."
          ],
          "ordered": true
        },
        {
          "p": "Labs handle the second problem in two ways. One is to rescale the model so that the best learning rate stops moving with width. This is <strong>μP</strong>, used by Cerebras-GPT and MiniCPM. The other is to let it move, measure the trend on small models, and extrapolate, as DeepSeek, Qwen, and StepFun do."
        },
        {
          "table": {
            "head": [
              "Model / lab",
              "How LR and batch size are set",
              "What the scaling study covers"
            ],
            "rows": [
              [
                "Cerebras-GPT (2023)",
                "μP on the 111M–2.7B models",
                "Uses Chinchilla's 20:1; loss is easier to predict with μP"
              ],
              [
                "MiniCPM (2024)",
                "μP with base LR 0.01; batch size fitted to loss",
                "WSD sweep, then Chinchilla Methods 1 and 3; optimum 96–192:1"
              ],
              [
                "DeepSeek LLM (2024)",
                "No μP; both fitted as power laws of compute",
                "Stepped WSD, then IsoFLOP curves (Method 2)"
              ],
              [
                "Llama 3 (2024)",
                "Few details published",
                "IsoFLOP (39:1), then compute &rarr; loss &rarr; benchmark accuracy"
              ],
              [
                "Hunyuan-Large (2024)",
                "Few details published",
                "IsoFLOP for MoE (96 tokens per active parameter)"
              ],
              [
                "Qwen 2.5 / 3 (2024–25)",
                "Both fitted, for dense and MoE models",
                "44M–14B dense and 44M–1B active MoE; formulas not published"
              ],
              [
                "MiniMax-01 (2025)",
                "Few details published",
                "Softmax vs. linear vs. hybrid attention, 70M–7B"
              ],
              [
                "Kimi K2 (2025)",
                "Muon-based optimizer (MuonClip)",
                "How sparse the MoE should be"
              ]
            ]
          }
        },
        {
          "p": "Newer reports often study one new design choice. Kimi K2 varied sparsity, the total number of experts divided by the number active per token, while holding the active parameters fixed. Sparsity 48 reached a validation loss of 1.5 with 1.69&times; fewer FLOPs than sparsity 8, but only 1.15&times; fewer than sparsity 32. With the gain shrinking and the infrastructure getting harder, K2 stopped at 48: 8 active experts out of 384."
        },
        {
          "p": "Llama 3 forecasts benchmark accuracy in two steps: a power law from compute to loss, then an S-shaped curve from loss to accuracy."
        },
        {
          "callout": "Labs do not agree on μP. MiniCPM used it and found that the best learning rate stayed near 0.01 from 40M to 500M parameters, and again at 2.1B. DeepSeek skipped it, and its fitted curves predicted the final losses of its 7B and 67B models well.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "wsd",
      "title": "WSD schedules: cheap Chinchilla sweeps",
      "blocks": [
        {
          "p": "To fit a scaling law you need the final loss at several token budgets. The cheap idea is to train one long run and read the loss along the way. A cosine schedule breaks this. It spreads its decay over a planned length \\(T\\), so at \\(T/2\\) the learning rate is still about half its peak. Much of the loss drop comes while the learning rate falls, so that checkpoint looks worse than a run planned to end at \\(T/2\\). So each budget needs its own run, and the slides describe the bill as growing from \\(n\\) to \\(n^2\\)."
        },
        {
          "p": "<strong>WSD</strong> (warmup–stable–decay), the schedule MiniCPM introduced under that name, splits training into three phases: a short warmup, a long <em>stable</em> phase at constant peak LR, and a short <em>decay</em> in which the LR falls and the loss drops quickly. Until the decay starts, nothing in the run depends on where it will end. MiniCPM found that a decay lasting 10% of the tokens was enough and 2.5% was too short. The sketch below decays linearly; MiniCPM uses an exponential decay and Kimi K2 a cosine one."
        },
        {
          "code": "def wsd_lr(step, warmup, stable_end, total, peak):\n    if step < warmup:\n        return peak * step / warmup\n    if step < stable_end:\n        return peak                      # long stable phase, constant LR\n    # decay phase (~last 10% of steps): rapid loss drop\n    frac = (step - stable_end) / (total - stable_end)\n    return peak * (1.0 - frac)",
          "lang": "python"
        },
        {
          "callout": "Train <strong>one</strong> stable run, save checkpoints, and branch a short decay for each budget. For budgets of 10B, 20B, 30B, and 40B tokens, cosine costs 100B tokens. WSD costs 46B: 36B for the shared run and 1 + 2 + 3 + 4 = 10B for the decays.",
          "kind": "insight"
        },
        {
          "chart": "wsdsweep"
        },
        {
          "p": "During the stable phase WSD looks worse than cosine; in MiniCPM's tests, it catches up after the decay. DeepSeek uses steps in place of a smooth decay: constant LR for 80% of the tokens, 31.6% of the peak until 90%, and 10% of the peak after that. It also reports a final loss on par with cosine. Later reports favor cosine for the final run. GLM-4.5 (2025) chose it after early WSD models scored lower on benchmarks. Kimi K3 (2026) tuned the learning rate and batch size separately for each schedule, and cosine's final loss was consistently lower."
        },
        {
          "table": {
            "head": [
              "Schedule",
              "Pros",
              "Cons"
            ],
            "rows": [
              [
                "<strong>Cosine</strong> (Chinchilla)",
                "Strong final loss when the run length is fixed; no decay length to choose.",
                "A sweep needs one run per budget. Extending a run means changing its schedule."
              ],
              [
                "<strong>WSD</strong> (MiniCPM, Kimi K2; stepped in DeepSeek)",
                "One shared run serves every budget. Training can continue from any checkpoint before the decay.",
                "Checkpoints must be decayed before they can be compared. Decay length and shape are extra choices. Lost to cosine in Kimi K3's tests. LR rules fitted with cosine may not carry over."
              ]
            ]
          }
        },
        {
          "callout": "The decay is also a natural place for the best data. MiniCPM mixes in high-quality instruction data there, while the loss is falling fastest.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "lr-batch",
      "title": "Batch size and learning rate scaling",
      "blocks": [
        {
          "p": "Basic μP keeps the best learning rate steady across width, but it does not choose a batch size. Without μP, both have to be predicted. The lecture covers three ways, using the loss, total compute, or model and data size separately."
        },
        {
          "h": "Critical batch size (McCandlish 2018)"
        },
        {
          "p": "A larger batch averages away gradient noise, but once the noise is small next to the gradient, extra examples add cost and little progress. Let \\(S\\) be the optimizer steps and \\(E\\) the examples needed to reach a given loss. Huge batches approach the fewest possible steps, \\(S_{\\min}\\). Tiny batches approach the fewest possible examples, \\(E_{\\min}\\). One curve links the two, and its bend is the <strong>critical batch size</strong> \\(B_{\\mathrm{crit}}\\):"
        },
        {
          "math": "\\left(\\frac{S}{S_{\\min}} - 1\\right)\\!\\left(\\frac{E}{E_{\\min}} - 1\\right) = 1, \\qquad B_{\\mathrm{crit}} = \\frac{E_{\\min}}{S_{\\min}}"
        },
        {
          "p": "Training at exactly \\(B_{\\mathrm{crit}}\\) costs twice the minimum of both. If the minimums are 10,000 steps and 10 million examples, \\(B_{\\mathrm{crit}}\\) is 1,000, and training there takes 20,000 steps and 20 million examples. As the loss falls, the gradient shrinks while the noise between examples remains, so \\(B_{\\mathrm{crit}}\\) grows. MiniCPM measured a similar trend for the best batch size on 9M, 30M, and 170M models, \\(B_{\\text{opt}} \\propto L^{-6.24}\\): a drop in loss from 5.0 to 3.5 calls for a batch about 9&times; larger."
        },
        {
          "h": "DeepSeek and StepFun empirical HP laws"
        },
        {
          "p": "DeepSeek ties both settings to training compute \\(C\\). It trains small models over a grid of batch sizes and learning rates, keeps the runs whose loss is within 0.25% of the best, and fits \\(\\eta_{\\text{opt}} = 0.3118\\,C^{-0.1250}\\) and \\(B_{\\text{opt}} = 0.2920\\,C^{0.3271}\\), with \\(C\\) in non-embedding FLOPs and \\(B\\) in tokens. Ten times the compute calls for a batch about 2.1&times; larger and a learning rate about 1.3&times; lower. The learning-rate points are scattered, and the slides call that fit \"a bit questionable.\""
        },
        {
          "p": "StepFun's <strong>Step Law</strong> (Li et al. 2025) asks whether model size and data size matter separately. It fits dense models from 59M to 1B parameters on up to 100B tokens, in a study of 3,700 runs. The loss is a smooth bowl in batch size and learning rate, so the best point is easy to find:"
        },
        {
          "math": "B^*(D) = 0.58\\,D^{0.571}, \\qquad \\eta^*(N, D) = 1.79\\,N^{-0.713}\\,D^{0.307}"
        },
        {
          "p": "The best batch size depends on the data and hardly at all on the model: 10&times; the tokens calls for a batch 3.7&times; larger. The learning rate depends on both. It falls 5.2&times; for 10&times; the parameters and rises 2.0&times; for 10&times; the tokens. On a test case with 1B parameters and 100B tokens, Step Law's loss was within 0.094% of the best found by grid search, against about 0.93% for DeepSeek's formula. It also came close to the optimum for MoE models and for bilingual and code-heavy data."
        },
        {
          "callout": "\\(D^{+0.307}\\) does not say that a longer run always wants a higher learning rate. The formula gives the LR to use <em>together with</em> the larger batch \\(B^*(D)\\), and larger batches usually tolerate larger LRs. Zhou et al. (2026) held the batch at 4M tokens and the LR constant, as in WSD's stable phase, and the best LR <em>fell</em> with data, as \\(D^{-0.35}\\). Use a formula only with the batch rule and schedule it was fitted on.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "optimizers",
      "title": "Optimizer scaling and Muon",
      "blocks": [
        {
          "p": "New optimizers are often reported to reach AdamW's loss with 1.4&times; to 2&times; less training. Wen et al. (2025) checked such claims by tuning eleven optimizers with equal care, on 130M–1.2B models and 1&times;–8&times; Chinchilla's data ratio. They found two reasons that small benchmarks mislead:"
        },
        {
          "list": [
            "<strong>Unequal tuning.</strong> At 130M, raising AdamW's learning rate from <code>6e-4</code> to <code>8e-3</code> gave a 2&times; speedup by itself. The best weight decay also differs: about 0.6 for Lion, 0.1 for AdamW.",
            "<strong>Small scale.</strong> At 8&times; Chinchilla, Muon and SOAP needed about 1.4&times; fewer tokens than AdamW at 130M, but only about 1.1&times; fewer at 1.2B. At 1.2B, NAdamW, a small change to AdamW, did about as well as either."
          ]
        },
        {
          "p": "A clean small-scale fit can also fail when extended. The Delphi models first used an AdamW variant whose learning rate grew as \\(\\sqrt{B}\\). Budgets from \\(3\\times 10^{18}\\) to \\(3\\times 10^{20}\\) FLOPs gave tidy IsoFLOP curves. Beyond them, the forecast missed by 0.8% at \\(10^{21}\\) and 2.5% at \\(10^{22}\\), and the \\(10^{23}\\) run <strong>diverged</strong>. The learning rate had grown with the batch and had no correction for longer training. The new recipe added one and switched to AdamH, which keeps each weight matrix at a fixed norm instead of using weight decay. Its \\(10^{23}\\) run landed within 0.2% of the forecast."
        },
        {
          "h": "Muon: orthogonalizing matrix updates"
        },
        {
          "p": "Adam treats a weight matrix as a list of separate numbers. In practice, a few directions dominate a matrix's update and the rest barely move. Shampoo (2018) and SOAP (2024) correct this by tracking how the rows and columns of the gradient vary together, which means storing extra matrices and computing roots or eigenvectors of them. <strong>Muon</strong> (Jordan 2024) aims for a similar effect without those statistics. Write the momentum matrix as \\(B_t = USV^\\top\\), where the singular values in \\(S\\) are the strengths of its directions. Muon sets them all to about 1, giving \\(UV^\\top\\), so weak directions move about as much as strong ones:"
        },
        {
          "code": "# Muon step for a 2-D hidden weight matrix W\nB = mu * B + grad                     # momentum buffer (no second moment)\nO = newton_schulz_5(B)                # ~5 matmul iterations: USV^T -> ~UV^T\nW = W - lr * O                        # 1-D params, embeddings, head use AdamW",
          "lang": "python"
        },
        {
          "p": "An exact SVD at every step is slow on a GPU. Muon approximates \\(UV^\\top\\) with five rounds of <strong>Newton–Schulz iteration</strong>, which applies the polynomial \\(p(s) = 3.4445s - 4.7750s^3 + 2.0315s^5\\) to the singular values using only matrix multiplications. In the NanoGPT speedrun on 8 H100s, a step took <strong>142 ms</strong> with Muon, 139 ms with Adam, 154–179 ms with DistributedShampoo, and 301 ms with an early version of SOAP."
        },
        {
          "anim": "muon"
        },
        {
          "table": {
            "head": [
              "Optimizer",
              "Pros",
              "Cons"
            ],
            "rows": [
              [
                "<strong>AdamW</strong> (per-weight steps)",
                "Cheap step, works on every kind of parameter, well understood. Good tuning closes much of the gap to newer methods.",
                "Ignores matrix structure, so a few directions dominate each update. Keeps two buffers per weight."
              ],
              [
                "<strong>Shampoo / SOAP</strong> (row and column statistics)",
                "Rescales whole directions; SOAP runs Adam in Shampoo's basis. SOAP overtook Muon in long runs on small models (8&times;–16&times; Chinchilla).",
                "Extra matrices to store and slower steps, though a good implementation can cut the overhead below 10%. SOAP's lead over AdamW shrinks with size; Shampoo was not in that study."
              ],
              [
                "<strong>Muon / MuonClip</strong> (orthogonalized momentum)",
                "One buffer per weight and a step time close to Adam's. Used to train Kimi K2, with 1T parameters.",
                "Same shrinking lead (~1.4&times; at 130M, ~1.1&times; at 1.2B). Needs AdamW for embeddings, output head, norms, and biases. Plain Muon let attention logits pass 1,000 in a 53B test model, so K2 added clipping."
              ]
            ]
          }
        },
        {
          "callout": "<strong>What Kimi K2 shows:</strong> <strong>MuonClip</strong> is Muon with weight decay, a rule for update size, and QK-Clip, which shrinks the query and key weights when attention logits grow too large. With it, K2 (1.04T total parameters, 32B active) trained on 15.5T tokens without a loss spike. There was no matched AdamW run, so any speedup at 1T is unmeasured.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "mup",
      "title": "μP: hyperparameter transfer across width",
      "blocks": [
        {
          "p": "The other option is to stop the best learning rate from moving. <strong>Maximal update parameterization</strong> (μP; Yang et al. 2022) rescales the initial weights and the per-layer learning rates with width, so that one <em>base</em> learning rate suits every width. You tune it on a cheap narrow model and reuse it on a wide one: Cerebras-GPT tuned at 40M parameters and reused the settings up to 2.7B."
        },
        {
          "p": "Why does it move? Under <strong>standard parameterization</strong> (SP), Adam moves each weight by roughly \\(\\eta\\), whatever the size of the gradient. In a layer with \\(n\\) inputs, those moves can all push an output the same way, so it changes by about \\(\\eta \\cdot n\\). With \\(\\eta = 0.001\\), that is about 0.26 at width 256 and 4 at width 4,096, while the output itself starts near 1 at both. So the best learning rate falls as about \\(1/\\text{width}\\)."
        },
        {
          "anim": "mupwidth"
        },
        {
          "p": "μP asks that signals, and the changes to them, have the same size at every width. For a layer \\(h_l = W_l h_{l-1}\\) with \\(n_{l-1}\\) inputs and \\(n_l\\) outputs, and with \\(\\Theta(1)\\) meaning \"does not grow or shrink with width\":"
        },
        {
          "list": [
            "<strong>A1 (at initialization):</strong> each coordinate of \\(h_l\\) is \\(\\Theta(1)\\), so \\(\\|h_l\\|_2 = \\Theta(\\sqrt{n_l})\\).",
            "<strong>A2 (after one step):</strong> each coordinate of \\(h_l\\) <em>changes</em> by \\(\\Theta(1)\\), so \\(\\|\\Delta h_l\\|_2 = \\Theta(\\sqrt{n_l})\\). A larger change is unstable; a vanishing one means the layer stops learning new features (the NTK limit)."
          ]
        },
        {
          "p": "A Gaussian matrix stretches its input by at most about \\(\\sigma_l(\\sqrt{n_{l-1}} + \\sqrt{n_l})\\), so A1 sets the initialization variance \\(\\sigma_l^2\\). Bounding the update \\(\\Delta W_l\\) the same way, A2 sets the learning rate (Yang, Simon &amp; Bernstein 2023):"
        },
        {
          "math": "\\sigma_l^2 = \\Theta\\!\\left(\\frac{1}{n_{l-1}}\\,\\min\\!\\left(1, \\frac{n_l}{n_{l-1}}\\right)\\right), \\qquad \\eta_l^{\\text{SGD}} = \\Theta\\!\\left(\\frac{n_l}{n_{l-1}}\\right), \\qquad \\eta_l^{\\text{Adam}} = \\Theta\\!\\left(\\frac{1}{n_{l-1}}\\right)"
        },
        {
          "p": "For a hidden layer trained with Adam, only the learning rate changes: going from width 512 to 2,048 divides it by 4. The output layer also gets a smaller initialization."
        },
        {
          "table": {
            "head": [
              "Layer / component (width n)",
              "Standard (SP)",
              "μP"
            ],
            "rows": [
              [
                "Input / embedding (O(1) &rarr; n)",
                "init var Θ(1); SGD Θ(1); Adam Θ(1)",
                "init var Θ(1); SGD Θ(n); Adam Θ(1)"
              ],
              [
                "Hidden layers: Q/K/V/O, MLP (n &rarr; n)",
                "init var Θ(1/n); SGD Θ(1); Adam Θ(1)",
                "init var Θ(1/n); SGD Θ(1); Adam Θ(1/n)"
              ],
              [
                "Readout / unembed (n &rarr; O(1))",
                "init var Θ(1/n); SGD Θ(1); Adam Θ(1)",
                "init var Θ(1/n&sup2;); SGD Θ(1/n); Adam Θ(1/n)"
              ],
              [
                "Readout, tied/equivalent form (Cerebras-GPT)",
                "logit multiplier 1",
                "init var Θ(1) &amp; Adam LR Θ(1), logits &times; 1/n"
              ],
              [
                "Attention logits (if d<sub>head</sub> scales)",
                "QK<sup>T</sup> / &radic;d<sub>head</sub>",
                "QK<sup>T</sup> / d<sub>head</sub>"
              ]
            ]
          }
        },
        {
          "p": "Does it hold up on real transformers? Lingle (2024) swept the learning rate in steps of 4&times;. From width 128 to 2,048 (24 layers), the best base rate stayed at \\(2^{-6}\\) under μP. Under SP it fell from \\(2^{-6}\\) to \\(2^{-8}\\) to \\(2^{-10}\\), 16-fold for a 16-fold increase in width. A 12-layer test kept \\(2^{-6}\\) from 2M parameters to 10B (width 8,192), with a slight drift in a finer sweep. The paper also changes one component at a time:"
        },
        {
          "table": {
            "head": [
              "Change to the model or training",
              "Does the best LR still transfer?"
            ],
            "rows": [
              [
                "SwiGLU or squared-ReLU, projection biases",
                "Yes"
              ],
              [
                "4&times; larger or 4&times; smaller batch",
                "Yes"
              ],
              [
                "Zero-initialized queries, standard output-layer init",
                "Yes"
              ],
              [
                "Learnable RMSNorm gains",
                "No, but the gains can be dropped with little loss"
              ],
              [
                "Lion (updates use only the sign)",
                "Not with one seed; yes when averaged over three"
              ],
              [
                "Decoupled weight decay of 0.1",
                "Not from the smallest model, whose best LR was 4&times; lower. The slides call it \"maybe the only significant muP failure\""
              ]
            ]
          }
        },
        {
          "h": "μP vs. empirical HP laws: head-to-head"
        },
        {
          "table": {
            "head": [
              "Strategy",
              "Pros",
              "Cons"
            ],
            "rows": [
              [
                "<strong>μP</strong> (Cerebras-GPT, MiniCPM)",
                "One LR sweep on a small model. Loss is easier to predict across sizes.",
                "The basic version covers width only; depth, batch size, and training length need extensions such as Complete(d)P. Needs custom initialization and per-layer LRs. Some components break transfer."
              ],
              [
                "<strong>Fitted laws</strong> (DeepSeek, Qwen, Step Law)",
                "Works with a standard model. Predicts batch size as well as LR.",
                "Needs a grid of small runs; a coarse grid gives a noisy slope. Constants depend on the schedule, batch rule, and data."
              ]
            ]
          }
        },
        {
          "callout": "Which one wins is not settled. Zhou et al. (2026) tested both on MoE models with 4B and 12B total parameters, and the fitted learning rate gave better models than μP transfer. Delphi's second recipe forecast well with rules adapted from Complete(d)P. Either way, check the LR at an intermediate size before the big run.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "data-constrained",
      "title": "Data-constrained scaling",
      "blocks": [
        {
          "p": "Chinchilla assumes you can always get more fresh tokens. When a corpus runs out, the obvious fix is to train on it again. How much is a second or tenth pass worth? Muennighoff et al. (2023), introduced in Lecture 9, measured it."
        },
        {
          "p": "Up to <strong>about 4 epochs, repeated data is nearly as good as fresh data</strong>: four passes over 100B unique tokens are worth about 373B fresh ones, or 93% of 400B. Then the value of each extra pass falls. After 16 epochs, one more pass is worth about 38% of a fresh one; after 40, about 8%. The formula adds a shrinking contribution from the repeats to the unique tokens:"
        },
        {
          "math": "D' = U_D + U_D\\,R_D^{*}\\left(1 - e^{-R_D / R_D^{*}}\\right), \\qquad R_D^{*} \\approx 15.4"
        },
        {
          "p": "\\(U_D\\) is the number of unique tokens, \\(R_D\\) the number of <em>repetitions</em> (epochs minus one), and \\(D'\\) the <em>effective</em> token count to use in the Chinchilla loss formula. \\(R_D^{*}\\) sets how fast repeats lose value: after 15.4 repetitions, another pass is worth \\(1/e\\), or 37%, of a fresh one. However long you train, \\(D'\\) cannot pass \\(U_D(1 + R_D^{*}) \\approx 16.4\\,U_D\\)."
        },
        {
          "chart": "effdata"
        },
        {
          "callout": "This changes how to filter data. A small budget can be filled with only the best tokens. A large budget would repeat that small set many times, so somewhat lower-quality unique tokens become the better buy. The best filter depends on the compute budget.",
          "kind": "connection"
        },
        {
          "callout": "Plain Chinchilla counts every repeated token as fresh, so it promises too low a loss once you pass one epoch. The error is modest at 2–4 epochs and large by 16.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "over-training",
      "title": "Inference-aware over-training and open gaps",
      "blocks": [
        {
          "p": "Chinchilla minimizes <em>training</em> compute. A heavily used model can spend far more compute answering requests (Lecture 10). Training costs about 6 FLOPs per parameter per token, once. Serving costs about 2 FLOPs per parameter for every token processed. The number to minimize is the sum (Sardana &amp; Frankle 2023):"
        },
        {
          "math": "C_{\\text{total}} \\approx \\underbrace{6 N D}_{\\text{train}} + \\underbrace{2 N D_{\\text{inf}}}_{\\text{inference}}"
        },
        {
          "p": "The more tokens \\(D_{\\text{inf}}\\) you expect to serve, the more it pays to choose a <strong>smaller \\(N\\) and a larger \\(D\\)</strong>. MiniCPM gives an example: a 36M model matched the loss of a 170M model after about 4&times; the training compute, and it is about 5&times; cheaper to run. By the formula, the extra training is paid back once you have served about 11 tokens for each token the larger model trained on."
        },
        {
          "chart": "lifetime"
        },
        {
          "p": "Released models moved this way:"
        },
        {
          "table": {
            "head": [
              "Model",
              "Tokens / param",
              "Note"
            ],
            "rows": [
              [
                "Chinchilla 70B",
                "20",
                "chosen to minimize training compute"
              ],
              [
                "Llama 2 70B",
                "≈ 29",
                "2T tokens"
              ],
              [
                "Llama 3 70B",
                "≈ 214",
                "15T tokens"
              ],
              [
                "Llama 3 8B",
                "≈ 1,875",
                "15T tokens, ~94&times; Chinchilla's ratio"
              ]
            ]
          }
        },
        {
          "p": "The best ratio for <em>training</em> compute alone also varies: 20:1 for Chinchilla, 39:1 for Llama 3, 96:1 for Hunyuan (per active parameter), and 96–192:1 for MiniCPM. These studies differ in data, tokenizer, architecture, and schedule."
        },
        {
          "callout": "<strong>What is still missing:</strong> every law in Lectures 9 and 11 predicts <em>pretraining</em> loss. No established law says how to split compute among pretraining, mid-training and SFT (Lecture 15), and RLVR (Lecture 16).",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>The problem:</strong> learning rate, batch size, and optimizer choice drift with scale. Labs either remove the drift across width with μP (Cerebras-GPT, MiniCPM) or measure it on small runs and extrapolate (DeepSeek, Qwen, StepFun).",
    "<strong>WSD:</strong> one constant-LR run with a ~10% decay branched off for each budget replaces one cosine run per budget. MiniCPM and DeepSeek matched cosine's final loss; Kimi K3 found cosine better once each was tuned. Checkpoints can be compared only after a decay.",
    "<strong>Batch size:</strong> training at \\(B_{\\mathrm{crit}} = E_{\\min}/S_{\\min}\\) costs twice the minimum steps and twice the minimum examples. \\(B_{\\mathrm{crit}}\\) grows as the loss falls.",
    "<strong>Step Law:</strong> \\(B^*(D) = 0.58\\,D^{0.571}\\) and \\(\\eta^*(N,D) = 1.79\\,N^{-0.713}D^{0.307}\\). The learning rate rises with \\(D\\) when the batch grows too; at a fixed batch size, longer runs need a lower one.",
    "<strong>Optimizer claims:</strong> tune each optimizer separately and test at more than one size. The lead of Muon and SOAP over tuned AdamW shrank from ~1.4&times; at 130M to ~1.1&times; at 1.2B. Delphi's first recipe fitted small runs well and diverged at \\(10^{23}\\) FLOPs.",
    "<strong>Muon:</strong> about five rounds of matrix multiplication push the momentum's singular values toward 1, with one buffer per weight and a step time close to Adam's. Kimi K2 shows that it works at 1T parameters with added safeguards; its speedup there is unmeasured.",
    "<strong>μP:</strong> with Adam, hidden-layer learning rates scale as \\(1/\\text{width}\\), so one base rate fits every width. Learnable RMSNorm gains break this, and strong weight decay can shift the optimum of a small tuning model.",
    "<strong>Data and serving:</strong> four epochs keep ~93% of the value of fresh data, with a ceiling of 16.4&times; the unique tokens. Minimizing \\(6ND + 2ND_{\\text{inf}}\\) favors smaller models trained longer, such as Llama 3 8B at 1,875 tokens per parameter."
  ],
  "references": [
    {
      "label": "CS336 Lecture 11 slides — Scaling: case study and details (Tatsu Hashimoto, Spring 2026)",
      "url": "https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf"
    },
    {
      "label": "Hu et al. 2024 — MiniCPM (WSD + μP scaling)",
      "url": "https://arxiv.org/abs/2404.06395"
    },
    {
      "label": "DeepSeek-AI 2024 — DeepSeek LLM (empirical HP fits & multi-step WSD)",
      "url": "https://arxiv.org/abs/2401.02954"
    },
    {
      "label": "Li et al. 2025 — Predictable Scale: Part I, Step Law (StepFun HP scaling)",
      "url": "https://arxiv.org/abs/2503.04715"
    },
    {
      "label": "Zhou et al. 2026 — How to Set the Learning Rate for Large-Scale Pre-training?",
      "url": "https://arxiv.org/abs/2601.05049"
    },
    {
      "label": "Wen et al. 2025 — Fantastic Pretraining Optimizers and Where to Find Them",
      "url": "https://arxiv.org/abs/2509.02046"
    },
    {
      "label": "Jordan 2024 — Muon: an optimizer for hidden layers in neural networks",
      "url": "https://kellerjordan.github.io/posts/muon/"
    },
    {
      "label": "Kimi Team 2025 — Kimi K2 (MuonClip & MoE sparsity scaling)",
      "url": "https://arxiv.org/abs/2507.20534"
    },
    {
      "label": "Kimi Team 2026 — Kimi K3 (cosine vs. WSD, each tuned separately)",
      "url": "https://arxiv.org/abs/2607.24653"
    },
    {
      "label": "GLM-4.5 Team 2025 — GLM-4.5 (Muon with cosine decay)",
      "url": "https://arxiv.org/abs/2508.06471"
    },
    {
      "label": "Held 2026 — Scaling laws that extrapolate 300× past the fit (Marin / Delphi)",
      "url": "https://openathena.ai/blog/delphi/"
    },
    {
      "label": "Yang et al. 2022 — Tensor Programs V: μTransfer (zero-shot HP transfer)",
      "url": "https://arxiv.org/abs/2203.03466"
    },
    {
      "label": "Yang, Simon & Bernstein 2023 — A Spectral Condition for Feature Learning",
      "url": "https://arxiv.org/abs/2310.17813"
    },
    {
      "label": "Lingle 2024 — An Empirical Study of μP Learning Rate Transfer (first titled A Large-Scale Exploration of μ-Transfer)",
      "url": "https://arxiv.org/abs/2404.05728"
    },
    {
      "label": "Dey et al. 2023 — Cerebras-GPT (μP at scale)",
      "url": "https://arxiv.org/abs/2304.03208"
    },
    {
      "label": "McCandlish et al. 2018 — An empirical model of large-batch training",
      "url": "https://arxiv.org/abs/1812.06162"
    },
    {
      "label": "Muennighoff et al. 2023 — Scaling data-constrained language models",
      "url": "https://arxiv.org/abs/2305.16264"
    },
    {
      "label": "Sardana & Frankle 2023 — Beyond Chinchilla-optimal: accounting for inference",
      "url": "https://arxiv.org/abs/2401.00448"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Practice",
      "q": "How did DeepSeek LLM choose the batch size and learning rate for its 7B and 67B runs?",
      "options": [
        "It tuned both on a narrow proxy and used μP",
        "It fitted both as power laws of training compute",
        "It derived both from the gradient noise scale",
        "It reused the values published for Chinchilla"
      ],
      "answer": 1,
      "explain": "DeepSeek ran batch and learning-rate grids on small models, kept configurations within 0.25% of the minimum loss, and extrapolated \\(B_{\\text{opt}} \\propto C^{0.33}\\) and \\(\\eta_{\\text{opt}} \\propto C^{-0.125}\\). Tuning a narrow proxy and transferring with μP is MiniCPM and Cerebras-GPT's route."
    },
    {
      "id": 2,
      "section": "WSD",
      "q": "You read the loss at 50B tokens from a cosine run scheduled for 100B. Why does it overstate the loss of a run scheduled for 50B?",
      "options": [
        "Its data has not been fully shuffled by 50B tokens",
        "Its learning rate is still high at 50B, not yet decayed",
        "Its warmup phase is still in progress at 50B tokens",
        "Its batch size has not reached the maximum by 50B"
      ],
      "answer": 1,
      "explain": "Much of the loss drop arrives during learning-rate decay, and halfway through a cosine schedule the rate is still near half its peak. A fair scaling-law point needs a schedule that ends at that budget, so cosine requires a separate run per budget."
    },
    {
      "id": 3,
      "section": "WSD",
      "q": "You need losses at budgets of 20B, 40B, 60B, 80B, and 100B tokens for one model size. Separate cosine runs cost 300B tokens. With WSD, one shared run is branched so that the last 10% of each budget is decay. What is the total cost?",
      "options": [
        "30B tokens",
        "90B tokens",
        "120B tokens",
        "270B tokens"
      ],
      "answer": 2,
      "explain": "The shared constant-LR run goes to 90B, where the last decay begins. The five decays add 2 + 4 + 6 + 8 + 10 = 30B, for 120B in total. The 30B and 90B answers each count only one of the two parts."
    },
    {
      "id": 4,
      "section": "Batch & LR",
      "q": "In McCandlish et al.'s model, \\((S/S_{\\min} - 1)(E/E_{\\min} - 1) = 1\\), where \\(S\\) is optimizer steps and \\(E\\) is examples processed. What does training at exactly \\(B_{\\mathrm{crit}} = E_{\\min}/S_{\\min}\\) cost?",
      "options": [
        "Twice the minimum steps and examples",
        "Minimum steps, twice the examples",
        "Minimum examples, twice the steps",
        "The minimum steps and examples"
      ],
      "answer": 0,
      "explain": "At the critical batch size \\(E/S = E_{\\min}/S_{\\min}\\), so both ratios are equal and each equals 2. Neither minimum is reached exactly: steps approach \\(S_{\\min}\\) with huge batches, and examples approach \\(E_{\\min}\\) with tiny batches."
    },
    {
      "id": 5,
      "section": "Batch & LR",
      "q": "The critical batch size rises as the training loss falls. What explains this?",
      "options": [
        "Gradient noise shrinks relative to the gradient",
        "The best learning rate grows as loss falls",
        "The data loader repeats examples more often",
        "Gradient noise grows relative to the gradient"
      ],
      "answer": 3,
      "explain": "Late in training the true gradient is small, so per-example noise dominates and averaging over more examples continues to pay off. If noise shrank relative to the gradient, small batches would suffice."
    },
    {
      "id": 6,
      "section": "Batch & LR",
      "q": "Step Law's optimal learning rate, \\(1.79\\,N^{-0.713}\\,D^{0.307}\\), was fitted with batch size also set to its optimum, \\(0.58\\,D^{0.571}\\). You keep the model and batch size fixed and train on 10× the tokens. Why not double the learning rate, as the formula suggests?",
      "options": [
        "The formula holds only for models larger than the ones it was fitted on",
        "The formula assumes the batch grows with D, and yours does not",
        "The doubling applies to the batch size, and the learning rate should stay put",
        "The model term cancels the data term whenever training runs longer"
      ],
      "answer": 1,
      "explain": "The \\(D^{0.307}\\) term describes a learning rate paired with a batch 3.7× larger. Zhou et al. (2026) fitted runs at a fixed batch of 4M tokens and found the opposite trend, \\(D^{-0.35}\\). \\(N\\) did not change, so the model term cancels nothing."
    },
    {
      "id": 7,
      "section": "Optimizers",
      "q": "What does Muon do to the momentum matrix \\(B_t = USV^\\top\\) of a 2-D hidden weight layer?",
      "options": [
        "Divides each entry by a running average of its squared gradient",
        "Sets the small singular values to zero before updating the weights",
        "Pushes the singular values toward 1 using matrix products",
        "Rescales it with stored statistics of the rows and columns"
      ],
      "answer": 2,
      "explain": "About five Newton–Schulz steps approximate \\(UV^\\top\\), so weak directions move about as much as strong ones, with no SVD. Dividing by a running average of squared gradients is Adam. Stored row and column statistics are Shampoo and SOAP, which Muon avoids."
    },
    {
      "id": 8,
      "section": "Optimizers",
      "q": "Wen et al. tuned several optimizers with equal care on models from 130M to 1.2B parameters. At 8× Chinchilla's data ratio, what happened to the lead of Muon and SOAP over AdamW as models grew?",
      "options": [
        "It shrank from about 1.4× to about 1.1×",
        "It grew from about 1.1× to about 1.4×",
        "It stayed near 1.4× at every size",
        "It turned into a deficit past 500M"
      ],
      "answer": 0,
      "explain": "Both still led at 1.2B, but by only about 1.1×, and NAdamW, a small change to AdamW, did about as well there. A gain measured on a 130M model can overstate what a large run will see."
    },
    {
      "id": 9,
      "section": "Optimizers",
      "q": "Kimi K2, a 1T-parameter MoE, trained on 15.5T tokens without a loss spike using MuonClip, a modified Muon. There was no matched AdamW run. What does the result show?",
      "options": [
        "Muon needs about half as many tokens as AdamW at 1T",
        "Plain Muon needs no extra safeguards, even at 1T",
        "Muon's lead over AdamW stops shrinking before 1T",
        "Muon with added safeguards can train stably at 1T"
      ],
      "answer": 3,
      "explain": "One stable run shows that the method works at that size. Any claim about its lead over AdamW needs an AdamW run to compare with. The safeguards mattered: in a smaller test model, plain Muon let attention logits pass 1,000."
    },
    {
      "id": 10,
      "section": "μP",
      "q": "Under standard parameterization with Adam, a learning rate tuned on a narrow model is too large for a much wider one. What goes wrong?",
      "options": [
        "Activations at initialization are too large",
        "Hidden-layer gradients vanish with width",
        "Adam's moment estimates fail to converge",
        "Each step changes the activations too much"
      ],
      "answer": 3,
      "explain": "Adam moves each weight by roughly \\(\\eta\\), and those aligned moves add up across the fan-in, so each activation changes by \\(\\Theta(\\eta \\cdot \\text{width})\\). Standard \\(1/\\text{fan-in}\\) initialization already keeps initial activations at \\(\\Theta(1)\\)."
    },
    {
      "id": 11,
      "section": "μP",
      "q": "With Adam under μP, a hidden layer's learning rate is 0.008 at width 256. What does it become at width 4,096?",
      "options": [
        "0.0005",
        "0.0020",
        "0.0080",
        "0.1280"
      ],
      "answer": 0,
      "explain": "Under μP, Adam's hidden-layer rate scales as \\(1/\\text{width}\\). Width grows 16-fold, so the rate becomes 0.008 / 16 = 0.0005. Keeping 0.008 is standard parameterization, and 0.0020 would be \\(1/\\sqrt{\\text{width}}\\) scaling."
    },
    {
      "id": 12,
      "section": "μP",
      "q": "In Lingle's (2024) replication study of μP, which change made learning-rate transfer across width unreliable?",
      "options": [
        "SwiGLU nonlinearity",
        "A larger batch size",
        "Learnable RMSNorm gains",
        "Zero-initialized queries"
      ],
      "answer": 2,
      "explain": "The best base learning rate stayed the same with SwiGLU, with batches 4× larger or smaller, and with zero-initialized queries. With learnable RMSNorm gains it moved, and the gains can be dropped with little loss. Weight decay of 0.1 also caused trouble, by shifting the optimum of the smallest model."
    },
    {
      "id": 13,
      "section": "Data",
      "q": "A lab has 1T unique tokens and trains for 4 epochs. Under Muennighoff et al.'s fit, about how many fresh tokens is that worth?",
      "options": [
        "About 1.0T",
        "About 1.6T",
        "About 2.5T",
        "About 3.7T"
      ],
      "answer": 3,
      "explain": "With \\(R_D = 3\\) repetitions and \\(R_D^{*} \\approx 15.4\\), \\(D' = 1 + 15.4\\,(1 - e^{-3/15.4}) \\approx 3.73\\)T, or ~93% of the value of 4T fresh tokens. That is why up to ~4 epochs cost little."
    },
    {
      "id": 14,
      "section": "Data",
      "q": "A corpus is filtered so strictly that a small budget uses it up in one epoch. The token budget then grows 20-fold. What does scale-aware data selection recommend?",
      "options": [
        "Loosen the filter, since repeated data loses value",
        "Tighten the filter, since larger models amplify bad data",
        "Keep the filter, since the best mixture is independent of scale",
        "Drop the filter, since quality stops mattering at large scale"
      ],
      "answer": 0,
      "explain": "After 20 passes, one more pass over the clean set is worth less than a third of fresh data, so slightly lower-quality unique tokens can beat it. Quality still matters; what shifts with compute is the balance between quality and quantity."
    },
    {
      "id": 15,
      "section": "Over-train",
      "q": "Llama 3 8B was trained on about 15T tokens. By what factor does its tokens-per-parameter ratio exceed Chinchilla's 20?",
      "options": [
        "About 9×",
        "About 94×",
        "About 750×",
        "About 1,875×"
      ],
      "answer": 1,
      "explain": "15T / 8B = 1,875 tokens per parameter, and 1,875 / 20 = 93.75 (about 94×). That ratio pays off when the model is served heavily, because a smaller model cuts inference cost on every generated token."
    },
    {
      "id": 16,
      "section": "Over-train",
      "q": "Total cost is roughly \\(6ND + 2ND_{\\text{inf}}\\) for \\(N\\) parameters, \\(D\\) training tokens, and \\(D_{\\text{inf}}\\) served tokens. If \\(D_{\\text{inf}}\\) rises tenfold at a fixed quality target, how does the cheapest design change?",
      "options": [
        "A larger model trained on fewer tokens",
        "A smaller model trained on fewer tokens",
        "A smaller model trained on more tokens",
        "The same model trained on more tokens"
      ],
      "answer": 2,
      "explain": "Serving cost scales linearly with \\(N\\), so higher traffic favors a smaller model. To hold loss constant, that smaller model must train on more tokens; shrinking both would miss the quality target."
    }
  ]
});
