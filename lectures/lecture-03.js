/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 3,
  "estMinutes": 22,
  "topics": [
    "pre-norm",
    "SwiGLU",
    "RoPE",
    "QK-norm",
    "GQA"
  ],
  "overview": "Dozens of teams build dense language models, and most end up with one template: <strong>pre-norm, RMSNorm, SwiGLU, RoPE and GQA</strong>, with few or no biases. This lecture goes through the choices one by one, with the evidence behind each. It covers the block, the positions, the hyperparameters, the tricks that keep training stable, and the attention heads.",
  "sections": [
    {
      "id": "recap",
      "title": "The standard Transformer, and what you built",
      "blocks": [
        {
          "p": "The best way to learn an architecture is to build one, which is what Assignment 1 is for. The second best is to learn from other people's experience, and this lecture does that by comparing what was shipped. The lecture counts more than 19 new dense models in 2024 and 2025 alone, and newer ones such as Gemma 4, OLMo 3 and Qwen 3.5 keep arriving."
        },
        {
          "callout": "A single paper's ablation covers one codebase at one scale. When dozens of teams with different data and hardware pick the same part, that is stronger evidence. The survey finds a strong pull toward <strong>LLaMA-like</strong> designs, with two newer trends: <strong>QK-norm</strong> and <strong>hybrid attention</strong>.",
          "kind": "key"
        },
        {
          "h": "The original against the version you built"
        },
        {
          "table": {
            "head": [
              "Axis",
              "Original Transformer (2017)",
              "Modern decoder (LLaMA-like)"
            ],
            "rows": [
              [
                "Norm placement",
                "post-norm",
                "pre-norm"
              ],
              [
                "Norm type",
                "LayerNorm",
                "RMSNorm"
              ],
              [
                "Positions",
                "sinusoidal, added to the input",
                "RoPE, in every attention layer"
              ],
              [
                "FFN",
                "ReLU, d_ff = 4·d_model",
                "SwiGLU, d_ff ≈ (8/3)·d_model"
              ],
              [
                "Biases",
                "in linear layers and norms",
                "none"
              ],
              [
                "Topology",
                "encoder and decoder",
                "decoder only"
              ]
            ]
          }
        },
        {
          "p": "Each row is a separate decision with its own literature. The skeleton is unchanged since 2017: scaled dot-product attention, residual connections, and attention followed by an FFN."
        }
      ]
    },
    {
      "id": "normalization",
      "title": "Normalization: where it goes, and what kind",
      "blocks": [
        {
          "p": "There are two choices: <em>where</em> the norm sits and <em>which</em> norm it is. Norms are there to keep the numbers in a deep network at a sensible size. The 2017 Transformer used <strong>post-norm</strong>, \\(x_{l+1} = \\mathrm{Norm}(x_l + F(x_l))\\), where \\(F\\) is attention or the FFN. Every layer's output then has a fixed size, which sounds safe. But the residual connection is supposed to give gradients a direct way back to the early layers, and now a norm sits on it at every sublayer. <strong>Pre-norm</strong> moves the norm onto the branch and leaves the direct path alone:"
        },
        {
          "math": "x_{l+1} \\;=\\; x_l \\,+\\, F\\big(\\mathrm{Norm}(x_l)\\big) \\qquad \\text{(pre-norm)}"
        },
        {
          "anim": "prepost"
        },
        {
          "p": "Real gradients show the same picture. Xiong et al. (2020) measured 6-layer models at initialization. With post-norm, the FFN gradient is below 0.1 in layer 1 and about 1.25 in layer 6; with pre-norm, all layers sit near 0.2. Nguyen and Salazar (2019) also saw more gradient spikes with post-norm during training. Pre-norm was first sold as a way to drop learning-rate warmup. Today it is used for stability and larger learning rates, and large runs still warm up."
        },
        {
          "callout": "Keeping the norm off the residual path is the one thing almost everyone agrees on. BERT was post-norm, and OPT-350M is the odd exception among later models.",
          "kind": "insight"
        },
        {
          "callout": "<strong>What pre-norm costs.</strong> Nothing rescales the stream, so it grows with depth and needs one final norm before the output head. Each new sublayer also changes it by a smaller fraction. Liu et al. (2020) blame this weak reliance on the sublayers for slightly worse final models: post-norm won 7 of the 8 translation settings where it converged. It diverged in the other 7 of 15, though, and a large run that diverges is worth nothing. Vanishing gradients are not the whole reason. Post-norm still diverged after the authors fixed them. They blame its heavy reliance on each sublayer, which amplifies small changes in the weights.",
          "kind": "pitfall"
        },
        {
          "h": "A norm after the sublayer"
        },
        {
          "p": "Newer models get some control back without touching the direct path: a norm at the end of the branch keeps any sublayer from writing an oversized output. Grok and Gemma 2, 3 and 4 use both ends (“double norm”), \\(x + \\mathrm{Norm}(F(\\mathrm{Norm}(x)))\\). OLMo 2 and OLMo 3 keep only the second, \\(x + \\mathrm{Norm}(F(x))\\). Neither is post-norm in the 2017 sense, because the residual path stays clean."
        },
        {
          "h": "RMSNorm or LayerNorm"
        },
        {
          "p": "The 2017 choice was <strong>LayerNorm</strong>. It takes the \\(d\\) entries of one token's vector, subtracts their mean \\(\\mu\\), divides by their standard deviation \\(\\sigma\\), and applies a learned gain \\(\\gamma\\) and bias \\(\\beta\\) (\\(\\epsilon\\) prevents division by zero). <strong>RMSNorm</strong> (Zhang &amp; Sennrich 2019) keeps the rescaling and drops the mean and the bias:"
        },
        {
          "math": "\\mathrm{LayerNorm}(x) = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}}\\odot\\gamma + \\beta, \\qquad \\mathrm{RMSNorm}(x) = \\frac{x}{\\sqrt{\\tfrac1d\\sum_i x_i^2 + \\epsilon}}\\odot\\gamma"
        },
        {
          "p": "GPT-1/2/3, OPT, GPT-J and BLOOM use LayerNorm; the LLaMA family, Gemma, Qwen and OLMo use RMSNorm. The usual reason is that it is faster and just as good. That sounds odd, because norms cost almost no arithmetic. Ivanov et al. (2020) profiled BERT-large training:"
        },
        {
          "table": {
            "head": [
              "Operation",
              "Share of FLOPs",
              "Share of runtime"
            ],
            "rows": [
              [
                "Matrix multiplication",
                "99.80%",
                "61.0%"
              ],
              [
                "Normalization (LayerNorm and softmax)",
                "0.17%",
                "25.5%"
              ],
              [
                "Element-wise (dropout, add, activation)",
                "0.03%",
                "13.5%"
              ]
            ]
          }
        },
        {
          "callout": "<strong>FLOPs are not runtime.</strong> Multi-head attention does about 153 FLOPs for each value it moves, LayerNorm about 3.5. A norm spends its time waiting for memory, so dropping the mean and the bias saves data movement. Narang et al. (2021) measured 3.68 steps per second with RMSNorm against 3.50 for the baseline, with a slightly lower loss (1.821 against 1.838).",
          "kind": "insight"
        },
        {
          "p": "Bias terms in the linear layers went the same way. Most modern models compute \\(W_2\\,\\sigma(W_1x)\\) without them, to save memory traffic and for more stable optimization."
        }
      ]
    },
    {
      "id": "activations",
      "title": "Activations, gates and parallel layers",
      "blocks": [
        {
          "p": "The 2017 FFN used <strong>ReLU</strong>, \\(\\max(0,xW_1)W_2\\). It is cheap, but it passes no gradient for a negative input, so a unit that is negative on every token stops learning. <strong>GeLU</strong> (GPT-1/2/3, GPT-J, BLOOM) rounds off the kink: \\(\\mathrm{GELU}(z)=z\\,\\Phi(z)\\), with \\(\\Phi\\) the Gaussian CDF, still lets some gradient through just below zero. The larger shift since 2023 is <em>gating</em>."
        },
        {
          "h": "Gated linear units"
        },
        {
          "p": "A gated linear unit computes a second projection \\(xV\\) and multiplies it in elementwise. One projection now decides, for each hidden unit and each token, how much of the other gets through. With ReLU, \\(\\max(0,xW_1)\\) becomes \\(\\max(0,xW_1)\\otimes xV\\), called ReGLU. A GeLU gives <strong>GeGLU</strong> (T5 v1.1, LaMDA, Gemma 2, 3 and 4), and a Swish gives <strong>SwiGLU</strong> (PaLM, LLaMA, Mistral, OLMo, Qwen and most models since 2023):"
        },
        {
          "math": "\\mathrm{FF}_{\\mathrm{SwiGLU}}(x) = \\big(\\mathrm{Swish}(xW_1)\\otimes xV\\big)\\,W_2, \\qquad \\mathrm{Swish}(z) = z\\,\\sigma(z)"
        },
        {
          "chart": "activations"
        },
        {
          "code": "def swiglu_ffn(x, W1, V, W2):           # W1, V: d_model -> d_ff ;  W2: d_ff -> d_model\n    g = silu(x @ W1)                   # silu(z) = z * sigmoid(z)  (Swish)\n    return (g * (x @ V)) @ W2           # elementwise gate, then project back down",
          "lang": "python"
        },
        {
          "p": "There are now three matrices instead of two. To keep the parameter count of \\(d_{ff}=4d_{model}\\), make the hidden layer 2/3 as wide:"
        },
        {
          "math": "d_{ff} \\;=\\; \\tfrac{2}{3}\\cdot 4\\,d_{model} \\;=\\; \\tfrac{8}{3}\\,d_{model} \\;\\approx\\; 2.67\\,d_{model}"
        },
        {
          "p": "At equal size the gates help a little, in two independent studies:"
        },
        {
          "table": {
            "head": [
              "Activation",
              "Shazeer 2020, average score (higher is better)",
              "Narang 2021, final loss (lower is better)"
            ],
            "rows": [
              [
                "ReLU",
                "83.80",
                "1.838"
              ],
              [
                "GeLU",
                "83.86",
                "1.838"
              ],
              [
                "Swish",
                "83.60",
                "1.847"
              ],
              [
                "GLU (sigmoid gate)",
                "84.20",
                "1.814"
              ],
              [
                "ReGLU",
                "<strong>84.67</strong>",
                "1.803"
              ],
              [
                "GeGLU",
                "84.12",
                "1.792"
              ],
              [
                "SwiGLU",
                "84.36",
                "<strong>1.789</strong>"
              ]
            ]
          }
        },
        {
          "callout": "Shazeer's runs differ by about 0.24 from seed to seed, so the order <em>among</em> the gated versions means little, while gated against ungated is consistent. As for why they work, the paper offers no explanation and credits “divine benevolence”.",
          "kind": "insight"
        },
        {
          "callout": "A gate is helpful, not required. GPT-3 used a plain GeLU, Falcon 2 11B does too, and Nemotron-4 340B uses a squared ReLU.",
          "kind": "note"
        },
        {
          "h": "Serial or parallel sublayers"
        },
        {
          "p": "A normal block runs attention, then the FFN on the result. GPT-J introduced the parallel form, also used by PaLM, GPT-NeoX, Command R+, Falcon 2 11B and Command A:"
        },
        {
          "math": "y \\;=\\; x + \\mathrm{MLP}(\\mathrm{LN}(x)) + \\mathrm{Attn}(\\mathrm{LN}(x))"
        },
        {
          "p": "Both branches read the same input, so they can share one norm, and their input projections can be fused into one large matmul. PaLM reports about 15% faster training at large scale, with a small loss of quality at 8B and none at 62B. Most recent models still use serial layers."
        }
      ]
    },
    {
      "id": "positions",
      "title": "Positional information: from sinusoids to RoPE",
      "blocks": [
        {
          "p": "Without a mask, attention ignores order: permute the inputs and the outputs are permuted the same way. Position has to be added. The 2017 Transformer added fixed <strong>sinusoids</strong> to the input embeddings, hoping they would extend to longer texts. GPT-1/2/3 <strong>learned</strong> one vector per position, which is simple but leaves nothing to add past the trained length. Both encode absolute positions, while attention mostly needs to know how far apart two tokens are. T5 therefore added a term for the <strong>relative</strong> offset to each attention score. Most models now use <strong>RoPE</strong>, which gets the distance out of the inner product itself:"
        },
        {
          "table": {
            "head": [
              "Scheme",
              "Mechanism",
              "Notable models"
            ],
            "rows": [
              [
                "Sinusoidal absolute",
                "add fixed sines/cosines PE_i to the input",
                "Original Transformer"
              ],
              [
                "Learned absolute",
                "add a learned vector u_i to the input",
                "GPT-1/2/3, OPT"
              ],
              [
                "Relative",
                "add a relative-offset term to the attention logits",
                "T5, Gopher, Chinchilla"
              ],
              [
                "RoPE (rotary)",
                "rotate Q/K by an angle ∝ position, every layer",
                "GPT-J, PaLM, LLaMA, most 2024+"
              ]
            ]
          }
        },
        {
          "h": "RoPE: rotary position embeddings"
        },
        {
          "p": "The goal (Su et al. 2021) is an embedding \\(f(x,i)\\) of word \\(x\\) at position \\(i\\) whose inner products depend only on the distance: \\(\\langle f(x,i), f(y,j)\\rangle = g(x,y,i-j)\\). Added embeddings fail, because expanding \\(\\langle x+p_i,\\,y+p_j\\rangle\\) leaves terms such as \\(\\langle x, p_j\\rangle\\) that depend on the absolute position. Rotations work, because turning two vectors by the same angle doesn't change their inner product."
        },
        {
          "p": "In the lecture's example, “we know” stands at positions 0 and 1 in “we know that”, and at positions 2 and 3 in “of course we know”. Both sentences should give the pair the same score. The animation uses slightly different words in front:"
        },
        {
          "anim": "ropeturn"
        },
        {
          "p": "In a real head of width \\(d\\), coordinates are paired up and pair \\(k\\) rotates by angle \\(i\\theta_k\\) at position \\(i\\), with frequencies \\(\\theta_k=10000^{-2k/d}\\). Grouping those 2-D blocks into \\(R_i\\) makes the rotated query–key inner product depend strictly on the offset \\(j-i\\):"
        },
        {
          "math": "R_{i,k} = \\begin{pmatrix}\\cos i\\theta_k & -\\sin i\\theta_k \\\\ \\sin i\\theta_k & \\cos i\\theta_k\\end{pmatrix}, \\qquad (R_i q)^{\\top}(R_j k) = q^{\\top} R_{j-i}\\, k"
        },
        {
          "code": "# q, k: (B, H, T, d_head);  cos, sin: (T, d_head/2) from theta_k = base ** (-2k/d)\ndef apply_rope(x, cos, sin):\n    x1, x2 = x[..., 0::2], x[..., 1::2]            # pair up coordinates\n    rot = stack([x1 * cos - x2 * sin,\n                 x1 * sin + x2 * cos], dim=-1)      # rotate each 2-D pair\n    return rot.flatten(-2)                          # re-interleave the pairs",
          "lang": "python"
        },
        {
          "callout": "RoPE multiplies where older schemes add, so there are no cross terms. It is applied to the queries and keys of <strong>every</strong> attention layer. The values are not rotated, because only the score needs to know the distance.",
          "kind": "insight"
        },
        {
          "h": "Rotate only some of the pairs"
        },
        {
          "p": "Gemma 4 uses a variant, <strong>p-RoPE</strong>, in its global layers. It rotates only the fastest pairs, 2 of 8 coordinates in the lecture's figure and a quarter of each head in the released configs. The rest stay unrotated and compare content only, whatever the distance. At the far end is <strong>NoPE</strong>: no position signal at all in some layers, as in Command A. The causal mask still gives such a layer some sense of order."
        },
        {
          "callout": "RoPE does not stretch to longer contexts for free. The slow pairs reach angles they never saw in training, and quality drops. Common fixes raise the base of the frequencies (NTK-aware scaling), compress the positions (interpolation), or slow only the slow pairs (YaRN, which OLMo 3 uses in its full-attention layers).",
          "kind": "pitfall"
        },
        {
          "chart": "ropefix"
        }
      ]
    },
    {
      "id": "hparams",
      "title": "Hyperparameters that (don't) matter",
      "blocks": [
        {
          "p": "How wide should the FFN be, how many heads, how many layers, how large a vocabulary? Most models give similar answers, and the loss is nearly flat around them. What limits the choice is usually the hardware."
        },
        {
          "h": "FFN width"
        },
        {
          "p": "Two rules cover most models: \\(d_{ff}=4\\,d_{model}\\) without a gate, and \\(\\tfrac83 d_{model}\\) with one. The gated models spread out somewhat:"
        },
        {
          "table": {
            "head": [
              "Gated model",
              "d_ff / d_model"
            ],
            "rows": [
              [
                "PaLM, Gemma 3, Gemma 4",
                "4"
              ],
              [
                "Mistral 7B, LLaMA-2 70B",
                "3.5"
              ],
              [
                "Yi 34B",
                "2.86"
              ],
              [
                "LLaMA 65B, DeepSeek 67B, OLMo 3 7B",
                "2.69"
              ],
              [
                "T5 v1.1",
                "2.5"
              ]
            ]
          }
        },
        {
          "p": "Kaplan et al. (2020) scanned the ratio and found a wide basin from about 1 to 10. Two models went further. Gemma 2 27B uses 8. T5-11B used \\(d_{ff}=65{,}536\\) with \\(d_{model}=1{,}024\\), a ratio of <strong>64</strong>, on the argument that accelerators are fastest on large dense matmuls. T5 still worked, so the rules are not laws. But its successor, T5 v1.1, went back to 2.5."
        },
        {
          "h": "Heads and head size"
        },
        {
          "p": "By convention, \\(n_{heads}\\cdot d_{head} = d_{model}\\), so more heads means smaller ones and the total cost stays the same. GPT-3 (96 × 128 = 12,288) follows it exactly, as most models do. Among the exceptions, the heads add up to 16 times \\(d_{model}\\) in T5, 1.2 times in Qwen 3.5 27B and only 0.67 times in PaLM. There is little evidence that 1 is best, and little that it hurts."
        },
        {
          "h": "Aspect ratio: wide or deep"
        },
        {
          "table": {
            "head": [
              "Model",
              "d_model / n_layers"
            ],
            "rows": [
              [
                "BLOOM",
                "205"
              ],
              [
                "PaLM 540B",
                "156"
              ],
              [
                "GPT-3, OPT, Mistral 7B, OLMo 3 7B",
                "128"
              ],
              [
                "LLaMA, LLaMA-2",
                "102"
              ],
              [
                "Gemma 3 27B",
                "87"
              ],
              [
                "Gemma 4 E4B",
                "61"
              ]
            ]
          }
        },
        {
          "p": "Most models fall between 100 and 200, and Kaplan et al. found similar loss over a wide range. Systems decide the rest. Every layer waits for the one before it, so depth adds latency and can only be spread over machines as a pipeline (Lecture 8). Width can be split inside a layer."
        },
        {
          "h": "Vocabulary"
        },
        {
          "p": "English-only models get by with 30,000 to 50,000 tokens (LLaMA has 32,000). Multilingual and production systems use 100,000 to 260,000 (Gemma 4 has 262,144). A larger vocabulary writes other languages, code and emoji in fewer tokens. The price is a bigger embedding table and a bigger output layer."
        },
        {
          "h": "Dropout and weight decay"
        },
        {
          "p": "Pretraining sees trillions of tokens, usually once, so overfitting is hardly a risk. Accordingly most newer models dropped dropout (T5 v1.1, PaLM, LLaMA), but many keep weight decay, often 0.1. Andriushchenko et al. (2023) explain why. Whatever the decay strength, training and validation loss stay on the same line, so it does not act as a regularizer. It interacts with the learning-rate schedule: with cosine decay, the runs with strong weight decay start slower and end at a <em>lower training loss</em>."
        },
        {
          "callout": "Copy the defaults: 4 or 8/3 for the FFN, heads that add up to \\(d_{model}\\), an aspect ratio of 100 to 200, no dropout, some weight decay. The basins are wide, so tuning time is better spent on data and scale.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "stability",
      "title": "Stability: keep the softmaxes under control",
      "blocks": [
        {
          "p": "Longer and larger runs made one failure common: the gradient norm starts to spike, and sooner or later the run diverges. The lecture compares two 7B runs. The gradient norm of OLMo 0424 is full of spikes; that of OLMo 2 is smooth. The lecture's advice: don't train models that look like the first curve."
        },
        {
          "p": "The usual suspects are the <strong>softmaxes</strong>, which take exponentials and divide by a sum. A Transformer has two kinds: one at the output, and one in every attention layer."
        },
        {
          "h": "The output softmax: z-loss"
        },
        {
          "p": "Adding the same constant to all logits leaves the probabilities unchanged, so nothing stops the logits from drifting as a group. Writing \\(U_v(x)\\) for the unnormalized output logit of vocabulary token \\(v\\) and \\(Z(x)\\) for the softmax normalizer, the <strong>z-loss</strong> adds a penalty of strength \\(\\alpha\\) pulling \\(\\log Z\\) back toward 0 (\\(Z \\approx 1\\)):"
        },
        {
          "math": "\\mathcal{L} \\;=\\; -\\log P(y \\mid x) \\;+\\; \\alpha\\,\\log^2 Z(x), \\qquad Z(x)=\\sum_{v} e^{U_v(x)}"
        },
        {
          "p": "The idea is from Devlin et al. (2014). PaLM used it with \\(\\alpha = 10^{-4}\\), then came Baichuan 2, DCLM, OLMo 2 and OLMo 3 (\\(10^{-5}\\)). For scale: if \\(\\log Z\\) drifts to 20, the penalty with \\(\\alpha=10^{-4}\\) is \\(10^{-4}\\cdot 400 = 0.04\\), small next to a language-model loss of about 2 but enough to push back."
        },
        {
          "h": "The attention softmax: QK-norm"
        },
        {
          "p": "The scores \\(QK^\\top\\) grow with the projections that produce \\(Q\\) and \\(K\\), and one oversized score takes over the softmax. <strong>QK-norm</strong> normalizes queries and keys before the product. After RMSNorm each has length \\(\\sqrt{d_{head}}\\), so without the learned gain no score below can exceed \\(\\sqrt{d_{head}}\\), about 11 for 128 dimensions. The trick came from vision and multimodal models (Dehghani et al. 2023) and is now one of the clearest trends in the survey: OLMo 2 and 3, Gemma 3 and 4, and Qwen 3 all use it."
        },
        {
          "math": "\\mathrm{softmax}\\!\\left(\\frac{\\mathrm{Norm}(Q)\\,\\mathrm{Norm}(K)^{\\top}}{\\sqrt{d_{head}}}\\right)V"
        },
        {
          "h": "Soft-capping"
        },
        {
          "p": "Gemma 2 squeezes the logits through \\(c\\cdot\\tanh(\\text{logits}/c)\\), with \\(c=50\\) in attention and 30 at the output, so they never exceed \\(\\pm c\\). Rybakov et al. (2024) compared such fixes on an 830M-parameter model:"
        },
        {
          "table": {
            "head": [
              "Variant",
              "Perplexity (±0.1)"
            ],
            "rows": [
              [
                "Baseline",
                "11.19"
              ],
              [
                "Soft cap",
                "11.24"
              ],
              [
                "QK-norm",
                "<strong>10.84</strong>"
              ],
              [
                "QK-norm and cap",
                "11.00"
              ]
            ]
          }
        },
        {
          "callout": "In that study both fixes survived higher learning rates than the baseline, but only QK-norm also improved perplexity. The field followed: Gemma 3 replaced the attention cap with QK-norm, and Gemma 4 keeps a cap only on the final logits.",
          "kind": "insight"
        },
        {
          "callout": "Look at how often “add a norm” is the answer: before the sublayer, after it, and now inside attention. Each one costs some memory traffic, and a diverged run costs far more.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "attention",
      "title": "Attention heads and the KV cache",
      "blocks": [
        {
          "p": "<strong>Multi-head attention (MHA)</strong> gives every query head its own keys and values. In training that is fine, because all tokens are processed at once. In <em>decoding</em>, tokens come one at a time, and each needs the keys and values of every token before it. The model keeps them in a <strong>KV cache</strong> and reads the whole cache for each new token, so the GPU spends its time waiting for memory. Two changes help: sharing KV heads (MQA and GQA), and limiting most layers to a local window. For batch size \\(b\\), \\(n_{\\mathrm{layers}}\\) layers, \\(n_{kv}\\) KV heads of width \\(d_{head}\\), and context length \\(T\\):"
        },
        {
          "math": "\\text{KV cache bytes} \\;=\\; 2 \\cdot b \\cdot n_{\\mathrm{layers}} \\cdot n_{kv} \\cdot d_{head} \\cdot T \\cdot (\\text{bytes per value})"
        },
        {
          "anim": "kvshare"
        },
        {
          "h": "Counting FLOPs per value moved"
        },
        {
          "p": "Arithmetic intensity (Lecture 2) says how much work the GPU gets for each value it loads. With batch \\(b\\), length \\(n\\), width \\(d\\), \\(h\\) heads and \\(k=d/h\\), up to constants:"
        },
        {
          "table": {
            "head": [
              "Setting",
              "Intensity",
              "d = 4,096, h = 32, n = 4,096, b = 32"
            ],
            "rows": [
              [
                "Training, MHA",
                "\\(\\big(\\tfrac1k+\\tfrac1{bn}\\big)^{-1}\\)",
                "about 128"
              ],
              [
                "Decoding, MHA",
                "\\(\\big(\\tfrac nd+\\tfrac1b\\big)^{-1}\\)",
                "about 1"
              ],
              [
                "Decoding, MQA",
                "\\(\\big(\\tfrac1d+\\tfrac n{dh}+\\tfrac1b\\big)^{-1}\\)",
                "about 16"
              ]
            ]
          }
        },
        {
          "p": "In decoding, the term \\(n/d\\) is the cache. To keep it small, MHA would need short sequences or very wide models. Sharing one KV head divides it by \\(h\\), and then the batch size is the next limit."
        },
        {
          "h": "MQA and GQA"
        },
        {
          "p": "<strong>MQA</strong> (Shazeer 2019) keeps all query heads and gives them a single key and value head. <strong>GQA</strong> (Ainslie et al. 2023) sits in between, with one KV head per group of query heads. The number of groups goes from 1 (MQA) to \\(h\\) (MHA)."
        },
        {
          "table": {
            "head": [
              "Model",
              "Time per sample",
              "Average score"
            ],
            "rows": [
              [
                "MHA, T5-XXL",
                "1.51 s",
                "47.2"
              ],
              [
                "GQA with 8 groups",
                "0.28 s",
                "47.1"
              ],
              [
                "MQA",
                "0.24 s",
                "46.6"
              ]
            ]
          }
        },
        {
          "p": "In Ainslie et al., GQA is almost as fast as MQA and almost as good as MHA. Shazeer's own test found a small loss for MQA, a perplexity of 30.2 against 29.9. LLaMA-2 70B has 64 query heads and 8 KV heads, so at 4,096 tokens in bf16 its cache is 1.34 GB per sequence where MHA would need 10.7 GB."
        },
        {
          "code": "# H query heads share n_kv KV heads; each KV head serves g = H // n_kv queries\ndef repeat_kv(k, g):                     # k: (B, n_kv, T, d_head)\n    return k.repeat_interleave(g, dim=1)  # -> (B, H, T, d_head), then attend as MHA",
          "lang": "python"
        },
        {
          "callout": "DeepSeek's MLA attacks the same bottleneck by caching a compressed vector, and state-space hybrids avoid most of the cache. Both are in Lecture 4.",
          "kind": "note"
        },
        {
          "h": "Sliding windows, mixed with full attention"
        },
        {
          "p": "Attention to the whole context costs compute quadratic in its length, and a cache that keeps growing. Sparse patterns (Child et al. 2019, GPT-3) and sliding windows limit each token to part of the context. The current standard is to <strong>interleave</strong>: most layers look at a local window, and every few layers one looks at everything."
        },
        {
          "table": {
            "head": [
              "Model",
              "Local layers",
              "Full layers"
            ],
            "rows": [
              [
                "Command A",
                "sliding window, RoPE",
                "every 4th, NoPE"
              ],
              [
                "OLMo 3",
                "4,096-token window, RoPE",
                "every 4th, RoPE with YaRN"
              ],
              [
                "Gemma 4 31B",
                "1,024-token window, RoPE",
                "every 6th, p-RoPE"
              ],
              [
                "gpt-oss-120b",
                "128-token window, RoPE with YaRN",
                "every 2nd, RoPE with YaRN"
              ],
              [
                "Qwen 3.5 27B",
                "linear attention (Lecture 4)",
                "every 4th, partial RoPE"
              ]
            ]
          }
        },
        {
          "p": "For OLMo 3 at its full context of 65,536 tokens, a local layer caches 4,096 tokens, 1/16 of a full layer. On average a layer holds \\(\\tfrac14 + \\tfrac34\\cdot\\tfrac1{16} \\approx 0.30\\) of a full cache, a saving of 3.4×. Information from far back still gets through in the full layers."
        }
      ]
    },
    {
      "id": "consensus",
      "title": "The consensus decoder, and where models differ",
      "blocks": [
        {
          "p": "Put the winners together and you have the default: a decoder with <strong>pre-norm, RMSNorm, SwiGLU, RoPE and GQA</strong>, no biases, and more and more often QK-norm."
        },
        {
          "table": {
            "head": [
              "Axis",
              "Old default",
              "Consensus",
              "Why it won"
            ],
            "rows": [
              [
                "Norm placement",
                "post-norm",
                "off the residual path",
                "stable gradients, larger learning rates"
              ],
              [
                "Norm type",
                "LayerNorm",
                "RMSNorm",
                "equal quality, less memory traffic"
              ],
              [
                "Activation",
                "ReLU",
                "SwiGLU or GeGLU",
                "small, steady gain at equal size"
              ],
              [
                "Positions",
                "added to the input",
                "RoPE",
                "scores depend only on distance"
              ],
              [
                "KV heads",
                "one per query head",
                "GQA",
                "smaller cache, almost no quality loss"
              ],
              [
                "Attention softmax",
                "unprotected",
                "QK-norm (trend)",
                "stable at higher learning rates"
              ],
              [
                "Biases",
                "present",
                "none",
                "less memory traffic, more stable"
              ]
            ]
          }
        },
        {
          "p": "Recent models show how much variety is left:"
        },
        {
          "table": {
            "head": [
              "Model",
              "Norms",
              "FFN",
              "Attention"
            ],
            "rows": [
              [
                "Qwen 3 8B",
                "pre-norm, QK-norm",
                "SwiGLU, 3×",
                "full, RoPE"
              ],
              [
                "OLMo 3 7B",
                "after the sublayer, QK-norm",
                "SwiGLU, 2.69×",
                "window and full"
              ],
              [
                "Command A",
                "pre-norm, LayerNorm",
                "SwiGLU, parallel to attention",
                "window and full"
              ],
              [
                "Gemma 4 31B",
                "before and after, QK-norm",
                "GeGLU, 4×",
                "window and full"
              ],
              [
                "Qwen 3.5 27B",
                "pre-norm, QK-norm",
                "SwiGLU, 3.4×",
                "linear and full"
              ]
            ]
          }
        },
        {
          "callout": "Know which choices carry weight. A clean residual path and shared KV heads have a mechanism and large effects behind them. The exact FFN width or aspect ratio is one point in a wide basin. Convergence is strong evidence, but part of it is teams copying LLaMA because it is known to work.",
          "kind": "key"
        },
        {
          "p": "The lecture's closing answer to “what are the major differences?” is <strong>position embeddings, activations and tokenization</strong>. Add the mix of attention layers, which is moving fastest and is where Lecture 4 continues."
        }
      ]
    }
  ],
  "takeaways": [
    "<strong>Norms off the residual path</strong> are the one near-universal choice. On the direct path, post-norm shrinks the signal at every sublayer; pre-norm passes it on unchanged.",
    "<strong>FLOPs are not runtime</strong>: normalization is 0.17% of the FLOPs and 25.5% of the runtime in Ivanov et al.'s BERT profile. That is the case for RMSNorm and for dropping biases.",
    "<strong>SwiGLU and GeGLU</strong> give small, steady gains at equal size, with \\(d_{ff} = \\tfrac{8}{3}d_{model}\\) to pay for the third matrix.",
    "<strong>RoPE</strong> turns queries and keys in every layer, so \\((R_i q)^\\top(R_j k) = q^\\top R_{j-i} k\\) depends only on the distance.",
    "<strong>Hyperparameters</strong> sit in wide basins: FFN ratio 1 to 10, heads that add up to \\(d_{model}\\), aspect ratio 100 to 200. Weight decay helps optimization; overfitting is not the issue.",
    "<strong>Softmaxes</strong> cause much of the instability. The z-loss steadies the output softmax, QK-norm the attention softmax.",
    "<strong>GQA</strong> cuts the KV cache by the ratio of query heads to KV heads (8× in LLaMA-2 70B) at almost no cost in quality. Mixing window layers with full ones cuts it further."
  ],
  "references": [
    {
      "label": "CS336 Lecture 3 slides, Spring 2026 (Tatsu Hashimoto)",
      "url": "https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf"
    },
    {
      "label": "Vaswani et al. 2017 — Attention Is All You Need",
      "url": "https://arxiv.org/abs/1706.03762"
    },
    {
      "label": "Xiong et al. 2020 — On Layer Normalization in the Transformer",
      "url": "https://arxiv.org/abs/2002.04745"
    },
    {
      "label": "Zhang & Sennrich 2019 — Root Mean Square Layer Normalization",
      "url": "https://arxiv.org/abs/1910.07467"
    },
    {
      "label": "Shazeer 2020 — GLU Variants Improve Transformer",
      "url": "https://arxiv.org/abs/2002.05202"
    },
    {
      "label": "Su et al. 2021 — RoFormer (RoPE)",
      "url": "https://arxiv.org/abs/2104.09864"
    },
    {
      "label": "Ainslie et al. 2023 — GQA",
      "url": "https://arxiv.org/abs/2305.13245"
    },
    {
      "label": "Narang et al. 2021 — Do Transformer Modifications Transfer Across Implementations and Applications?",
      "url": "https://arxiv.org/abs/2102.11972"
    },
    {
      "label": "Liu et al. 2020 — Understanding the Difficulty of Training Transformers",
      "url": "https://arxiv.org/abs/2004.08249"
    },
    {
      "label": "Ivanov et al. 2020 — Data Movement Is All You Need",
      "url": "https://arxiv.org/abs/2007.00072"
    },
    {
      "label": "Shazeer 2019 — Fast Transformer Decoding (MQA)",
      "url": "https://arxiv.org/abs/1911.02150"
    },
    {
      "label": "Chowdhery et al. 2022 — PaLM",
      "url": "https://arxiv.org/abs/2204.02311"
    },
    {
      "label": "Kaplan et al. 2020 — Scaling Laws for Neural Language Models",
      "url": "https://arxiv.org/abs/2001.08361"
    },
    {
      "label": "Andriushchenko et al. 2023 — Why Do We Need Weight Decay in Modern Deep Learning?",
      "url": "https://arxiv.org/abs/2310.04415"
    },
    {
      "label": "Dehghani et al. 2023 — Scaling Vision Transformers to 22 Billion Parameters (QK-norm)",
      "url": "https://arxiv.org/abs/2302.05442"
    },
    {
      "label": "Rybakov et al. 2024 — Methods of Improving LLM Training Stability",
      "url": "https://arxiv.org/abs/2410.16682"
    },
    {
      "label": "Peng et al. 2023 — YaRN",
      "url": "https://arxiv.org/abs/2309.00071"
    },
    {
      "label": "OLMo team 2025 — Olmo 3",
      "url": "https://arxiv.org/abs/2512.13961"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Architecture",
      "q": "Which departure from the 2017 Transformer does the lecture single out as the one almost every model agrees on?",
      "options": [
        "Rotary position embeddings",
        "Norms off the residual path",
        "Gated feed-forward layers",
        "Shared key and value heads"
      ],
      "answer": 1,
      "explain": "The lecture calls it the one thing everyone agrees on, with OPT-350M as a stray exception. Rotary positions are nearly as common, but T5, OPT and models with NoPE layers do without them. Activations and KV-head counts vary too."
    },
    {
      "id": 2,
      "section": "Normalization",
      "q": "What makes very deep post-norm Transformers harder to train than pre-norm ones?",
      "options": [
        "Each sublayer reads raw activations, so its inputs can overflow",
        "Each norm averages over the batch, so small batches add noise",
        "Each residual sum is normalized, so gradients lose a direct path",
        "Each residual branch is dropped, so early layers never get updates"
      ],
      "answer": 2,
      "explain": "Post-norm computes Norm(x + F(x)), so no identity path runs from top to bottom, and gradients shrink or spike with depth. Pre-norm computes x + F(Norm(x)), which leaves the residual path untouched. Averaging over the batch is BatchNorm; LayerNorm and RMSNorm work on one token's vector."
    },
    {
      "id": 3,
      "section": "Normalization",
      "q": "Take x = (3, 3, 3, 3), gain 1, bias 0 and negligible ε. What do the two norms return for each entry?",
      "options": [
        "LayerNorm 0, RMSNorm 1",
        "LayerNorm 1, RMSNorm 0",
        "LayerNorm 0, RMSNorm 0.5",
        "LayerNorm 1, RMSNorm 0.5"
      ],
      "answer": 0,
      "explain": "LayerNorm subtracts the mean, so a constant vector becomes 0. RMSNorm only divides by the root-mean-square, 3/3 = 1. Getting 0.5 means dividing by the L2 norm (6) and forgetting the mean over d."
    },
    {
      "id": 4,
      "section": "Normalization",
      "q": "A training profile shows normalization at 0.2% of the FLOPs but 25% of the runtime. What explains the gap?",
      "options": [
        "It moves a lot of data for each FLOP, so memory traffic is the limit",
        "It handles tokens one after another, so it cannot use the GPU",
        "It takes square roots, so each element costs hundreds of FLOPs",
        "It needs means from other GPUs, so it waits on the network"
      ],
      "answer": 0,
      "explain": "Norms do a few operations on every value they load, so they are limited by memory bandwidth, not arithmetic. This is why RMSNorm, with no mean and no bias, can save time while hardly changing the FLOP count. Costly square roots would show up in the FLOP share."
    },
    {
      "id": 5,
      "section": "Activations",
      "q": "A model has d_model = 4096. Which SwiGLU hidden width gives about the same parameter count as a ReLU FFN with d_ff = 4·d_model?",
      "options": [
        "8,192",
        "10,923",
        "12,288",
        "16,384"
      ],
      "answer": 1,
      "explain": "A GLU has three matrices instead of two, so 3·d_ff = 2·(4·4096), giving d_ff = (8/3)·4096 ≈ 10,923. Keeping 16,384 would add 50% more FFN parameters."
    },
    {
      "id": 6,
      "section": "Activations",
      "q": "Which statement about SwiGLU matches the evidence presented in the lecture?",
      "options": [
        "Small, steady gains that disappear once parameters are matched",
        "Large gains at equal size, as the theory of gating had predicted",
        "Large gains that leave ungated models unable to compete",
        "Small, steady gains at equal size, with no clear explanation"
      ],
      "answer": 3,
      "explain": "Shazeer 2020 and Narang et al. 2021 find modest gains in parameter-matched tests, and Shazeer credits “divine benevolence” for them. GPT-3 and Nemotron-4 340B show that a strong model does not need a GLU."
    },
    {
      "id": 7,
      "section": "Architecture",
      "q": "A block computes y = x + MLP(LN(x)) + Attn(LN(x)). What is the main benefit of this parallel form at large scale?",
      "options": [
        "Faster training, since the input matmuls can be fused",
        "Faster training, since the MLP reuses attention weights",
        "Lower memory use, since only one branch is kept",
        "Lower loss, since the MLP sees the attention output"
      ],
      "answer": 0,
      "explain": "Both branches read the same normalized input, so one large matmul can serve both. PaLM reports about 15% faster training. The MLP no longer sees the attention output of its own block, which may explain the small quality loss at 8B; at 62B it was gone."
    },
    {
      "id": 8,
      "section": "Positions",
      "q": "With RoPE, a query at position 5 and a key at position 3 give some attention score. At which positions would the same two vectors give exactly that score?",
      "options": [
        "Query at 6, key at 2",
        "Query at 3, key at 5",
        "Query at 105, key at 103",
        "Query at 10, key at 6"
      ],
      "answer": 2,
      "explain": "The score depends only on the signed offset between query and key, here 2. Swapping the positions flips the sign of the offset, and doubling both positions doubles it."
    },
    {
      "id": 9,
      "section": "Positions",
      "q": "In its global layers, Gemma 4 applies RoPE to only a quarter of each head's coordinates. What do the other coordinates add to an attention score?",
      "options": [
        "A term that grows with the distance between the tokens",
        "A term that shrinks with the distance between the tokens",
        "Nothing, since coordinates without rotation cancel out",
        "A term that compares content and ignores the distance"
      ],
      "answer": 3,
      "explain": "Unrotated coordinates give an ordinary inner product, the same at any distance. The rotated, high-frequency quarter still tells nearby positions apart."
    },
    {
      "id": 10,
      "section": "Hyperparameters",
      "q": "T5-11B used d_ff = 64·d_model, while its successor T5 v1.1 went back to about 2.5×. What is the most reasonable conclusion?",
      "options": [
        "The ratio is a hard limit, since models beyond 4× do not train",
        "The ratio is flexible, but 64× was probably not the best choice",
        "The ratio is irrelevant, so 64× and 2.5× should do equally well",
        "The ratio should rise with size, and 64× suits an 11B model"
      ],
      "answer": 1,
      "explain": "T5-11B works, so the usual ratios are not a law, and Kaplan et al. 2020 find a flat region from about 1× to 10×. But 64× lies far outside it, and the same line of models dropped it."
    },
    {
      "id": 11,
      "section": "Hyperparameters",
      "q": "Within the usual range of d_model / n_layers, what does the lecture give as the main reason to prefer a wider, shallower model?",
      "options": [
        "Lower loss, since width helps accuracy more than depth",
        "Fewer FLOPs, since wide layers cost less per parameter",
        "Lower latency, since fewer layers run in sequence",
        "More stability, since wide layers train without any norms"
      ],
      "answer": 2,
      "explain": "Loss is nearly flat across the range, so systems constraints decide: layers run one after another, and deep models are harder to parallelize. Matmul cost per parameter is the same for wide and narrow layers."
    },
    {
      "id": 12,
      "section": "Hyperparameters",
      "q": "Across weight-decay settings, LLM runs keep the same relation between training and validation loss, yet strong decay ends at a lower training loss. What does weight decay do here?",
      "options": [
        "It helps the optimizer, together with the learning-rate decay",
        "It narrows the gap between training and validation loss",
        "It stops the model from memorizing its training documents",
        "It stands in for the dropout that newer models leave out"
      ],
      "answer": 0,
      "explain": "If weight decay fought overfitting, it would improve validation loss relative to training loss, and that relation does not move. The gain shows up in the training loss itself, and it appears as the learning rate decays (Andriushchenko et al. 2023)."
    },
    {
      "id": 13,
      "section": "Stability",
      "q": "A run becomes unstable because the logits of the attention softmax grow very large. Which change targets that directly?",
      "options": [
        "Penalize log² Z of the output softmax",
        "Share key and value heads among queries",
        "Normalize the values before they are averaged",
        "Normalize queries and keys before their product"
      ],
      "answer": 3,
      "explain": "QK-norm bounds the size of the query–key products before the softmax sees them. The z-loss, log² Z, treats a similar problem in the output softmax, which is a different layer. Normalizing the values changes what is averaged, after the softmax has already set the weights."
    },
    {
      "id": 14,
      "section": "Attention",
      "q": "Which workload lets a GPU use the largest share of its FLOP/s while decoding with a KV cache?",
      "options": [
        "Small batches of short sequences",
        "Small batches of long sequences",
        "Large batches of short sequences",
        "Large batches of long sequences"
      ],
      "answer": 2,
      "explain": "A large batch spreads the cost of reading the weights over more tokens, and short sequences leave less cache to read per token. For multi-head attention, FLOPs per byte scale like (n/d + 1/b)⁻¹ with length n, width d and batch b."
    },
    {
      "id": 15,
      "section": "Attention",
      "q": "A model with 64 query heads has a 32 GB KV cache under standard multi-head attention. How big is the cache with GQA and 8 KV heads, all else equal?",
      "options": [
        "0.5 GB",
        "4 GB",
        "8 GB",
        "32 GB"
      ],
      "answer": 1,
      "explain": "The cache is proportional to the number of KV heads: 32 × 8/64 = 4 GB. 0.5 GB is MQA, with a single KV head. The number of query heads does not affect the cache."
    },
    {
      "id": 16,
      "section": "Attention",
      "q": "In a model, every fourth layer attends to a full context of 64,000 tokens. The other layers keep only the last 4,000. How large is the KV cache, compared with full attention in all layers?",
      "options": [
        "About 6%",
        "About 25%",
        "About 75%",
        "About 30%"
      ],
      "answer": 3,
      "explain": "A quarter of the layers hold everything and three quarters hold 4,000/64,000 = 1/16: 0.25 + 0.75/16 ≈ 0.30. Of that, the full layers account for 25 points; 6% would be a model with local layers only."
    }
  ]
});
