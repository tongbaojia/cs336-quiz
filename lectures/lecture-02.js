/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 2,
  "estMinutes": 22,
  "topics": [
    "dtypes",
    "einops",
    "6ND",
    "MFU",
    "arithmetic intensity",
    "memory"
  ],
  "overview": "Before you ask for a cluster you should be able to say how long the run takes and whether the model fits. This lecture builds up training in PyTorch, from tensors to the training loop, and counts two resources at every step: <strong>memory</strong> in bytes and <strong>compute</strong> in FLOPs. The code is simple. What to take away is the habit of counting, and a feel for where the bytes and the time go.",
  "sections": [
    {
      "id": "napkin",
      "title": "Two questions for a napkin",
      "blocks": [
        {
          "p": "Lecture 1 framed the course as training the best model you can with fixed resources, which means maximizing efficiency. That starts with knowing what a computation costs. Two questions come up before any run, and a few lines of arithmetic answer both. The rest of the lecture explains where each number comes from."
        },
        {
          "h": "How long does it take?"
        },
        {
          "p": "Train a 70B-parameter model on 15T tokens with 1024 H100s. Training costs about 6 FLOPs per parameter per token, an H100 does at most 989.5 TFLOP/s in bf16, and a good run gets half of that."
        },
        {
          "code": "total_flops   = 6 * 70e9 * 15e12               # 6.3e24\nh100_peak     = 1979e12 / 2                    # dense bf16; 1979 assumes sparsity\nflops_per_day = 1024 * h100_peak * 0.5 * 86400 # 4.38e22 at MFU 0.5\ndays          = total_flops / flops_per_day    # 143.9",
          "lang": "python"
        },
        {
          "h": "How big can the model be?"
        },
        {
          "p": "Take 8 H100s with 80 GB each and train with AdamW. Each parameter needs 2 bytes for its value and 2 for its gradient in bf16, plus 4 + 4 bytes for Adam's two running averages in fp32. That is 12 bytes per parameter, and 640 GB / 12 B ≈ <strong>53B parameters</strong>."
        },
        {
          "callout": "Know what the estimate leaves out. Activations are not counted, so 53B is an <strong>upper bound</strong>. It assumes the state is split evenly over the 8 GPUs; with plain data parallelism every GPU holds a full copy, and the limit is 80 / 12 ≈ 6.7B. And many recipes also keep an fp32 master copy of the weights, which makes it 16 bytes per parameter and 40B.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "dtypes",
      "title": "Tensors and dtypes: counting bytes",
      "blocks": [
        {
          "p": "Data, parameters, gradients, optimizer state and activations are all stored as tensors. The parameters of DeepSeek-V3.2, for example, are published as a long list of named tensors with a shape and a dtype each. A tensor's memory depends on two things only: how many values it has, and how many bytes each takes."
        },
        {
          "math": "\\text{bytes} = \\text{number of values} \\times \\text{bytes per value}"
        },
        {
          "table": {
            "head": [
              "Tensor",
              "Values",
              "Memory"
            ],
            "rows": [
              [
                "(4, 8), fp32",
                "32",
                "128 B"
              ],
              [
                "Attention-shaped, (32, 16, 16, 64) = batch, sequence, heads, hidden per head, fp32",
                "524,288",
                "2 MiB"
              ],
              [
                "One feed-forward matrix of GPT-3, (4 · 12288, 12288), fp32",
                "604 million",
                "2.25 GiB (2.42 GB)"
              ]
            ]
          }
        },
        {
          "p": "GPT-3 has 96 layers with two such matrices each. New tensors land in CPU memory unless you say otherwise, so move them with <code>x.to(\"cuda\")</code>, or create them on the GPU inside <code>with torch.device(\"cuda\"):</code>."
        },
        {
          "h": "What the bits buy you"
        },
        {
          "p": "A float splits its bits between an <strong>exponent</strong>, which sets the range, and a <strong>mantissa</strong>, which sets the precision. fp32 is PyTorch's default and the baseline in scientific computing. Deep learning tolerates much less, and a lot of its efficiency comes from exploiting that."
        },
        {
          "table": {
            "head": [
              "dtype",
              "exponent / mantissa bits",
              "bytes",
              "role"
            ],
            "rows": [
              [
                "fp32",
                "8 / 23",
                "4",
                "default; optimizer state"
              ],
              [
                "fp16",
                "5 / 10",
                "2",
                "finer steps but a narrow range"
              ],
              [
                "bf16 (Google Brain, 2018)",
                "8 / 7",
                "2",
                "usual training format; fp32's range, coarse steps"
              ],
              [
                "fp8 E4M3 / E5M2 (2022)",
                "4 / 3 and 5 / 2",
                "1",
                "matmuls on H100-class GPUs"
              ],
              [
                "NVFP4 (2025)",
                "2 / 1",
                "0.5 + scales",
                "matmuls on Blackwell GPUs"
              ]
            ]
          }
        },
        {
          "chart": "dtyperange"
        },
        {
          "code": "torch.tensor([1e-8], dtype=torch.float16)  == 0   # True: underflow\ntorch.tensor([1e-8], dtype=torch.bfloat16) != 0   # True: survives",
          "lang": "python"
        },
        {
          "callout": "fp16 rounds anything below about 3e-8 to zero, so small gradients vanish and training can become unstable. bf16 gives up precision instead of range, and that matters less for deep learning.",
          "kind": "insight"
        },
        {
          "h": "Mixed precision"
        },
        {
          "p": "bf16 alone is still risky. Just above 1.0 its steps are 1/128 apart, so 1.0 + 0.003 rounds back to 1.0 and a small update is lost. The answer is <strong>mixed precision</strong>: bf16 for parameters, activations and gradients, and fp32 for optimizer state, which sums small numbers over many steps. PyTorch's AMP library picks dtypes per operation. Under <code>torch.amp.autocast</code>, matmuls run in bf16, while sensitive operations such as <code>exp</code> stay in fp32."
        },
        {
          "h": "8 bits, then 4"
        },
        {
          "p": "fp8 comes in two layouts: E4M3 reaches ±448 with finer steps, E5M2 reaches ±57,344 with coarser ones. <strong>NVFP4</strong> has room for only 15 values: 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4 and ±6. It works because every block of 16 values shares an fp8 scale factor, on top of one fp32 scale for the tensor. The range is wide again, but neighbors in a block cannot differ much in size. With the scales it takes about 4.5 bits per value."
        },
        {
          "p": "NVIDIA pre-trained Nemotron 3 Super on 25T tokens this way. Most linear layers used NVFP4, while the embeddings and the last 15% of the network stayed in bf16. Much of this happens inside NVIDIA's libraries, out of your control."
        }
      ]
    },
    {
      "id": "einops",
      "title": "einops: name your dimensions",
      "blocks": [
        {
          "p": "Typical PyTorch code refers to axes by position: <code>z = x @ y.transpose(-2, -1)</code>. Which axis is −2? If two axes happen to have the same size, a wrong transpose gives no error, only a wrong answer. <strong>einops</strong> lets you name the axes inside the operation. Three functions cover almost everything."
        },
        {
          "code": "from einops import einsum, reduce, rearrange\n\n# x, y: (batch, seq, hidden) = (2, 3, 4)\nz = einsum(x, y, \"batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2\")   # (2, 3, 3)\nz = einsum(x, y, \"... seq1 hidden, ... seq2 hidden -> ... seq1 seq2\")         # any leading axes\nm = reduce(x, \"... hidden -> ...\", \"sum\")                                     # (2, 3)",
          "lang": "python"
        },
        {
          "list": [
            "<strong>einsum</strong> is matrix multiplication with bookkeeping. Entries that share a name are multiplied, and a name missing from the output is summed over.",
            "<strong>reduce</strong> collapses the missing axes of one tensor with <code>sum</code>, <code>mean</code>, <code>max</code> or <code>min</code>.",
            "<strong>rearrange</strong> splits, merges and reorders axes. Parentheses mark an axis that is really two packed together."
          ]
        },
        {
          "p": "rearrange is what you need for attention heads, where one hidden axis holds all heads side by side. Split it, work on one head at a time, and merge again:"
        },
        {
          "code": "# x: (seq, total_hidden) = (3, 8)     w: (hidden1, hidden2) = (4, 4)\nx = rearrange(x, \"... (heads hidden1) -> ... heads hidden1\", heads=2)   # (3, 2, 4)\nx = einsum(x, w, \"... hidden1, hidden1 hidden2 -> ... hidden2\")         # (3, 2, 4)\nx = rearrange(x, \"... heads hidden2 -> ... (heads hidden2)\")            # (3, 8)",
          "lang": "python"
        },
        {
          "anim": "einopsheads"
        },
        {
          "callout": "A pattern for two tensors also tells you the cost. Multiply the sizes of all distinct names, then double it, for one multiply and one add per combination. A plain matmul has three names, so it costs \\(2BDK\\), the count used in the next section.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "flops",
      "title": "FLOPs, FLOP/s and MFU",
      "blocks": [
        {
          "p": "Two acronyms sound the same. <strong>FLOPs</strong> are floating-point operations, an amount of work. <strong>FLOP/s</strong> are operations per second, the speed of the hardware (also written FLOPS)."
        },
        {
          "table": {
            "head": [
              "Amount of work",
              "FLOPs"
            ],
            "rows": [
              [
                "8 H100s for two weeks at dense peak",
                "9.58 × 10²¹"
              ],
              [
                "Training GPT-3 (2020)",
                "3.14 × 10²³"
              ],
              [
                "70B parameters, 15T tokens",
                "6.3 × 10²⁴"
              ],
              [
                "Training GPT-4 (2023), speculated",
                "2 × 10²⁵"
              ]
            ]
          }
        },
        {
          "h": "A matmul costs 2BDK"
        },
        {
          "p": "Multiply \\(B\\) data points of size \\(D\\) by a \\(D \\times K\\) weight matrix. Every triple \\((i, j, k)\\) takes one multiply and one add. The matrix has \\(DK\\) parameters, so this is also 2 × data points × parameters:"
        },
        {
          "math": "\\text{FLOPs}\\big(X_{B\\times D}\\,W_{D\\times K}\\big) = 2BDK"
        },
        {
          "p": "With large matrices this dwarfs the rest. An elementwise operation on the result costs a few FLOPs for each of its \\(BK\\) values, which is less by a factor of about \\(D\\)."
        },
        {
          "h": "Promised and actual speed"
        },
        {
          "code": "B, D, K = 16384, 32768, 8192\nx = torch.ones(B, D, device=\"cuda\")\nw = torch.randn(D, K, device=\"cuda\")\n\ntorch.cuda.synchronize(); start = time.time()\ny = x @ w\ntorch.cuda.synchronize()                  # wait: GPU calls return before the work is done\nelapsed = time.time() - start\n\nflops = 2 * B * D * K                     # 8.8e12\nmfu   = (flops / elapsed) / promised_flop_per_sec",
          "lang": "python"
        },
        {
          "p": "These 8.8 × 10¹² FLOPs take at least 8.9 ms in bf16 on an H100, and 131 ms in fp32, which is what this code uses because it sets no dtype. The promised speed comes from the spec sheet and depends strongly on the dtype:"
        },
        {
          "table": {
            "head": [
              "GPU",
              "fp32",
              "bf16, dense",
              "bf16, sparse headline"
            ],
            "rows": [
              [
                "A100",
                "19.5 TFLOP/s",
                "312 TFLOP/s",
                "624 TFLOP/s"
              ],
              [
                "H100",
                "67 TFLOP/s",
                "989.5 TFLOP/s",
                "1979 TFLOP/s"
              ],
              [
                "B200",
                "75 TFLOP/s",
                "2250 TFLOP/s",
                "4500 TFLOP/s"
              ]
            ]
          }
        },
        {
          "callout": "The headline number assumes that half of the weights are zero in a fixed pattern. Dense training gets half of it. If you divide by the sparse number, your reported MFU is half its true value.",
          "kind": "pitfall"
        },
        {
          "p": "<strong>Model FLOPs utilization</strong> compares the two speeds. The actual speed counts only the FLOPs the model needs, so waiting, communication and overhead all lower it. An MFU of 0.5 or more is quite good."
        },
        {
          "math": "\\text{MFU} = \\frac{\\text{actual FLOP/s}}{\\text{promised FLOP/s}} \\qquad\\quad T_{\\text{train}} \\approx \\frac{6ND}{\\text{GPUs} \\times \\text{promised FLOP/s} \\times \\text{MFU}}"
        },
        {
          "chart": "traintime"
        }
      ]
    },
    {
      "id": "mfu",
      "title": "Why MFU stays below 1: arithmetic intensity",
      "blocks": [
        {
          "p": "To compute anything, the GPU loads the inputs from memory, does the work, and writes the outputs back. So a chip has two speeds. An H100 computes at 989.5 TFLOP/s in bf16 and moves 3.35 TB/s to and from its memory. If the two overlap perfectly, the slower one sets the time:"
        },
        {
          "math": "T = \\max\\!\\left(\\frac{\\text{bytes moved}}{\\text{bytes/s}},\\; \\frac{\\text{FLOPs}}{\\text{FLOP/s}}\\right)"
        },
        {
          "p": "Take a ReLU on 1024² values in bf16. It reads and writes 2 bytes per value, 4.2 MB in total, which takes 1.25 µs. The 1024² comparisons take 0.001 µs. The compute units are idle 99.9% of the time, and the operation is <strong>memory-bound</strong>."
        },
        {
          "h": "Compare two ratios"
        },
        {
          "list": [
            "<strong>Accelerator intensity</strong>: how many FLOPs the chip can do in the time it moves one byte. For the H100 in bf16, 989.5 TFLOP/s ÷ 3.35 TB/s ≈ <strong>295 FLOP/byte</strong>.",
            "<strong>Arithmetic intensity</strong>: how many FLOPs the operation does per byte it moves. Below the accelerator's number it is memory-bound, above it is <strong>compute-bound</strong>."
          ]
        },
        {
          "table": {
            "head": [
              "Operation in bf16, n = 1024",
              "FLOPs",
              "Bytes moved",
              "FLOP/byte",
              "Best possible MFU"
            ],
            "rows": [
              [
                "ReLU, per value",
                "1",
                "4",
                "0.25",
                "0.1%"
              ],
              [
                "GELU, per value",
                "about 20",
                "4",
                "5",
                "1.7%"
              ],
              [
                "Dot product",
                "\\(2n - 1\\)",
                "\\(4n + 2\\)",
                "0.5",
                "0.2%"
              ],
              [
                "Matrix × vector",
                "\\(n(2n-1)\\)",
                "\\(2n^2 + 4n\\)",
                "1",
                "0.3%"
              ],
              [
                "Matrix × matrix",
                "\\(n^2(2n-1)\\)",
                "\\(6n^2\\)",
                "341 (≈ \\(n/3\\))",
                "100%"
              ]
            ]
          }
        },
        {
          "callout": "Only the matrix product is compute-bound. It does \\(O(n^3)\\) work on \\(O(n^2)\\) data, so each loaded number is used about \\(n\\) times. In bf16 on an H100 the crossover is at \\(n \\approx 887\\). Large matmuls are what training mostly consists of, and why it can reach a high MFU.",
          "kind": "key"
        },
        {
          "list": [
            "GELU does 20 times the work of ReLU but moves the same bytes. Both wait for memory, so in isolation <strong>ReLU is not faster</strong>.",
            "Generating text one token at a time multiplies weight matrices by single vectors, at about 1 FLOP/byte. That is why inference is memory-bound (Lecture 10).",
            "Precision changes both ratios. In fp32 the H100 computes at 67 TFLOP/s, so its intensity drops to 20 FLOP/byte and matmuls become compute-bound at \\(n \\approx 120\\)."
          ]
        },
        {
          "h": "The roofline"
        },
        {
          "p": "A <strong>roofline plot</strong> has arithmetic intensity on the x-axis and achievable FLOP/s on the y-axis. The speed rises with intensity until it reaches the chip's peak, then stays flat. The kink sits at the accelerator intensity, and each chip has its own roof. This gives the best MFU an operation can hope for:"
        },
        {
          "math": "\\text{MFU} \\le \\min\\!\\left(1,\\; \\frac{\\text{arithmetic intensity}}{\\text{accelerator intensity}}\\right)"
        },
        {
          "callout": "Lecture 5 has a roofline you can move along, and explains the caches and registers that this simple model of a GPU skips. Lecture 6 measures the same effects on real kernels.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "six-nd",
      "title": "Forward, backward and the 6ND rule",
      "blocks": [
        {
          "p": "The running example is a deep network with \\(L\\) blocks, each a \\(D \\times D\\) matmul followed by a ReLU. With \\(D = 8\\) and \\(L = 3\\) it has \\(8 \\cdot 8 \\cdot 3 = 192\\) parameters. Calling <code>loss.backward()</code> fills in the gradient of every parameter. A case small enough for paper:"
        },
        {
          "code": "x = torch.tensor([1., 2, 3])\nw = torch.tensor([1., 1, 1], requires_grad=True)\nloss = 0.5 * (x @ w - 5).pow(2)    # x @ w = 6, so loss = 0.5\nloss.backward()                    # w.grad = (6 - 5) * x = [1, 2, 3]",
          "lang": "python"
        },
        {
          "h": "Zoom in on one layer"
        },
        {
          "p": "For <code>h2 = h1 @ w2</code> with \\(B\\) data points, forward costs \\(2BD^2\\). Backward starts from <code>h2.grad</code> and has to produce two things: the gradient of the weights, for the optimizer, and the gradient of the input, for the layer before."
        },
        {
          "code": "w2_grad = einsum(h2.grad, h1, \"batch out, batch in -> in out\")   # 2 * B * D * D FLOPs\nh1_grad = einsum(h2.grad, w2, \"batch out, in out -> batch in\")   # 2 * B * D * D FLOPs",
          "lang": "python"
        },
        {
          "p": "Both patterns have the same three names as the forward pass, so each costs as much as the forward pass. Add this up over all layers:"
        },
        {
          "table": {
            "head": [
              "Pass",
              "Matmuls per weight matrix",
              "FLOPs"
            ],
            "rows": [
              [
                "Forward",
                "1",
                "2 × data points × parameters"
              ],
              [
                "Backward",
                "2",
                "4 × data points × parameters"
              ],
              [
                "Training step",
                "3",
                "<strong>6 × data points × parameters</strong>"
              ]
            ]
          }
        },
        {
          "math": "C_{\\text{train}} \\approx 6ND \\qquad\\qquad C_{\\text{inference}} \\approx 2N \\text{ per token}"
        },
        {
          "p": "For a language model a data point is a token, so \\(N\\) parameters and \\(D\\) training tokens cost \\(6ND\\). Here \\(D\\) is the size of the dataset and no longer the width of a layer."
        },
        {
          "callout": "The rule is derived for multilayer perceptrons. It is a good approximation for Transformers with <strong>short contexts</strong>. It leaves out the products between queries, keys and values, which have no parameters and grow with the square of the context length. It also charges for input embeddings, which are lookups and cost almost nothing.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "train-memory",
      "title": "The optimizer and a full training step",
      "blocks": [
        {
          "p": "An optimizer keeps numbers of its own for every parameter. The common ones are small steps from one another:"
        },
        {
          "table": {
            "head": [
              "Optimizer",
              "What it adds",
              "fp32 state"
            ],
            "rows": [
              [
                "Momentum",
                "SGD + running average of the gradient",
                "4 B/param"
              ],
              [
                "AdaGrad",
                "SGD, scaled by the sum of squared gradients",
                "4 B/param"
              ],
              [
                "RMSProp",
                "AdaGrad with a running average instead of a sum",
                "4 B/param"
              ],
              [
                "Adam",
                "RMSProp + momentum",
                "8 B/param"
              ]
            ]
          }
        },
        {
          "code": "# AdaGrad, for each parameter p\ng2 = state.get(\"g2\", torch.zeros_like(p.grad)) + p.grad**2    # one extra number per parameter\nstate[\"g2\"] = g2\np.data -= lr * p.grad / torch.sqrt(g2 + 1e-5)",
          "lang": "python"
        },
        {
          "h": "Count a whole step by hand"
        },
        {
          "p": "Take \\(B = 2\\) data points, width \\(D = 4\\) and \\(L = 3\\) layers, trained with AdaGrad. There are \\(4 \\cdot 4 \\cdot 3 = 48\\) parameters."
        },
        {
          "table": {
            "head": [
              "What",
              "Count",
              "Memory"
            ],
            "rows": [
              [
                "Parameters, bf16",
                "48",
                "96 B"
              ],
              [
                "Gradients, bf16",
                "48",
                "96 B"
              ],
              [
                "Optimizer state, fp32",
                "48",
                "192 B"
              ],
              [
                "Activations, bf16",
                "\\(B D L\\) = 24",
                "48 B"
              ],
              [
                "<strong>Total</strong>",
                "",
                "<strong>432 B</strong>"
              ]
            ]
          }
        },
        {
          "p": "The step takes 6 · 2 · 48 = 576 FLOPs. A Transformer has more kinds of layers but is counted the same way, and Assignment 1 asks you to do it."
        },
        {
          "chart": "trainmem"
        },
        {
          "callout": "Adam's state is the largest item. If you also keep an fp32 master copy of the weights, so that small updates are not rounded away, mixed precision needs 2 + 2 + 4 + 8 = 16 bytes per parameter, <strong>the same as all-fp32</strong>. What you gain is faster matmuls and activations of half the size.",
          "kind": "insight"
        },
        {
          "h": "The training loop"
        },
        {
          "code": "for t in range(num_train_steps):\n    x, y = get_batch()\n    loss = F.mse_loss(model(x).mean(), y)      # forward: activations pile up\n    loss.backward()                            # backward: gradients appear, activations go\n    optimizer.step()                           # parameters and optimizer state change\n    optimizer.zero_grad(set_to_none=True)      # gradients are freed",
          "lang": "python"
        }
      ]
    },
    {
      "id": "less-memory",
      "title": "Two ways to need fewer activations",
      "blocks": [
        {
          "p": "Parameters, gradients and optimizer state have a fixed size. Activations grow with the batch size, and for language models with the sequence length. With \\(B = 64\\), \\(D = 1024\\) and \\(L = 16\\), the example network holds \\(2BDL\\) = 2 MiB of them. In a real run they are often what makes you run out of memory. Two techniques shrink them without changing the gradient."
        },
        {
          "h": "Gradient accumulation"
        },
        {
          "p": "Large batches make training more stable, but they may not fit. So split the batch into micro-batches and run forward and backward on each. PyTorch adds new gradients to <code>.grad</code>, so just don't zero them in between. After batch size ÷ micro-batch size rounds, take one optimizer step."
        },
        {
          "code": "for i, (x, y) in enumerate(micro_batches):        # 4 micro-batches of 16\n    loss = F.mse_loss(model(x), y) / accum_steps  # the loss is a mean, so divide by 4\n    loss.backward()                               # adds to .grad\n    if (i + 1) % accum_steps == 0:\n        optimizer.step()\n        optimizer.zero_grad(set_to_none=True)",
          "lang": "python"
        },
        {
          "anim": "gradaccum"
        },
        {
          "p": "With micro-batches of 16, the 2 MiB become 0.5 MiB. The FLOPs stay the same, and so does the memory for parameters, gradients and optimizer state. Without the division, the accumulated gradient is 4 times too large."
        },
        {
          "h": "Activation checkpointing"
        },
        {
          "p": "Inference has no backward pass, so it only needs the current layer's activations. Training keeps all layers because backward will read them. <strong>Activation checkpointing</strong>, also called gradient checkpointing or rematerialization, keeps only some of them. When backward needs a missing one, it is recomputed from the last checkpoint. You pay compute to save memory."
        },
        {
          "anim": "actckpt"
        },
        {
          "table": {
            "head": [
              "Keep",
              "Memory",
              "Recomputation",
              "\\(L = 9\\): peak held, layers rerun"
            ],
            "rows": [
              [
                "Every layer",
                "\\(O(L)\\)",
                "none",
                "9 held, 0 rerun"
              ],
              [
                "Every \\(\\sqrt{L}\\) layers",
                "\\(O(\\sqrt{L})\\)",
                "\\(O(L)\\)",
                "5 held, 6 rerun"
              ],
              [
                "Nothing",
                "\\(O(1)\\)",
                "\\(O(L^2)\\)",
                "2 held, 36 rerun"
              ]
            ]
          }
        },
        {
          "p": "Why the square root? With a checkpoint every \\(k\\) layers you hold \\(L/k\\) checkpoints plus one segment of up to \\(k\\) layers, and \\(L/k + k\\) is smallest at \\(k = \\sqrt{L}\\)."
        },
        {
          "callout": "Checkpointing with segments reruns at most one extra forward pass, so training goes from \\(6ND\\) to at most about \\(8ND\\), a third more compute.",
          "kind": "key"
        },
        {
          "p": "The simplest version wraps every block:"
        },
        {
          "code": "for layer in self.layers:\n    x = torch.utils.checkpoint.checkpoint(layer, x)   # keep the block's input, recompute the inside",
          "lang": "python"
        },
        {
          "p": "The output of every block is still stored, so memory still grows with \\(L\\). What disappears is everything inside a block. That is little in this toy network and a lot in a Transformer block, which holds queries, keys, values and wide feed-forward activations."
        }
      ]
    }
  ],
  "takeaways": [
    "Everything is a tensor, and its memory is the number of values × bytes per value: fp32 takes 4 bytes, bf16 and fp16 take 2, fp8 takes 1, and NVFP4 about 0.56 with its scales.",
    "bf16 has fp32's range with coarse steps. Use it for parameters, activations and gradients, and keep the optimizer state in fp32.",
    "einops names the axes. Names missing from the output are summed, and 2 × the product of all names is the cost of an einsum over two tensors.",
    "Forward costs 2 and backward 4 FLOPs per parameter per token, so training costs \\(6ND\\). Divide by GPUs × promised FLOP/s × MFU to get the time: 70B parameters on 15T tokens take 144 days on 1024 H100s at MFU 0.5.",
    "An operation is compute-bound only if it does more FLOPs per byte than the chip can, about 295 for an H100 in bf16. Large matmuls qualify. Elementwise operations and matrix-vector products are memory-bound.",
    "AdamW needs 12 bytes per parameter with bf16 parameters and gradients, or 16 with an fp32 master copy, before activations.",
    "Gradient accumulation divides activation memory by the number of micro-batches at no extra FLOPs. Checkpointing every \\(\\sqrt{L}\\) layers cuts it to \\(O(\\sqrt{L})\\) for at most one extra forward pass."
  ],
  "references": [
    {
      "label": "CS336 Lecture 2 trace (Percy Liang)",
      "url": "https://cs336.stanford.edu/lectures/?trace=lecture_02"
    },
    {
      "label": "einops tutorial",
      "url": "https://einops.rocks/1-einops-basics/"
    },
    {
      "label": "How to Scale Your Model — All about rooflines",
      "url": "https://jax-ml.github.io/scaling-book/roofline/"
    },
    {
      "label": "Micikevicius et al. 2017 — Mixed Precision Training",
      "url": "https://arxiv.org/abs/1710.03740"
    },
    {
      "label": "Micikevicius et al. 2022 — FP8 Formats for Deep Learning",
      "url": "https://arxiv.org/abs/2209.05433"
    },
    {
      "label": "NVIDIA 2025 — Introducing NVFP4",
      "url": "https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/"
    },
    {
      "label": "NVIDIA 2026 — Nemotron 3 Super technical report",
      "url": "https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf"
    },
    {
      "label": "Duchi et al. 2011 — AdaGrad",
      "url": "https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf"
    },
    {
      "label": "Rajbhandari et al. 2019 — ZeRO (16 bytes/param)",
      "url": "https://arxiv.org/abs/1910.02054"
    },
    {
      "label": "Kaplan et al. 2020 — Scaling laws (6ND)",
      "url": "https://arxiv.org/abs/2001.08361"
    },
    {
      "label": "Chen et al. 2016 — Training Deep Nets with Sublinear Memory Cost (√L checkpointing)",
      "url": "https://arxiv.org/abs/1604.06174"
    },
    {
      "label": "Rees — Transformer training memory",
      "url": "https://erees.dev/transformer-memory/"
    },
    {
      "label": "Casson 2023 — Transformer FLOPs accounting",
      "url": "https://www.adamcasson.com/posts/transformer-flops"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "dtypes",
      "q": "A GPT-3 feed-forward matrix has shape (4·12288, 12288). How much memory does it take in fp32?",
      "options": [
        "0.56 GiB",
        "1.13 GiB",
        "2.25 GiB",
        "4.50 GiB"
      ],
      "answer": 2,
      "explain": "49152 × 12288 = 603,979,776 values; × 4 bytes = 2,415,919,104 bytes = 2.25 GiB (2.42 GB). 0.56 GiB is 1 byte per value, and 1.13 GiB is a 2-byte format."
    },
    {
      "id": 2,
      "section": "dtypes",
      "q": "You switch a training run from fp16 to bf16. What happens to the numbers you can represent?",
      "options": [
        "Wider range, finer precision",
        "Narrower range, finer precision",
        "Same range, coarser precision",
        "Wider range, coarser precision"
      ],
      "answer": 3,
      "explain": "Both formats use 16 bits. bf16 has 8 exponent and 7 mantissa bits, fp16 has 5 and 10, so bf16 gains range (the same as fp32) and loses precision."
    },
    {
      "id": 3,
      "section": "dtypes",
      "q": "Which value becomes 0 when stored in fp16 but stays nonzero in bf16?",
      "options": [
        "1e-8",
        "1e-4",
        "1e-50",
        "1e5"
      ],
      "answer": 0,
      "explain": "fp16's smallest positive value is about 6e-8, so 1e-8 underflows, while bf16 reaches about 1e-38 even without subnormals. 1e-50 underflows in both, 1e-4 survives in both, and 1e5 overflows fp16 to infinity."
    },
    {
      "id": 4,
      "section": "dtypes",
      "q": "NVFP4 has only 15 distinct values. How can it represent both a tensor of tiny gradients and one of large weights?",
      "options": [
        "Every value carries its own extra exponent in fp8",
        "Each block of 16 values has its own scale factor",
        "The optimizer rescales the loss to fit the format",
        "Values that are out of range are stored in bf16"
      ],
      "answer": 1,
      "explain": "The 4-bit values are multiplied by an fp8 scale shared by 16 neighbors, and by one fp32 scale for the tensor. Range comes from the scales, so values within one block cannot differ much in size."
    },
    {
      "id": 5,
      "section": "einops",
      "q": "x and y both have shape (8, 10, 64), named batch, seq, hidden. What does <code>einsum(x, y, \"b s1 h, b s2 h -> b s1 s2\")</code> return?",
      "options": [
        "Shape (8, 10, 10), summed over h",
        "Shape (8, 64, 64), summed over s",
        "Shape (10, 10), summed over b and h",
        "Shape (8, 10, 64), with nothing summed"
      ],
      "answer": 0,
      "explain": "The output names are b, s1 and s2, so its shape is (8, 10, 10). h is the only name missing from the output, so it is summed: every entry is a dot product of two positions."
    },
    {
      "id": 6,
      "section": "einops",
      "q": "x has shape (10, 512). What is the shape of <code>rearrange(x, \"seq (heads h) -> heads seq h\", heads=8)</code>?",
      "options": [
        "(10, 8, 64)",
        "(8, 64, 10)",
        "(64, 10, 8)",
        "(8, 10, 64)"
      ],
      "answer": 3,
      "explain": "The parentheses split 512 into heads = 8 and h = 64, and the right side puts heads first: (8, 10, 64). (10, 8, 64) would be the pattern -> seq heads h."
    },
    {
      "id": 7,
      "section": "compute",
      "q": "A is 1000 × 200 and B is 200 × 50. About how many FLOPs does the product AB take?",
      "options": [
        "1 × 10⁵",
        "1 × 10⁷",
        "2 × 10⁷",
        "8 × 10⁷"
      ],
      "answer": 2,
      "explain": "One multiply and one add for each of the 1000 × 200 × 50 triples: 2 × 10⁷. Dropping the factor 2 gives 10⁷."
    },
    {
      "id": 8,
      "section": "compute",
      "q": "You time one large matmul on a GPU without calling <code>torch.cuda.synchronize()</code>, and the MFU comes out as 30. What went wrong?",
      "options": [
        "The timer included moving both inputs from the CPU",
        "The timer stopped before the GPU had finished",
        "The FLOP count left out the additions",
        "The peak was taken for bf16, not for fp32"
      ],
      "answer": 1,
      "explain": "GPU calls return to Python right away, so the timer measured only the launch, and an MFU above 1 is impossible. Extra transfer time, missing additions or a peak that is too high would all make MFU too low."
    },
    {
      "id": 9,
      "section": "MFU",
      "q": "A team trains in bf16 on H100s, sustains 490 TFLOP/s per GPU, and reports an MFU of 0.25. How should you read the number?",
      "options": [
        "They used the sparse peak, so the MFU is really about 0.50",
        "They left out the backward pass, so it is really about 0.75",
        "They used the fp32 peak, so the MFU is really about 0.02",
        "They made no mistake, so the kernels are really that slow"
      ],
      "answer": 0,
      "explain": "490 / 1979 ≈ 0.25, but 1979 TFLOP/s assumes sparsity. Against the dense peak, 490 / 989.5 ≈ 0.50, which is quite good."
    },
    {
      "id": 10,
      "section": "MFU",
      "q": "A run takes 120 days on 512 GPUs at MFU 0.5. On 1024 GPUs of the same type, MFU drops to 0.4. How long does it take?",
      "options": [
        "48 days",
        "60 days",
        "75 days",
        "150 days"
      ],
      "answer": 2,
      "explain": "Time = 6ND ÷ (GPUs × peak × MFU), so 120 × (512/1024) × (0.5/0.4) = 75 days. 60 ignores the MFU drop, and 48 applies it in the wrong direction."
    },
    {
      "id": 11,
      "section": "arithmetic intensity",
      "q": "GELU does about 20 times the FLOPs of ReLU. On a large tensor in GPU memory, why do the two take about the same time?",
      "options": [
        "The GPU has special circuits that compute GELU in one step",
        "Both are compute-bound, and the GPU runs at its peak speed",
        "Both move the same bytes, and moving them takes the longest",
        "The compiler replaces GELU by ReLU when the tensor is large"
      ],
      "answer": 2,
      "explain": "Both read and write 2 bytes per value in bf16. At 0.25 and 5 FLOP/byte they are far below the H100's 295, so the time is set by memory bandwidth and the extra arithmetic is hidden."
    },
    {
      "id": 12,
      "section": "arithmetic intensity",
      "q": "An operation does 59 FLOPs per byte moved. The accelerator intensity is 295 FLOP/byte. What is the best MFU it can reach?",
      "options": [
        "0.05",
        "0.20",
        "0.59",
        "1.00"
      ],
      "answer": 1,
      "explain": "Below the kink the bound is arithmetic intensity ÷ accelerator intensity = 59 / 295 = 0.20. It would be 1 only from 295 FLOP/byte on."
    },
    {
      "id": 13,
      "section": "6ND",
      "q": "For y = xW with x of shape (B, D) and W of shape (D, K), which matmul in the backward pass gives the gradient that is passed on to the previous layer?",
      "options": [
        "\\(x^\\top(\\partial L/\\partial y)\\)",
        "\\((\\partial L/\\partial y)\\,W\\)",
        "\\(x^\\top (x\\,W)\\)",
        "\\((\\partial L/\\partial y)\\,W^\\top\\)"
      ],
      "answer": 3,
      "explain": "∂L/∂x must have shape (B, D), and (B, K) × (K, D) gives it. The product xᵀ(∂L/∂y) is the gradient for W itself. Each costs as much as the forward matmul, which is why backward takes 4 and forward 2 FLOPs per parameter and data point."
    },
    {
      "id": 14,
      "section": "memory",
      "q": "You train with AdaGrad on 4 GPUs of 80 GB each, with the state split evenly: bf16 parameters and gradients, fp32 optimizer state, no master copy. What is the largest model, ignoring activations?",
      "options": [
        "20B parameters",
        "27B parameters",
        "40B parameters",
        "80B parameters"
      ],
      "answer": 2,
      "explain": "AdaGrad keeps one fp32 number per parameter: 2 + 2 + 4 = 8 bytes, and 320 GB / 8 B = 40B. 27B is the count for Adam, with 12 bytes. 80B leaves out the optimizer state."
    },
    {
      "id": 15,
      "section": "memory",
      "q": "You split a batch of 64 into 4 micro-batches of 16 and accumulate gradients. What changes per optimizer step?",
      "options": [
        "Activation memory falls to a quarter, and FLOPs stay the same",
        "Gradient memory falls to a quarter, and FLOPs stay the same",
        "Activation memory falls to a quarter, and FLOPs rise fourfold",
        "Activation memory stays the same, and FLOPs fall to a quarter"
      ],
      "answer": 0,
      "explain": "Only 16 examples' activations are alive at a time, but all 64 examples still go through forward and backward once. There is one gradient per parameter, whatever the batch size."
    },
    {
      "id": 16,
      "section": "memory",
      "q": "A network has 100 equal layers. You keep the activations of every 10th layer and recompute the rest segment by segment. How does this compare with keeping everything?",
      "options": [
        "About 1/5 of the memory, and up to 10 extra forward passes",
        "About 1/5 of the memory, and up to 1 extra forward pass",
        "About 1/2 of the memory, and up to 1 extra forward pass",
        "About 1/100 of the memory, and up to 50 extra forward passes"
      ],
      "answer": 1,
      "explain": "At the peak you hold 10 checkpoints plus the roughly 9 layers of one segment, 19 of 100. Every missing layer is rerun once, so 90 of 100 layers: less than one forward pass. Keeping nothing would cost about 50 forward passes."
    }
  ]
});
