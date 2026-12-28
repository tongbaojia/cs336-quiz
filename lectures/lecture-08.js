/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 8,
  "estMinutes": 23,
  "topics": [
    "topology",
    "ZeRO/FSDP",
    "pipeline",
    "tensor parallel",
    "expert & context parallel",
    "3D parallelism"
  ],
  "overview": "Lecture 7 built data, tensor and pipeline parallelism in code. This lecture prices them. It starts from the network, shards data-parallel state with <em>ZeRO</em> and <em>FSDP</em>, cuts the model by <em>pipeline</em> and <em>tensor</em>, then deals with activations, <em>experts</em> and <em>long contexts</em>. Each method exists because the one before it ran out of memory, bandwidth or batch size. The end is how real runs combine them, with their configurations.",
  "sections": [
    {
      "id": "why-parallel",
      "title": "Why go multi-GPU at all",
      "blocks": [
        {
          "p": "Lecture 7 gave two reasons to use many GPUs. <strong>Memory</strong>: a 70B model needs 1.1&nbsp;TB before any activations, and an H100 holds 80&nbsp;GB. <strong>Compute</strong>: a run of \\(10^{26}\\)&nbsp;FLOPs, the scale of the largest models, would take about 6,300 years on one device sustaining 500&nbsp;TFLOP/s."
        },
        {
          "p": "So the unit of compute is the <strong>datacenter</strong>. What we want from it:"
        },
        {
          "list": [
            "<strong>Linear memory scaling</strong>: the largest model grows with the number of GPUs.",
            "<strong>Linear compute scaling</strong>: useful FLOP/s grow with the number of GPUs.",
            "<strong>Simple primitives</strong>: everything is expressed with a handful of collectives."
          ]
        },
        {
          "p": "Three resources limit how close you get: <strong>memory</strong>, <strong>bandwidth</strong> and <strong>batch size</strong>. Every scheme in this lecture saves one by spending another, so keep asking which one it spends."
        },
        {
          "h": "The bandwidth cliff"
        },
        {
          "list": [
            "<strong>Inside a node</strong>: 8 H100s on NVLink and NVSwitch, 450&nbsp;GB/s each way per GPU.",
            "<strong>Between nodes</strong>: 50&nbsp;GB/s each way per 400&nbsp;Gb/s InfiniBand port, 9&times; slower. (Lecture 7's factor of 18 was for the B200, whose NVLink is twice as fast.)",
            "<strong>Inside a rack-scale domain</strong>: GB200 NVL72 joins 72 GPUs with NVLink at 900&nbsp;GB/s each way, so the cliff moves from 8 GPUs to 72."
          ]
        },
        {
          "callout": "Schemes that talk in every layer go on the fast side of the cliff. Schemes that talk rarely, or in small messages, can cross it. Most layouts at the end of this lecture follow from that one sentence.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "collectives",
      "title": "What a collective costs, and on which network",
      "blocks": [
        {
          "p": "Lecture 7 went through the collectives one by one. Three facts are needed here."
        },
        {
          "list": [
            "<strong>Reduce-scatter</strong> sums a tensor and leaves each rank one slice of the sum. <strong>All-gather</strong> gives every rank all the slices.",
            "<strong>All-reduce = reduce-scatter, then all-gather.</strong> ZeRO is built on doing something useful between the two halves.",
            "<strong>All-to-all</strong> sends a different piece from every rank to every other. Expert parallelism needs it."
          ]
        },
        {
          "anim": "ringreduce"
        },
        {
          "h": "Volume and delay"
        },
        {
          "p": "A ring all-reduce of \\(P\\) bytes over \\(N\\) GPUs takes \\(2(N-1)\\) steps. With \\(\\beta\\) for bandwidth (bytes per second) and \\(\\alpha\\) for the fixed delay of one step:"
        },
        {
          "math": "T \\;\\approx\\; \\underbrace{2(N-1)\\,\\alpha}_{\\text{delay}} \\;+\\; \\underbrace{\\frac{2(N-1)}{N}\\cdot\\frac{P}{\\beta}}_{\\text{volume}}"
        },
        {
          "p": "Take a 4&nbsp;GB gradient on 8 H100s at 450&nbsp;GB/s. Each GPU sends \\(2\\cdot\\tfrac{7}{8}\\cdot 4 = 7\\)&nbsp;GB, which takes 15.6&nbsp;ms. With a delay of 5&nbsp;&micro;s per step, the 14 steps add 0.07&nbsp;ms, which is nothing. The two terms are equal at \\(P = N\\alpha\\beta\\), here 18&nbsp;MB. Smaller messages are limited by delay, and the limit grows with \\(N\\)."
        },
        {
          "callout": "For large messages the ring is <strong>bandwidth optimal</strong>: if the GPUs do the adding, none can send less. That is why later costs are quoted as multiples of the parameter count, with one gradient all-reduce at \\(2\\times\\) #params. For small messages libraries switch to trees, which need about \\(\\log_2 N\\) steps instead of \\(N\\).",
          "kind": "insight"
        },
        {
          "h": "Torus or switches"
        },
        {
          "p": "The volume formula assumes each GPU can reach its ring neighbor at full speed. How the network is wired decides which patterns get that."
        },
        {
          "table": {
            "head": [
              "",
              "Torus (TPU)",
              "Switched, fat tree (GPU)"
            ],
            "rows": [
              [
                "Wiring",
                "each chip to its neighbors, ends joined",
                "every chip to switches, any pair one or two hops apart"
              ],
              [
                "Good at",
                "rings, so all-reduce, all-gather and tensor parallelism",
                "any pattern, including all-to-all"
              ],
              [
                "Bad at",
                "all-to-all: messages cross many chips on the way",
                "price, power and cables"
              ],
              [
                "Growth",
                "cheap: neighbors stay neighbors",
                "each larger size needs more switch layers"
              ]
            ]
          }
        },
        {
          "p": "The switched side pays for reach. In NVIDIA's comparison of 256-GPU SuperPODs, the H100 generation extended NVLink across nodes. The bandwidth across the middle of the machine rose from 6,400 to 57,600&nbsp;GB/s, 9&times;, while within one 8-GPU box it rose only 1.5&times;."
        },
        {
          "p": "<strong>MoE changed the trade.</strong> Dense models mostly run rings, which suit a torus. A mixture of experts sends each token to experts that can sit anywhere, and that is all-to-all. Google's eighth generation shows both answers. TPU&nbsp;8t, for training, keeps a 3D torus inside a pod and joins pods through a switched network called Virgo. TPU&nbsp;8i, for inference, drops the torus for groups that are fully connected at each level: 4 chips on a board, 8 boards in a group, 36 groups in a pod."
        },
        {
          "p": "Why not connect everything? Huawei's CloudMatrix 384 comes close. It joins 384 weaker chips in one domain and reaches 300&nbsp;PFLOP/s, 1.7&times; an NVL72, but draws about 600&nbsp;kW against 145, which is 2.5&times; the power per FLOP (SemiAnalysis estimates). A large domain is something you buy with optics and power."
        }
      ]
    },
    {
      "id": "data-parallel",
      "title": "Data parallelism and its two limits",
      "blocks": [
        {
          "p": "Split the batch of \\(B\\) examples across \\(M\\) GPUs, run forward and backward on \\(B/M\\) each, all-reduce the gradients, and every copy takes the same step."
        },
        {
          "list": [
            "<strong>Compute</strong> scales: each GPU does \\(1/M\\) of the work.",
            "<strong>Traffic</strong> is \\(2\\times\\) #params per step, whatever the batch size. A larger batch makes it relatively cheaper.",
            "<strong>Memory</strong> does not scale at all."
          ]
        },
        {
          "h": "Limit 1: memory"
        },
        {
          "p": "Mixed-precision Adam keeps five tensors the size of the model, <strong>16 bytes per parameter</strong>:"
        },
        {
          "table": {
            "head": [
              "Tensor",
              "Bytes per parameter"
            ],
            "rows": [
              [
                "BF16 weights",
                "2"
              ],
              [
                "BF16 gradients",
                "2"
              ],
              [
                "FP32 master weights",
                "4"
              ],
              [
                "FP32 Adam first moment",
                "4"
              ],
              [
                "FP32 Adam second moment",
                "4"
              ]
            ]
          }
        },
        {
          "p": "Every GPU stores all of it. For a 7.5B model that is 120&nbsp;GB per GPU, on one GPU or on a thousand. And 12 of the 16 bytes are optimizer state, which the forward and backward passes never touch."
        },
        {
          "h": "Limit 2: batch size"
        },
        {
          "p": "You cannot use more GPUs than there are examples in the batch, so scaling out means a larger batch. That helps only up to a point. Below the <strong>critical batch size</strong>, averaging more examples removes gradient noise, and doubling the batch nearly halves the number of steps. Above it the gradient is already accurate, and extra examples hardly save any steps."
        },
        {
          "callout": "Treat batch size as a resource with a fixed budget. Data parallelism spends it, and so does pipeline parallelism, which cuts the batch into micro-batches. Tensor parallelism spends none.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "zero-fsdp",
      "title": "ZeRO and FSDP: shard the redundant state",
      "blocks": [
        {
          "p": "<strong>ZeRO</strong> (Rajbhandari et al. 2020) removes the copies in three stages. Write the memory per parameter as \\(4 + K\\) bytes: 2 for weights, 2 for gradients, and \\(K\\) for the optimizer, with \\(K = 12\\) for the table above. The number of data-parallel ranks is \\(N\\)."
        },
        {
          "table": {
            "head": [
              "Stage",
              "Sharded",
              "Bytes per parameter",
              "Traffic (&times; #params)",
              "7.5B model, N = 64"
            ],
            "rows": [
              [
                "DDP",
                "nothing",
                "\\(4 + K\\)",
                "2: one all-reduce",
                "120 GB"
              ],
              [
                "ZeRO-1",
                "optimizer state",
                "\\(4 + K/N\\)",
                "2: reduce-scatter gradients, all-gather weights",
                "31.4 GB"
              ],
              [
                "ZeRO-2",
                "+ gradients",
                "\\(2 + (2+K)/N\\)",
                "2: the same, layer by layer",
                "16.6 GB"
              ],
              [
                "ZeRO-3 / FSDP",
                "+ weights",
                "\\((4+K)/N\\)",
                "3: all-gather weights twice, reduce-scatter gradients",
                "1.9 GB"
              ]
            ]
          }
        },
        {
          "p": "<strong>ZeRO-1</strong> goes after the largest waste, the optimizer state, and uses the gap inside the all-reduce. After the reduce-scatter, each rank holds the summed gradient for its slice, which is enough to update that slice. All-gathering updated <em>weights</em> then costs the same as all-gathering gradients would have. The memory in the example falls from 120 to 31.4&nbsp;GB and not one extra byte is sent, so there is almost never a reason to leave it off."
        },
        {
          "p": "<strong>ZeRO-2</strong> also stops keeping whole gradients: as soon as backward leaves a layer, its gradient goes to its owners and the rest is freed. The traffic is the same, in more and smaller messages. But every rank still has all the weights, so 80&nbsp;GB still caps the model at 40B parameters, however many GPUs you add."
        },
        {
          "p": "<strong>ZeRO-3</strong>, which PyTorch calls <strong>FSDP</strong>, removes that cap by sharding the weights as well. No rank can run even one layer alone, so weights are fetched just before use, once in forward and once in backward, and freed just after. That second all-gather is why the traffic rises from 2 to 3."
        },
        {
          "anim": "zeroshards"
        },
        {
          "callout": "FSDP looks slow on paper and works well because the transfers <strong>overlap</strong> with compute: while layer 1 runs, layer 2's weights are already arriving. If a layer computes for longer than the next one takes to fetch, the traffic costs almost no time. It also wraps any architecture, since it never looks inside a layer, so it is what most people try first. It stops working well when each GPU has little to compute or the network is slow, because then the layers wait for their weights.",
          "kind": "insight"
        },
        {
          "h": "Will it fit?"
        },
        {
          "p": "The lecture's example is a node of 8 A100s with 80&nbsp;GB each and 12 bytes per parameter (\\(K = 8\\), with BF16 Adam moments). The largest models are 6.7B with DDP, 16B with ZeRO-1, 24.6B with ZeRO-2 and 53.3B with ZeRO-3, before any activations."
        },
        {
          "chart": "zeromem"
        },
        {
          "callout": "Two things ZeRO does not solve. It leaves <strong>activations</strong> alone, and with long sequences they can be the larger part. And it stays data parallelism, so it still spends batch size. Narayanan et al. kept the global batch of a 175B model at 1,536 and added GPUs: ZeRO-3 fell from 144&nbsp;TFLOP/s per GPU on 384 GPUs to 88 on 768 and 44 on 1,536.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "model-parallel",
      "title": "Model parallelism: cut by depth or by width",
      "blocks": [
        {
          "p": "Model parallelism splits the weights, as ZeRO-3 does, but leaves them where they are and moves <strong>activations</strong> instead. A transformer can be cut between layers (pipeline) or through each layer (tensor)."
        },
        {
          "h": "Pipeline parallelism: by depth"
        },
        {
          "p": "Give each GPU a run of consecutive layers. With one batch going through \\(p\\) stages, only one GPU works at a time. <strong>GPipe</strong> (2019) cuts the batch into \\(m\\) <strong>micro-batches</strong>, so that the stages overlap as on an assembly line."
        },
        {
          "anim": "pipesched"
        },
        {
          "p": "The idle time at the start and the end is called the <strong>bubble</strong>:"
        },
        {
          "math": "\\frac{T_{\\text{bubble}}}{T_{\\text{useful}}} = \\frac{p-1}{m} \\qquad\\qquad \\text{idle share} = \\frac{p-1}{m+p-1}"
        },
        {
          "p": "The price of a small bubble is batch size. Narayanan et al. went from 1 stage to 8. With a batch of 8, speed fell from about 165 to 87&nbsp;TFLOP/s per GPU; with a batch of 128 it lost only about a tenth. GPipe has a second problem: it runs all forward passes first, so each stage has to store activations for all \\(m\\) micro-batches. Three later schedules repair one thing each:"
        },
        {
          "chart": "bubble"
        },
        {
          "list": [
            "<strong>1F1B</strong> (one forward, one backward) repairs the memory. It starts a micro-batch's backward as soon as it can, so a stage keeps activations for at most \\(p\\) micro-batches instead of \\(m\\). The bubble stays the same.",
            "<strong>Interleaving</strong> repairs the bubble with bandwidth. Each GPU gets \\(v\\) separate short runs of layers. The bubble shrinks \\(v\\) times, and the number of transfers grows \\(v\\) times.",
            "<strong>Zero-bubble</strong> pipelines (Qi et al. 2024) repair the bubble by splitting backward in two. The previous stage waits for the gradient of the <em>activations</em>, so that goes first. Nobody waits for the gradient of the <em>weights</em>, so it can fill the idle slots. The authors report up to 23% more throughput than 1F1B at similar memory. Removing nearly the whole bubble takes about twice the activation memory."
          ]
        },
        {
          "callout": "Why bother, when FSDP exists? A pipeline sends only the \\(b\\times s\\times h\\) activations (batch, sequence length, width) at each stage boundary, from one GPU to one other. That is little enough for the slow links between nodes, and memory per GPU shrinks as well. The costs are batch size and very fiddly code, so it pays off when a model outgrows one node and the batch is large.",
          "kind": "key"
        },
        {
          "h": "Tensor parallelism: by width"
        },
        {
          "p": "A matrix multiplication can be split into blocks whose partial results are added. Megatron-LM pairs a <strong>column</strong> split with a <strong>row</strong> split, so that a pair needs one all-reduce. (Lecture 7's toy used column splits only and had to gather after every matrix.)"
        },
        {
          "table": {
            "head": [
              "Split",
              "Which matrices",
              "Communication"
            ],
            "rows": [
              [
                "By columns",
                "query, key and value projections; MLP up-projection",
                "none forward, all-reduce backward"
              ],
              [
                "By rows",
                "attention output; MLP down-projection",
                "all-reduce forward, none backward"
              ],
              [
                "Replicated",
                "norms, MoE routers",
                "none"
              ]
            ]
          }
        },
        {
          "p": "With one pair in attention and one in the MLP, each layer runs 2 all-reduces forward and 2 backward. Each carries \\(b\\,s\\,h\\) values, so on \\(t\\) GPUs a GPU sends about \\(8\\,b\\,s\\,h\\,\\tfrac{t-1}{t}\\) values per layer. A pipeline boundary sends \\(b\\,s\\,h\\) forward and the same backward, once per stage. With \\(t = 8\\) and 10 layers per stage, that is 70 against 2, or 35&times; less."
        },
        {
          "callout": "There is no bubble, no need for a large batch, and little change to the model code. But the all-reduces block: the next matrix cannot start without them. On a 3B model, doubling the split from 2 to 4 GPUs and from 4 to 8 cost 11% and 12% of the throughput per GPU. From 8 to 16, across the node boundary, it cost another 43%, and from 16 to 32 another 66%. Hence the rule for GPUs: <strong>tensor parallelism stays inside the fast domain</strong>, usually 8 GPUs.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "activations",
      "title": "Activations: the memory that moves",
      "blocks": [
        {
          "p": "Everything so far counted static memory. During a step, activations pile up through the forward pass and are released in the backward pass, while gradients pile up. The peak comes early in backward, and for large models with long sequences the activations decide it."
        },
        {
          "p": "Korthikanti et al. count the bytes saved per layer, with \\(a\\) attention heads and \\(t\\)-way tensor parallelism:"
        },
        {
          "table": {
            "head": [
              "Setup",
              "Bytes per layer"
            ],
            "rows": [
              [
                "One GPU",
                "\\(s\\,b\\,h\\,(34 + 5as/h)\\)"
              ],
              [
                "Tensor parallel",
                "\\(s\\,b\\,h\\,(10 + 24/t + 5as/(ht))\\)"
              ],
              [
                "+ sequence parallel",
                "\\(s\\,b\\,h\\,(34 + 5as/h)/t\\)"
              ],
              [
                "+ recomputing attention",
                "\\(34\\,s\\,b\\,h/t\\)"
              ]
            ]
          }
        },
        {
          "p": "Tensor parallelism divides the activations inside the matrix products, but <strong>10 of the 34</strong> stay whole on every GPU: 4 around the two LayerNorms, 2 for dropout masks and 4 for the inputs of attention and MLP. At \\(t = 8\\) that is 10 against \\(24/8 = 3\\), so more than three quarters of what remains is the part that was not divided."
        },
        {
          "p": "<strong>Sequence parallelism</strong> removes them. Norms and dropout treat each position separately, so each GPU can take \\(1/t\\) of the positions. Between those parts and the matrix products the layout changes: an <strong>all-gather</strong> on the way in and a <strong>reduce-scatter</strong> on the way out. Together they are the two halves of the all-reduce that was there anyway, so the traffic does not change. That is why it is nearly always switched on together with tensor parallelism."
        },
        {
          "chart": "actmem"
        },
        {
          "p": "The other term, \\(5as/h\\), is the attention scores, which grow with the square of the sequence. FlashAttention never stores them; otherwise they are recomputed in the backward pass."
        },
        {
          "callout": "Recomputation can pay for itself. It costs extra FLOPs, but the memory it frees allows more micro-batches, which shrink the pipeline bubble. In Narayanan et al.'s test (8-way tensor, 16-way pipeline), runs without recomputation ran out of memory beyond batch 8 at about 4 sequences per second. With it, batch 256 reached almost 8.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "expert-context",
      "title": "Expert and context parallelism",
      "blocks": [
        {
          "p": "Two more axes have become standard: one because models are mixtures of experts, the other because sequences are long."
        },
        {
          "h": "Expert parallelism"
        },
        {
          "p": "Place whole experts on different GPUs and send each token's activations to the experts its router chose, then back. Each MoE layer needs two <strong>all-to-alls</strong> forward and two backward."
        },
        {
          "p": "Why not use tensor parallelism here too? Both divide the expert weights and both need a lot of bandwidth in every layer. But GPUs are most efficient on large matrix products, and the experts of a fine-grained MoE are already small, so slicing them further hurts. Expert parallelism keeps them <strong>whole</strong>. In Megatron's Mixtral 8&times;7B test, 8-way expert parallelism beat 4-way expert with 2-way tensor. Three things make it harder:"
        },
        {
          "list": [
            "<strong>Load balance</strong>: the GPU with the popular expert finishes last, and everyone waits for it.",
            "<strong>Slow links</strong>: a large MoE needs more GPUs than a node has, and then the all-to-all crosses nodes. It has to overlap with compute, or the GPUs wait.",
            "<strong>Sharing the GPUs with other axes</strong>: the tokens to exchange usually come from the data-parallel replicas, so the expert split is limited by the number of replicas. <strong>Folding</strong> loosens that. Megatron lets attention and MoE layers divide the same GPUs differently, for example by context for attention and by expert for the MoE. Context 8 with expert 8 then needs 8 GPUs instead of 64."
          ]
        },
        {
          "h": "Context parallelism"
        },
        {
          "p": "Sequence parallelism splits only the parts that treat each position separately; attention still sees the whole sequence on every GPU. At a million tokens that no longer fits, and a batch of one cannot be split by examples. <strong>Context parallelism</strong> splits the sequence for attention too. In <strong>Ring Attention</strong> each GPU keeps the queries of its own segment, and the blocks of keys and values travel around a ring. After \\(N\\) steps every query has met every key, and no GPU ever held more than two blocks of keys and values."
        },
        {
          "table": {
            "head": [
              "",
              "Sequence parallelism",
              "Context parallelism"
            ],
            "rows": [
              [
                "Splits",
                "norms, dropout, block inputs",
                "attention itself, and everything else"
              ],
              [
                "Goes with",
                "tensor parallelism, same GPUs",
                "its own axis of GPUs"
              ],
              [
                "Extra traffic",
                "none",
                "keys and values around the ring, every layer"
              ],
              [
                "Used",
                "nearly always",
                "for long sequences; Megatron suggests 8K tokens and up"
              ]
            ]
          }
        },
        {
          "callout": "Compute and communication overlap here as well: while a GPU works on one block of keys and values, the next one is arriving. Attention over a block costs time that grows with the square of the block length, and sending it grows linearly, so long contexts hide the transfer well.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "putting-together",
      "title": "Putting it together, and what real runs do",
      "blocks": [
        {
          "table": {
            "head": [
              "Method",
              "Communication",
              "Shrinks weights",
              "Shrinks activations",
              "Spends batch size"
            ],
            "rows": [
              [
                "DDP, ZeRO-1",
                "gradients, once per step",
                "no",
                "no",
                "yes"
              ],
              [
                "FSDP (ZeRO-3)",
                "weights and gradients, can overlap",
                "yes",
                "no",
                "yes"
              ],
              [
                "Pipeline",
                "activations at stage boundaries",
                "yes",
                "depends on the schedule",
                "yes, as micro-batches"
              ],
              [
                "Tensor + sequence",
                "activations in every layer, blocking",
                "yes",
                "yes",
                "no"
              ],
              [
                "Expert",
                "tokens, all-to-all in every MoE layer",
                "experts only",
                "no",
                "no, but experts need enough tokens"
              ],
              [
                "Context",
                "keys and values in every layer",
                "no",
                "yes",
                "no"
              ]
            ]
          }
        },
        {
          "p": "No row wins everywhere, so runs combine them, which is called <strong>3D parallelism</strong> or, with more axes, 4D. The number that decides is the <strong>global batch per chip</strong>, in tokens. The JAX scaling book works it out for a TPU v5p with a 3D torus: above about 850 tokens per chip, FSDP alone keeps up with the compute. Down to about 100, you need FSDP mixed with tensor parallelism. Below that, every layout waits for the network."
        },
        {
          "h": "A recipe"
        },
        {
          "list": [
            "<strong>Make it fit, inside the node first.</strong> Tensor parallelism (experts for a MoE) up to the size of the fast domain.",
            "<strong>Then across nodes.</strong> Pipeline, or ZeRO-3 if the network is good enough.",
            "<strong>Spend the rest on data parallelism.</strong> Megatron's advice says the same: as little model parallelism as memory allows.",
            "<strong>Long sequences</strong>: add context parallelism. <strong>Small batch</strong>: accumulate gradients, which trades a larger batch for less communication per example."
          ],
          "ordered": true
        },
        {
          "p": "Narayanan et al. followed it from 1.7B to 1 trillion parameters:"
        },
        {
          "table": {
            "head": [
              "Parameters",
              "Tensor",
              "Pipeline",
              "Data",
              "GPUs",
              "TFLOP/s per GPU"
            ],
            "rows": [
              [
                "1.7B",
                "1",
                "1",
                "32",
                "32",
                "137"
              ],
              [
                "7.5B",
                "4",
                "1",
                "32",
                "128",
                "142"
              ],
              [
                "39.1B",
                "8",
                "2",
                "32",
                "512",
                "138"
              ],
              [
                "145.6B",
                "8",
                "8",
                "24",
                "1,536",
                "148"
              ],
              [
                "529.6B",
                "8",
                "35",
                "9",
                "2,520",
                "163"
              ],
              [
                "1,008B",
                "8",
                "64",
                "6",
                "3,072",
                "163"
              ]
            ]
          }
        },
        {
          "p": "Tensor grows first and stops at 8, then pipeline takes over, and data parallelism gets what is left. The last column is the point: 44% of peak on 32 GPUs and 52% on 3,072. That is the linear scaling asked for at the start."
        },
        {
          "h": "Real configurations"
        },
        {
          "table": {
            "head": [
              "Model",
              "Layout"
            ],
            "rows": [
              [
                "OLMo 7B",
                "FSDP alone"
              ],
              [
                "DeepSeek LLM",
                "ZeRO-1, tensor, sequence, 1F1B pipeline"
              ],
              [
                "DeepSeek-V3",
                "ZeRO-1, pipeline 16, experts over 64 GPUs in 8 nodes, no tensor parallelism; its DualPipe schedule runs the all-to-all during compute"
              ],
              [
                "Llama 3 405B, pretraining",
                "16,384 GPUs: tensor 8, pipeline 16, data 128; 400 TFLOP/s per GPU (41% of peak)"
              ],
              [
                "Llama 3 405B, 131K context",
                "16,384 GPUs: tensor 8, context 16, pipeline 16, data 8; 380 TFLOP/s (38%)"
              ],
              [
                "Gemma 2 27B",
                "6,144 TPUs: 768 data &times; 8 model, optimizer state sharded in the style of ZeRO-3"
              ],
              [
                "Mixtral 8&times;22B (Megatron)",
                "256 GPUs: tensor 4, pipeline 4, expert 8 (data 2)"
              ],
              [
                "Qwen3 235B-A22B (Megatron)",
                "512 GPUs: tensor 2, pipeline 8, expert 32"
              ],
              [
                "Nemotron 3 Super (120B-A12B), 1M context",
                "tensor 2, context 64, expert 64 on GB200; global batch 16"
              ]
            ]
          }
        },
        {
          "list": [
            "In this table tensor parallelism never exceeds 8.",
            "MoEs trade tensor for expert parallelism and push it across nodes when they must. DeepSeek wrote its own all-to-all code to make that work.",
            "Long-context phases replace data by context parallelism. Llama 3 went from 128 data &times; 1 context to 8 &times; 16 on the same GPUs."
          ]
        },
        {
          "callout": "At this scale machines fail all the time. Llama 3 counted 419 unexpected interruptions in 54 days, almost 8 a day, about 78% of them from confirmed or suspected hardware faults. Checkpoints and fast restarts are part of the parallelism design.",
          "kind": "note"
        }
      ]
    }
  ],
  "takeaways": [
    "A ring all-reduce costs \\(2(N-1)\\alpha + \\tfrac{2(N-1)}{N}P/\\beta\\): volume near \\(2P\\) however many GPUs, and a delay that grows with \\(N\\) and rules small messages.",
    "A torus is cheap and good at rings. A switched network costs more and handles all-to-all, which MoE needs.",
    "Data parallelism costs \\(2\\times\\) #params per step, saves no memory, and stops paying above the critical batch size.",
    "ZeRO-1 divides the optimizer state for free, ZeRO-2 the gradients too, and ZeRO-3/FSDP the weights as well, at \\(3\\times\\) #params that can overlap with compute. None of them shrinks activations.",
    "Pipeline parallelism sends little and crosses nodes, but its bubble is \\((p-1)/m\\) of the work and shrinks only with more micro-batches.",
    "Tensor parallelism has no bubble and needs no batch, but blocks on \\(8\\,b\\,s\\,h\\) values per layer, so it stays on NVLink. Sequence parallelism adds the leftover activations at no extra traffic.",
    "Expert parallelism keeps large matrices whole and pays with all-to-all. Context parallelism splits attention over long sequences by passing keys and values around a ring.",
    "Recipe: tensor or expert up to the fast domain, pipeline until it fits, data parallelism for the rest, context parallelism for long sequences."
  ],
  "references": [
    {
      "label": "CS336 Lecture 8 slides, Spring 2026 (Hashimoto)",
      "url": "https://github.com/stanford-cs336/lectures/blob/8b59b50730766695c2ffedd1a79c50cd09b9eb91/lecture_08.pdf"
    },
    {
      "label": "Rajbhandari et al. 2020 — ZeRO",
      "url": "https://arxiv.org/abs/1910.02054"
    },
    {
      "label": "Zhao et al. 2023 — PyTorch FSDP",
      "url": "https://arxiv.org/abs/2304.11277"
    },
    {
      "label": "Huang et al. 2019 — GPipe (pipeline)",
      "url": "https://arxiv.org/abs/1811.06965"
    },
    {
      "label": "Qi et al. 2024 — Zero Bubble pipeline parallelism",
      "url": "https://arxiv.org/abs/2401.10241"
    },
    {
      "label": "Shoeybi et al. 2019 — Megatron-LM (tensor parallel)",
      "url": "https://arxiv.org/abs/1909.08053"
    },
    {
      "label": "Narayanan et al. 2021 — Efficient large-scale training (PTD-P)",
      "url": "https://arxiv.org/abs/2104.04473"
    },
    {
      "label": "Korthikanti et al. 2022 — Sequence parallelism & activation recomputation",
      "url": "https://arxiv.org/abs/2205.05198"
    },
    {
      "label": "Liu et al. 2023 — Ring Attention",
      "url": "https://arxiv.org/abs/2310.01889"
    },
    {
      "label": "McCandlish et al. 2018 — An empirical model of large-batch training (critical batch size)",
      "url": "https://arxiv.org/abs/1812.06162"
    },
    {
      "label": "NVIDIA Megatron Core — MoE parallelism guidelines and folding",
      "url": "https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/moe.html"
    },
    {
      "label": "JAX scaling book — How to parallelize a transformer for training",
      "url": "https://jax-ml.github.io/scaling-book/training/"
    },
    {
      "label": "Google Cloud — TPU 8t and TPU 8i technical deep dive",
      "url": "https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive"
    },
    {
      "label": "SemiAnalysis — Huawei CloudMatrix 384 against GB200 NVL72",
      "url": "https://newsletter.semianalysis.com/p/huawei-ai-cloudmatrix-384-chinas-answer-to-nvidia-gb200-nvl72"
    },
    {
      "label": "Llama Team 2024 — The Llama 3 Herd of Models (Section 3.3)",
      "url": "https://arxiv.org/abs/2407.21783"
    },
    {
      "label": "DeepSeek-AI 2024 — DeepSeek-V3 Technical Report (parallelism, Section 3.2)",
      "url": "https://arxiv.org/abs/2412.19437"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Collectives",
      "q": "A ring all-reduce runs over 8 GPUs on a 4&nbsp;GB gradient buffer. How much data does each GPU send?",
      "options": [
        "3.5 GB",
        "7 GB",
        "8 GB",
        "28 GB"
      ],
      "answer": 1,
      "explain": "Each GPU sends \\(2(n-1)/n\\) times the message: \\(2 \\cdot 7/8 \\cdot 4 = 7\\)&nbsp;GB. One of the two phases alone is 3.5&nbsp;GB, and 8&nbsp;GB is the limit for many GPUs."
    },
    {
      "id": 2,
      "section": "Collectives",
      "q": "A job all-reduces many 10&nbsp;KB tensors one at a time over a ring of 512 GPUs, and it is slow. What helps most?",
      "options": [
        "Links with twice the bandwidth",
        "Fewer bits per value in each tensor",
        "Packing the tensors into one large message",
        "Splitting each tensor into smaller messages"
      ],
      "answer": 2,
      "explain": "A ring takes \\(2(N-1) = 1{,}022\\) steps and pays the fixed delay at each one, so for tiny tensors delay is nearly all of the time. One packed message pays it once. Bandwidth and precision only change the volume term, and splitting makes the delay worse."
    },
    {
      "id": 3,
      "section": "Topology",
      "q": "Which workload gains most from moving from a torus to a switched network of the same speed per chip?",
      "options": [
        "Gradient all-reduce in a dense model",
        "Routing tokens to experts on other chips",
        "Passing activations between pipeline stages",
        "Passing keys and values around a ring"
      ],
      "answer": 1,
      "explain": "Expert routing is all-to-all: any chip may send to any other, and on a torus those messages cross many chips in between. The other three run between neighbors or in rings, which a torus does at full speed."
    },
    {
      "id": 4,
      "section": "Data parallel",
      "q": "A data-parallel run is already well above its critical batch size. You double the GPUs and the global batch with them. What do you get?",
      "options": [
        "About half as many steps to the same loss",
        "About the same number of steps to the same loss",
        "Half the gradient traffic per GPU in each step",
        "Half the optimizer state on each of the GPUs"
      ],
      "answer": 1,
      "explain": "Above the critical batch size the gradient is already accurate, so more examples per step hardly reduce the number of steps, and the extra GPUs are mostly wasted. Traffic per step stays at \\(2\\times\\) #params, and data parallelism never divides the state."
    },
    {
      "id": 5,
      "section": "ZeRO",
      "q": "Why can ZeRO-1 shard the optimizer state without sending more than plain data parallelism?",
      "options": [
        "It sends the gradients in half precision to make room.",
        "It overlaps its transfers with the backward pass.",
        "It lets each rank skip the parts it does not update.",
        "It updates between the two halves of the all-reduce."
      ],
      "answer": 3,
      "explain": "An all-reduce is a reduce-scatter and an all-gather. After the first half, each rank has the summed gradient for one slice and updates it. The second half then carries updated weights instead of gradients, which is the same size."
    },
    {
      "id": 6,
      "section": "ZeRO",
      "q": "A 10B-parameter model keeps 2 bytes of weights, 2 of gradients and 12 of optimizer state per parameter. How much static memory does each of 8 GPUs need with ZeRO-1?",
      "options": [
        "20 GB",
        "37.5 GB",
        "55 GB",
        "160 GB"
      ],
      "answer": 2,
      "explain": "Only the optimizer state is divided: \\(4 + 12/8 = 5.5\\) bytes per parameter, or 55&nbsp;GB. ZeRO-2 would need \\(2 + 14/8 = 3.75\\) bytes (37.5&nbsp;GB), ZeRO-3 2 bytes (20&nbsp;GB) and plain data parallelism all 16 (160&nbsp;GB)."
    },
    {
      "id": 7,
      "section": "ZeRO",
      "q": "FSDP sends 1.5 times as much as plain data parallelism, yet a step is often barely slower. Why?",
      "options": [
        "Weights for the next layer arrive while the current one computes.",
        "Weights are gathered once and then kept for the whole step.",
        "Gradients are no longer needed once the weights are sharded.",
        "Activations are sharded too, so each layer has less to compute."
      ],
      "answer": 0,
      "explain": "The transfers overlap with compute, so they cost time only when a layer takes longer to fetch than its predecessor takes to run. Gathered weights are freed after use, gradients are still reduce-scattered, and activations are not sharded."
    },
    {
      "id": 8,
      "section": "Pipeline",
      "q": "A 4-stage pipeline processes 12 equal micro-batches. Ignoring communication, what share of the total time is each GPU idle?",
      "options": [
        "20%",
        "25%",
        "33%",
        "75%"
      ],
      "answer": 0,
      "explain": "Each pass lasts \\(m + p - 1 = 15\\) slots and a GPU works in 12 of them, so 3/15 = 20% is idle. \\((p-1)/m = 25\\%\\) compares the bubble with useful time, not with the total, and 75% is the figure for a single micro-batch."
    },
    {
      "id": 9,
      "section": "Pipeline",
      "q": "Zero-bubble schedules move part of the backward pass into idle slots. Which part can be moved?",
      "options": [
        "The gradient with respect to the activations",
        "The gradient with respect to the weights",
        "The transfer of activations between stages",
        "The recomputation of the forward pass"
      ],
      "answer": 1,
      "explain": "The previous stage waits for the activation gradient, so that must be computed first. Nobody needs the weight gradient until the optimizer step, so it can run whenever the stage would otherwise wait."
    },
    {
      "id": 10,
      "section": "Tensor",
      "q": "Splitting layers over 16 GPUs in two nodes gives each GPU 43% less throughput than splitting over 8 GPUs in one node. What is the main cause?",
      "options": [
        "A larger bubble between more stages",
        "A smaller share of the batch per GPU",
        "Weights gathered again in every layer",
        "All-reduces in every layer on slow links"
      ],
      "answer": 3,
      "explain": "Each layer blocks on about \\(8\\,b\\,s\\,h\\) values of all-reduce traffic, and some of it now runs at InfiniBand speed instead of NVLink speed. The other answers belong to other methods: stages to pipelines, a smaller share of the batch to data parallelism, gathered weights to FSDP."
    },
    {
      "id": 11,
      "section": "Activations",
      "q": "With 8-way tensor parallelism and attention scores recomputed, the saved activations per layer are \\(s\\,b\\,h\\,(10 + 24/8)\\) bytes. What does adding sequence parallelism bring them to, in units of \\(s\\,b\\,h\\)?",
      "options": [
        "1.25",
        "3",
        "4.25",
        "10"
      ],
      "answer": 2,
      "explain": "It splits the 10 that every GPU held in full, so all 34 are divided: \\(34/8 = 4.25\\), down from 13. The 3 is only the part tensor parallelism had already divided, and 1.25 is only the newly divided part."
    },
    {
      "id": 12,
      "section": "Activations",
      "q": "Recomputing activations adds FLOPs, but in a pipelined run it raised the throughput. How?",
      "options": [
        "The freed memory allowed more micro-batches, which shrank the bubble.",
        "The freed memory allowed fewer stages, which removed the transfers.",
        "The recomputed values skipped the all-reduces inside every layer.",
        "The recomputed values had lower precision and took less time."
      ],
      "answer": 0,
      "explain": "Without recomputation the run ran out of memory beyond batch 8. With it, a much larger batch fitted, and bubble over work is \\((p-1)/m\\). The gain was larger than the cost of the extra FLOPs."
    },
    {
      "id": 13,
      "section": "Experts",
      "q": "A MoE has many small experts. Why prefer placing whole experts on different GPUs over slicing every expert across them?",
      "options": [
        "It needs no communication within the layer.",
        "It keeps the load equal on all of the GPUs.",
        "It keeps each GPU's matrix products large.",
        "It also divides the weights of attention."
      ],
      "answer": 2,
      "explain": "Both ways divide the expert weights and both communicate in every MoE layer. Whole experts avoid cutting matrices that are already small, and GPUs are more efficient on large ones. Balance is a weakness: a popular expert keeps everyone waiting."
    },
    {
      "id": 14,
      "section": "Context",
      "q": "In Ring Attention over \\(N\\) GPUs, what travels around the ring?",
      "options": [
        "Blocks of keys and values, while queries stay",
        "Blocks of queries, while the weights stay",
        "Attention scores, while keys and queries stay",
        "Slices of the weights, while the tokens stay"
      ],
      "answer": 0,
      "explain": "Each GPU keeps the queries of its own segment and meets one block of keys and values per step, so after a full turn every query has seen the whole sequence. No GPU ever stores all keys and values or the full score matrix."
    },
    {
      "id": 15,
      "section": "Layouts",
      "q": "You have 512 GPUs in 8-GPU nodes, and a dense model needs the memory of 16 GPUs. Which layout follows the lecture's recipe?",
      "options": [
        "tensor 8, pipeline 2, data 32",
        "tensor 16, pipeline 1, data 32",
        "tensor 2, pipeline 8, data 32",
        "tensor 8, pipeline 64, data 1"
      ],
      "answer": 0,
      "explain": "Tensor parallelism fills the node (8), pipeline crosses nodes until the model fits (\\(8 \\times 2 = 16\\)), and data parallelism takes the remaining factor of 32. Tensor 16 would put blocking all-reduces on the slow links, tensor 2 leaves the fast ones underused, and pipeline 64 spreads the model over 512 GPUs when 16 are enough."
    },
    {
      "id": 16,
      "section": "Layouts",
      "q": "Llama 3 moved from 8K to 131K context on the same 16,384 GPUs, keeping 8-way tensor and 16-way pipeline parallelism. What did it change?",
      "options": [
        "Context from 1 to 8, data from 128 to 16",
        "Context from 1 to 16, data from 128 to 8",
        "Context from 1 to 128, data from 128 to 1",
        "Context from 1 to 16, data unchanged at 128"
      ],
      "answer": 1,
      "explain": "The product has to stay at \\(8 \\times 16 \\times 128 = 16{,}384\\), so a factor of 16 moved from data to context: \\(8 \\times 16 \\times 16 \\times 8\\). Keeping data at 128 would need 16 times as many GPUs. Each sequence is 16 times longer, so fewer of them in parallel still carry the same number of tokens."
    }
  ]
});
