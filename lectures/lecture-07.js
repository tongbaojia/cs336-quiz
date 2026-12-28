/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 7,
  "estMinutes": 22,
  "topics": [
    "collectives",
    "RDMA & NVLink",
    "torch.distributed",
    "DDP",
    "tensor parallel",
    "pipeline"
  ],
  "overview": "Training on many GPUs takes a handful of communication patterns and a decision about where to cut. This lecture introduces the <strong>collectives</strong> and the links they run on, calls them from <code>torch.distributed</code>, times them on 4 GPUs, and then cuts one small MLP in three ways: by <strong>data</strong>, by <strong>width</strong> and by <strong>depth</strong>, each in about 10 lines. Lecture 8 does the same for full-size models.",
  "sections": [
    {
      "id": "setup",
      "title": "From one GPU to many",
      "blocks": [
        {
          "p": "Last week stayed inside one GPU. This week uses many, and the problem has the same shape: <strong>compute is far from data</strong>, so the work has to be arranged to move as little as possible. Inside a GPU the tools were fusion and tiling. Across GPUs they are <strong>replication</strong> (keep a copy where it is needed) and <strong>sharding</strong> (cut the data and the model so that each GPU works on its own piece)."
        },
        {
          "p": "There are two reasons to put up with the extra trouble:"
        },
        {
          "list": [
            "<strong>Memory.</strong> Parameters, optimizer state, gradients and activations don't fit on one GPU. A 70B model trained with fp32 weights and AdamW needs 16 bytes per parameter, so 1.12&nbsp;TB before any activations. A B200 has 180&nbsp;GB, so that is at least 7 GPUs.",
            "<strong>Time.</strong> More GPUs do more FLOP/s. The 70B run from Lecture 2 takes about 144 days on 1,024 H100s; on one it would take 400 years."
          ]
        },
        {
          "h": "SPMD: processes, ranks, world size"
        },
        {
          "p": "The programming model is <strong>SPMD</strong> (<em>Single Program, Multiple Data</em>), a classic idea from 1980s parallel computing. You launch one process per GPU and every process runs <em>the exact same code</em>. The number of processes is the <strong>world size</strong>, and each gets an ID from 0 to world size − 1, its <strong>rank</strong>. Because the rank is the only variable that differs, every “which slice of data or weights is mine?” is computed directly from it:"
        },
        {
          "code": "local_batch_size = batch_size // world_size     # 128 // 4 = 32\nstart = rank * local_batch_size                 # rank 2 starts at row 64\ndata = data[start : start + local_batch_size]   # ... and takes rows 64 to 95",
          "lang": "python"
        },
        {
          "p": "The lecture has two parts. First the building blocks: the communication patterns, the wires they run on, how to call them from PyTorch and how to time them. Then three ways to cut a deep MLP over several GPUs: by data, by width and by depth. Lecture 8 takes the same ideas to full-size models."
        }
      ]
    },
    {
      "id": "collectives-code",
      "title": "Eight collective operations",
      "blocks": [
        {
          "p": "Programs rarely say “GPU 3, send this to GPU 5”. Written by hand, such transfers are easy to get wrong and rarely use the network well. Instead the code calls a <strong>collective</strong>: a named pattern that all ranks take part in together, while a library picks the route. Eight of them cover nearly everything. Three do most of the work in a dense model, and a mixture of experts (MoE) adds a fourth, all-to-all. Step through them on four ranks:"
        },
        {
          "anim": "collectives"
        },
        {
          "p": "The names follow a system. <strong>Reduce</strong> means combining values with an operation whose order doesn't matter (sum, min, max). <strong>Scatter</strong> is the inverse of gather. <strong>All</strong> means that every rank gets the result, where the plain version leaves it on one rank."
        },
        {
          "table": {
            "head": [
              "Collective",
              "Effect",
              "Where it shows up"
            ],
            "rows": [
              [
                "Broadcast",
                "one rank's tensor → everyone",
                "rank 0 loads a checkpoint and shares it"
              ],
              [
                "Scatter, gather, reduce",
                "one rank ↔ everyone",
                "rare by themselves; parts of the ones below"
              ],
              [
                "All-gather",
                "everyone's pieces → everyone",
                "sharded parameters, made whole for a forward pass"
              ],
              [
                "Reduce-scatter",
                "sum, one piece per rank",
                "sum gradients and leave them sharded"
              ],
              [
                "All-reduce",
                "sum, everything everywhere",
                "average gradients in data parallelism"
              ],
              [
                "All-to-all",
                "a different piece for each pair",
                "send tokens to their experts in an MoE"
              ]
            ]
          }
        },
        {
          "callout": "<strong>All-reduce = reduce-scatter + all-gather.</strong> The first half leaves the sum spread over the ranks; the second half hands it to everyone. The split matters because you can stop halfway or do other work in between: that is what ZeRO and FSDP (Lecture 8) build on.",
          "kind": "key"
        },
        {
          "p": "All-to-all is the odd one out: nothing is combined and nothing is copied, each piece has exactly one destination. With equal pieces it transposes the rank × slot table. In an MoE the pieces are tokens, and the router decides how many go where, so they can be unequal. The operation supports that, but the rank with the most popular expert then receives the most and everyone waits for it. That is one more reason to want balanced experts (Lecture 4)."
        }
      ]
    },
    {
      "id": "hardware",
      "title": "The wires",
      "blocks": [
        {
          "p": "What a collective costs depends on the link it runs over. The classic setup, still what you find in a desktop, connects the GPUs of one machine over the PCIe bus and machines over Ethernet. Neither was built for GPUs talking to each other. A modern cluster has a level for each distance:"
        },
        {
          "list": [
            "<strong>Node</strong>: 8 GPUs, connected by NVLink through NVSwitch chips. On a B200, NVLink 5.0 gives each GPU 1.8&nbsp;TB/s, counting both directions; its own HBM runs at 8&nbsp;TB/s.",
            "<strong>Pod</strong>: 256 nodes on InfiniBand. A GPU reaches its network card (NIC) over PCIe, and one 400&nbsp;Gb/s port carries 50&nbsp;GB/s each way.",
            "<strong>Cluster</strong>: several pods over Ethernet, with the CPU in the path."
          ]
        },
        {
          "chart": "links"
        },
        {
          "callout": "Leaving the GPU costs a factor of 4.4 (8 against 1.8&nbsp;TB/s). Leaving the node costs another <strong>18</strong> (900 against 50&nbsp;GB/s each way). Most layout decisions come down to keeping the frequent traffic on the near side of that second step.",
          "kind": "key"
        },
        {
          "h": "Keeping the CPU out of it: RDMA"
        },
        {
          "p": "Over ordinary Ethernet, the CPU handles every message: it copies the data into a kernel buffer, cuts it into TCP packets and copies those to the network card. With <strong>RDMA</strong> (remote direct memory access), the network card reads and writes GPU memory by itself. <strong>InfiniBand</strong> was built this way and costs more. <strong>RoCE</strong> (RDMA over converged Ethernet) does the same on Ethernet switches, and it is good enough for the largest runs: Meta trained Llama 3 405B on a 400&nbsp;Gb/s RoCE network."
        },
        {
          "h": "Making the fast zone bigger: NVL72"
        },
        {
          "p": "The other way to escape the factor of 18 is to put more GPUs on the near side. An <strong>NVL72</strong> rack (GB200 or GB300) connects 72 GPUs in one NVLink domain, so any of them reaches any other at 900&nbsp;GB/s each way. Which traffic deserves the fast zone? The kind that makes every GPU wait, many times per step:"
        },
        {
          "list": [
            "<strong>Stay inside if you can</strong>: exchanges in every layer. That is <strong>tensor parallelism</strong>, which cuts each layer, and the all-to-all that sends an MoE's tokens to their experts. The largest MoEs outgrow a node and have to cross anyway (Lecture 8).",
            "<strong>Can cross nodes</strong>: traffic that is small, or can run while the GPUs compute. That is the activations a <strong>pipeline</strong> hands from one group of layers to the next, and the gradients of <strong>data parallelism</strong>."
          ]
        },
        {
          "callout": "The lecture notes describe the rack as 9 trays of 8 GPUs. NVIDIA's has 18 compute trays with 4 GPUs each; the 9 other trays hold the NVLink switches. The lecture also lists PCIe 7.0 (242&nbsp;GB/s) for the classic setup, which is the newest standard and faster than what these machines have: PCIe 5.0 x16 gives about 64&nbsp;GB/s each way.",
          "kind": "note"
        },
        {
          "p": "You don't program any of this yourself. <strong>NCCL</strong>, NVIDIA's collective communication library, detects how the GPUs are connected, picks the paths, and launches the GPU kernels that send, receive and add. You ask for an all-reduce and it decides how."
        }
      ]
    },
    {
      "id": "torch-distributed",
      "title": "torch.distributed",
      "blocks": [
        {
          "p": "<code>torch.distributed</code> is PyTorch's interface to these libraries. It has several <strong>backends</strong>: <code>nccl</code> for GPUs and <code>gloo</code> for CPUs, so the same script can be tried on a laptop. Each process first joins the group:"
        },
        {
          "code": "import os\nimport torch\nimport torch.distributed as dist\n\ndef setup(rank, world_size):\n    # Where the processes find each other. The data itself goes through NCCL.\n    os.environ[\"MASTER_ADDR\"] = \"localhost\"\n    os.environ[\"MASTER_PORT\"] = \"15623\"\n    backend = \"nccl\" if torch.cuda.is_available() else \"gloo\"\n    dist.init_process_group(backend, rank=rank, world_size=world_size)",
          "lang": "python"
        },
        {
          "p": "Then the three workhorses, on the same numbers as in the animation:"
        },
        {
          "code": "# All-reduce: overwrites its input\ndata = torch.tensor([0., 1, 2, 3], device=device) + rank\ndist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)\n# every rank: [6., 10., 14., 18.]\n\n# Reduce-scatter: world_size elements in, one out\ninput = torch.arange(world_size, dtype=torch.float32, device=device) + rank\noutput = torch.empty(1, device=device)\ndist.reduce_scatter_tensor(output=output, input=input, op=dist.ReduceOp.SUM, async_op=False)\n# ranks 0 to 3: [6.], [10.], [14.], [18.]\n\n# All-gather, starting from that output\ninput, output = output, torch.empty(world_size, device=device)\ndist.all_gather_into_tensor(output_tensor=output, input_tensor=input, async_op=False)\n# every rank: [6., 10., 14., 18.], the same as the all-reduce",
          "lang": "python"
        },
        {
          "p": "What to know before you use them:"
        },
        {
          "list": [
            "<strong><code>all_reduce</code> works in place.</strong> Clone the tensor first if you still need the old values. The other two write to a buffer that you allocate.",
            "<strong><code>async_op=True</code></strong> returns a handle right away. You can compute on other tensors in the meantime and call <code>.wait()</code> when you need the result.",
            "<strong><code>ReduceOp.AVG</code></strong> only exists on NCCL. On gloo, use <code>SUM</code> and divide by the world size.",
            "<strong><code>dist.barrier()</code></strong> makes every rank wait until all have arrived. The lecture uses it to keep the printed output in order; even so, the ranks print as 3, 1, 2, 0, because nothing orders them <em>within</em> a step."
          ]
        },
        {
          "callout": "Every rank must make the same collective calls in the same order. If one rank skips a call, the others wait for it; if a call sits inside <code>if rank == 0:</code>, rank 0 waits for everyone else. There is no error message, only a job that hangs until a timeout ends it.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "benchmarking",
      "title": "How fast is it really?",
      "blocks": [
        {
          "p": "To compare a measured speed with the numbers on the box, the lecture times one all-reduce over 4 GPUs on \\(100 \\times 1024^2\\) fp32 numbers (400&nbsp;MiB). The clock has to deal with two kinds of asynchrony: GPU kernels run behind the Python process, and the four processes run independently of one another."
        },
        {
          "code": "dist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)   # warmup\ntorch.cuda.synchronize()   # wait for my GPU\ndist.barrier()             # wait for the other processes\n\nstart = time.time()\ndist.all_reduce(tensor=data, op=dist.ReduceOp.SUM, async_op=False)\ntorch.cuda.synchronize()\ndist.barrier()\nduration = time.time() - start\n\nsize_bytes = data.element_size() * data.numel()\nsent_bytes = size_bytes * 2 * (world_size - 1)       # by all ranks together\nbandwidth = sent_bytes / (world_size * duration)     # per rank",
          "lang": "python"
        },
        {
          "p": "Even with <code>async_op=False</code>, an NCCL call only waits until the work is queued on the GPU, so without <code>synchronize()</code> you would time Python. The warmup is there because the first call also sets up the connections."
        },
        {
          "h": "Counting the bytes"
        },
        {
          "p": "Take \\(p\\) ranks and a tensor of \\(S\\) bytes on each. In the reduce-scatter half a rank keeps one of its \\(p\\) pieces and sends the other \\(p-1\\). In the all-gather half it sends its finished piece to \\(p-1\\) others. Each half is \\(\\frac{p-1}{p}S\\), so"
        },
        {
          "math": "\\text{sent per rank} = \\underbrace{\\tfrac{p-1}{p}S}_{\\text{reduce-scatter}} + \\underbrace{\\tfrac{p-1}{p}S}_{\\text{all-gather}} = 2\\,\\tfrac{p-1}{p}\\,S \\;\\approx\\; 2S"
        },
        {
          "p": "For 4 ranks and 400&nbsp;MiB that is 600&nbsp;MiB per rank. The factor 2 counts the two halves. (A comment in the script says “send + receive”, but received bytes are not counted anywhere.) A reduce-scatter by itself has only the first half. In the lecture's test its input is four times as large, 1,600&nbsp;MiB, so each rank sends \\(\\frac34 \\times 1600 = 1200\\)&nbsp;MiB."
        },
        {
          "table": {
            "head": [
              "4 GPUs",
              "Input per rank",
              "Sent per rank",
              "Time",
              "Measured"
            ],
            "rows": [
              [
                "all_reduce",
                "400 MiB",
                "600 MiB",
                "1.38–1.60 ms",
                "366–426 GiB/s"
              ],
              [
                "reduce_scatter",
                "1,600 MiB",
                "1,200 MiB",
                "2.39–2.61 ms",
                "450–490 GiB/s"
              ]
            ]
          }
        },
        {
          "callout": "The reduce-scatter moves twice the bytes in about 1.7 times the time, so the two bandwidths are close, as they should be on the same wires. The log doesn't name the GPU, but it can't be an H100: that one sends at most 450&nbsp;GB/s, and in the reduce-scatter all four ranks beat it. (The script divides by 1024³, so its 450–490 are really 483–526&nbsp;GB/s.) If it is a B200, with 900&nbsp;GB/s each way, the program gets about half of what the box says.",
          "kind": "insight"
        },
        {
          "callout": "Measure your own machine before blaming your model. An all-reduce that runs at 40&nbsp;GB/s inside a node usually means that traffic is going over PCIe instead of NVLink; <code>nvidia-smi topo -m</code> shows how the GPUs are connected.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "data-parallel-impl",
      "title": "Cut the data: DDP",
      "blocks": [
        {
          "p": "Now the second part. The model is a deep MLP: 4 layers of \\(1024 \\times 1024\\) weights with a GELU after each, on a batch of 128 rows. MLPs are where a Transformer does most of its computing, so this is a fair small stand-in. It can be cut in three directions:"
        },
        {
          "anim": "threecuts"
        },
        {
          "p": "<strong>Data parallelism</strong> cuts the batch. Each of 4 ranks has the whole model and 32 rows. The code is ordinary single-GPU training plus one loop:"
        },
        {
          "code": "params = [get_init_params(num_dim, num_dim, rank) for _ in range(num_layers)]\noptimizer = torch.optim.AdamW(params, lr=1e-3)    # every rank has its own\n\nfor step in range(num_steps):\n    optimizer.zero_grad()      # the lecture runs one step and leaves this out\n    x = data                   # this rank's 32 rows\n    for param in params:\n        x = F.gelu(x @ param)\n    loss = x.square().mean()\n    loss.backward()\n\n    # The only difference from training on one GPU\n    for param in params:\n        dist.all_reduce(tensor=param.grad, op=dist.ReduceOp.AVG, async_op=False)\n\n    optimizer.step()",
          "lang": "python"
        },
        {
          "p": "The lecture's log shows what to expect. The four <strong>losses differ</strong> (0.0115 to 0.0128), because each is computed on other rows. The <strong>parameters agree</strong> after the step on every rank, because they started equal and got the same gradient. <code>AVG</code> is right because each rank's loss is already a mean over its own rows, and the mean of four equal-sized means is the mean over the batch."
        },
        {
          "list": [
            "<strong>Traffic</strong>: 4.2M parameters are 16&nbsp;MiB of gradients, and each rank sends 1.5 times that, 24&nbsp;MiB per step. The amount doesn't depend on the batch size.",
            "<strong>Memory</strong>: nothing is saved. All four ranks hold the same weights, gradients and Adam moments, 16 bytes per parameter each."
          ]
        },
        {
          "h": "What real DDP adds"
        },
        {
          "p": "The loop above is correct but slow. PyTorch's DDP changes two things about <em>when</em> the gradients are sent:"
        },
        {
          "list": [
            "<strong>Buckets.</strong> Every all-reduce has a fixed startup cost, and a large model has hundreds of parameter tensors, many of them small. DDP packs the gradients into buckets of about 25&nbsp;MB, so it pays that cost far less often.",
            "<strong>Overlap.</strong> The loop starts sending when the backward pass has ended, so first the network idles and then the GPUs do. DDP sends each bucket as soon as it is full. The backward pass goes from the last layer to the first, so the last layers' gradients travel while the earlier layers are still computing."
          ]
        },
        {
          "callout": "The averaged gradient is the same, and most of the waiting is gone. What DDP does not fix is memory: every rank still stores everything, so adding GPUs never makes the 70B model fit. That takes sharding, with ZeRO and FSDP, which is where Lecture 8 begins.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "tensor-parallel-impl",
      "title": "Cut the width: tensor parallelism",
      "blocks": [
        {
          "p": "<strong>Tensor parallelism</strong> cuts every layer. Each rank has all 128 rows but only 256 of the 1,024 columns of each weight matrix, so it can compute 256 of the 1,024 outputs. The next layer needs all of them, which takes an all-gather:"
        },
        {
          "code": "local_num_dim = num_dim // world_size      # 1024 // 4 = 256\nparams = [get_init_params(num_dim, local_num_dim, rank) for _ in range(num_layers)]\n\nx = data                                   # 128 x 1024, on every rank\nfor layer in range(num_layers):\n    x = F.gelu(x @ params[layer])          # 128 x 256: my part of the output\n    activations = [torch.empty(batch_size, local_num_dim, device=device)\n                   for _ in range(world_size)]\n    dist.all_gather(tensor_list=activations, tensor=x, async_op=False)\n    x = torch.cat(activations, dim=1)      # 128 x 1024 again",
          "lang": "python"
        },
        {
          "p": "The GELU may run before the gather because it looks at one number at a time and each rank has <em>finished</em> numbers. If the matrix were cut by rows instead, each rank would have a partial sum of every output, and those have to be added up before the GELU."
        },
        {
          "p": "Each rank stores a quarter of the parameters. In exchange it sends \\(3 \\times 128\\)&nbsp;KiB in every layer, 1.5&nbsp;MiB for the forward pass. That is far less than the 24&nbsp;MiB of data parallelism here, but it comes in 4 stops where nobody can go on, and it grows with the batch. So tensor parallelism wants the fastest links there are, and usually stays inside one NVLink domain."
        },
        {
          "h": "The backward pass"
        },
        {
          "p": "The lecture leaves it as homework. The interesting part is the all-gather. Going forward, every rank received a copy of rank \\(r\\)'s activations, so going backward every rank has a contribution to their gradient. Rank \\(r\\) needs the sum of those contributions, for its own 256 columns only. A sum of which each rank keeps its slice is a <strong>reduce-scatter</strong>. The two operations are each other's backward pass."
        },
        {
          "callout": "The script shows the communication, but its output is not that of the unsharded model. <code>get_init_params</code> resets the random seed on every call, so all four ranks create the <em>same</em> 256 columns, and it scales them for 256 outputs instead of 1,024. To test your own version, create the full matrix once and give each rank its slice; the result should then match the single-GPU model.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "pipeline-fsdp",
      "title": "Cut the depth, and what is missing",
      "blocks": [
        {
          "p": "<strong>Pipeline parallelism</strong> cuts between layers. The lecture uses 2 ranks with 2 layers each. Only neighbors talk, so this needs no collective, only <code>send</code> and <code>recv</code>:"
        },
        {
          "code": "micro_batch_size = batch_size // num_micro_batches      # 128 // 4 = 32\nif rank == 0:\n    micro_batches = data.chunk(chunks=num_micro_batches, dim=0)\nelse:                                                   # buffers to receive into\n    micro_batches = [torch.empty(micro_batch_size, num_dim, device=device)\n                     for _ in range(num_micro_batches)]\n\nfor x in micro_batches:\n    if rank > 0:\n        dist.recv(tensor=x, src=rank - 1)\n    for param in local_params:                          # this rank's 2 layers\n        x = F.gelu(x @ param)\n    if rank + 1 < world_size:\n        dist.send(tensor=x, dst=rank + 1)",
          "lang": "python"
        },
        {
          "p": "With one big batch, rank 1 would sit idle until rank 0 is done, and then the other way round. Cutting the batch into 4 <strong>microbatches</strong> lets rank 1 start on the first while rank 0 works on the second. Some idle time stays at the start and the end, the <strong>bubble</strong>; Lecture 8 works out how large it is. The traffic is small: \\(128 \\times 1024\\) fp32 numbers per boundary, 512&nbsp;KiB, whatever the number of layers. That is why the pipeline is the cut that can live with slower links between nodes."
        },
        {
          "h": "The three cuts side by side"
        },
        {
          "table": {
            "head": [
              "",
              "Data",
              "Width (tensor)",
              "Depth (pipeline)"
            ],
            "rows": [
              [
                "Each rank holds",
                "the whole model, 1/p of the batch",
                "1/p of every layer, the whole batch",
                "some of the layers, the whole batch in turn"
              ],
              [
                "What it sends",
                "gradients, once per step",
                "activations, in every layer",
                "activations, to the next rank"
              ],
              [
                "Call",
                "all_reduce",
                "all_gather",
                "send, recv"
              ],
              [
                "Traffic grows with",
                "parameters",
                "batch × width × layers",
                "batch × width"
              ],
              [
                "Main problem",
                "memory: everything is replicated",
                "every layer waits",
                "idle ranks"
              ]
            ]
          }
        },
        {
          "p": "For a full-size model, the same comparison looks like this:"
        },
        {
          "chart": "traffic"
        },
        {
          "h": "What this code leaves out"
        },
        {
          "list": [
            "<strong>Overlap.</strong> Every call here blocks. Real implementations communicate during the computation, as DDP does with its buckets, and most of their complexity is the bookkeeping for that.",
            "<strong>Sharded data parallelism.</strong> FSDP cuts the batch <em>and</em> spreads the parameters: all-gather a layer's weights just before it runs, free them, and reduce-scatter the gradients. Same primitives, much less memory.",
            "<strong>The rest of the Transformer.</strong> Attention can be cut too, along the sequence as well, and MoE layers by expert. Large runs combine several cuts.",
            "<strong>Letting a compiler do it.</strong> In JAX you define the model and say how each array is sharded, and the compiler inserts the communication. PyTorch shows you more of the machinery, which is why this course uses it."
          ]
        },
        {
          "callout": "Whenever something is needed twice, there are three choices: <strong>recompute</strong> it, <strong>keep</strong> it in memory, or keep it in <strong>another GPU's memory</strong> and communicate. Hardware gets faster, but models grow with it, so the choice doesn't go away.",
          "kind": "insight"
        }
      ]
    }
  ],
  "takeaways": [
    "All ranks run the same program; the rank decides which part of the data or the model is theirs. Every rank must make the same collective calls in the same order, or the job hangs.",
    "All-reduce = reduce-scatter + all-gather. Per rank it sends \\(2\\frac{p-1}{p}\\) times the tensor; each half sends \\(\\frac{p-1}{p}\\). All-to-all transposes, and routes tokens to experts.",
    "On a B200 node, HBM has 8&nbsp;TB/s, NVLink 0.9&nbsp;TB/s each way, and one 400&nbsp;Gb/s port 0.05&nbsp;TB/s: leaving the node costs a factor of 18. Traffic that blocks every layer belongs inside the NVLink domain (8 GPUs, or 72 in an NVL72). RDMA keeps the CPU out of the path between nodes.",
    "Time collectives with a warmup, then <code>torch.cuda.synchronize()</code> and <code>dist.barrier()</code> before and after. The lecture measured 366–426&nbsp;GiB/s for all-reduce and 450–490 for reduce-scatter on 4 GPUs.",
    "Data parallelism adds one loop, an all-reduce of each gradient with <code>AVG</code>. Real DDP sends buckets of about 25&nbsp;MB while the backward pass is still running. It saves time but no memory.",
    "Tensor parallelism all-gathers activations in every layer and needs the fastest links. Pipeline parallelism sends activations only between neighbors and can use slower ones, but has to fight idle time."
  ],
  "references": [
    {
      "label": "CS336 Lecture 7 code: lecture_07.py (Percy Liang)",
      "url": "https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_07.py"
    },
    {
      "label": "Output of the lecture's 4-GPU run",
      "url": "https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/var/traces/lecture_07_stdout.txt"
    },
    {
      "label": "PyTorch torch.distributed documentation",
      "url": "https://pytorch.org/docs/stable/distributed.html"
    },
    {
      "label": "NCCL tests: how to reason about collective performance",
      "url": "https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md"
    },
    {
      "label": "stas00: all_reduce bandwidth benchmark",
      "url": "https://github.com/stas00/ml-engineering/blob/master/network/benchmarks/all_reduce_bench.py"
    },
    {
      "label": "NVIDIA DGX B200 user guide (NVLink, HBM and network figures)",
      "url": "https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html"
    },
    {
      "label": "Llama 3 team 2024: The Llama 3 Herd of Models (RoCE network, Section 3.3)",
      "url": "https://arxiv.org/abs/2407.21783"
    },
    {
      "label": "Li et al. 2020: PyTorch Distributed (DDP, gradient bucketing)",
      "url": "https://arxiv.org/abs/2006.15704"
    },
    {
      "label": "Zhao et al. 2023: PyTorch FSDP",
      "url": "https://arxiv.org/abs/2304.11277"
    },
    {
      "label": "Levanter: sharded training in JAX",
      "url": "https://crfm.stanford.edu/2023/06/16/levanter-1_0-release.html"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Setup",
      "q": "A job runs one process per GPU on two nodes with 8 GPUs each, in a single process group. What are the world size and the highest rank?",
      "options": [
        "16 and 15",
        "16 and 7",
        "8 and 7",
        "2 and 15"
      ],
      "answer": 0,
      "explain": "World size counts all processes in the group, and ranks run from 0 to \\(n-1\\). The 0–7 numbering that restarts on each node is the <em>local</em> rank."
    },
    {
      "id": 2,
      "section": "Collectives",
      "q": "Four ranks each store a quarter of a weight matrix, and each needs the whole matrix for a forward pass. Which collective does that?",
      "options": [
        "scatter",
        "broadcast",
        "all-to-all",
        "all-gather"
      ],
      "answer": 3,
      "explain": "Every rank has a piece and every rank needs the full set. A broadcast or a scatter starts from one rank that already has everything, and an all-to-all gives each rank different pieces."
    },
    {
      "id": 3,
      "section": "Collectives",
      "q": "Rank \\(r\\) of 4 holds <code>[0,1,2,3] + r</code> and calls a reduce-scatter with <code>SUM</code>. What does rank 1 receive?",
      "options": [
        "[2]",
        "[10]",
        "[6]",
        "[6, 10, 14, 18]"
      ],
      "answer": 1,
      "explain": "The elementwise sum is [6, 10, 14, 18] and rank 1 keeps slice 1. [2] is its own slice before the reduction, and the full vector is what an all-reduce returns."
    },
    {
      "id": 4,
      "section": "Collectives",
      "q": "Four ranks hold [0,1,2,3], [4,5,6,7], [8,9,10,11] and [12,13,14,15]. What does rank 1 hold after an all-to-all with equal pieces?",
      "options": [
        "[4, 5, 6, 7]",
        "[24, 28, 32, 36]",
        "[1, 5, 9, 13]",
        "[0, 4, 8, 12]"
      ],
      "answer": 2,
      "explain": "Rank 1 gets the piece in slot 1 from every rank: a transpose. [0, 4, 8, 12] is what rank 0 gets, and [24, 28, 32, 36] is the sum, which an all-reduce would give."
    },
    {
      "id": 5,
      "section": "Hardware",
      "q": "A GPU sends a tensor over one 400&nbsp;Gb/s InfiniBand port instead of over NVLink 5.0 at 900&nbsp;GB/s each way. Ignoring latency, how much longer does it take?",
      "options": [
        "about 2.3&times;",
        "about 4.5&times;",
        "about 144&times;",
        "about 18&times;"
      ],
      "answer": 3,
      "explain": "400 <em>gigabits</em> per second is 50 gigabytes per second, and \\(900/50 = 18\\). Dividing 900 by 400 (2.3) mixes bytes and bits."
    },
    {
      "id": 6,
      "section": "Hardware",
      "q": "What does RDMA remove from the path of a message between GPUs in different nodes?",
      "options": [
        "the network card at each end",
        "the CPU's copies and packet handling",
        "the switches between the two nodes",
        "the PCIe link from GPU to network card"
      ],
      "answer": 1,
      "explain": "With RDMA the network card reads and writes GPU memory directly. With ordinary Ethernet the CPU copies the data to a kernel buffer, builds TCP packets and copies those to the card. The data still crosses PCIe, both network cards and the switches."
    },
    {
      "id": 7,
      "section": "torch.distributed",
      "q": "Rank \\(r\\) of 4 holds <code>t = [0,1,2,3] + r</code>, runs <code>old = t</code>, then calls <code>dist.all_reduce(t, op=SUM)</code>. What is <code>old</code> on rank 2 afterwards?",
      "options": [
        "[2, 3, 4, 5]",
        "[3, 4, 5, 6]",
        "[6, 10, 14, 18]",
        "[8, 12, 16, 20]"
      ],
      "answer": 2,
      "explain": "<code>all_reduce</code> overwrites its input, and <code>old</code> is a second name for the same tensor. To keep [2, 3, 4, 5] you need <code>t.clone()</code>."
    },
    {
      "id": 8,
      "section": "torch.distributed",
      "q": "To save time, someone writes <code>if rank == 0: dist.all_reduce(loss)</code>, because only rank 0 logs the loss. What happens?",
      "options": [
        "Rank 0 hangs, waiting for the others.",
        "Rank 0 gets back its own loss value.",
        "Rank 0 logs the sum of all losses.",
        "All ranks stop with an error."
      ],
      "answer": 0,
      "explain": "A collective needs every rank in the group. The others never make the call, so rank 0 waits for partners that don't come, or gets matched with a later collective of theirs. With NCCL the hang shows up when rank 0 reads the result. All ranks must call it; only the printing belongs inside the <code>if</code>."
    },
    {
      "id": 9,
      "section": "torch.distributed",
      "q": "What does <code>async_op=True</code> let a rank do that <code>async_op=False</code> does not?",
      "options": [
        "issue its collectives in a different order from the other ranks",
        "read the reduced tensor before calling <code>.wait()</code> on it",
        "compute on other tensors while the transfer is in flight",
        "skip a collective while its own data is not ready"
      ],
      "answer": 2,
      "explain": "The call returns a handle at once, so communication and computing can overlap until <code>.wait()</code>. Every rank must still issue the same collectives in the same order, and the output is undefined until the wait."
    },
    {
      "id": 10,
      "section": "Benchmarking",
      "q": "Four ranks all-reduce a 400&nbsp;MB tensor in 2&nbsp;ms. What per-rank bandwidth does the lecture's formula report?",
      "options": [
        "150 GB/s",
        "200 GB/s",
        "1,200 GB/s",
        "300 GB/s"
      ],
      "answer": 3,
      "explain": "The ranks together send \\(2 \\cdot 3 \\cdot 400\\) MB = 2.4&nbsp;GB, and dividing by \\(4 \\times 2\\) ms gives 300&nbsp;GB/s. Without the division by the world size you get 1,200, the total over all ranks."
    },
    {
      "id": 11,
      "section": "Benchmarking",
      "q": "In the lecture's benchmark the reduce-scatter took 2.4–2.6&nbsp;ms and the all-reduce 1.4–1.6&nbsp;ms, although a reduce-scatter is only half of an all-reduce. Why?",
      "options": [
        "Its input was 4&times; as large, so each rank sent twice the bytes.",
        "Its output was sharded, so each rank had to wait for its own slice.",
        "Its additions ran on the CPU, so the data had to cross PCIe twice.",
        "Its bandwidth was lower, so the same bytes needed twice the time."
      ],
      "answer": 0,
      "explain": "The all-reduce had 400&nbsp;MiB per rank and sent 600. The reduce-scatter had 1,600&nbsp;MiB per rank and sent 1,200. Its measured bandwidth was in fact a little higher."
    },
    {
      "id": 12,
      "section": "Data parallel",
      "q": "In the lecture's data-parallel run, what do the four ranks print after one step?",
      "options": [
        "the same losses and different parameters",
        "different losses and the same parameters",
        "the same losses and the same parameters",
        "different losses and different parameters"
      ],
      "answer": 1,
      "explain": "Each rank computes the loss on its own 32 rows, and only the gradients are averaged. The ranks start with equal parameters and apply equal gradients, so the parameters stay equal."
    },
    {
      "id": 13,
      "section": "Data parallel",
      "q": "An SGD run on 8 GPUs uses a mean loss on each rank. Someone changes the gradient all-reduce from <code>AVG</code> to <code>SUM</code>. What is the new run equivalent to?",
      "options": [
        "8&times; the batch size",
        "8&times; the learning rate",
        "1/8 of the learning rate",
        "\\(\\sqrt{8}\\)&times; the learning rate"
      ],
      "answer": 1,
      "explain": "The sum of eight per-rank means is 8 times the mean over the full batch. The batch itself has not changed. AdamW would hide most of this, because it divides by the gradient's own scale."
    },
    {
      "id": 14,
      "section": "Tensor parallel",
      "q": "In the tensor-parallel MLP (batch 128, width 1024, 4 ranks), what is the shape of <code>x</code> after the local matmul, and after the gather and concatenation?",
      "options": [
        "128&times;256, then 128&times;1024",
        "128&times;256, then 512&times;256",
        "128&times;1024, then 128&times;4096",
        "32&times;1024, then 128&times;1024"
      ],
      "answer": 0,
      "explain": "Each rank has a 1024&times;256 slice of the weights, so it produces 256 of the 1,024 outputs for the whole batch, and concatenating along <code>dim=1</code> restores the width. Splitting the batch into 32 rows is data parallelism."
    },
    {
      "id": 15,
      "section": "Tensor parallel",
      "q": "The forward pass all-gathers the activations of a layer. What does the backward pass need at the same place?",
      "options": [
        "a broadcast of the gradient from rank 0",
        "an all-gather of each rank's gradient",
        "a reduce-scatter of the gradient",
        "no communication, only a local slice"
      ],
      "answer": 2,
      "explain": "Every rank used the gathered activations, so each has one term of their gradient. Rank \\(r\\) needs the sum of all terms for its own columns. Taking the local slice would drop the other ranks' terms."
    },
    {
      "id": 16,
      "section": "Pipeline",
      "q": "The batch size doubles and the model stays the same. How does the traffic per step change for the three cuts?",
      "options": [
        "It doubles for data, and stays for tensor and pipeline.",
        "It doubles for all three, since each sends activations.",
        "It stays for data and pipeline, and doubles for tensor.",
        "It stays for data, and doubles for tensor and pipeline."
      ],
      "answer": 3,
      "explain": "Data parallelism sends gradients, which have the size of the parameters. The other two send activations, one row per example."
    }
  ]
});
