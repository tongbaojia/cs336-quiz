/* CS336 Companion lecture data (math: \(..\)/\[..\]; $ is literal). */
registerLecture({
  "id": 17,
  "estMinutes": 23,
  "topics": [
    "CLIP",
    "SigLIP",
    "LLaVA",
    "Qwen-VL",
    "Chameleon"
  ],
  "overview": "A language model reads tokens, so teaching it to see means turning pictures into tokens. Lecture 17 follows that idea from <strong>ViT</strong> patches and the contrastive encoders <strong>CLIP</strong> and <strong>SigLIP</strong> to the recipe behind most open models, <strong>encoder + projector + language model</strong> (LLaVA, Qwen-VL), and then to <strong>Chameleon</strong>, which makes images discrete so that one model can also draw them. Throughout, the same bill comes due: detail costs tokens.",
  "sections": [
    {
      "id": "everything-a-token",
      "title": "Everything becomes a token",
      "blocks": [
        {
          "p": "Every model so far has been text in, text out. The long-term goal is an <strong>omni model</strong>: any mix of text, images, audio and video in (<em>understanding</em>), any mix out (<em>generation</em>). The transformer stays, because it scales and because the text model already exists. A transformer takes a sequence of vectors, so the work is in turning a picture into a sequence whose elements each mean something."
        },
        {
          "p": "Text needed that step too: Lecture 1 spent its time on BPE because bytes are too small a unit. For a 336×336 RGB image the choices look like this:"
        },
        {
          "table": {
            "head": [
              "Unit",
              "Sequence length",
              "What one element says"
            ],
            "rows": [
              [
                "pixel",
                "112,896",
                "a color, almost nothing on its own"
              ],
              [
                "14×14 patch",
                "576",
                "an edge, an eye, part of a letter"
              ],
              [
                "whole image",
                "1",
                "“a dog on a beach”, with the details gone"
              ]
            ]
          }
        },
        {
          "p": "Patches are the usual compromise. After that there is one more choice, and it splits the lecture in two."
        },
        {
          "table": {
            "head": [
              "",
              "Discrete token",
              "Continuous token"
            ],
            "rows": [
              [
                "What it is",
                "an id from a fixed vocabulary",
                "a vector straight out of an encoder"
              ],
              [
                "Into the model",
                "look up its embedding",
                "project it to the model's width"
              ],
              [
                "Out of the model",
                "softmax over the vocabulary, as with text",
                "needs another kind of output, such as diffusion"
              ],
              [
                "Loses",
                "whatever the vocabulary can't express",
                "whatever the encoder wasn't trained to keep"
              ],
              [
                "Used by",
                "Chameleon (last section)",
                "LLaVA, Qwen-VL and most current models"
              ]
            ]
          }
        },
        {
          "callout": "Two questions organize the field: how do images get <em>in</em>, and how do they get <em>out</em>? Most of the lecture, and most open models, answer only the first. LLaVA and Qwen-VL read images and write text.",
          "kind": "key"
        }
      ]
    },
    {
      "id": "vit",
      "title": "ViT: a picture is a sequence of patches",
      "blocks": [
        {
          "p": "The <strong>Vision Transformer</strong> (Dosovitskiy et al. 2020) does the obvious thing. Cut the image into squares of \\(P\\times P\\) pixels, flatten each into a vector of \\(3P^2\\) numbers, multiply by one learned matrix, add a position embedding, and run a standard transformer encoder. There are no convolutions beyond the cut itself and no causal mask: every patch attends to every other."
        },
        {
          "math": "N \\;=\\; \\frac{H}{P}\\cdot\\frac{W}{P}, \\qquad z_i \\;=\\; E\\,x_i + e^{\\mathrm{pos}}_i, \\quad x_i\\in\\mathbb{R}^{3P^2},\\; E\\in\\mathbb{R}^{d\\times 3P^2}"
        },
        {
          "anim": "patchtokens"
        },
        {
          "table": {
            "head": [
              "Encoder",
              "Input",
              "Patches",
              "Tokens"
            ],
            "rows": [
              [
                "ViT-B/16",
                "224×224",
                "14×14",
                "196"
              ],
              [
                "ViT-L/14",
                "224×224",
                "16×16",
                "256"
              ],
              [
                "CLIP ViT-L/14@336px",
                "336×336",
                "24×24",
                "576"
              ],
              [
                "SigLIP SO400M/14",
                "384×384",
                "27×27",
                "729"
              ]
            ]
          }
        },
        {
          "p": "The number after the slash is the patch size, so a <em>smaller</em> number means more tokens. Halving \\(P\\) gives 4× the tokens and 16× the attention pairs. Doubling the image side does the same."
        },
        {
          "h": "Two details that carry over"
        },
        {
          "list": [
            "<strong>Positions barely needed to be 2D.</strong> In ViT's ablation (ImageNet 5-shot, B/16) learned 1D positions score 64.2%, 2D positions 64.0% and no positions 61.4%. With 196 fixed slots the model can learn the layout itself. That stops working once image sizes vary, which is why 2D comes back later in this lecture.",
            "<strong>Raising the resolution means more tokens.</strong> Keep \\(P\\), feed a bigger image and interpolate the position embeddings. CLIP's best model trained at 224 and then ran one more epoch at 336, going from 256 to 576 tokens."
          ]
        },
        {
          "callout": "Cutting and projecting doesn't have to throw anything away. A 336×336×3 image is 338,688 numbers, and 576 tokens of width 1,024 are 589,824. The detail is lost later, when the encoder is trained on a goal that doesn't need it. So the training goal decides what a vision-language model can see.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "clip",
      "title": "CLIP: let captions be the labels",
      "blocks": [
        {
          "p": "Vision models used to learn from labeled sets like ImageNet: 1.28M images, 1,000 classes. <strong>CLIP</strong> (Radford et al. 2021) asked whether noisy (image, caption) pairs from the web could replace the labels. It searched for 500K queries, kept up to 20K pairs for each, and ended with 400M pairs. The set was never released; OpenCLIP later reproduced the recipe on the public LAION-5B, which was itself filtered with CLIP."
        },
        {
          "h": "The game"
        },
        {
          "p": "Take a batch of \\(N\\) pairs. Encode every image and every caption into one shared space and normalize them to unit length, so that \\(v_i^\\top t_j\\) is a cosine similarity. For each image, pick its caption out of all \\(N\\). For each caption, pick its image out of all \\(N\\). That is \\(2N\\) classification problems from one \\(N\\times N\\) matrix:"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{CLIP}} = -\\frac{1}{2N}\\sum_{i=1}^{N}\\left[\\log\\frac{e^{v_i^\\top t_i/\\tau}}{\\sum_j e^{v_i^\\top t_j/\\tau}} + \\log\\frac{e^{v_i^\\top t_i/\\tau}}{\\sum_j e^{v_j^\\top t_i/\\tau}}\\right]"
        },
        {
          "code": "v = normalize(image_encoder(images))         # [N, d]\nt = normalize(text_encoder(captions))        # [N, d]\nlogits = v @ t.T / tau                       # [N, N], tau is learned, starts at 0.07\nlabels = arange(N)                           # the match is on the diagonal\nloss = (cross_entropy(logits, labels)        # each image picks a caption\n      + cross_entropy(logits.T, labels)) / 2 # each caption picks an image",
          "lang": "python"
        },
        {
          "p": "CLIP uses \\(N=32{,}768\\). Guessing scores \\(\\ln 32{,}768 \\approx 10.4\\) nats, and a big batch makes the game hard, because among 32K captions there will be other dogs. Two captions that fit the same image are label noise, which training tolerates because true pairs still win on average."
        },
        {
          "h": "Why it works"
        },
        {
          "list": [
            "<strong>Ranking is easier than writing.</strong> OpenAI first trained the model to <em>generate</em> the caption. Predicting only its bag of words learned 3× faster, and swapping prediction for the contrastive goal gave another 4×. The exact wording of a caption is mostly noise, so predicting it wastes compute.",
            "<strong>Text brings meaning.</strong> Image-only contrastive methods (SimCLR) match two crops of one photo. No crop or color shift turns a beagle into a poodle, but the word “dog” covers both.",
            "<strong>Classes become sentences.</strong> To classify, embed “a photo of a {label}” for each label and take the closest. CLIP reaches 76.2% on ImageNet this way, level with the original ResNet-50, without using any of its 1.28M labeled images."
          ]
        },
        {
          "h": "What it gives up"
        },
        {
          "p": "CLIP keeps what helps to match a caption. Captions rarely say how many chairs there are, what the small print reads or what is left of what, so those details are free to vanish. Preprocessing hurts too: scale the short side to 336 and crop the center. A 3:2 photo loses a third of its area, and a page of text becomes unreadable."
        },
        {
          "callout": "The softmax ties the loss to the batch. Every row and column needs all \\(N\\) similarities before a single probability exists, so the loss doesn't split cleanly across devices, and a different \\(N\\) is a different task. Small batches make a poor CLIP.",
          "kind": "pitfall"
        }
      ]
    },
    {
      "id": "siglip",
      "title": "SigLIP: one yes-or-no question per pair",
      "blocks": [
        {
          "p": "<strong>SigLIP</strong> (Zhai et al. 2023) keeps the two encoders and changes the loss. Each cell of the matrix becomes its own binary question, “do these two belong together?”, with label \\(z_{ij}=+1\\) on the diagonal and \\(-1\\) elsewhere:"
        },
        {
          "math": "\\mathcal{L}_{\\mathrm{SigLIP}} = -\\frac{1}{N}\\sum_{i=1}^{N}\\sum_{j=1}^{N}\\log\\sigma\\!\\left(z_{ij}\\,(a\\,v_i^\\top t_j + b)\\right)"
        },
        {
          "anim": "contrast"
        },
        {
          "h": "Why there is a bias"
        },
        {
          "p": "Of \\(N^2\\) questions only \\(N\\) have the answer yes. At \\(N=32{,}768\\) that is one in 32,768, so an untrained model with \\(b=0\\) starts with a loss of \\(N\\ln 2\\approx 22{,}700\\) per image, nearly all of it from negatives, and spends its first steps learning to say no. SigLIP starts at \\(a=10,\\ b=-10\\), which already says no to everything:"
        },
        {
          "table": {
            "head": [
              "At similarity 0",
              "Positives, per image",
              "Negatives, per image",
              "Total"
            ],
            "rows": [
              [
                "\\(b=0\\)",
                "\\(\\ln 2 = 0.69\\)",
                "\\(32{,}767\\times 0.69 \\approx 22{,}712\\)",
                "\\(\\approx 22{,}713\\)"
              ],
              [
                "\\(b=-10\\)",
                "\\(\\ln(1+e^{10}) = 10.0\\)",
                "\\(32{,}767\\times 4.5\\times10^{-5} \\approx 1.5\\)",
                "\\(\\approx 11.5\\)"
              ]
            ]
          }
        },
        {
          "h": "What the change buys"
        },
        {
          "list": [
            "<strong>It splits across devices.</strong> The loss is a plain sum over cells. Each device holds its own images, computes one block of the matrix, passes its block of captions to its neighbor and repeats until every block is done. It is the ring from Lecture 8, and no device ever holds the full matrix.",
            "<strong>The batch size is free.</strong> A smaller batch asks fewer questions of the same kind. SigLIP beats the softmax clearly below 16K. The authors went up to 1M and found that <strong>32K is enough</strong>, much like the critical batch size of Lecture 9.",
            "<strong>It is cheap.</strong> A B/16 model reaches 73.4% zero-shot on ImageNet in 5 days on 32 TPUv4 chips. The paper puts CLIP at about 10 days on 256 TPUv3 cores."
          ]
        },
        {
          "p": "The data changed as well: WebLI has 10 billion web images with alt-text in over 100 languages. Its builders trained on only the best-matching 10%, and SigLIP's main models use the English pairs. SigLIP 2 keeps the sigmoid loss and adds captioning and self-distillation goals, which make the vectors of single patches more useful. The two are now the usual eyes of an open vision-language model, including LLaVA-OneVision and Qwen3-VL below."
        },
        {
          "callout": "Both losses train the same thing: an encoder that maps an image to its meaning. For a language model we skip the pooled vector and take the <strong>grid of patch vectors</strong> from the last layers, which still knows what is where.",
          "kind": "note"
        }
      ]
    },
    {
      "id": "vlm-recipe",
      "title": "LLaVA: encoder, projector, language model",
      "blocks": [
        {
          "p": "A good vision encoder and a good language model already exist, and training one model on both from scratch would pay for that knowledge twice. <strong>LLaVA</strong> (Liu et al. 2023) reuses them: it takes a pretrained encoder (CLIP ViT-L/14) and a pretrained language model (Vicuna, a LLaMA tuned on ShareGPT chats) and connects them with one matrix, the <strong>projector</strong>. This is called <strong>late fusion</strong>, and nearly all open vision-language models (VLMs) still follow it."
        },
        {
          "math": "\\underbrace{X_{\\mathrm{image}}}_{336\\times336\\times3}\\;\\xrightarrow{\\ \\text{ViT}\\ }\\;\\underbrace{H}_{576\\times1024}\\;\\xrightarrow{\\ W\\ }\\;\\underbrace{HW}_{576\\times4096}\\;\\xrightarrow{\\ \\text{joined with text embeddings}\\ }\\;\\text{LM}"
        },
        {
          "code": "img = vision_encoder(image)            # [576, 1024]  one vector per patch\nimg = projector(img)                   # [576, 4096]  the language model's width\ntxt = lm.embed(tokens)                 # [T, 4096]\nx   = concat([txt[:k], img, txt[k:]])  # the image sits where <image> stood in the prompt\nlogits = lm(x)                         # loss only on the assistant's text",
          "lang": "python"
        },
        {
          "p": "The projected vectors match no word in the vocabulary, and they don't need to. The language model only has to find them useful. (The original LLaVA ran at 224; the numbers here are LLaVA-1.5's, at 336.)"
        },
        {
          "h": "Training: align first, then tune"
        },
        {
          "table": {
            "head": [
              "Stage",
              "Trains",
              "Frozen",
              "Data"
            ],
            "rows": [
              [
                "1. Alignment",
                "the projector \\(W\\)",
                "encoder, LM",
                "595K image-caption pairs"
              ],
              [
                "2. Instruction tuning",
                "\\(W\\) and the LM",
                "encoder",
                "158K generated conversations"
              ]
            ]
          }
        },
        {
          "p": "A fresh projector outputs noise. Trained together from step one, its noise would send large, useless gradients into a language model that already works. So the projector first learns to speak to a fixed listener. This only makes sense because the listener was pretrained: with a random LM there would be nothing to align to."
        },
        {
          "h": "Data from a model that never saw the images"
        },
        {
          "p": "COCO images come with human captions and object boxes. LLaVA's authors pasted those as text into a <em>text-only</em> GPT-4 and asked for a conversation about the scene, a detailed description, or a question that needs reasoning. That gave 58K, 23K and 77K examples. The famous demo is a man ironing clothes on the back of a taxi: asked what is unusual, LLaVA explains why this is an odd place to iron."
        },
        {
          "h": "Kinds of projector"
        },
        {
          "table": {
            "head": [
              "Connector",
              "Example",
              "Visual tokens",
              "Trade-off"
            ],
            "rows": [
              [
                "Linear or 2-layer MLP",
                "LLaVA, LLaVA-1.5",
                "one per patch: 576",
                "simple, keeps layout, long sequences"
              ],
              [
                "Learned queries with cross-attention",
                "Flamingo, BLIP-2, Qwen-VL",
                "fixed: 64, 32, 256",
                "short sequences, detail squeezed out"
              ],
              [
                "Merge 2×2, then MLP",
                "Qwen2-VL, Qwen3-VL",
                "patches ÷ 4",
                "keeps layout, follows image size"
              ],
              [
                "Add into several LM layers",
                "DeepStack in Qwen3-VL",
                "none extra",
                "early and late features both arrive"
              ]
            ]
          }
        },
        {
          "p": "The field moved from clever connectors to plain ones. LLaVA-1.5 beat models with elaborate resamplers by swapping the matrix for a 2-layer MLP, raising the resolution to 336 and adding task data."
        },
        {
          "callout": "Look at where the parameters are. In LLaVA-OneVision 72B the projector has 72M, the vision encoder about 0.4B and the language model 72.7B. Seeing patches is a local job. Knowing that taxis don't usually come with an ironing board is the language model's.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "resolution",
      "title": "Resolution is paid for in tokens",
      "blocks": [
        {
          "p": "At 336×336 a page of text is a blur, and a J looks like an I. More pixels fix that, and more pixels mean more tokens. The field went through three answers, each fixing a problem of the one before:"
        },
        {
          "list": [
            "<strong>Fixed budget.</strong> CLIP shrinks the image and keeps the center 336×336. Qwen-VL squeezes it into 448×448 (1,024 patches) and summarizes those into 256 learned queries. Every image costs the same, but edges are cut off or shapes distorted, and small print blurs.",
            "<strong>Tiles (AnyRes).</strong> LLaVA-NeXT and LLaVA-OneVision keep an encoder that was trained at one size, for OneVision 384×384. They cut a large image into crops of that size, encode each one separately and add a shrunken overview, so the model also sees the whole layout. Small print survives. But every crop costs another 729 tokens, and a border can run through a word. OneVision allows up to 36 crops; beyond nine it shrinks the feature grids, so the total stays at 7,290 tokens.",
            "<strong>Native size, then merge.</strong> Qwen2-VL gives the encoder 2D rotary positions, which work for any height and width, so it reads the whole image with its shape intact. An MLP then merges each 2×2 group of patches into one token. That is 28×28 pixels per token, or 32×32 in Qwen3-VL, where \\(P=16\\). The count follows the image size smoothly. The price is an encoder trained for variable sizes and batches of unequal length."
          ]
        },
        {
          "anim": "tiling"
        },
        {
          "math": "N_{\\mathrm{AnyRes}} = 729\\,(1 + \\text{crops}), \\qquad N_{\\mathrm{native}} = \\frac{H}{P m}\\cdot\\frac{W}{P m} + 2 \\quad (m=2)"
        },
        {
          "p": "The Qwen2-VL paper's example is a 224×224 image with \\(P=14\\): 16×16 = 256 patches, merged to 64, plus a start and an end marker, <strong>66 tokens</strong>."
        },
        {
          "chart": "visiontokens"
        },
        {
          "h": "Is the detail worth it?"
        },
        {
          "p": "Qwen2-VL-7B was tested with every image forced to a fixed number of tokens, and then at each image's own size:"
        },
        {
          "table": {
            "head": [
              "Tokens per image",
              "InfoVQA (dense graphics)",
              "OCRBench",
              "MMMU (reasoning)"
            ],
            "rows": [
              [
                "64",
                "28.9",
                "572",
                "53.3"
              ],
              [
                "576",
                "65.7",
                "828",
                "52.8"
              ],
              [
                "1,600",
                "75.0",
                "824",
                "52.9"
              ],
              [
                "3,136",
                "77.3",
                "786",
                "53.4"
              ],
              [
                "native, 1,924 on average",
                "75.9",
                "866",
                "53.4"
              ]
            ]
          }
        },
        {
          "p": "Reading needs tokens. Reasoning about a diagram barely does. And blowing small images up can hurt, as OCRBench shows at 3,136."
        },
        {
          "h": "What it costs"
        },
        {
          "p": "Image tokens are ordinary context: they fill the window and sit in the KV cache (Lecture 10). Qwen3-VL-8B has 36 layers with 8 KV heads of 128 dimensions, so each token takes \\(2\\times36\\times8\\times128\\times2 = 147{,}456\\) bytes in bf16. A 1024×1024 image is 1,024 tokens, or <strong>151 MB</strong>. The same number of text tokens would be about a page and a half."
        },
        {
          "h": "Video: spend the same budget differently"
        },
        {
          "p": "A video is a pile of images that mostly repeat each other. OneVision keeps the totals close, so no input type dominates training:"
        },
        {
          "table": {
            "head": [
              "Input",
              "Tokens each",
              "Maximum"
            ],
            "rows": [
              [
                "One image",
                "729 per view",
                "(1 + 9) × 729 = 7,290"
              ],
              [
                "Several images",
                "729 per image",
                "12 × 729 = 8,748"
              ],
              [
                "Video",
                "196 per frame",
                "32 × 196 = 6,272"
              ]
            ]
          }
        },
        {
          "p": "Qwen2-VL samples 2 frames per second, fuses each pair of frames into one grid, and caps a video at 16,384 tokens. One minute leaves 273 tokens per second of video, roughly a 460×460 picture. Ten minutes leave 27, roughly 145×145."
        },
        {
          "callout": "OneVision's other lesson is about data, as in Lecture 14. Its middle stage adds 4M “high-quality knowledge” examples, 99.8% of them synthetic, mostly new captions by an earlier LLaVA. Training goes from easy to hard, and the authors report that skills transfer: chart reading learned on single images works across several images, and following a circle drawn on a photo works in video.",
          "kind": "connection"
        }
      ]
    },
    {
      "id": "qwen-vl",
      "title": "From Qwen-VL to Qwen3-VL",
      "blocks": [
        {
          "p": "Three generations of one family show what changed while the template stayed the same."
        },
        {
          "table": {
            "head": [
              "",
              "Qwen-VL (2023)",
              "Qwen2-VL (2024)",
              "Qwen3-VL (2025)"
            ],
            "rows": [
              [
                "Encoder",
                "OpenCLIP ViT-bigG, 1.9B",
                "ViT from DFN, 675M",
                "SigLIP 2 SO400M"
              ],
              [
                "Connector",
                "cross-attention, 256 queries",
                "2×2 merge + MLP",
                "2×2 merge + MLP, DeepStack"
              ],
              [
                "Image tokens",
                "256, always",
                "follow the image size",
                "follow the image size"
              ],
              [
                "Positions in the LM",
                "1D",
                "M-RoPE",
                "interleaved M-RoPE + timestamps"
              ],
              [
                "Language model",
                "Qwen-7B",
                "Qwen2, up to 72B",
                "Qwen3, up to 235B-A22B (MoE)"
              ],
              [
                "Longest context trained",
                "2K",
                "16K, tested up to 80K",
                "256K"
              ]
            ]
          }
        },
        {
          "p": "Qwen-VL already answered with boxes, written as text: special tokens mark an image, a box and the phrase it refers to, and the coordinates are plain numbers. No pixels come out of any of these models."
        },
        {
          "h": "M-RoPE: three position numbers per token"
        },
        {
          "p": "Flatten a 32×32 image row by row and two patches that touch vertically end up 32 positions apart. The next word lands 1,024 positions later. <strong>M-RoPE</strong> gives every token a triple \\((t,h,w)\\) and splits the rotary dimensions between the three. For text all three are equal, which is exactly ordinary RoPE, so a pretrained language model still works."
        },
        {
          "anim": "mrope"
        },
        {
          "p": "The next piece of the sequence starts at the largest id so far plus one. A 32×32 image therefore uses up 32 positions instead of 1,024, which helps on inputs longer than any seen in training."
        },
        {
          "h": "Why Qwen3-VL interleaves the axes"
        },
        {
          "p": "RoPE turns pair \\(k\\) of the 64 pairs at a rate \\(\\theta^{-k/64}\\): the first pairs spin fast, the last ones hardly move. Qwen2-VL-7B handed them out in blocks: 16 pairs to time, then 24 to height, then 24 to width. With its \\(\\theta=10^6\\) the wavelengths are:"
        },
        {
          "table": {
            "head": [
              "Axis",
              "Pairs",
              "Wavelengths, in positions",
              "Consequence"
            ],
            "rows": [
              [
                "time",
                "0–15",
                "6.3 to 160",
                "nothing slow: far-apart moments blur together"
              ],
              [
                "height",
                "16–39",
                "199 to 28,000",
                "nothing fast"
              ],
              [
                "width",
                "40–63",
                "35,000 to 5 million",
                "one step right turns the fastest pair by 0.0002 radians"
              ]
            ]
          }
        },
        {
          "p": "So a 40-column image is almost invisible to the width channels, and a video longer than 160 steps wraps around in the time channels. Qwen3-VL deals the pairs out like cards, t, h, w, t, h, w, and raises \\(\\theta\\) to \\(5\\times10^6\\). Each axis now runs from wavelengths of about 10 positions or less, for near neighbors, to more than 7 million, for long range."
        },
        {
          "h": "The other changes in Qwen3-VL"
        },
        {
          "list": [
            "<strong>Timestamps as text.</strong> Each video step is prefixed with a string such as <code>&lt;3.0 seconds&gt;</code>. “What happens after two seconds?” becomes a lookup, and the ids no longer have to encode real time.",
            "<strong>Square-root loss weights.</strong> Take a chat with 100 supervised tokens and a long video example with 10,000. Averaged per token, the long one counts 100× as much; averaged per example, the same. The paper names its middle way “square-root-normalized” without a formula. Read as dividing each example's summed loss by \\(\\sqrt{n}\\), it gives 10×.",
            "<strong>DeepStack.</strong> The encoder's last layer knows what things are; earlier layers still know edges and strokes. Features from three encoder depths (layers 8, 16 and 24 of 27 in the 8B model) go through their own mergers and are <em>added</em> to the image positions in the first three LM layers. More detail arrives and no token is added."
          ]
        },
        {
          "h": "Stages, again"
        },
        {
          "table": {
            "head": [
              "Model",
              "First",
              "Then",
              "Last"
            ],
            "rows": [
              [
                "Qwen-VL",
                "encoder + adapter, 1.4B noisy pairs, LM frozen",
                "everything, task data at 448×448",
                "adapter + LM on instructions, encoder frozen"
              ],
              [
                "Qwen2-VL",
                "encoder only",
                "everything, mixed data",
                "LM on instructions, encoder frozen"
              ],
              [
                "Qwen3-VL",
                "merger only, 67B tokens at 8K",
                "everything: ~1T tokens at 8K, ~1T at 32K, 100B at 256K",
                "SFT, distillation from a stronger model, RL"
              ]
            ]
          }
        },
        {
          "callout": "The order is always the same: align the connector, unfreeze everything on lots of data, finish on instructions. Long sequences come last because they are the most expensive, as with long-context training for text. In the paper's test, the 235B Qwen3-VL finds one inserted frame in videos of up to 30 minutes, about 256K tokens, every time.",
          "kind": "insight"
        }
      ]
    },
    {
      "id": "chameleon-generation",
      "title": "Chameleon, and how images get out",
      "blocks": [
        {
          "p": "LLaVA and Qwen-VL are <strong>late fusion</strong>: two separately trained models joined near the top. <strong>Chameleon</strong> (Meta, 2024) is <strong>early fusion</strong>: turn images into <em>discrete</em> tokens, mix them with text from the first step of pretraining, and train one ordinary decoder on everything. Input and output then work the same way, and the model can write a paragraph, an image and another paragraph."
        },
        {
          "h": "An image tokenizer: VQ-VAE"
        },
        {
          "list": [
            "An <strong>encoder</strong> turns the image into a grid of vectors.",
            "Each vector is <strong>rounded</strong> to the nearest entry of a learned codebook. The entry's index is the token.",
            "A <strong>decoder</strong> rebuilds the image from the entries, and all parts train to make the copy match. Rounding has no useful gradient, so the gradient is copied straight across it, with extra terms that pull codebook and encoder together."
          ]
        },
        {
          "p": "Chameleon's tokenizer turns 512×512 pixels into 32×32 = 1,024 tokens from a codebook of 8,192. Each token has \\(\\log_2 8192 = 13\\) bits, so an image is 1,664 bytes, against 786,432 bytes of raw RGB: <strong>473× smaller</strong>. A 16×16 patch holding a few small letters doesn't fit in 13 bits, and the paper says so: images with a lot of text come back badly, which caps the model on OCR."
        },
        {
          "h": "Two modalities in one softmax"
        },
        {
          "p": "The first 80% of training used 2.9T text tokens, 1.5T from image-caption pairs and 400B from interleaved pages; the last 20% shifted to better data. The runs kept diverging. The next word is often easy to guess, but the exact shade of the next patch is not, so image tokens have much higher entropy. Softmax gives the same output when all its inputs shift by a constant, so nothing stops the logits from drifting, and the two modalities pushed each other's norms up until bf16 broke down."
        },
        {
          "list": [
            "<strong>QK-norm</strong> normalizes queries and keys, which bounds what enters the attention softmax. Without it the 7B run diverged after about 20% of an epoch.",
            "<strong>z-loss</strong> adds \\(10^{-5}\\log^2 Z\\) and holds the output softmax in place.",
            "The 34B model also needed its norms moved to the outputs of the blocks."
          ]
        },
        {
          "p": "Lecture 3 covers the first two as general stability tricks. Here they decided whether training finished."
        },
        {
          "h": "Three ways to produce an image"
        },
        {
          "table": {
            "head": [
              "Route",
              "How",
              "Strength and weakness"
            ],
            "rows": [
              [
                "Discrete tokens",
                "predict 1,024 codes one by one, then decode (Chameleon)",
                "one model, one loss; quality capped by the codebook"
              ],
              [
                "Diffusion inside the transformer",
                "one transformer, next-token loss on text, denoising loss on continuous patches (Transfusion)",
                "no rounding, one model; two losses to balance"
              ],
              [
                "Separate generator",
                "the LM writes a prompt or features, a diffusion model paints",
                "good images, easy to swap; a detour through text loses detail"
              ]
            ]
          }
        },
        {
          "p": "Transfusion (Zhou et al. 2024) compared the first two routes directly. Keeping the patches continuous and training them with a denoising loss gave better images than the Chameleon recipe at <strong>less than a third of the compute</strong>. Codes still have one attraction: a single kind of token and a single loss."
        },
        {
          "callout": "<strong>Understanding and generation want different encoders.</strong> To answer a question, a model needs meaning and can drop the texture. To paint, it needs the texture. CLIP features are good at the first and poor at the second; a VQ-VAE or VAE trained to rebuild pixels is the reverse. One tokenizer that does both jobs well is still an open problem.",
          "kind": "insight"
        },
        {
          "p": "Frontier labs call their models natively multimodal and publish few details. Percy Liang's guess is continuous encoders on the way in, a transformer in the middle and diffusion on the way out. The open question for training is balance: images and video bring many tokens with little information in each, and text brings few tokens with a lot."
        }
      ]
    }
  ],
  "takeaways": [
    "A transformer needs a sequence of meaningful vectors. A ViT cuts the image into \\(P\\times P\\) patches and projects them, giving \\(HW/P^2\\) tokens: 576 for a 336×336 image with \\(P=14\\).",
    "CLIP learns images from captions by matching pairs in an \\(N\\times N\\) matrix with softmax in both directions. It reached 76.2% zero-shot on ImageNet, and it keeps only what captions talk about.",
    "SigLIP asks an independent yes-or-no question per pair, so the loss splits into blocks across devices and works at smaller batches. 32K pairs are enough, and a bias of −10 handles the flood of negatives.",
    "The standard VLM is a pretrained encoder, a small projector and a pretrained language model. Train the projector first with the rest frozen, then unfreeze, then finish on instructions.",
    "Resolution is paid for in context: AnyRes costs \\(729\\,(1+\\text{crops})\\) tokens, a 2×2 merge costs one token per 28×28 pixels (Qwen2-VL) or 32×32 (Qwen3-VL). OCR needs those tokens; MMMU barely notices.",
    "M-RoPE gives each token a \\((t,h,w)\\) position and equals plain RoPE on text. Qwen3-VL interleaves the axes so each gets fast and slow frequencies, and adds text timestamps, square-root loss weights and DeepStack.",
    "Chameleon turns images into 1,024 discrete codes so one model reads and writes both. It pays with lost detail and unstable training (fixed by QK-norm and z-loss), and Transfusion's continuous patches gave better images for less compute."
  ],
  "references": [
    {
      "label": "CS336 Lecture 17 (executable lecture)",
      "url": "https://cs336.stanford.edu/lectures/?trace=lecture_17"
    },
    {
      "label": "Dosovitskiy et al. 2020 — ViT",
      "url": "https://arxiv.org/abs/2010.11929"
    },
    {
      "label": "Radford et al. 2021 — CLIP",
      "url": "https://arxiv.org/abs/2103.00020"
    },
    {
      "label": "Cherti et al. 2022 — OpenCLIP scaling laws",
      "url": "https://arxiv.org/abs/2212.07143"
    },
    {
      "label": "Zhai et al. 2023 — SigLIP",
      "url": "https://arxiv.org/abs/2303.15343"
    },
    {
      "label": "Tschannen et al. 2025 — SigLIP 2",
      "url": "https://arxiv.org/abs/2502.14786"
    },
    {
      "label": "Chen et al. 2022 — PaLI (WebLI data)",
      "url": "https://arxiv.org/abs/2209.06794"
    },
    {
      "label": "Alayrac et al. 2022 — Flamingo",
      "url": "https://arxiv.org/abs/2204.14198"
    },
    {
      "label": "Li et al. 2023 — BLIP-2",
      "url": "https://arxiv.org/abs/2301.12597"
    },
    {
      "label": "Liu et al. 2023 — LLaVA",
      "url": "https://arxiv.org/abs/2304.08485"
    },
    {
      "label": "Liu et al. 2023 — LLaVA-1.5",
      "url": "https://arxiv.org/abs/2310.03744"
    },
    {
      "label": "Li et al. 2024 — LLaVA-OneVision",
      "url": "https://arxiv.org/abs/2408.03326"
    },
    {
      "label": "Bai et al. 2023 — Qwen-VL",
      "url": "https://arxiv.org/abs/2308.12966"
    },
    {
      "label": "Wang et al. 2024 — Qwen2-VL",
      "url": "https://arxiv.org/abs/2409.12191"
    },
    {
      "label": "Bai et al. 2025 — Qwen3-VL",
      "url": "https://arxiv.org/abs/2511.21631"
    },
    {
      "label": "Meng et al. 2024 — DeepStack",
      "url": "https://arxiv.org/abs/2406.04334"
    },
    {
      "label": "van den Oord et al. 2017 — VQ-VAE",
      "url": "https://arxiv.org/abs/1711.00937"
    },
    {
      "label": "Gafni et al. 2022 — Make-A-Scene",
      "url": "https://arxiv.org/abs/2203.13131"
    },
    {
      "label": "Chameleon Team 2024 — Chameleon",
      "url": "https://arxiv.org/abs/2405.09818"
    },
    {
      "label": "Zhou et al. 2024 — Transfusion",
      "url": "https://arxiv.org/abs/2408.11039"
    }
  ],
  "quiz": [
    {
      "id": 1,
      "section": "Tokens",
      "q": "What makes a 14×14 patch a better token for a transformer than a single pixel?",
      "options": [
        "It carries local structure and keeps the sequence far shorter",
        "It can be looked up in a fixed vocabulary, which a single pixel never can be",
        "It is smaller in memory than a pixel once both are projected to model width",
        "It removes the need for position information, since each patch is unique"
      ],
      "answer": 0,
      "explain": "A 336×336 image has 112,896 pixels but 576 patches, and a patch can show an edge or part of a letter. Patches are continuous vectors with no vocabulary, projection gives every token the same width, and positions still help (61.4% against 64.2% in ViT's ablation)."
    },
    {
      "id": 2,
      "section": "ViT",
      "q": "A ViT uses 14×14 patches on a 448×448 image. How many patch tokens does it produce?",
      "options": [
        "256",
        "1,024",
        "2,048",
        "4,096"
      ],
      "answer": 1,
      "explain": "448/14 = 32 patches per side, and 32×32 = 1,024. A 224×224 image gives 256, so doubling the side multiplies the count by four."
    },
    {
      "id": 3,
      "section": "ViT",
      "q": "You swap a ViT-B/32 for a ViT-B/16 at the same input size. What happens to the encoder's attention matrix?",
      "options": [
        "It has 2× as many entries per head",
        "It has 4× as many entries per head",
        "It has 8× as many entries per head",
        "It has 16× as many entries per head"
      ],
      "answer": 3,
      "explain": "Halving the patch side gives 4× the tokens. Attention compares every token with every other, so the matrix grows by 4² = 16."
    },
    {
      "id": 4,
      "section": "CLIP",
      "q": "In a CLIP batch of 4 image-caption pairs, how many classification problems does the loss contain?",
      "options": [
        "4, one for each matching pair",
        "8, one per image and per caption",
        "16, one for each cell of the matrix",
        "12, one for each mismatched pair"
      ],
      "answer": 1,
      "explain": "Each image picks among 4 captions and each caption picks among 4 images: 2N = 8 softmaxes. Sixteen independent questions, one per cell, is SigLIP."
    },
    {
      "id": 5,
      "section": "CLIP",
      "q": "OpenAI first tried training the model to generate captions. Why did the contrastive goal learn faster?",
      "options": [
        "It needs no text encoder, so all the compute goes into the image side",
        "It uses clean labels, while generated captions have to come from the web",
        "It only tells captions apart instead of predicting every word",
        "It works with small batches, while generating captions needs large ones"
      ],
      "answer": 2,
      "explain": "Much of a caption's wording is arbitrary. Predicting a bag of words was 3× more efficient than predicting the sequence, and the contrastive goal another 4×. CLIP does have a text encoder, uses noisy web captions, and needs large batches."
    },
    {
      "id": 6,
      "section": "CLIP",
      "q": "A VLM built on CLIP features names every object in a photo but misreads a small street sign. What best explains it?",
      "options": [
        "The softmax loss makes the encoder forget rare objects such as signs",
        "The text encoder is too small to have learned how signs are spelled",
        "Matching captions rarely required the encoder to keep small text",
        "The patch projection compresses each patch to far fewer numbers"
      ],
      "answer": 2,
      "explain": "The encoder keeps what helped to match captions, and those seldom quote small print. The projection isn't the bottleneck: 14×14×3 = 588 numbers go into a vector of 1,024. Center-cropping and a 336-pixel input make it worse."
    },
    {
      "id": 7,
      "section": "SigLIP",
      "q": "Why does SigLIP's loss split across devices more easily than CLIP's?",
      "options": [
        "Its batch is smaller, so the whole matrix always fits on a single device",
        "Its embeddings are shorter, so sending them between devices is cheaper",
        "Its diagonal terms are dropped, so matching pairs need not be collected",
        "Each cell is scored alone, so the matrix splits cleanly into blocks"
      ],
      "answer": 3,
      "explain": "A softmax needs a whole row or column before any probability exists. A sigmoid scores one cell from one image and one caption, so devices can rotate caption blocks and add up partial sums. The diagonal holds the positives and is essential."
    },
    {
      "id": 8,
      "section": "SigLIP",
      "q": "SigLIP starts its bias at −10. What problem does that avoid?",
      "options": [
        "Embeddings that grow without limit, because nothing normalizes their length",
        "A first phase dominated by negatives, which outnumber matches N − 1 to 1",
        "A temperature that falls to zero, because all similarities start out equal",
        "Duplicate captions in one batch, which would be counted as wrong matches"
      ],
      "answer": 1,
      "explain": "At zero similarity and zero bias every pair costs ln 2, or about 22,700 nats per image at N = 32,768, nearly all from negatives. Starting at “no” brings that down to about 11.5. Embeddings are normalized in both methods."
    },
    {
      "id": 9,
      "section": "VLM recipe",
      "q": "Why does LLaVA train only the projector in its first stage?",
      "options": [
        "The projector has most of the parameters, so it needs the most training",
        "The encoder and language model would no longer fit in memory together",
        "The first-stage captions are too long for a language model to learn from",
        "An untrained projector would send useless gradients into a working model"
      ],
      "answer": 3,
      "explain": "The encoder and LM are already trained, and the projector starts random. Freezing them gives it a fixed target to align to. It is by far the smallest part: 72M against 72.7B in LLaVA-OneVision 72B."
    },
    {
      "id": 10,
      "section": "VLM recipe",
      "q": "How did LLaVA's authors get 158K visual conversations from a GPT-4 that could not see images?",
      "options": [
        "They gave it the human captions and object boxes of each image as text",
        "They gave it the CLIP embedding of each image as a list of numbers",
        "They gave it the image's file name and had people check the answers",
        "They gave it the questions and had LLaVA fill in the answers itself"
      ],
      "answer": 0,
      "explain": "COCO images already had captions and boxes. In text form they describe the scene well enough for GPT-4 to write conversations, descriptions and reasoning questions, which were then paired with the original images."
    },
    {
      "id": 11,
      "section": "Resolution",
      "q": "With AnyRes, an image is cut into 2×2 crops and an overview is added. At 729 tokens per view, how many tokens is that?",
      "options": [
        "1,458",
        "2,916",
        "3,645",
        "7,290"
      ],
      "answer": 2,
      "explain": "Four crops plus one overview are 5 views, and 5×729 = 3,645. Leaving out the overview gives 2,916; 7,290 is the maximum, with 9 crops."
    },
    {
      "id": 12,
      "section": "Resolution",
      "q": "Qwen3-VL uses 16-pixel patches and merges them 2×2. About how many tokens does a 1920×1080 screenshot take?",
      "options": [
        "About 500",
        "About 2,000",
        "About 8,000",
        "About 32,000"
      ],
      "answer": 1,
      "explain": "One token covers 32×32 = 1,024 pixels. 1920×1080 is 2,073,600 pixels, so about 2,025 tokens (60×34 = 2,040 after rounding the sides). Without the merge it would be about 8,100."
    },
    {
      "id": 13,
      "section": "M-RoPE",
      "q": "Under M-RoPE, text ends at position 9 and is followed by an image of 6×8 merged tokens. What position does the next word get?",
      "options": [
        "11",
        "16",
        "18",
        "58"
      ],
      "answer": 2,
      "explain": "The image starts at 10. Its rows are 10–15 and its columns 10–17, so the largest id is 17 and text continues at 18. Counting all 48 tokens in one dimension would give 58."
    },
    {
      "id": 14,
      "section": "Qwen3-VL",
      "q": "Qwen2-VL gave RoPE pairs to time, height and width in three blocks. What did interleaving them fix?",
      "options": [
        "Each axis got only one band of frequencies, either fast, medium or slow",
        "Each axis got the same frequencies, so the three could not be separated",
        "Each axis got too few pairs, so the head dimension had to be increased",
        "Each axis got its own rotation, so plain text no longer matched 1D RoPE"
      ],
      "answer": 0,
      "explain": "Pair \\(k\\) turns at \\(\\theta^{-k/64}\\), so time had wavelengths of only 6 to 160 positions and width 35,000 or more. Dealing the pairs out in turn gives every axis fast and slow ones. Text matches 1D RoPE under both layouts, because its three ids are equal."
    },
    {
      "id": 15,
      "section": "Chameleon",
      "q": "Chameleon stores a 512×512 image as 1,024 codes from a codebook of 8,192. How much information is that at most?",
      "options": [
        "About 1.7 KB",
        "About 13 KB",
        "About 65 KB",
        "About 786 KB"
      ],
      "answer": 0,
      "explain": "Each code is log₂ 8,192 = 13 bits, and 1,024×13 bits = 13,312 bits = 1,664 bytes. Raw RGB would be 786 KB, 473 times as much, which is why small text gets lost."
    },
    {
      "id": 16,
      "section": "Generation",
      "q": "Transfusion beat the Chameleon recipe on image quality at under a third of the compute. What did it change?",
      "options": [
        "It trained a separate image generator and passed it a written prompt",
        "It generated images first and text second, so both used the same tokens",
        "It used a larger codebook, so each image token could carry more detail",
        "It kept image patches continuous and trained them with a diffusion loss"
      ],
      "answer": 3,
      "explain": "One transformer handles both, with next-token loss on text and a denoising loss on continuous patches, so no codebook limits the detail. A separate generator that gets a prompt from the LM is a different route."
    }
  ]
});
