/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(17, {
  "read": 3,
  "blocks": [
    {
      "p": "Transformers scale across modalities, and they have one strict interface: a sequence of vectors. Teaching a language model to see therefore starts as a tokenization problem. A 336×336 RGB image contains 112,896 pixels, which would produce 12.7 billion attention pairs while carrying almost no meaning per pixel. A <strong>Vision Transformer (ViT)</strong> splits the image into \\(14\\times14\\) patches and projects each through one linear matrix into 576 tokens of width 1,024. That projection loses nothing at all: 589,824 projected floats exceed the 338,688 raw RGB values. Whatever vanishes disappears later, because the training objective never asks the encoder to keep it."
    },
    {
      "p": "<strong>CLIP</strong> replaced hand-labeled ImageNet classes with 400M web image-caption pairs, scoring an \\(N\\times N\\) cosine-similarity matrix with row and column softmaxes at \\(N=32{,}768\\). Ranking captions beat generating them by 12× in compute efficiency and matched a supervised ResNet-50 on ImageNet at 76.2% zero-shot. Yet a global softmax ties the objective to the batch size and blocks clean sharding. <strong>SigLIP</strong> replaces it with \\(N^2\\) independent binary sigmoids, initialized with bias \\(b=-10\\) so the 32,767-to-1 flood of negatives starts at loss 11.5 per image instead of 22,713. Because every cell scores alone, devices rotate caption blocks in a ring without holding the full matrix, batch size decouples from the task (32K suffices, and small batches stay strong), and training drops to 5 days on 32 TPUv4 chips."
    },
    {
      "p": "Turning a vision encoder into a vision-language model follows the modular recipe set by <strong>LLaVA</strong>: pretrained encoder, small projector, pretrained language model. The projector maps patch vectors directly into the LM's input stream alongside text embeddings. Stage 1 freezes both endpoints and trains only the projector so its random initial outputs do not send destructive gradients into a working LM; later stages unfreeze and tune on curated multimodal conversations, including LLaVA's 158K examples synthesized by feeding COCO captions and boxes to a text-only GPT-4. Most capability still lives in the language backbone: in LLaVA-OneVision 72B, the LM holds 72.7B parameters against roughly 0.4B for the vision encoder and 72M for the projector."
    },
    {
      "p": "Once an image enters the LM, fine detail is paid for in context tokens. CLIP's 336×336 crop blurs small text, so <strong>AnyRes</strong> cuts large images into 384×384 crops plus a downsized overview—costing \\(729\\,(1+\\text{crops})\\) tokens, up to 7,290—while <strong>Qwen2-VL</strong> and <strong>Qwen3-VL</strong> give the ViT 2D RoPE and a \\(2\\times2\\) MLP patch merge to read native resolutions at one token per \\(28\\times28\\) or \\(32\\times32\\) pixels. OCR pays off immediately (InfoVQA rises from 28.9 at 64 tokens to 75.9 at native size), whereas diagram reasoning on MMMU barely budges. To keep spatial layout intact, <strong>M-RoPE</strong> assigns every token a \\((t,h,w)\\) triple that collapses to ordinary 1D RoPE on text. Qwen3-VL fixes Qwen2-VL's blocked frequency split—where time wrapped past 160 steps and width barely rotated at 0.0002 radians per step—by interleaving \\((t,h,w)\\) pairs across fast and slow bands, and adds explicit text timestamps, \\(1/\\sqrt{n}\\) length-balanced loss, and <strong>DeepStack</strong> multi-layer visual injection up to 256K context."
    },
    {
      "p": "All of those VLMs remain multimodal only on the input side: they read pictures and emit text. <strong>Chameleon</strong> pursues true early fusion by discretizing 512×512 images with a <strong>VQ-VAE</strong> into 1,024 tokens from an 8,192-entry codebook, letting one autoregressive transformer read and write interleaved text and images. The elegance carries two steep costs. At 13 bits per \\(16\\times16\\) patch, an image compresses 473× to 1,664 bytes, erasing small print and capping OCR. And mixing low-entropy text with high-entropy image tokens triggered logit drift and norm blow-ups until QK-norm and z-loss stabilized the run. When <strong>Transfusion</strong> kept image patches continuous inside one transformer with a diffusion loss, it beat discrete image tokens on visual quality at under a third of the compute."
    },
    {
      "callout": "Understanding and generation pull visual tokens in opposite directions: naming a scene discards texture, while reading fine print or painting pixels demands it. Until one tokenizer reconciles both, the practical omni stack stays specialized: continuous encoders on the way in, a transformer in the middle, and diffusion on the way out—with the hardest work spent on resolution budgets, data curation, and balancing low-density video against dense text.",
      "kind": "insight"
    }
  ]
});
