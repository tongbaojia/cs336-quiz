/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(17, {
  "read": 3,
  "blocks": [
    {
      "p": "How does a model that only reads text learn to see? A transformer takes a sequence of vectors, so the obvious answer is to feed it the pixels. A small 336×336 photo has 112,896 of them. Attention would compare 12.7 billion pairs, and one pixel says almost nothing. So the <strong>Vision Transformer (ViT)</strong> cuts the photo into 14×14 squares and turns each into one vector: 576 tokens. An edge or part of a letter fits in one square."
    },
    {
      "p": "The cut itself doesn't have to lose anything, because the 576 vectors hold more numbers than the photo did. What the model can see later depends on what those vectors were trained to keep. <strong>CLIP</strong> trained them on 400 million captioned images from the web. Given a batch of pictures and captions, find which belong together. That is far cheaper than writing the caption, and it taught the model to recognize ImageNet classes without a single ImageNet label. It also set a limit. Captions rarely mention the small print or how many chairs there are, so the encoder has little reason to keep either."
    },
    {
      "p": "CLIP's loss had a practical problem too. Each picture picks its caption from the whole batch, so every device needs everyone's data, and small batches make the game too easy. <strong>SigLIP</strong> asks a separate yes-or-no question for every pair, starting biased toward “no” (\\(b = -10\\)) because almost every pair is a mismatch. The work splits into blocks, and smaller batches work. Its successor is the encoder in many open models."
    },
    {
      "p": "Now there is an encoder that understands pictures and a language model that understands text. Training one model on both from scratch would pay for that knowledge twice. <strong>LLaVA</strong> joined them with a single matrix, the projector, which maps each patch vector to the width of a word vector. The projector starts random, and its noise could damage a language model that already works. So it is trained alone first, and the language model joins later. Encoder, projector and language model, trained in that order, are still the standard recipe."
    },
    {
      "p": "The price shows up in the context window. At 336×336 a page of text is a blur, and more detail means more tokens. <strong>Tiling</strong> cuts a large image into crops the encoder can handle: a 768×768 image costs 3,645 tokens. Qwen3-VL reads the image at its own size in 16×16 patches and merges every 2×2, so the same image costs 578 tokens (Qwen2-VL's 14×14 patches cost 731). Whether that is worth paying depends on the job. When Qwen2-VL went from 64 tokens per image to native size, its score on dense infographics rose from 28.9 to 75.9. Its score on MMMU, a reasoning test, didn't move."
    },
    {
      "p": "These models look at pictures and answer in words. To draw as well, <strong>Chameleon</strong> gave images a vocabulary: every 16×16 patch becomes one of 8,192 codes, and one transformer reads and writes both kinds of token. It is a clean idea, but a 512×512 image becomes 1,024 codes of 13 bits, or 1,664 bytes in all, and small text doesn't survive that. Text and image tokens in one softmax also made training unstable. <strong>Transfusion</strong> kept the patches continuous and learned to remove noise from them, as diffusion models do. It drew better images for less than a third of the compute."
    },
    {
      "callout": "An image becomes useful to a language model once it is a short sequence of meaningful vectors. Every step here trades length against detail, and the training goal decides which detail survives. Understanding can drop the texture that drawing needs, so one representation that serves both well is still an open problem.",
      "kind": "insight"
    }
  ]
});
