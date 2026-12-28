/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(2, {
  "read": 3,
  "blocks": [
    {
      "p": "You want to train a model with 70 billion parameters on 15 trillion tokens, and you can rent 1,024 H100 GPUs. How long will it take, and will the model fit? You can't try it to find out. You have to work it out on paper."
    },
    {
      "p": "Start with the work. Nearly all of it is matrix multiplication, where each token meets each weight in one multiplication and one addition. That is 2 operations per weight on the way forward. The backward pass does two such products, one for the gradient of the weights and one for the gradient it hands to the layer before. That makes 4 more:"
    },
    {
      "math": "C_{\\text{train}} \\approx 6ND = 6 \\times 70\\text{ billion} \\times 15\\text{ trillion} = 6.3\\times10^{24}\\text{ FLOPs}"
    },
    {
      "p": "The obvious next step is to divide by the speed in the brochure, 1,979 trillion operations per second for each GPU. The answer is 36 days. It is wrong by a factor of four."
    },
    {
      "p": "The first factor of two is in the fine print: that speed assumes half of the weights are zero. The second is waiting. A chip has to fetch numbers before it can use them, and an H100 can do about 295 operations in the time it takes to move one byte. A large matrix product uses every number it loads many times, so it can keep up. Most other steps use a number once or twice and leave the chip idle. Add the communication between GPUs, and a run that reaches half of the honest peak is a good one. The real answer is about <strong>144 days</strong>."
    },
    {
      "p": "Will it fit? In a 16-bit format a weight takes 2 bytes, so the model is 140 GB, and two 80 GB GPUs should do. That fails too, because training stores more than the weights. Each weight has a gradient, 2 bytes, and the Adam optimizer keeps two running averages for it, 4 bytes each. That makes <strong>12 bytes</strong>, or 840 GB in total: eleven GPUs, before counting the output of every layer, which the backward pass still needs."
    },
    {
      "p": "Why not store everything in 16 bits? Because short numbers lose things. The older 16-bit format, fp16, turns a tiny gradient like \\(10^{-8}\\) into zero. Its successor, <strong>bf16</strong>, can hold very small numbers, but its steps are coarse: 1 + 0.003 comes out as 1. A running average built from thousands of small changes would get stuck, so it stays in 32 bits. The weights have the same problem, and many teams pay 4 more bytes for a 32-bit copy of them. The newest chips multiply in 8 or even 4 bits, by giving each small group of numbers its own scale."
    },
    {
      "p": "The layer outputs, called activations, can be reduced as well, at a price. Process the batch in four parts and add up the gradients, and you hold a quarter of them, with no extra work. Or throw most of them away and recompute them when they are needed. That takes far less memory and up to a third more compute."
    },
    {
      "callout": "Count the operations, divide by a speed you can really get, and count every byte that training stores. A few lines of arithmetic changed 36 days into 144 and two GPUs into at least eleven, before anyone paid for a cluster.",
      "kind": "insight"
    }
  ]
});
