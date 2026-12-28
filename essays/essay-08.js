/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(8, {
  "read": 3,
  "blocks": [
    {
      "p": "Lecture 7 ended with every GPU holding a full copy of the model. For 7.5B parameters, with gradients and the optimizer's notes, that is 120&nbsp;GB, and an H100 has 80. Buying more GPUs doesn't help, because each one needs the same 120. So how do you train something a hundred times larger?"
    },
    {
      "p": "Start with what is wasted. Of the 16 bytes per parameter, 12 belong to the optimizer and are used once per step. And in the middle of the gradient all-reduce, each GPU already holds the finished sum for one slice of the model. So let it keep the optimizer state for that slice only, update the slice, and send out new weights in the second half where it would have sent gradients. This is <strong>ZeRO-1</strong>. On 64 GPUs the 120&nbsp;GB become 31.4, with no extra traffic."
    },
    {
      "p": "<strong>FSDP</strong> goes all the way and spreads the weights too. Each layer is fetched just before it runs and thrown away after. That leaves 1.9&nbsp;GB per GPU for half again as much traffic, and most of it can travel while the previous layer is computing."
    },
    {
      "p": "Why not stop there? Because FSDP still cuts the <strong>batch</strong>. More GPUs mean a larger batch, and beyond some size a larger batch hardly saves any training steps. It also does nothing about activations, the intermediate results kept for the backward pass."
    },
    {
      "p": "So large runs cut the model as well. There are two ways, and each is good where the other is bad. <strong>Tensor parallelism</strong> cuts every layer by width. It needs no extra batch, but the GPUs stop to exchange results four times per layer. In one test, going from 8 to 16 GPUs, and so out of the machine, cost 43% of the speed per GPU. <strong>Pipeline parallelism</strong> gives each GPU a few layers. It sends so little that slow links are fine, but GPUs idle while the pipeline fills and drains. With \\(p\\) stages and the batch cut into \\(m\\) pieces:"
    },
    {
      "math": "\\frac{\\text{idle time}}{\\text{useful time}} \\;=\\; \\frac{p-1}{m}"
    },
    {
      "p": "Eight stages and 8 pieces waste almost as much time as they use; with 56 pieces it is an eighth. So a pipeline wants a large batch too. Newer schedules like DeepSeek-V3's DualPipe shrink the bubble by overlapping forward and backward passes, at the cost of extra activation memory."
    },
    {
      "p": "No method is free, so you use each one where it is cheap. Tensor parallelism fills the machine, up to 8 GPUs. Pipelines add machines until the model fits. Data parallelism takes all the GPUs that are left. Llama 3 405B did exactly this: 8 &times; 16 &times; 128 = 16,384 GPUs."
    },
    {
      "p": "Newer models change the pieces and keep the recipe. In a mixture of experts, whole experts live on different GPUs and the tokens travel to them. For very long inputs, <strong>context parallelism</strong> cuts the sequence itself. When Llama 3 moved to 131K tokens, it went from 128 copies of the model to 8 and spread each sequence over 16 GPUs instead."
    },
    {
      "callout": "When you meet a new layout, ask what it spends: <strong>memory</strong>, <strong>bandwidth</strong> or <strong>batch size</strong>. Every method here saves one of them by paying with another.",
      "kind": "insight"
    }
  ]
});
