/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(7, {
  "read": 3,
  "blocks": [
    {
      "p": "Eight GPUs train one model. Each took an eighth of the batch and computed gradients from it. Before anyone can take a step, the eight sets of gradients have to be averaged, and every GPU needs the result. How should they do that?"
    },
    {
      "p": "The obvious way is a boss: everyone sends to GPU 0, which adds things up and sends the answer back. With 4&nbsp;GB of gradients, 28&nbsp;GB must squeeze into GPU 0 and 28&nbsp;GB must leave it, over one link, while the other links are mostly idle. With 64 GPUs it is 252&nbsp;GB each way. The boss gets slower with every worker you hire."
    },
    {
      "p": "The better way has no boss. Cut the gradients into eight slices and make each GPU responsible for adding up one of them. That step is called a <strong>reduce-scatter</strong>. Then everyone sends their finished slice to everyone else, an <strong>all-gather</strong>. The two together are an <strong>all-reduce</strong>. All links work all the time, and each GPU sends 7&nbsp;GB. In general, for \\(S\\) bytes on \\(p\\) GPUs:"
    },
    {
      "math": "\\text{sent per GPU} \\;=\\; 2\\,\\frac{p-1}{p}\\,S \\;<\\; 2S"
    },
    {
      "p": "So with 4&nbsp;GB of gradients no GPU ever sends more than 8&nbsp;GB, even if there are thousands of them. That is why training on many GPUs works at all. Patterns like this are called <strong>collectives</strong>, and they come ready-made. Every GPU runs the same program and knows only its own number. The price is discipline: if one GPU skips a call, the others wait for it, with no error message, until a timeout ends the job."
    },
    {
      "p": "Is the batch the right thing to cut, though? You could also cut each layer by <strong>width</strong>, or give each GPU a few layers, a cut by <strong>depth</strong>. The lecture tries all three on a small 4-layer network with 4 GPUs. Cutting the batch sends the most, 24&nbsp;MiB per GPU, but once per step. Cutting the width sends only 1.5&nbsp;MiB in the forward pass, but in four stops where everybody waits. Cutting the depth sends just 0.5&nbsp;MiB, but GPUs sit idle until their turn comes."
    },
    {
      "p": "Which one wins depends on the wires. A B200 reads its own memory at 8,000&nbsp;GB/s. It reaches the other GPUs in its machine at 900&nbsp;GB/s, and another machine at 50&nbsp;GB/s per network port, 18× slower (9× on an H100). So the cut that stops at every layer has to stay inside the machine. The other two can go between machines: depth because it sends little, and the batch because its gradients can travel while earlier layers are still computing. It is also why NVIDIA sells racks in which 72 GPUs share the fast links."
    },
    {
      "callout": "One problem is still there. Every GPU keeps a full copy of everything, 16 bytes per parameter, and for a 70B model that is 1.12&nbsp;TB. But look at the middle of the all-reduce again: at that moment each GPU is responsible for just one slice. What if it <strong>kept</strong> only that slice? Lecture 8 starts there.",
      "kind": "key"
    }
  ]
});
