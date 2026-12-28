/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(8, {
  "read": 3,
  "blocks": [
    {
      "p": "Sixty-four people share the work of one long calculation, and each keeps a complete copy of the same notebook. The copies are identical by design. Doesn't that seem a waste of notebooks?"
    },
    {
      "p": "That's data parallelism, and in memory terms it is absurd. Take a model of 7.5 billion parameters on 64 GPUs. Weights and gradients in 16-bit take 4 bytes per parameter, and the optimizer's records take another 12: a full-precision master copy and Adam's two running averages. (These are the 16 bytes of chapter 2, split differently.) That's 120 GB on <em>every</em> GPU, more than an H100 holds. And three quarters of it is optimizer records that nobody looks at except in the single moment when the weights are updated."
    },
    {
      "p": "So cut the records into 64 pieces and give each GPU one. But then who can do the update? You can only update a weight if you know its total gradient. Go back to the people passing cards. Halfway through the all-reduce, each person has the finished total for one column. That is exactly what's needed! Let each GPU stop there, update its own slice, and then, in the second half, send around the new <em>weights</em> instead of the gradients. They are the same size, so the traffic is the same to the last byte. The memory per GPU goes from 120 GB to 31.4 GB:"
    },
    {
      "math": "7.5\\text{B}\\times\\left(4 + \\tfrac{12}{64}\\right)\\text{ bytes} = 31.4\\text{ GB}"
    },
    {
      "p": "This is the first stage of ZeRO, and it is hard to think of a more satisfying trick. Going further, you can split the gradients and the weights too. That brings it under 2 GB. Now, though, you must fetch each layer's weights just before you use them, and the traffic goes up by half. FSDP in PyTorch works this way."
    },
    {
      "p": "The assembly line has a waste of its own. While the first batch is on its way down the line, the last station has nothing to do; at the end, the first station has nothing to do. With \\(p\\) stations and \\(m\\) small batches, the idle time compared with the useful time is"
    },
    {
      "math": "\\frac{p-1}{m}"
    },
    {
      "p": "With 4 stations and one batch, you waste three times what you use. With 16 small batches, it's about 19%. The more crumbs you cut the work into, the smoother it runs, until the crumbs are too small to keep a chip busy. (Remember the cook.)"
    },
    {
      "p": "Then there's the building. Inside a box the chips are joined by fast links, and between boxes by slower ones. In one experiment, cutting a model's layers eight ways instead of four cost 12% of each GPU's speed. Going from eight to sixteen, where the cut first crosses out of the box, cost another 43%. Nothing about the mathematics had changed. The mail had to go outside."
    },
    {
      "p": "So real runs combine all of it. Llama 3 405B used 16,384 GPUs: each layer cut 8 ways inside a box, the depth cut 16 ways between boxes, and that whole arrangement copied 128 times over different data. Eight times sixteen times 128. You could have guessed the order: the chattiest cut gets the fastest wire."
    },
    {
      "p": "That tidy picture is getting harder to keep. A big mixture-of-experts model has to mail words to their experts in every layer, all-to-all, and has too many experts to fit in one box. The chatty traffic <em>must</em> go outside. So the current work is on hiding it: DeepSeek-V4, for example, uses one large kernel that computes on the words that have arrived while the others are still in the mail."
    },
    {
      "p": "And with this many machines, something is always broken. Over one stretch of 54 days, that Llama run was unexpectedly interrupted 419 times, about once every three hours. If your plan needs 16,384 chips to work perfectly for two months, you don't have a plan. Saving often and restarting fast are part of the design."
    },
    {
      "callout": "Look for the copies nobody needs, and for the waits that could be spent working. When you can't avoid talking, talk over the fastest wire you have.",
      "kind": "key"
    }
  ]
});
