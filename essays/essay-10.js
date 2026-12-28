/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(10, {
  "read": 3,
  "blocks": [
    {
      "p": "An H100 can do about 990 trillion operations per second. While it writes text for a single user, it uses less than 1% of that. The bottleneck is memory. To produce one token of Llama 2 13B, the chip reads all 26 GB of weights and does about one operation per byte read. It would need about 295 operations per byte to stay busy."
    },
    {
      "p": "Reading a prompt does not have this problem. All its tokens are known, so one read of the weights serves all of them at once. That phase is called <strong>prefill</strong>, and it keeps the chip busy. Writing the answer is <strong>decode</strong>: each token depends on the one before it, so every token costs another full read."
    },
    {
      "p": "The obvious fix is to serve many users together and share each read. It works for a while. In a simple bandwidth model, a batch of 64 raises total throughput about 22&times;, and each user waits 3&times; longer per token. Then memory runs out. To avoid recomputing the past, the model keeps a <strong>KV cache</strong> for every conversation, 0.84 GB per 1,024 tokens. Sixty-four of them take 53.7 GB, twice the size of the weights, and the 80 GB card is full. Batching cannot share this part, because each cache belongs to one conversation."
    },
    {
      "p": "So the methods in use today go further in three directions. The first is to <strong>read fewer bytes</strong>. Grouped-query attention lets several query heads share one set of keys and values, which is simple but can cost some accuracy. DeepSeek's MLA caches a small compressed vector instead, about 57&times; smaller than the full cache, and keeps the quality at the price of a more complex model. Weights can shrink too, from 16 bits to 8 or 4. Early attempts broke large models, because a few very large activations ruined the rounding for everything else. Methods such as AWQ now protect the weights those activations touch."
    },
    {
      "p": "The second is to <strong>get more tokens from each read</strong>. In speculative sampling, a small draft model guesses several tokens, and the large model checks them all in one pass. A careful accept-or-resample rule keeps the output distribution exactly the same. The checking uses compute that was idle, so the gain fades once a large batch keeps the chip busy."
    },
    {
      "p": "The third is to <strong>stop wasting the batch</strong>. Continuous batching fills a slot as soon as a request finishes, so nobody waits for the longest answer. PagedAttention hands out cache memory in small blocks as needed; earlier systems reserved so much in advance that only 20&ndash;38% of it held real tokens. One conflict remains: a long prompt still stalls everyone who is mid-answer. Large deployments therefore run prefill and decode on separate GPUs, and pay for it by moving each cache across a fast link."
    },
    {
      "callout": "Training is paid for once, and decode is paid for on every token the model ever writes. That is why so much work goes into this one step. When you meet a new inference trick, ask which of three things it does: read fewer bytes, get more tokens from each read, or keep the batch full. Then ask what it costs.",
      "kind": "insight"
    }
  ]
});
