/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(18, {
  "read": 3,
  "blocks": [
    {
      "p": "Suppose you run a service that answers trillions of tokens a day, and you want it to be faster. The natural plan is to find the slowest part and fix it. Dan Fu's guest lecture shows why that plan never quite finishes: each fix moves the bottleneck to another layer. The lecture follows it through three layers, from the cluster to the GPU to the model."
    },
    {
      "p": "<strong>The cluster.</strong> A request has two phases. Prefill reads the prompt and is limited by compute. Decode writes the answer and is limited by memory bandwidth. Running them on separate GPUs is now standard, because a long prompt would otherwise stall everyone who is mid-answer. But the prefill GPUs still mix two kinds of request. If a conversation lasts ten turns, only one request in ten is new. That one may carry a whole book. The other nine have most of their text cached already, and they get stuck behind the book. The fix is a small routing rule: send requests with little cached text to one group of GPUs and the rest to another. In Together AI's synthetic test, this carried up to 35&ndash;40% more traffic within the same response-time limits. The price is that the router must know what every cache holds."
    },
    {
      "p": "<strong>The GPU.</strong> Now the requests are well placed, and the chip itself is the limit. A model normally runs as a long series of small GPU programs, called <strong>kernels</strong>. Between two kernels, the H100's 132 processors wait for the slowest one to finish and for the next one to launch. A <strong>megakernel</strong>, planned ahead of time, replaces the series with one program that overlaps the steps. For example, it starts loading the KV cache while the queries are still being computed. In the talk's small Llama example, decode used 72% of the H100's memory bandwidth, which Fu calls close to the physical limit. The price is labor. Fu estimates that one skilled engineer, working for a year, can cover one type of GPU, two or three models, and batch sizes up to 16."
    },
    {
      "p": "<strong>The model.</strong> Once the kernel is near the hardware limit, what remains is to ask for less. A <strong>looped transformer</strong> runs the same block of layers several times, so it gets depth without more weights to store. Earlier looped models were hard to train: about nine learning rates in ten blew up. The reason is repeated multiplication. Double a number 16 times and it grows 65,536-fold. Adding normalization layers did not cure this, because the model kept pushing its values up while the norm pushed them down. Fu's group built <strong>Parcae</strong>, which restricts the repeated matrix so that each pass can only shrink the old state (its <strong>spectral radius</strong> stays below 1). A 770M-parameter Parcae roughly matched a 1.3B Transformer trained on the same data."
    },
    {
      "p": "This has a price too. Each token takes more computation, and the bottleneck moves once more. Every pass through the loop normally keeps its own KV cache, so the memory saved on weights can be spent again on cache. Fu's group has since published a method for sharing one cache across the passes."
    },
    {
      "callout": "The lesson is about how to look for speed. A fast kernel cannot help a request stuck in the wrong queue, and good routing cannot help a model that does not fit in memory. After each improvement, measure the whole system again, because the slowest part has probably changed.",
      "kind": "insight"
    }
  ]
});
