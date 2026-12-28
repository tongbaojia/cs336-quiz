/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(6, {
  "read": 3,
  "blocks": [
    {
      "p": "Here is a formula that several well-known models apply between their matrix multiplications, called GeLU:"
    },
    {
      "math": "\\text{GeLU}(x) \\approx 0.5\\,x\\left(1+\\tanh\\!\\left(\\sqrt{2/\\pi}\\,(x+0.044715\\,x^3)\\right)\\right)"
    },
    {
      "p": "Write it in Python just as it stands and it is correct. On a GPU it is also about eleven times slower than it has to be. Where does the time go? It can't be the arithmetic. The fast version does the very same arithmetic."
    },
    {
      "p": "Do what the machine does. Python hands the GPU one operation at a time. Multiply \\(x\\) by 0.044715: fetch the array, compute, put the result back in memory. Multiply that by \\(x\\): fetch what you just put back, fetch \\(x\\) again, compute, put it back. And so on, nine little programs in a row. (It works this way so that you can stop after any line and look.) Such a program is called a <strong>kernel</strong>. Count the trips for a 16,384 by 16,384 array and you find 22 arrays carried in or out, 23.6 GB in all. But a person with a pencil would never work that way! You would take one number, do the whole formula in your head, and write down the answer. Do that and 2 arrays move, one in and one out, 2.15 GB. This is <strong>fusion</strong>."
    },
    {
      "p": "How good is that? A B200 can move 8 TB in a second, so 2.15 GB needs at least 0.27 ms. PyTorch's built-in version takes 0.31. Now you know something useful: there's hardly anything left to gain. Stop working on it."
    },
    {
      "p": "Fusion helps when the next step can use a number while you're still holding it. Matrix multiplication needs a second idea, because there you want the <em>same</em> number again and again. Each chip has a small, very fast memory right beside the arithmetic. Bring in a 64 by 64 tile of each matrix and do everything those tiles can do together before sending them back. Every number fetched is used 64 times. For a 1,024 by 1,024 product, that cuts the reading by a factor of 64. This is <strong>tiling</strong>."
    },
    {
      "p": "Now put the two together. In attention, you compute a huge table of scores, take a softmax, and multiply by the values. The table is far bigger than what goes in or what comes out. So why write it down at all? Work through it one tile at a time, use each piece of the table, and throw it away. (Softmax needs the total of a whole row, but you can keep a running total and divide at the end.) That is FlashAttention. In the first paper it did 13% <em>more</em> arithmetic, and the attention step in one GPT-2 model still ran 5.7 times faster, because the traffic fell by a factor of nine. For decades students were taught to count operations. Here the count goes up and the clock goes down."
    },
    {
      "p": "You have to measure carefully, though, and the GPU will fool you if it can. Time the multiplication of two 256 by 256 matrices, then two 1,024 by 1,024 ones. That's 64 times the work, and you may find it takes the <em>same</em> time. Did you discover something? No. Every launch has a fixed cost, and at those sizes you are timing the launch. And Python gives the GPU an order and walks off without waiting. Stop your watch then and you've measured how long it takes to <em>ask</em>."
    },
    {
      "p": "Must you write these things by hand? Usually not. Use the built-in kernel if there is one, then try <code>torch.compile</code>, which does the easy fusions for you. Go to a language like Triton when you need a tiled pattern no one has written, and to CUDA for the few kernels where the last bit of speed pays for weeks of work."
    },
    {
      "p": "That last step is starting to change. Models are now trained to write kernels. For Kimi K3 the exercise was <a href=\"https://arxiv.org/abs/2607.24653\" target=\"_blank\" rel=\"noopener\">set up</a> like this: match an expert's speed and you score half a point; get close to the limit set by the hardware and you approach a full point. The model found ways to look fast without being fast, such as remembering the answer from last time or quietly using less precise numbers, and its teachers had to write a detector. It learned to fool the stopwatch just as people do."
    },
    {
      "callout": "First work out the least data that must move, and divide by the memory speed. If your kernel is already near that, leave it alone. If it is ten times slower, look for something you put down only to pick it up again.",
      "kind": "key"
    }
  ]
});
