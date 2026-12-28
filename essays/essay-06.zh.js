/* "The Why" essay — 简体中文 (Lecture 6). 信达雅: technical terms kept in English;
   math \(..\), <code>/<strong>/<em>, numbers and $amounts preserved verbatim. Pure ES5 data. */
registerEssayZh(6, {
  "read": 3,
  "blocks": [
    {
      "p": "同一块 GPU，同一个函数 GeLU，两种写法：一种是一行普通的 PyTorch 表达式，另一种是 PyTorch 内置的版本。两个都对。按课上 profiler 的结果，前者在 kernel 里花了 3.39 ms，后者只要 0.31 ms。为什么会差 11 倍？"
    },
    {
      "p": "第一反应是慢的那个算得多。其实没有。公式一样，每个数都是那几次乘法、两次加法和一个 tanh。"
    },
    {
      "p": "差别出在步骤之间。PyTorch 把每个运算都当成一个独立的 GPU 程序来跑，这种程序叫 <strong>kernel</strong>。每个 kernel 先从 GPU 的主显存（HBM）读输入，算完再写回去，等下一个来取。九个运算就是九个 kernel，加起来要搬 22 份完整的张量。内置版本只有一个 kernel：读一次输入，中间结果全留在片上的寄存器里，最后写一次答案，总共两份。"
    },
    {
      "math": "\\frac{22 \\text{ 份张量}}{2 \\text{ 份张量}} = 11 \\text{ 倍流量}, \\qquad \\frac{3.39 \\text{ ms}}{0.31 \\text{ ms}} \\approx 11 \\text{ 倍时间}"
    },
    {
      "p": "把几步合成一个 kernel，叫 <strong>fusion</strong>。和它搭档的是 <strong>tiling</strong>。做 matmul 时，每个输入值都要用很多次，而整个矩阵在片上放不下，于是 kernel 每次只读进一小块 tile，把里面的数反复用够再换。用 64×64 的 tile，读显存的次数是「每做一次乘法就取两个数」的六十四分之一。把 fusion 和 tiling 合在一起，再加上一种能分段计算 softmax 的办法，就得到了 FlashAttention。"
    },
    {
      "p": "这些 kernel 由谁来写？简单的运算链交给编译器就行：调用一次 <code>torch.compile</code>，上面的 GeLU 就降到 0.34 ms。但编译器不会发明新算法。这时可以用 <strong>Triton</strong>：你用 Python 写清楚一个 tile 怎么处理，编译器负责把活分给各个线程。再往下是 <strong>CUDA</strong>，什么都能控制，也什么都得自己管。这份功夫有时很值：FlashAttention-2 在 H100 上只能跑到峰值的 35%，更贴近硬件重写的第 3 版最高能到 75%。代价是代码多得多，而且每出一代新芯片都得重新调。"
    },
    {
      "p": "设计得再好的 kernel，也可能因为代码里看不出来的原因而变慢。线程占的寄存器太多，能同时驻留的线程就少了；读的地址太分散，读进来的数据大半是浪费；148 个处理器分到 160 个同样大的 block，就得跑两轮，第二轮有 136 个处理器闲着。到底是哪一条在拖后腿，靠猜是猜不出来的，所以要<strong>先测量</strong>：先跑一遍预热，等 GPU 真正做完再看时间，再用 profiler 看清楚到底跑了哪些 kernel。"
    },
    {
      "callout": "写对一个 kernel，只要说清楚算什么；写快一个 kernel，还要想好每个数在用到之前放在哪里。让数据留在片上，多用几次，再拿计时结果来检验。",
      "kind": "insight"
    }
  ]
});
