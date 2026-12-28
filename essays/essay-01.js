/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(1, {
  "read": 4,
  "blocks": [
    {
      "p": "We want to teach a machine to read, and there is a difficulty before the first word. All the machine takes in is a list of whole numbers. So somebody has to decide what gets a number. It sounds like a job for a clerk. Let's do it and see what happens."
    },
    {
      "p": "First try: a number for every character. <code>Hello, 🌍! 你好!</code> has 13 characters, so it becomes 13 numbers. That seems fair, until you ask how many numbers you need in all. Unicode has about 150,000 characters, and the model must learn what each one means from seeing it used. Most of them it will see a handful of times. You are paying for a huge table that is mostly guesswork."
    },
    {
      "p": "Second try: the computer already stores text as bytes, and a byte has only 256 values. The greeting is 20 bytes. The table is now tiny, and nothing can ever be missing from it, because every text there is or will be is made of the same 256 pieces. This looks like the perfect answer. What's wrong with it?"
    },
    {
      "p": "Count the work. A Transformer compares each position with every position before it, so twice the length means four times the comparisons. A page of English that a modern tokenizer cuts into 1,000 pieces is about 4,000 bytes. Four times as long, sixteen times the comparisons, for the same page with the same meaning in it."
    },
    {
      "p": "Third try: go the other way and number whole words. Now the page is short, but the list of words never ends. There are names, typos, and words somebody will make up tomorrow. Older systems replaced anything not on the list with one symbol, <code>UNK</code>, and it tended to be the interesting word in the sentence that went missing."
    },
    {
      "p": "So a small table makes long sequences, and a large table is full of things you rarely see. Once you say it that way you can guess what to do: give common strings their own number and spell out the rare ones. And you don't have to decide which strings are common. You can count."
    },
    {
      "p": "Take <code>the cat in the hat</code>, 18 characters. Look for a pair of neighbors that shows up most often. Several are tied at two, so pick <code>t</code>+<code>h</code> and glue them: 16 pieces. Now <code>th</code>+<code>e</code>: 14. Now <code>the</code> and the space after it: 12. Nobody told the procedure that <em>the</em> is an English word. It found that out by counting. Run it on a mountain of text, keep gluing until you have 100,000 or 200,000 pieces, and you have <strong>byte-pair encoding</strong>, BPE. It started in 1994 as a trick for compressing files, was borrowed for machine translation in 2016, and nearly every large language model today uses some version of it. If you start from bytes, the rarest string can still be spelled out, so <code>UNK</code> is gone."
    },
    {
      "p": "Counting has its price, and you have probably seen the bill without knowing what it was for:"
    },
    {
      "list": [
        "People laugh when a model miscounts the letters in <em>strawberry</em>. But <code>␣strawberry</code>, with the space in front, is one piece. The model was handed a number, and nobody showed it the letters.",
        "<code>1234</code> is cut <code>123|4</code> and <code>12345</code> is cut <code>123|45</code>. Try doing long addition when the columns move around like that.",
        "If the counting is done mostly on English, other languages get spelled out in crumbs. With one OpenAI tokenizer the same greeting cost 27 tokens in English and 90 in Hindi. A later one, with twice as many pieces, brought that to 24 and 31."
      ]
    },
    {
      "p": "It is a little embarrassing. We let the network learn nearly everything, and then we freeze the alphabet by hand before it starts. Why not let it learn that too? People are trying. The company behind one such design, H-Net, <a href=\"https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2\" target=\"_blank\" rel=\"noopener\">reports</a> that a BPE model needs about 1.28 times the training compute to reach the same loss, while a plain Transformer on bytes needs about 9 times. Another project, <a href=\"https://arxiv.org/abs/2512.15586\" target=\"_blank\" rel=\"noopener\">Bolmo</a>, converts a finished model to bytes for less than 1% of a typical pretraining budget. These are small models by today's standards, and the people measuring are the people building. As of December 2026 the big ones still ship with BPE. Whether that is because it is better at that size or because nobody wants to bet a giant run on finding out, I don't think anyone can tell you yet."
    },
    {
      "callout": "A tokenizer gives short codes to common things and long codes to rare ones, so the model does less work per page. The rest of this book asks the same question of other parts: for this much computing, which arrangement wastes the least?",
      "kind": "insight"
    }
  ]
});
