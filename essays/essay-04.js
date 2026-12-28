/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(4, {
  "read": 4,
  "blocks": [
    {
      "p": "You are reading a long novel, and on page 400 a character says, \"I told you never to open that door.\" What door? You have three ways to find out."
    },
    {
      "p": "You can reread the first 399 pages. It always works, and it takes all night. That is ordinary attention: each new word is compared with every word before it. You can check notes you kept while reading. That's quick, however long the book, but you'll be sorry if you didn't write down the door. Or you can look in an index, find the few pages that mention a door, and read only those carefully. (Rereading only the last few pages is cheap too, and many models do that in some layers, but it won't find this door.) The cheaper kinds of attention that can reach back that far are nearly all one of these two: <strong>notes</strong> or an <strong>index</strong>."
    },
    {
      "p": "Notes first, because the arithmetic is surprising. Each word makes three vectors: a query (what I'm looking for), a key (what I can be found by) and a value (what I hand over). Stacked up, they are Q, K and V. Softmax turns each row of match scores into shares that add up to 1. So, leaving softmax aside for a moment, attention computes \\((QK^\\top)V\\). For 128,000 words and vectors of 128 numbers, \\(QK^\\top\\) is a table with 16 billion entries. But multiplication doesn't care where you put the parentheses, and \\(Q(K^\\top V)\\) gives the same answer with a middle table of 128 by 128. That is a thousand times fewer multiplications for moving a parenthesis! What's the catch? Softmax sits on the big table and won't let you regroup. So you drop softmax, and the small table becomes a running summary of the past. It is a notebook with a fixed number of pages."
    },
    {
      "p": "Watch what happens in the notebook. Under \"door\" it says 2. New information comes in: door is 7. The simplest method just adds, and now the line says 9, which is neither. A better one, Gated DeltaNet, first checks what the line says and writes the difference, so you read 7. That is a big improvement, but the notebook still has only so many lines. With enough doors in the story, something gets written over."
    },
    {
      "p": "An index throws no page away, though it can fail to open the right one. DeepSeek's version runs a tiny, cheap scorer over all the earlier words, picks the best 2,048, and does proper attention on those. DeepSeek put the cost of generating with a 128,000-token context at about $0.30 per million tokens, down from about $2.20. But the scorer still looks at every word, and every word has to be kept on the shelf."
    },
    {
      "p": "So which is better? In one test, the GLM-5 team took a model and gave half its layers notebooks. Its score at finding things in long texts fell from 75 to 64. One company, MiniMax, shipped a model that mostly took notes, went back to full rereading in the next one, and then moved to an index. That looks like dithering, and I think it is just what an open question looks like. By the end of 2026 many of the newest designs <a href=\"https://sebastianraschka.com/llm-architecture-gallery/\" target=\"_blank\" rel=\"noopener\">do both</a>: typically three layers take notes, and the fourth looks back at the text, often with an index. Nobody has shown that three to one is the right mix in general. It is what several good teams ended up with."
    },
    {
      "p": "Now the other half of the layer. After looking around, each word goes through a big block of stored knowledge, the feed-forward network. Here too the plain model does something silly: it consults <em>every</em> weight about <em>every</em> word. If you walk into a library with a question about frogs, you don't ask the whole staff."
    },
    {
      "p": "So hire many clerks and send each word to a few. DeepSeek-V3 has 256 in each such layer and asks 8, plus one who always answers. It stores 671 billion parameters and uses 37 billion per word. This is a <strong>mixture of experts</strong>, and \"expert\" is a flattering name. When the makers of one model, Mixtral, looked at who handled what, biology papers and philosophy papers went to much the same clerks, while the indentation in computer code always went to the same few."
    },
    {
      "p": "There is a trap in hiring clerks. The one who gets a few more questions early on learns more, so gets better, so gets more questions, and soon three clerks do everything while the rest play cards. Training has to keep pushing work toward the idle ones."
    },
    {
      "p": "And there are two bills. The idle clerks still need chairs: all 671 billion parameters must sit in memory. And if they sit on different machines, every word has to be mailed to its clerks and back at every layer, and all the machines must wait for the mail."
    },
    {
      "callout": "Both halves use one trick: spend effort where it is likely to matter. It works when the cheap guess about <em>where</em> is good, and when the guess is wrong the model won't know what it missed.",
      "kind": "key"
    }
  ]
});
