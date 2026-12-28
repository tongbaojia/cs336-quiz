/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(1, {
  "read": 3,
  "blocks": [
    {
      "p": "Building a language model means spending a fixed budget. You have so much computing time and so much text, and you want the best model they can buy. How should you spend them?"
    },
    {
      "p": "The obvious answer is to get a bigger budget. Language models did improve as they grew, and the “bitter lesson” of AI research is often quoted as saying that scale is all that counts."
    },
    {
      "p": "But waste grows with the budget. If a small experiment runs at half the speed it should, you wait a little longer. If a $100M training run does, $50M is gone. The course puts it in one line: <strong>accuracy = efficiency × resources</strong>. The two multiply, so doing the same work with half the compute is worth as much as twice the hardware. Such gains are real. Between 2012 and 2019, better algorithms cut the compute needed to match AlexNet, a famous image classifier, by 44×. Moore's law would have given about 11×. So the lesson is better read this way: <em>algorithms that scale are what matter</em>."
    },
    {
      "p": "The first place to use this idea comes before the model has done anything. A model reads numbers, so text has to be cut into pieces, and every distinct piece gets a number. How big should a piece be?"
    },
    {
      "p": "<strong>Words</strong> seem natural, and they keep the sequence short. But new words never stop coming, and a word that is not on the list turns into “unknown”. Its content is lost. So go to the other extreme and use <strong>bytes</strong>, the units in which a computer stores text. There are only 256 of them, and they can spell anything. Now the sequence is too long. An English text has about four times as many bytes as the pieces a good tokenizer would cut it into, and attention compares every piece with every other one. Four times the length means sixteen times the comparisons."
    },
    {
      "p": "<strong>Byte-pair encoding</strong> (BPE) lets the text decide. Start with bytes. Find the two neighbors that appear together most often, make them one new piece, and repeat. On <code>the cat in the hat</code>, the first three merges build <code>th</code>, then <code>the</code>, then <code>the</code> with its space, and 18 pieces become 12. After 100,000 merges or more, a common word is one piece and a rare word is several. Nothing is ever unknown, because the bytes are still there to fall back on."
    },
    {
      "p": "The price is that the pieces are fixed before training starts, and the model has to live with them. It sees <code>hello</code> and <code>␣hello</code>, with a space in front, as two unrelated numbers. It cannot see the letters inside a piece, which makes spelling hard. And a language that was rare in the text is cut into more pieces, so the same message costs more. Researchers have built models that read bytes directly, but none has replaced BPE in the largest models so far."
    },
    {
      "callout": "The rest of the course asks the same question of every other part: where does the compute go, and what can we do without? Small models are good for learning how to ask. Be careful with their answers: in Meta's OPT family, attention takes half of the compute at 760M parameters and only a fifth at 175B.",
      "kind": "insight"
    }
  ]
});
