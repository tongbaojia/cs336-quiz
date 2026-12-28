/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(2, {
  "read": 3,
  "blocks": [
    {
      "p": "Somebody hands you 1,024 H100 GPUs and asks how long it will take to train a model with 70 billion parameters on 15 trillion tokens. You have a napkin. You can get this right to within a factor of two or so, and you only need to know one thing: how many multiplications and additions each parameter costs."
    },
    {
      "p": "So think about what one weight does. A number comes in, gets multiplied by the weight, and is added to a running sum. One multiply, one add: 2 operations per token on the way forward."
    },
    {
      "p": "Now the way back. The model's one exercise is to guess the next token of a text. The <em>loss</em> measures how surprised it was by the right answer, and training means turning the weights to make that surprise smaller. To do that, we need to know how the loss would change if we nudged the weight. But we also need to know how it would change if we nudged the <em>input</em>, because that input was made by the layer below, and that layer is waiting to hear how it did. Each of these is a matrix multiplication the same size as the first. So backward costs 2 and 2, which is 4, and the total is 6:"
    },
    {
      "math": "\\text{FLOPs} \\approx 6 \\times \\text{parameters} \\times \\text{tokens}"
    },
    {
      "p": "Multiply it out. \\(6 \\times 70\\text{B} \\times 15\\text{T} = 6.3\\times10^{24}\\) operations. An H100 promises 989.5 trillion a second in the 16-bit format we train in. Nobody gets what is promised; about half is good. So 1,024 of them do about \\(5\\times10^{17}\\) a second, and you divide: 144 days. (The comparisons of chapter 1 are left out. For short texts they are a small extra; for very long ones they are not.)"
    },
    {
      "p": "If your colleague says three weeks, one of you has made a mistake, and it is worth finding out who before the electricity bill arrives."
    },
    {
      "p": "Memory works the same way. Ask what has to be kept for each weight. There is the weight. There is its gradient. And the usual optimizer, Adam, keeps two running averages for each weight, one of the gradient and one of its square, so it knows how big a step to take. Four numbers at 4 bytes each: 16 bytes per parameter. For 70 billion parameters that is 1.12 TB, or 14 H100s full to the top before you have stored a single activation. Now you know why so much of this book is about using many chips at once."
    },
    {
      "p": "Four bytes per number seems generous. Can't we use two? Mostly, yes, and there is a pretty puzzle in the \"mostly\". In the 16-bit format called bf16, the next number after 1 is about 1.008. So what is 1.0 plus 0.003? It is 1.0. The small number was simply lost. Now remember what training is: a weight near 1, and a million tiny nudges. In bf16 you could nudge it all day and it would never move. So the multiplying is done with short numbers, where a little coarseness does no harm, and the adding-up is done on a master copy with long ones."
    },
    {
      "p": "You can push this further than people expected. Give 16 neighbors a shared scale and each needs only 4.5 bits. NVIDIA pre-trained Nemotron 3 Super on 25 trillion tokens with most of its weight matrices in that format. The sensitive parts, such as the embeddings and the last layers, stayed in 16 bits."
    },
    {
      "p": "One warning about the napkin. It was drawn for a model that uses all its weights on every token, and most of the big open models no longer do. Kimi K3 <a href=\"https://arxiv.org/abs/2607.24653\" target=\"_blank\" rel=\"noopener\">holds</a> 2.8 trillion parameters and uses about 104 billion of them for any one token. So there are two different numbers to put in. For <em>time</em>, use what works: \\(6\\times104\\text{B}\\) per token. For <em>memory</em>, use what sits there: at 16 bytes each, 2.8 trillion parameters want about 45 TB, asleep or not. Mix those up and you are wrong by a factor of 27. (The 16 bytes are a convention, too. Change the optimizer or the number format and you count again.)"
    },
    {
      "callout": "The answer is rough, and it is supposed to be. A napkin cannot tell 144 days from 130. It can tell 144 days from ten years, and that is the first thing you need to know about a plan.",
      "kind": "key"
    }
  ]
});
