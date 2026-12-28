/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(20, {
  "read": 4,
  "blocks": [
    {
      "p": "You want to teach by reward. The model writes a program, you run the tests, and it gets 1 or 0. In most chapters, learning meant asking which way to turn each knob to make the result a little better, and calculus gave the answer. But try it here. Change one weight by a hair and the program comes out the same, and so does the score. Change it a bit more and it's a different program, with the score jumping from 0 to 1. A unit test has no slope. So what do we differentiate?"
    },
    {
      "p": "The way out is to notice that there's something smooth nearby. The score of a given program doesn't change smoothly, but the <em>probability</em> that the model writes that program does. So leave the test alone. Turn the knobs that make good programs more likely. A line of algebra gives"
    },
    {
      "math": "\\nabla\\,\\mathbb{E}[R] = \\mathbb{E}\\big[\\,R(a)\\,\\nabla\\log\\pi(a)\\,\\big]"
    },
    {
      "p": "and the thing to see is where the \\(\\nabla\\) is on the right. It's on the probability \\(\\pi(a)\\) of an answer \\(a\\), and never on the reward \\(R\\). You can use anything as a reward, as long as somebody can tell you its value: a test, a judge, a person with a clicker. In words: try something, and make it more likely in proportion to how well it went."
    },
    {
      "p": "That's correct, and if you use it like that you'll be miserable. Let's see why with the smallest example there is. There are two situations and two possible actions in each. In the first, the actions pay 11 and 9. In the second they pay 0 and 2. The model starts by choosing at random, half and half."
    },
    {
      "p": "In the first situation it happens to pick the worse action. It got 9! So we push hard toward the worse action. In the second, it happens to pick the better one. It got 2. We push a little. On average, over a great many tries, it all comes out right, because 11 pushes harder than 9. But any single try may tell you something quite wrong. With even odds the arithmetic is simple: the push toward the better action is half the reward, with a plus sign if you tried that one and a minus if you tried the other. So in the first situation the single tries say 5.5 or −4.5, and the true push, their average, is 0.5."
    },
    {
      "p": "You see the trouble. A reward of 9 sounds good until you hear that the usual reward here is 10. So subtract the usual. The first situation has an average of 10, so the two actions score +1 and −1. The second has an average of 1, so they score −1 and +1. Work out the push again and <em>both</em> actions in the first situation now say exactly 0.5. In this little example all the noise is gone. This is called a <strong>baseline</strong>."
    },
    {
      "p": "Is that cheating? We changed the rewards. But we took the same amount off every action in a situation, and if you ask for <em>everything</em> to be more likely by the same amount, nothing happens, because probabilities have to add up to 1. So the average push is just what it was, and most of the nonsense is gone. Most of what came later is a way of getting a good baseline, or of using each expensive try more than once."
    },
    {
      "p": "The second is where <strong>PPO</strong> comes in. Writing answers is slow, so you'd like to learn from a batch several times. But after the first step the model has changed, and the answers came from the old one. You can correct for it by weighting each word by how much more likely the new model is to write it. That's sound as long as the two are close. So PPO stops paying once a good word has become about 20% more likely than it was, or a bad one 20% less. It says, in effect: you've had your credit for this one, now go and get fresh data."
    },
    {
      "p": "And where does the \"usual reward\" come from? The older way is to train a second network, often as big as the first, to predict it. With a language model there's an easier way. Ask the same question several times and take the average! Four answers with rewards 1, 1, 0, 0 have an average of ½, so the first two go up and the last two go down. That's <strong>GRPO</strong>, the method of chapter 16, and the second network has disappeared. You pay by writing more answers. And if all four score the same you learn nothing."
    },
    {
      "p": "One more thing can go wrong, and it isn't in the mathematics. Suppose the task is to sort 3, 1, 0, 2, and to be encouraging you give a point for each number that appears and a point for each neighboring pair in order. The model answers 0, 3, 1, 2. That's wrong. It gets 6 points out of 7. It will be quite content with that, and so would you be, if you only looked at the average reward."
    },
    {
      "callout": "You can't take the slope of a test, but you can take the slope of the chance of passing it. The rest is asking \"better than what?\", and making sure the points are for the thing you wanted.",
      "kind": "insight"
    }
  ]
});
