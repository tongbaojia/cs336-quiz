/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(7, {
  "read": 3,
  "blocks": [
    {
      "p": "Four people sit around a table, each with a card that has four numbers on it. They want the four column totals, and at the end everyone should have all of them. They can only pass notes. What's the best way?"
    },
    {
      "math": "\\begin{matrix} \\text{rank 0:} & 0 & 1 & 2 & 3\\\\ \\text{rank 1:} & 1 & 2 & 3 & 4\\\\ \\text{rank 2:} & 2 & 3 & 4 & 5\\\\ \\text{rank 3:} & 3 & 4 & 5 & 6 \\end{matrix}"
    },
    {
      "p": "Most people say: send all the cards to one person, who adds them up and sends out the answer. That works, and that one person does all the reading and writing while the other three look out the window. With a thousand people at the table it is hopeless."
    },
    {
      "p": "Here is a better way. Give each person one <em>column</em> to be responsible for. Everybody sends each number to the person who owns its column, and now the first person has 6, the second 10, the third 14, the fourth 18. Then everyone tells everyone their total. Nobody was special, and each person sent out one and a half cards' worth of numbers. Try it with a thousand people and longer cards, and each still sends only about two cards' worth. That little trick, called an <strong>all-reduce</strong>, is what most large-scale training is built on. (The first half, where each has one total, is a <em>reduce-scatter</em>. The second is an <em>all-gather</em>. Remember that there are two halves. The next chapter gets something for nothing by stopping in the middle.)"
    },
    {
      "p": "Why do we need this at all? A 70-billion-parameter model in training takes 1.12 TB, so it doesn't fit on one chip. And if it did, one H100 at half its promised speed would need about 400 years to train it on 15 trillion tokens. We have to cut the job up. There are three ways to cut it, and it pays to do them once on something tiny: a network of four 1,024 by 1,024 matrices, a batch of 128 examples, four GPUs."
    },
    {
      "list": [
        "<strong>Cut the data.</strong> Each GPU gets a full copy of the model and 32 of the examples. At the end of the step they all-reduce their gradients, so the copies stay identical. Each GPU sends 24 MiB per step, however big the batch is. It's simple, and saves no memory at all: everybody has everything.",
        "<strong>Cut the width.</strong> Each GPU gets a quarter of every matrix, so the weights take a quarter of the memory. But each layer needs the <em>whole</em> output of the layer before, so the four must stop and trade pieces after every layer. That's only 1.5 MiB on the way forward here, in four stops where nobody can do anything until everyone is done.",
        "<strong>Cut the depth.</strong> Each GPU gets one of the four layers and hands its result to the next, as on an assembly line. It sends 512 KiB per handoff. The trouble is that while the first batch is in the first layer, the other three GPUs have nothing to do."
      ]
    },
    {
      "p": "You see there is no best one. One wastes memory, one is always waiting for the mail, one has idle hands. (Don't go by the megabytes in this toy. The data cut talks once per step, and its traffic doesn't grow with the batch. The width cut interrupts every layer, and its traffic does.) What decides is how good your mail service is, and it's very uneven. A B200 reads its own memory at 8 TB per second. The GPUs in its own box are reached at 0.9. The next box is reached through a port that does 0.05, eighteen times slower than that. So you do the chatty kind of cutting inside the box and send only quiet traffic outside."
    },
    {
      "p": "There is one surprise waiting for you when you write the program. All the GPUs run the same script, and a collective operation needs all of them to show up. Suppose you write \"if I am rank 0, compute the average loss and print it\", and computing the average is an all-reduce. Rank 0 makes the call and waits for the others. They're not coming. They went past that line long ago. Nothing crashes and nothing is printed. The job sits there, using electricity, until some timeout puts it out of its misery."
    },
    {
      "callout": "The three cuts are three answers to the question of what to pay with: memory, waiting, or idle time. Next we see what real training runs do, which is to pay a little of each.",
      "kind": "key"
    }
  ]
});
