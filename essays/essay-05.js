/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(5, {
  "read": 3,
  "blocks": [
    {
      "p": "Imagine the fastest cook in the world, with a very slow assistant who fetches from a pantry down the street. You order one fried egg. The cook needs a second. The assistant needs ten minutes. Would a faster cook help?"
    },
    {
      "p": "This is the state of a modern GPU. An H100 can do about 990 trillion operations a second, and in that second its memory can deliver about 3.35 trillion bytes. Divide one by the other. For each byte that comes through the door, the chip has time for about 295 operations. If your problem gives it fewer than that to do, it stands and waits."
    },
    {
      "p": "Try the simplest layer there is: go through a list of numbers and replace the negative ones with zero. For each number you read 2 bytes, do one operation, and write 2 bytes back. A quarter of an operation per byte, and the chip wanted 295. It is running at less than a tenth of a percent of its speed, and that is with a perfect program. If you buy a chip with twice the arithmetic and the same memory, this layer runs exactly as fast as before."
    },
    {
      "p": "Then how does anyone get good use out of these things? By finding work where each byte is used many times. Multiply two \\(n\\times n\\) matrices. You fetch on the order of \\(n^2\\) numbers and do on the order of \\(n^3\\) operations, because each number meets a whole row or column of the other matrix. So the work per byte <em>grows</em> with the size, at best as \\(n/3\\). Set that equal to 295 and you find that at about \\(n=900\\) the cook is finally busy. Below that, the pantry sets the pace; above it, the arithmetic does. Drawn as a graph, this has a slope and then a flat top, and people call it the <strong>roofline</strong>."
    },
    {
      "p": "This is a good part of the reason neural networks look the way they do. Matrix multiplication may not be how a brain does it, but it is the operation this hardware is happiest with, so designs that lean on it get trained faster, tried more often, and improved more. It's fair to wonder what we'd be using if chips had grown up differently."
    },
    {
      "p": "The same picture explains why talking to one user is expensive. To write one word for one person, the chip fetches every weight and uses each one once. That's about 1 operation per byte: a third of a percent of its speed. Serve 64 people together and each weight, once fetched, is used 64 times. Counting only the weights, that takes you to about a fifth of full speed, for the same fetching. (Chapter 10 adds what else has to be fetched.) This is why your request is almost always sharing a chip with strangers."
    },
    {
      "p": "One simplification I should own up to. I made it sound as though the cook waits first and cooks after. A good chip fetches the next thing while working on this one, so if the arithmetic takes 3 ms and the moving takes 10 ms, the job takes about 10, and speeding up the arithmetic gives you nothing. In real programs the overlap is never perfect, and there are other ways to lose time too. The rule tells you the best you could hope for. It doesn't promise you'll get it."
    },
    {
      "p": "Will this get better by itself? So far it has gone the other way. Over about twenty years, peak arithmetic grew some 600 times more than memory speed did. The newest chips have a good deal more memory bandwidth, but they've added arithmetic too. The ratio was about 280 for a B200 and is about 210 for its successor, Rubin. That's better, and it is still a couple of hundred operations for every byte. Part of the answer has been to use shorter numbers. Half the bits means half the fetching, and short multipliers are smaller, so you can fit more of them."
    },
    {
      "callout": "When something is slow, ask which one is waiting, the cook or the assistant. Most of the speedups in the next few chapters come from making fewer trips to the pantry.",
      "kind": "insight"
    }
  ]
});
