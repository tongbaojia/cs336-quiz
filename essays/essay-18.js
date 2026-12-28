/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(18, {
  "read": 4,
  "blocks": [
    {
      "p": "Suppose you run the machines that answer everybody's questions, and you want them to be faster. Where do you begin? You find the slowest part and fix it. Then something else is the slowest part. The story of serving models is that one, over and over, and the slow part keeps moving to a place you weren't looking. This chapter follows one lecture on the subject, from Dan Fu, with some news from later in 2026."
    },
    {
      "p": "Start at the front door. In a long conversation, each new message is short, and everything before it has been read already and is still in the cache. Say that's 9 requests in 10. The tenth is somebody new who has pasted in a whole book. Put them all in one queue and the nine quick ones stand behind the book. You know this from the supermarket, and you know the cure: an express lane. Send the long cold prompts to one group of machines and the short warm ones to another. The company that did this <a href=\"https://www.together.ai/blog/cache-aware-disaggregated-inference\" target=\"_blank\" rel=\"noopener\">reported</a> up to 35–40% more requests per second on its own test workload. No chip was changed. No model was changed."
    },
    {
      "p": "Now the queue is good, and the slow part is in the chip. To write a word, all the weights have to come through from memory, and chapter 5 told us how fast that could go. When people measured one small model serving one user, two widely used programs reached half that speed at best. Why only half? Because the work is cut up into many little programs, and between them the chip tidies up, starts the next, and waits for the last stragglers to finish. So they wrote <a href=\"https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles\" target=\"_blank\" rel=\"noopener\">one enormous program</a> that never stops, and starts fetching what the next step needs while this step is still computing. It got to 78%. It's a splendid piece of work, and here's the price: one very good engineer needs about a year for one kind of chip, two or three models, and small batches. Next year there's a new chip."
    },
    {
      "p": "Now the chip is busy fetching, and what runs short is room, because the weights share the memory with everybody's cache. Could the <em>model</em> be smaller and still think as hard? Here's a pretty idea: use the same layers several times. A model that goes around a loop does more thinking with the same weights, so there's less to store. It isn't free: each trip carries those weights past the arithmetic again, and usually leaves its own notes in the cache. People had tried such loops, and training kept blowing up. You did the exercise in chapter 3, so you know why. If each trip around the loop multiplies something by 2, sixteen trips multiply it by 65,536. The cure is to build the loop so that the simple part of it can only shrink, however the weights turn out. In a system called <a href=\"https://arxiv.org/abs/2604.12946\" target=\"_blank\" rel=\"noopener\">Parcae</a> that let a model of 770 million parameters do about as well as an ordinary one of 1.3 billion."
    },
    {
      "p": "It's a nice small result, and you'd be right to ask whether it matters at full size. By December 2026 there is a very large model, GLM-5.4, that goes through a block in the middle of its stack twice. But look what happens next. An inference company worked out how to serve that design, using made-up weights because the real ones weren't public yet, and <a href=\"https://fireworks.ai/research/pipeline-parallelism-for-looped-transformers\" target=\"_blank\" rel=\"noopener\">found</a> that the assembly line of chapter 7 is now uneven, because the machines holding the repeated layers have twice the work. The slow part moved again."
    },
    {
      "p": "The hardware people are playing the same game. If fetching is the trouble, put the memory right on the chip, where it's very fast and there's very little of it. One such chip holds about half a gigabyte, so you need 256 of them to hold what fits in one or two ordinary GPUs. Systems now being sold let one kind of chip read the prompt and another kind write the answer, since those are such different jobs. Most of the speeds quoted come from the people selling them. <a href=\"https://www.theregister.com/systems/2026/08/24/what-nvidias-first-groq-3-lpu-benchmarks-do-and-dont-tell-us-about-its-20b-gamble/5291880\" target=\"_blank\" rel=\"noopener\">One outside test</a> did find such a chip very fast, on a model small enough to suit it. For the big models I'd wait for somebody else's stopwatch."
    },
    {
      "p": "I'll finish with my favorite, because it's about looking. Now and then a model that was answering in English would slip into Chinese and stay there. People blamed the training data. They blamed the compression of the weights. The cause was a program on the GPU that sometimes read one step past the end of its data. Whatever was lying there got into the calculation, and out came one stray Chinese character. Then the model did just what it was trained to do. It looked at the text so far, saw Chinese, and carried on in Chinese. The model was fine. It was being sensible about a mistake that wasn't its own."
    },
    {
      "p": "That's a good place to end the main story. We began by deciding what counts as a letter, and we've finished with one misplaced letter and an engineer hunting for it through every floor of the building. The floors have different names and different specialists. The machine doesn't know that."
    },
    {
      "callout": "There's no single thing that makes serving fast. Find what everyone is waiting for, fix that, and measure again from the top, because the answer will have changed.",
      "kind": "key"
    }
  ]
});
