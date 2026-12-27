/* CS336 Companion — cartoon books. Page 1 of each book is the gist of the lecture; "section" is the
   lecture section a page explains, and lecture.js links back from there. Pictures: assets/comics/<name>.avif */
window.CS336.COMICS = [
  {
    "id": 1,
    "title": "Make every brick count",
    "gist": "With a fixed budget, the better model comes from wasting less, and gluing common letters into tokens is the first saving.",
    "pages": [
      {
        "name": "01-gist",
        "title": "Build it yourself, waste less",
        "section": null,
        "alt": "Three panels. A child puzzles over a locked box with a robot inside. The child builds a robot with a budget of 8 bricks. Two towers use the same 8 bricks: one wastes 4 and stands 4 high, the other uses all 8 and lifts its robot twice as high.",
        "caption": "The robot is a language model, the bricks are compute and data, and tower height is accuracy. The course opens the closed box, builds every part, and asks what the best model for a fixed budget is: <strong>accuracy = efficiency × resources</strong>. Real accuracy does not rise in even steps like a tower, and no real run wastes nothing."
      }
    ]
  },
  {
    "id": 2,
    "title": "Count before you build",
    "gist": "Two simple counts, bytes to store and FLOPs to compute, tell you whether a training run fits and how long it takes.",
    "pages": [
      {
        "name": "02-gist",
        "title": "Two counts before you start",
        "section": null,
        "alt": "Three panels. A child faces an empty shelf with 8 slots and a blank week, asking if the job fits and how long it takes. The child counts 8 bricks and 6 jobs. The shelf is full with 8 bricks, and at 2 jobs a day the work ends after 3 days.",
        "caption": "The top row is memory: bricks are bytes and the shelf is GPU memory. The bottom row is compute: job cards are FLOPs, and jobs per day is the speed you really get, which is well below the advertised peak. <strong>Count both before you ask for a cluster.</strong>"
      }
    ]
  },
  {
    "id": 3,
    "title": "Same robot, better parts",
    "gist": "The Transformer's frame has barely changed since 2017; most teams have settled on the same few part swaps for stability and cheaper serving.",
    "pages": [
      {
        "name": "03-gist",
        "title": "Same frame, four new parts",
        "section": null,
        "alt": "Three panels. A robot with four gray parts on its chest stands for the 2017 model. A builder picks four new colored parts. Three teams each show a robot with the same four colored parts.",
        "caption": "The robot is the Transformer: its frame of attention, feed-forward layers and residual connections has stayed since 2017. The four swapped parts are <strong>pre-norm, RoPE, SwiGLU and grouped-query attention</strong>, one per page from here. Not every model uses all four, and part of the agreement is teams copying each other."
      }
    ]
  },
  {
    "id": 4,
    "title": "Ask the right expert",
    "gist": "Spend less on every token: replace quadratic attention with fixed-size state or sparse picks, and wake only a few expert networks.",
    "pages": [
      {
        "name": "04-gist",
        "title": "Big model, small bill per token",
        "section": null,
        "alt": "Three panels with four numbered workers each. In a dense layer all four work on the token CAT. With a router only worker 3 works on it. In the last panel four tokens go to four different workers, so everyone is busy.",
        "caption": "The workers are parts of one feed-forward layer. A dense layer uses all of them for every token; a <strong>mixture of experts</strong> sends each token to only a few, so the layer can grow without more work per token. All four still take up memory, and real routers often pick more than one expert."
      },
      {
        "name": "moe",
        "title": "One token wakes two rooms",
        "section": "why-moe",
        "alt": "A building with eight expert rooms. A router at the front desk sends one token to rooms 2 and 7, where workers are awake; the other six rooms hold sleeping workers. A combiner merges the two results.",
        "caption": "Each room is an <strong>expert</strong>. All eight have to be built and heated (weight memory), but only two do any work for this token (compute). Where the picture simplifies: a real batch sends thousands of tokens at once, and other tokens wake other rooms."
      }
    ]
  },
  {
    "id": 5,
    "title": "Feed the hungry GPU",
    "gist": "A GPU can calculate far faster than its main memory can deliver numbers, so fast code makes few trips and reuses what it fetched.",
    "pages": [
      {
        "name": "05-gist",
        "title": "Fast hands, slow deliveries",
        "section": null,
        "alt": "Three panels with six kids. First, all six print stars at once. Second, a wagon brings one stamp from a far shed marked HBM; one kid prints a star and five wait. Third, the stamp stays on a tray marked SRAM and all six kids print a star with it.",
        "caption": "Kids are GPU threads, the stamp is a number from memory, and each star is one calculation. HBM is slow, so using each number once leaves most of the GPU waiting; keeping it in nearby SRAM and <strong>reusing</strong> it feeds many calculations per trip. Matrix multiply can reuse numbers this way; ReLU uses each only once, so there the cure is fewer trips."
      },
      {
        "name": "divergence",
        "title": "One baton, two parts",
        "section": "execution-model",
        "alt": "Six musicians with alternating violins and drums under one conductor. In step 1 only the violinists play while the drummers wait; in step 2 the drummers play and the violinists wait.",
        "caption": "The conductor can give one instruction at a time, so the <code>if</code> players and the <code>else</code> players take turns, and the piece lasts as long as both parts together. That is <strong>control divergence</strong>. Six players stand for the 32 threads of a warp."
      },
      {
        "name": "memory",
        "title": "Farther away, bigger and slower",
        "section": "memory-hierarchy",
        "alt": "A toy workshop with four storage levels at growing distance: a builder's hands for registers, a table tray for shared memory, a room shelf for the L2 cache, and a giant far-away tower for HBM.",
        "caption": "Hands are registers, the table's tray is a block's shared memory, the room shelf is L2, and the far tower is HBM. <strong>Each step away holds more and takes longer to reach</strong>. Where the picture simplifies: L2 is a hardware cache, so nobody decides what goes on that shelf."
      },
      {
        "name": "fusion",
        "title": "Fusion saves trips, not work",
        "section": "kernel-tricks",
        "alt": "Left: three workers at separate benches cut, paint and glue, and arrows show a trip from the HBM shed and back for every step. Right: the three share one bench and pass the block along, with one trip in and one trip out.",
        "caption": "Both halves cut, paint and glue the same block. On the left each step is its own <strong>kernel</strong>, so the half-finished block goes back to HBM every time. On the right the three steps are <strong>fused</strong> into one kernel, and it stays on the bench until it is done."
      }
    ]
  },
  {
    "id": 6,
    "title": "The one-trip workshop",
    "gist": "Measure first, then write kernels that keep work in fast on-chip memory, all the way to attention that never stores its score matrix.",
    "pages": [
      {
        "name": "06-gist",
        "title": "Cut the trips, keep the math",
        "section": null,
        "alt": "Left: three workers each make their own round trip to a far shed marked HBM. Middle: the same three workers share one bench marked SRAM with one trip in and one out. Right: a worker handles one small tile at the bench while a giant sheet is crossed out.",
        "caption": "In one BERT profile, the steps other than matrix multiply did about 0.2% of the math but took about 39% of the time, mostly moving data. One <strong>kernel</strong> (a program that runs on the GPU) that does several steps on-chip saves the trips between them. FlashAttention does this for attention, one small tile of scores at a time, and the answer is still exact."
      }
    ]
  },
  {
    "id": 7,
    "title": "Same script, different slice",
    "gist": "Every GPU runs the same short program on its own slice, and a few communication calls turn the pieces into one training step.",
    "pages": [
      {
        "name": "08-gist",
        "title": "One program, four workers",
        "section": null,
        "alt": "Three panels. Four children numbered 0 to 3 hold identical scripts. Each works on the slice of a long block that has their number. Then all four pass pieces to and from a table where the four slices sit together.",
        "caption": "The kids are four processes, one per GPU, all running the same code, and the number on each is its <strong>rank</strong>, which decides the slice it handles. A communication call combines the pieces, and if one rank skips the call, the others wait and the job hangs. The table stands for the network: GPUs send to each other, with no shared table in the middle."
      }
    ]
  },
  {
    "id": 8,
    "title": "Many hands, one model",
    "gist": "A model too big for one GPU is split across many, and the best split keeps the heaviest communication on the fastest links.",
    "pages": [
      {
        "name": "07-gist",
        "title": "Split the model, mind the talking",
        "section": null,
        "alt": "Three panels. A child cannot fit a big four-piece block into one small memory cubby. Four children each store one piece. Pairs of children share rooms, with thick fast arrows inside each room and one thin slow arrow between the rooms.",
        "caption": "The big block is a model with its training state, a cubby is one GPU's memory, and a room is one machine. Links inside a machine are about 9 times faster than links between machines, so the splits that talk most stay in one room. Not every method cuts the model: plain data parallelism cuts the batch instead."
      },
      {
        "name": "allreduce",
        "title": "All-reduce in two moves",
        "section": "collectives",
        "alt": "Three children each start with one red, one blue and one yellow brick. After reduce-scatter each child holds a stack of three bricks in one color. After all-gather every child holds all three stacks.",
        "caption": "A brick is one GPU's gradient for one slice of the parameters, and stacking is summing. After <strong>reduce-scatter</strong> each GPU holds the full sum for a single slice; <strong>all-gather</strong> then copies the finished slices to everyone. The two together are an all-reduce. The ring that carries the bricks is not shown."
      },
      {
        "name": "fsdp",
        "title": "FSDP borrows a layer just in time",
        "section": "zero-fsdp",
        "alt": "Left: four children each keep only their own color of puzzle piece for layers 1, 2 and 3. Right: they share copies so that each has a complete four-piece puzzle for layer 2, then throw the copies in a bin.",
        "caption": "In <strong>FSDP</strong>, at rest, each GPU stores a quarter of every layer. To run layer 2, everyone all-gathers the missing pieces, uses the whole layer, then frees the copies. Not shown: gradients come back through a reduce-scatter, and the next layer is fetched while this one computes."
      },
      {
        "name": "parallel",
        "title": "Two ways to cut the tower",
        "section": "model-parallel",
        "alt": "Left: a four-floor house where each child owns one whole floor and parcels move up floor by floor. Right: a house split into four vertical color columns, so all four children work on every floor and synchronize at each one.",
        "caption": "The house is one tower of layers. <strong>Pipeline parallel</strong> gives each GPU whole floors and passes numbered microbatches upward. <strong>Tensor parallel</strong> gives each GPU a slice of every floor, so all of them must sync before moving on. One floor stands for one layer or more; Megatron syncs twice per layer in the forward pass."
      }
    ]
  },
  {
    "id": 9,
    "title": "Small robots, big bets",
    "gist": "You can only afford the big training run once, so fit the trend on small cheap runs and let it plan the big one.",
    "pages": [
      {
        "name": "09-gist",
        "title": "Small runs predict the big one",
        "section": null,
        "alt": "Three panels. A child with one sack of coins looks at the faint outline of a giant robot. Three small robots of growing size have 8, 4 and 2 mistakes. The giant robot is built and has 1 mistake, right where the trend pointed.",
        "caption": "The robots are language models and the red bricks are their mistakes. The full-size run is too expensive to repeat, so you train a few small models, fit the trend, and read off what the big one should do. Real trends drop more slowly than this one, and they can fail far outside the range you tested."
      }
    ]
  },
  {
    "id": 10,
    "title": "One trip per word",
    "gist": "Generating text is slow because every step rereads the model from memory, so faster serving means smaller loads or more words per load.",
    "pages": [
      {
        "name": "prefill",
        "title": "Same model, two different jobs",
        "section": "prefill-decode",
        "alt": "Left: four children read the words once, upon, a, time all at once and file notes in a KV cache cabinet. Right: a single writer rereads all four notes to produce one new word, there, while helpers sleep.",
        "caption": "<strong>Prefill</strong> keeps every worker busy because the whole prompt is known. <strong>Decode</strong> writes one word, yet must reread every saved note first, so the arithmetic units wait on memory. The writer also rereads the model's weights for each word, which the picture leaves out."
      },
      {
        "name": "batching",
        "title": "Refill the seat at once",
        "section": "batching-serving",
        "alt": "Left: a four-seat train where only one rider remains and a closed gate keeps the queue out. Right: a rider leaves seat 3 and the next child in the queue takes it at once.",
        "caption": "Seats are batch slots and riders are requests. Static batching runs three empty seats until the longest request ends; <strong>continuous batching</strong> checks the queue after every decode step. In practice free KV-cache memory, not a fixed seat count, usually sets the limit."
      },
      {
        "name": "speculative",
        "title": "Draft small, check big",
        "section": "speculative-decoding",
        "alt": "A small helper lays down the words the, cat, sat, in. A large expert checks all four together and rejects the last. The final row reads the, cat, sat, on.",
        "caption": "The helper takes four quick steps; the expert <strong>checks all four at once</strong>: it reads the big model's weights once and keeps everything before the first miss, then supplies the next word itself. Where the picture simplifies: the check is a weighted coin flip with probability \\(\\min(1, q/p)\\), not right or wrong, and that is what keeps the output exact."
      }
    ]
  },
  {
    "id": 11,
    "title": "Shortcuts to full size",
    "gist": "Scaling up is affordable when settings carry over, test runs share their work, and the model's size accounts for how much it will be used.",
    "pages": [
      {
        "name": "11-gist",
        "title": "Three shortcuts shrink the bill",
        "section": null,
        "alt": "Left: a worried child faces three tall coin stacks for tuning, test runs and serving. Middle: three shortcuts, reusing a dial setting, branching one run, and giving a small robot more books. Right: the three stacks are much shorter.",
        "caption": "The laws say how big to build, but tuning, test runs and serving can still cost a fortune. So reuse the settings found on a small model (μP), branch several test runs off one long run (WSD), and train a smaller model on more data so each answer is cheaper. The stack heights are made up, and that extra training is a cost of its own that only a busy model earns back."
      }
    ]
  },
  {
    "id": 14,
    "title": "Sort, unstick, mix",
    "gist": "Raw web text becomes training data in three steps: filter for pages like your good examples, remove copies cheaply with hashing, and choose the mix.",
    "pages": [
      {
        "name": "bloom",
        "title": "A sure no and a maybe yes",
        "section": "exact-and-bloom",
        "alt": "Eight numbered lamps. Inserting cat lights lamps 1, 3 and 4; inserting dog lights 4, 6 and 8. Checking fish finds lamp 2 dark, so it is definitely new. Checking bird finds lamps 3, 6 and 8 all lit, so it may have been seen.",
        "caption": "The lamps are the bits of a <strong>Bloom filter</strong>. Fish needs lamp 2, which nobody lit, so fish was never inserted. Bird was never inserted either, but cat and dog between them lit all three of its lamps: a <strong>false positive</strong>. Lamp 4 is shared by cat and dog, which is why you can't switch lamps off to delete."
      },
      {
        "name": "minhash",
        "title": "Overlap sets the odds of a match",
        "section": "minhash-lsh",
        "alt": "Two children share three of five toys. Two conveyor belts show the toys in different random orders, and each child takes the first toy they own. In shuffle 1 both take the car, a match. In shuffle 2 one takes the boat and the other the kite, no match.",
        "caption": "Each hash function is one random order of all the toys. Both children pick the same toy exactly when the first toy that either of them owns is one they both own, which happens with probability 3/5, their <strong>Jaccard similarity</strong>."
      }
    ]
  },
  {
    "id": 15,
    "title": "Copy first, then choose",
    "gist": "Copying good examples gets a model started; learning from which answers people prefer can take it past those examples, up to a point.",
    "pages": [
      {
        "name": "goodhart",
        "title": "When the score stops meaning better",
        "section": "pitfalls",
        "alt": "Three stages of a toy castle with a robot scoring it. Early: plain castle, score 3, two stars from people. Best: fine castle, score 6, five stars. Too far: a collapsing castle covered in stickers, score 10, one star.",
        "caption": "The robot is a <strong>reward model</strong>: it learned what good castles look like from limited examples and overrates stickers. Optimize against it long enough and the builder finds that out. The scores and stars are made up; the lecture's chart shows the fitted shape."
      }
    ]
  },
  {
    "id": 16,
    "title": "Show me the answer key",
    "gist": "When a program can check the answer, the reward is much harder to fool, so a model can practice far longer and learn to reason.",
    "pages": [
      {
        "name": "16-gist",
        "title": "Swap the judge for a key",
        "section": null,
        "alt": "A judge gives 10 points to a wrong sum covered in star stickers. An answer key gives the same sum 0 and a plain correct sum 1. After more practice the robot tries, checks, fixes and gets the right answer.",
        "caption": "The gray robot is a learned reward model, which stickers can win over. The key is a program that checks the answer, so stickers earn nothing and training can run much longer; DeepSeek-R1-Zero's reasoning grew longer this way and checked itself more often. It works where answers can be checked, such as math and code."
      }
    ]
  },
  {
    "id": 20,
    "title": "More of what works",
    "gist": "If you can score an answer, you can train toward it: try, score, lean toward what scored well, and keep each update steady.",
    "pages": [
      {
        "name": "17-gist",
        "title": "Try, score, do more of it",
        "section": "policy-gradient",
        "alt": "A robot draws ball B from a jar with two each of A, B and C. A judge scores it 3. Three more B balls go into the jar, so B is now the likeliest draw.",
        "caption": "The jar is the model, and more balls of one kind means it gives that answer more often. Nobody shows it a right answer: it samples one, sees a score, and makes that answer more likely in proportion, which is the <strong>policy gradient</strong>. Real training nudges shared weights, so changing one answer also moves others."
      }
    ]
  }
];
