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
      },
      {
        "name": "01-pairs",
        "title": "Glue the most common neighbors",
        "section": "tokenization",
        "alt": "Three panels show the words HAT, CAT and THAT as letter cards. First there are 10 cards and A next to T appears 3 times. Gluing A and T leaves 7 cards. Gluing H and AT leaves 5 cards.",
        "caption": "Each card is one token, and <strong>Byte-Pair Encoding</strong> counts which neighbors appear together most, glues that pair everywhere, then counts again. Common chunks end up on one card and the rare C stays single. Real training starts from bytes and repeats this many times on a huge text."
      },
      {
        "name": "01-shelf",
        "title": "Bytes, whole words or pieces",
        "section": "tokenization",
        "alt": "Three workers each split the new word CHAT using a shelf of known cards. A tiny byte shelf gives 4 cards. An overflowing shelf of whole words has no match and gives a question mark. A medium shelf of pieces gives 2 cards, C and HAT.",
        "caption": "The shelf is the vocabulary, and the cards on the table are the tokens the model reads. Bytes need only 256 cards but make long sequences; a word list never stops growing and still meets words it has not seen. <strong>BPE lets you choose the shelf size</strong> and falls back to single bytes, so nothing is unknown (shelves are not to scale)."
      },
      {
        "name": "01-looks",
        "title": "Twice the cards, four times the looks",
        "section": "tokenization",
        "alt": "Left: the word CHAT as 2 cards makes a board of 2 by 2, 4 looks. Right: the same word as 4 cards makes a board of 4 by 4, 16 looks.",
        "caption": "In attention every token is scored against every token, itself included, and one tile is one score. Twice as many tokens make the board twice as wide and twice as tall, so <strong>the scores grow with the square of the length</strong>. That is why raw bytes get expensive, although other parts of the model grow only in step with length."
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
      },
      {
        "name": "02-bits",
        "title": "Two ways to spend 16 bits",
        "section": "dtypes",
        "alt": "Two rulers made from 16 bits each. FP16 spends 5 on range and 10 on detail: a short ruler with fine marks that misses a tiny gradient, which becomes 0. BF16 spends 8 on range and 7 on detail: a long ruler with coarse marks that catches it.",
        "caption": "Both formats have 16 bits, one of them the sign. Range bits (the exponent) make the ruler longer, and detail bits (the mantissa) put its marks closer together. A gradient of 0.00000001 falls off the end of fp16 and becomes 0, while <strong>bf16 keeps it, only roughly</strong>, which is why bf16 is the usual training default (rulers are not to scale)."
      },
      {
        "name": "02-passes",
        "title": "One part forward, two parts back",
        "section": "six-nd",
        "alt": "Three panels show one weight between the layer before and the layer after. Forward, numbers pass left to right. Backward job 1, the error arrives from the right and stays to correct the weight. Backward job 2, the error is passed on to the layer before. Each job is one multiply and one add, 6 in total.",
        "caption": "Follow one weight and one token: going back, the weight is needed twice, to learn <em>how it should change</em>, and to <em>pass the error to the layer before</em>. Each job is one multiply and one add, so N weights and D tokens cost about <strong>6ND</strong>. This counts weights only; attention scores add more at long context."
      },
      {
        "name": "02-memory",
        "title": "Training keeps more than the weights",
        "section": "train-memory",
        "alt": "Two cabinets for the same model. Running it needs 1 weight brick and a cache. Training it needs 1 weight brick, 1 gradient brick, 2 Adam bricks, together 16 bytes, plus a pile of activations that grows with the batch.",
        "caption": "The colored bricks are what one weight costs in fp32: the weight, its gradient and two running averages for the Adam optimizer, <strong>16 bytes in all</strong>. The white cards on the right are activations kept for the backward pass; they grow with batch size and sequence length, not with the number of weights, and their size here is not to scale."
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
      },
      {
        "name": "03-path",
        "title": "Keep the main road clear",
        "section": "normalization",
        "alt": "Two roads, each with 2 layers on side loops. In post-norm, a NORM booth stands on the main road after each layer and the red gradient card arrives shrunken. In pre-norm, the NORM boxes sit on the side loops, the road is clear and the card arrives whole.",
        "caption": "The road is the residual path, the side loops are the layers, and the red card is the gradient traveling back from the loss. In post-norm it must pass every NORM, which can shrink it or make it spike; <strong>pre-norm moves NORM onto the side loop</strong> and leaves the road clear. Post-norm can still train well, but it needs careful warmup and sometimes diverges."
      },
      {
        "name": "03-turn",
        "title": "Only the gap between seats counts",
        "section": "positions",
        "alt": "The words CAT and SAT sit in seats 1 and 3, then in seats 5 and 7. Each word's clock hand turns one hour per seat. Laid over each other, the two hands are the same angle apart in both cases.",
        "caption": "<strong>RoPE turns each word's query and key vectors by an amount set by the seat</strong>, here one clock hour per seat. Attention depends on the angle between the two vectors, so moving the pair further along the text changes nothing: the gap is still two hours. In a real model the words also set where each hand starts, and many hands turn at different speeds."
      },
      {
        "name": "03-gates",
        "title": "A second team works the taps",
        "section": "activations",
        "alt": "Left: a plain layer with 2 walls of 3 bricks; three lanes each pass a tap that sets itself. Right: a gated layer with 3 walls of 2 bricks; a separate gate wall sets the taps on two lanes. Both use 6 bricks.",
        "caption": "The walls are weight matrices and the lanes are the numbers inside a feed-forward layer. In a <strong>gated unit such as SwiGLU, a second matrix computes a tap setting for every lane</strong>, and the two are multiplied, so a tap can do more than open or shut. Making each wall 2/3 as wide pays for the extra one, so both sides use 6 bricks."
      },
      {
        "name": "03-share",
        "title": "Share notebooks, carry less",
        "section": "attention",
        "alt": "Three panels, each with 4 readers above a cart of notebooks. In MHA each reader has a notebook, 4 in total. In GQA each pair shares one, 2 in total. In MQA all four share a single notebook.",
        "caption": "The readers are query heads, and a notebook is one key/value head's notes on all earlier words, the KV cache. <strong>For every new word the GPU must read the whole cart from memory</strong>, so fewer notebooks make serving cheaper. Grouped sharing loses almost no quality, and real models have more heads: Llama 2 70B puts 8 readers on each notebook."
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
        "name": "04-linear",
        "title": "Keep one summary instead of every note",
        "section": "linear-attention",
        "alt": "Left: under FULL ATTENTION, a worker holding card 4 has arrows to all four cards on a shelf. Right: under FIXED STATE, a worker drops card 4 into one wooden box labeled STATE and reads the answer from that single box.",
        "caption": "Cards are past tokens. Standard softmax attention rereads every earlier token for each new one, so the shelf and the work grow with length. <strong>Linear attention and state-space models</strong> (such as Mamba-2 and Gated DeltaNet) fold each token into one fixed-size state box instead. Memory per step stays constant, but the box holds a blend, so an old card can't be taken back out whole."
      },
      {
        "name": "moe",
        "title": "One token wakes two rooms",
        "section": "why-moe",
        "alt": "A building with eight expert rooms. A router at the front desk sends one token to rooms 2 and 7, where workers are awake; the other six rooms hold sleeping workers. A combiner merges the two results.",
        "caption": "Each room is an <strong>expert</strong>. All eight have to be built and heated (weight memory), but only two do any work for this token (compute). Where the picture simplifies: a real batch sends thousands of tokens at once, and other tokens wake other rooms."
      },
      {
        "name": "04-balance",
        "title": "When most tokens pick one expert",
        "section": "load-balancing",
        "alt": "Left: expert 2 has five token cards but room for three, so two are skipped, while the other experts have one each. Middle: expert 2's score tower loses a brick and the others gain one, so the token CAT now picks expert 1. Right: every expert has two cards.",
        "caption": "Cards are tokens, and tokens beyond an expert's room <strong>skip the layer</strong>. The middle bricks are CAT's scores: DeepSeek-V3 lowers a busy expert's score a little and raises the quiet ones, so CAT now picks expert 1. In reality each token has its own scores, the nudges are tiny and repeated, and many other models use a balancing loss instead."
      },
      {
        "name": "04-shared",
        "title": "Smaller experts mix better",
        "section": "deepseek",
        "alt": "A token needs skills A and F. Left: four big experts each hold a star brick and two letters; picking one gives star, A and B, so F is missing. Right: a shared expert holds the star and eight small experts hold one letter each; picking two gives star, A and F.",
        "caption": "Bricks are what an expert knows: the star is common knowledge, letters are specialties. Both sides run three bricks, but <strong>small experts</strong> can be combined freely, and a <strong>shared expert</strong> that always runs saves the others from relearning the star. Real experts do not hold such neat skills, and OLMoE saw no gain from sharing."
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
        "caption": "Both halves cut, paint and glue the same block. On the left each step is its own <strong>kernel</strong>, so the half-finished block goes back to HBM every time. On the right the three steps are <strong>fused</strong> into one kernel, and it stays on the bench until it is done. A real tensor is too big for the bench, so it passes through in small pieces."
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
      },
      {
        "name": "06-clock",
        "title": "Stop the watch when work ends",
        "section": "benchmark-profile",
        "alt": "Left: a CPU kid hands an order to the GPU builders and stops the watch at once, at 1 second, with one of five bricks laid. Right: the CPU kid waits for the done signal, then stops the watch at 9 seconds with all five bricks laid.",
        "caption": "The CPU hands the GPU an order and moves on without waiting, so reading the clock then times only the <strong>order</strong>. <code>torch.cuda.synchronize()</code> makes the CPU wait until the GPU is done. The seconds are made up, and a warm-up run should come first because the first call pays setup costs."
      },
      {
        "name": "06-tiling",
        "title": "Fill the tray, then reuse it",
        "section": "tiling",
        "alt": "Both halves fill a 4 by 4 answer grid from four red row cards and four blue column cards. Left: a wagon brings cards 1 and A and one square is filled. Right: a wagon brings cards 1, 2, A and B and four squares are filled. Totals: 32 cards against 16.",
        "caption": "Red cards are rows of one matrix, blue cards are columns of the other, and each green square needs one of each. A fresh pair per square takes 32 cards; a tray that holds 2 + 2 fills four squares per load and needs 16. Bigger tiles save more until SRAM is full; real tiles also cut rows and columns into pieces, so squares fill up in partial sums."
      },
      {
        "name": "06-softmax",
        "title": "A new top score shrinks the rest",
        "section": "flashattention",
        "alt": "Left: a box holds four red bricks for score 2 and two blue bricks for score 1. Middle: score 3 arrives, so half of the old bricks are removed, leaving two red and one blue. Right: four green bricks are added, making seven.",
        "caption": "Bricks are softmax weights, scaled so the top score always has 4. When score 3 beats the old top, everything in the box <strong>shrinks by the same factor</strong>, so the final shares are exact: 4, 2 and 1 out of 7. Real softmax multiplies by about 2.7 per point, not 2, and keeps only the top score and the total, not each color."
      },
      {
        "name": "06-flash",
        "title": "Attention without the giant sheet",
        "section": "flashattention",
        "alt": "Left: a kid writes a 4 by 4 score sheet out to a big shed marked HBM and reads it back. Right: blocks 1 to 4 leave the shed one at a time; a kid makes one score tile on a small slate, adds it to a running total, wipes the slate and takes the next block. Only the answer goes back.",
        "caption": "The sheet holds a score for every pair of tokens; standard attention writes it to HBM and reads it back. <strong>FlashAttention</strong> makes one tile of scores in fast SRAM, adds its effect to a running total, wipes it and moves on, and the answer is still exact. The picture follows one group of tokens; training rebuilds the tiles on the way back instead of saving them."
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
      },
      {
        "name": "08-average",
        "title": "Averaging keeps the copies identical",
        "section": "data-parallel-impl",
        "alt": "Three children start with equal towers of three gray bricks, and their data asks for 1, 2 and 3 more. Left, each adds its own amount and the towers end at 4, 5 and 6. Right, the requests are averaged to 2 and every tower ends at 5.",
        "caption": "Each tower is one GPU's copy of the same weight, and +1, +2, +3 are the changes asked for by three slices of the batch. DDP averages the gradients with an all-reduce before the optimizer step, so every copy makes the same move instead of drifting apart. Real gradients can also push a weight down, and the optimizer decides how far it moves."
      },
      {
        "name": "08-strips",
        "title": "Multiply your slice, then swap",
        "section": "tensor-parallel-impl",
        "alt": "Three children start with the same input sheet and one third of the weights each. Each produces one strip of the output. After an all-gather every child holds all three strips.",
        "caption": "Each kid owns a third of a layer's weight columns, so it needs the <strong>whole</strong> input but computes only one strip of the output. An all-gather hands everyone copies of all the strips, and the full sheet feeds the next layer. This is the lecture's toy, which swaps after every layer; Megatron pairs up matrices so an MLP block needs only one swap."
      },
      {
        "name": "08-bubble",
        "title": "Small boxes shrink the waiting",
        "section": "pipeline-fsdp",
        "alt": "Two assembly lines of three workers, shown at ticks 1, 3 and 5. With one big box ABC only one worker is ever awake. With boxes A, B and C, all three work at tick 3, and the line finishes at tick 5 instead of 9.",
        "caption": "The kids are pipeline stages, each holding a third of the layers, and the boxes are one batch, whole or cut into microbatches. The big box keeps one stage busy for three ticks while the others wait; small boxes overlap, so the only idle time is at the start and the end, the <strong>bubble</strong>. Only the forward pass is shown, and passing a box is drawn as free, though the lecture's toy code waits on every transfer."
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
        "caption": "The big block is a model with its training state, a cubby is one GPU's memory, and a room is one machine. On H100 machines the links inside are about 9 times faster than the links between, so the splits that talk most stay in one room. Not every method cuts the model: plain data parallelism cuts the batch instead."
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
      },
      {
        "name": "09-halving",
        "title": "Every halving multiplies the data",
        "section": "data-scaling",
        "alt": "Four identical robots with stacks of 8, 4, 2 and 1 red bricks on a stone floor. Below them the data grows from 1 book to 10, 100 and 1,000 books.",
        "caption": "Books are training data, and red bricks are the error that more data can still remove. Every halving costs the same <em>multiple</em> of data, never the same amount, and nothing gets below the stone floor. The ×10 matches an early speech model; language models improve more slowly, and ten times the data cuts their loss by only about 20%."
      },
      {
        "name": "09-budget",
        "title": "Same budget, one sweet spot",
        "section": "three-methods",
        "alt": "Three robots each cost 8 coins. A tiny robot gets 8 books, a medium robot gets 4, and a giant robot gets only 1. The medium one does best.",
        "caption": "A robot twice as big costs twice as much to teach each book, so every robot here uses the same 8 coins. The tiny one has too little capacity, the giant one barely gets taught, and the lowest error sits in between. The exact balance point is invented here; Chinchilla measured about 20 tokens per parameter."
      },
      {
        "name": "09-grow",
        "title": "More budget? Grow both together",
        "section": "compute-optimal",
        "alt": "Starting from a size 1 robot with 1 book, the budget grows to 16 coins. The old rule builds a size 8 robot with 2 books. The new rule builds a size 4 robot with 4 books.",
        "caption": "The budget grows 16 times, and both rules spend all of it on size times books. Kaplan's 2020 fit put most of it into a bigger model, about 8 times the size with 2 times the data, which left models too big for their data. Chinchilla found that both should grow together, 4 times each, so tokens per parameter stay roughly constant."
      }
    ]
  },
  {
    "id": 10,
    "title": "One trip per word",
    "gist": "Generating text is slow because every step rereads the model from memory, so faster serving means smaller loads or more words per load.",
    "pages": [
      {
        "name": "10-gist",
        "title": "Lighten the load or share the trip",
        "section": null,
        "alt": "Three panels of a child pushing a cart from a memory shed to a workbench. A heavy load gives one word. A light load gives one word sooner. One heavy load with four notebooks gives four words.",
        "caption": "The shed is GPU memory, the crate is the model's weights, and a notebook is one request's KV cache; reading them for each word takes longer than the math. Quantization and smaller caches lighten the load, while batching shares one read of the weights among requests, each with its own notebook. Speculative decoding, not drawn here, shares a read another way, by checking several guessed words at once."
      },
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
      },
      {
        "name": "10-outlier",
        "title": "One giant spoils the ruler",
        "section": "cheaper-models",
        "alt": "Left: a ruler with four wide-apart marks fits a giant tower, and three small towers of 1, 2 and 3 bricks all read 0. Right: the giant is measured alone, the four marks sit close together, and the small towers read 1, 2 and 3.",
        "caption": "Towers are numbers inside the model, and quantizing keeps only the nearest mark on the ruler, so a ruler that must reach one huge value rounds the ordinary ones to 0. LLM.int8() keeps the rare outlier features in 16-bit and gives the rest a ruler that fits. Four marks exaggerate the effect: int8 has 256 levels, and values can be negative too."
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
      },
      {
        "name": "11-step",
        "title": "More pushers, smaller pushes",
        "section": "mup",
        "alt": "Two children each add one brick to a tower and reach the dashed line. Eight children each adding one brick overshoot it four times over. Eight children each adding a quarter brick reach the line exactly.",
        "caption": "Each child is one weight feeding a single activation, and the tower is how much one Adam step changes it, so a model 4 times wider overshoots 4 times. μP divides each hidden weight's step by the width, and the base setting you tuned on the narrow model still works. This covers width, not depth."
      }
    ]
  },
  {
    "id": 12,
    "title": "Which robot is better?",
    "gist": "No single score says which model is best: every test has a blind spot, so choose one that matches your decision.",
    "pages": [
      {
        "name": "12-gist",
        "title": "Match the test to the decision",
        "section": null,
        "alt": "Left: a shopkeeper looks at a robot with a score of 91 and wonders if it suits the job. Middle: three ways a test can mislead. Right: the shopkeeper tries the robot on real help desk questions.",
        "caption": "A score such as 91 answers the test's question, which may not be yours. Tests also have blind spots: the model may have seen the questions, or the judge may favor long or flashy answers. So start from the decision you need to make, choose a test close to it, and read some of the answers yourself."
      }
    ]
  },
  {
    "id": 13,
    "title": "Spring cleaning the web",
    "gist": "Training data is not lying around ready to use: people copy a messy web, clean it, check the rights and choose what goes in.",
    "pages": [
      {
        "name": "13-gist",
        "title": "Data is made, not found",
        "section": null,
        "alt": "Three panels. A child photographs five web pages: story, ad, menu, news and spam. At a table the child keeps story and news and bins the ad, menu and spam. A shelf holds web, books and code, and a small blue robot reads from it.",
        "caption": "A <strong>crawl</strong> is a snapshot of web pages, and most of what it catches is menus, ads and spam. People clean it, add other sources such as books and code, and the blue robot, the language model, learns only from what they put on the shelf. Not shown here: copyright also limits what may go in."
      }
    ]
  },
  {
    "id": 14,
    "title": "Sort, unstick, mix",
    "gist": "Raw web text becomes training data in three steps: filter for pages like your good examples, remove copies cheaply with hashing, and choose the mix.",
    "pages": [
      {
        "name": "14-gist",
        "title": "Filter, remove copies, mix",
        "section": null,
        "alt": "Three panels. Filter: of six pages, two spam pages go in a bin and pages A, B, A and C stay. Dedup: the second A goes in a bin, leaving A, B and C. Mix: a big web crate and small code and books crates give three, two and one bricks to a bowl for a small blue robot.",
        "caption": "Three jobs stand between a raw crawl and a model. <strong>Filtering</strong> keeps pages that resemble a chosen good set, and <strong>deduplication</strong> keeps one copy of each. <strong>Mixing</strong> then sets how much the model, the blue robot, reads from each source, which need not follow how big the source is. The 3, 2, 1 split is only an example; the hard part is finding copies without comparing every page with every other."
      },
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
        "caption": "A child is a document and the toys are the short word runs in it. Each hash function is one random order of all the toys. Both children pick the same toy exactly when the first toy that either of them owns is one they both own, which happens with probability 3/5, their <strong>Jaccard similarity</strong>. Two shuffles prove little; real systems use many."
      }
    ]
  },
  {
    "id": 15,
    "title": "Copy first, then choose",
    "gist": "Copying good examples gets a model started; learning from which answers people prefer can take it past those examples, up to a point.",
    "pages": [
      {
        "name": "15-gist",
        "title": "Copy, compare, improve",
        "section": null,
        "alt": "Three panels. A robot copies an example castle with one tower. A child compares two castles and picks the one with three towers. The robot now builds the three-tower castle, which beats the example.",
        "caption": "The robot is the language model and a castle is an answer. Copying examples (supervised finetuning) aims only to match them; learning from which answers people pick (RLHF or DPO) can go past them, and picking is cheaper than writing. The last page shows what goes wrong when this is pushed too far."
      },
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
    "id": 17,
    "title": "Teaching a model to see",
    "gist": "Turn pictures into patch tokens, align them with captions, and feed them straight into the language model alongside words.",
    "pages": [
      {
        "name": "m17-gist",
        "title": "Pictures become tokens too",
        "section": null,
        "alt": "Three panels. Left: a framed mountain picture is sliced into four square patch tiles. Middle: a wooden projector box turns the four picture tiles into four blue bricks beside two yellow word cards. Right: the blue robot reads the single row of bricks and cards and answers MOUNTAIN.",
        "caption": "A language model only reads a sequence of vectors. A <strong>vision-language model</strong> slices an image into patches, projects each one to the same vector width as a word, and hands the combined sequence to the language model. Not drawn: a pretrained vision encoder reads the patches before the projector does. CLIP's encoder cuts a 336×336 image into 576 patches, not 4."
      },
      {
        "name": "m17-siglip",
        "title": "Grade each pair on its own",
        "section": "siglip",
        "alt": "Left: under CLIP, a 3 by 3 grid of image-caption pairs is tied together by one rope labeled 1 BIG SOFTMAX while one worker strains to hold it all. Right: under SIGLIP, the same 3 rows are separate, each with its own cheerful worker, and every cell is marked YES or NO on its own.",
        "caption": "Each square is one image paired with one caption: green checks on the diagonal are matches, red crosses are mismatches. <strong>CLIP</strong> runs a softmax along every row and every column (the rope stands for all of them), so no score can be settled without the rest of the batch. <strong>SigLIP</strong> grades each pair with its own yes-or-no sigmoid, so the work splits across devices and smaller batches do well. The workers still have to pass captions around, because each image is checked against every caption."
      },
      {
        "name": "m17-tiling",
        "title": "Merging needs fewer tokens than crops",
        "section": "resolution",
        "alt": "Left: under ANYRES, a large picture is cut into 4 square crops plus 1 overview (5 views), producing 5 stacks of 3 blue token bricks (15 bricks). Right: under NATIVE + MERGE, the same picture keeps its shape and a 2 by 2 merge shrinks it into 4 blue token bricks.",
        "caption": "Blue bricks stand for the visual tokens sent to the language model. <strong>AnyRes</strong> keeps a fixed-size encoder and cuts a big image into crops plus an overview, and every view costs a full set of tokens. <strong>Native resolution with 2×2 patch merging</strong> (Qwen3-VL) encodes the image whole and packs four neighboring patches into one token. A 768×768 image takes 3,645 tokens the first way and 578 the second, a wider gap than the bricks show, and packing can lose some fine detail."
      },
      {
        "name": "m17-mrope",
        "title": "Give every patch a row and column",
        "section": "qwen-vl",
        "alt": "Left: under 1D POSITIONS, a 2 by 3 image grid is flattened into one line 1 to 6, so tiles 1 and 4 end up three places apart even though 4 sat right below 1. Right: under M-ROPE, tiles keep row and column tags (1,1) through (2,3), so vertical neighbors stay next to each other, and the next word gets position 4.",
        "caption": "Standard 1D RoPE numbers image patches left to right like a sentence, so vertically adjacent patches end up far apart. <strong>M-RoPE</strong> (Qwen2-VL and Qwen3-VL) gives every token three coordinates: time, row and column. Neighbors stay close in both directions, and the text after the image resumes at the largest coordinate plus one, here 3 + 1 = 4. Time is not drawn, because all patches of a still image share the same value."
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
