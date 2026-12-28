/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(14, {
  "read": 4,
  "blocks": [
    {
      "p": "You have a mountain of web pages, and you'd like to keep the good ones. Fine. Write down what \"good\" means."
    },
    {
      "p": "You'll find you can't. You can tell a good page when you see one, but every rule you write lets in some rubbish and throws out something lovely. So people do what you'd do with a new assistant: show examples. Here is a pile of good pages, here is a pile of random ones, learn to tell them apart. Then the assistant goes through the mountain and gives every page a score."
    },
    {
      "p": "Now ask yourself what the assistant learned. It has no idea what quality is. It learned to say how much a page <em>looks like your pile</em>. The LLaMA team used pages that Wikipedia links to, so good meant the sort of thing Wikipedia cites. The team behind DCLM used answers to instructions, so good meant sounding like a helpful explanation. FineWeb-Edu had a large model mark 460,000 pages for how educational they were, and trained a small one to copy the marks. Training on what such filters keep usually gives a better model than training on everything. But each of them is blind wherever its pile is blind, and a poet or a person who writes in dialect will probably do badly in all three. This is the first disguise of the trouble from chapter 12. You wanted quality, you could only measure resemblance, and resemblance is what you get."
    },
    {
      "p": "How strict should you be? You might think that's a matter of taste, but there's arithmetic in it. Say the strict setting leaves 10 billion tokens. If you're training on 10 billion, you read each once, and strict is wonderful. If you're training on 200 billion, you read the same pages 20 times, and by then a new page of ordinary quality would teach you more. A longer run wants a looser filter. There's no best cutoff until you say how much you're going to read."
    },
    {
      "p": "Next, the copies. One advertising blurb of 61 words turned up 61,036 times in a single cleaned-up collection. A model that sees something sixty thousand times will learn it by heart, and you've paid for sixty thousand readings. Exact copies are easy to find. But most differ a little: another date, another city in the same template. To find <em>near</em> copies you'd compare every page with every other, and with a billion pages that's \\(5\\times10^{17}\\) pairs. Forget it."
    },
    {
      "p": "There's a beautiful way around this, and you can do it by hand. Say page A contains the phrases 1, 2, 3, 4 and page B contains 1, 2, 3, 5. Five phrases in all, and they share three, so call them 3/5 alike. Now shuffle the five phrases like cards and ask of each page: which of <em>your</em> phrases came first? When do A and B give the same answer? Just when the top card of the deck is one they share. And the chance of that is 3 in 5!"
    },
    {
      "p": "So one shuffle turns \"how alike are these pages?\" into a coin that comes up \"same\" exactly that often. Each page can work out its answer without ever seeing the other. Do 112 different shuffles, keep the 112 answers as the page's fingerprint, and put them in 14 groups of 8. If two pages agree on a whole group, look at them more closely. Pages that are half alike get caught 5% of the time, and pages 80% alike, 92%. Pages that agree land in the same bin, so you never have to go through the pairs. This is called MinHash with locality-sensitive hashing, and it's a good deal easier than its name."
    },
    {
      "p": "Last, the mixing, where there's a trap that looks perfectly innocent. You have 10 trillion tokens of so-so text and 10 billion of excellent text. \"Let's be fair, half and half,\" you say, and train on a trillion tokens. Work out what you've ordered. Half a trillion tokens from a pile of 10 billion means reading it 50 times. Meanwhile you've seen a twentieth of the other pile. The percentages looked balanced and hid the one number that mattered. Always turn a mixture into <em>how many times do I read each pile</em>, and if the answer is more than a handful, stop."
    },
    {
      "p": "What do people do when the good pile is too small? Look in places that were skipped as too much trouble: PDFs are well under 1% of Common Crawl's files, and one team got over 3 trillion tokens out of them. Or have a model write more. Much of the material for teaching reasoning and tool use is now made this way, with a strong model solving problems and a program checking the answers where it can. One open set stretched about 75,000 questions into 1.2 million worked examples. It works well. But the student picks up the teacher's mistakes along with its methods, and you're back to asking what's in the pile."
    },
    {
      "callout": "A filter copies the taste of its examples, and a mixture hides how often you repeat yourself. Before you train, read a hundred pages your filter kept and a hundred it threw away.",
      "kind": "key"
    }
  ]
});
