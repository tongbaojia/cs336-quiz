/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(14, {
  "read": 3,
  "blocks": [
    {
      "p": "A crawl gives you far more text than you can afford to train on. Much of it is menus, spam and copies. So which pages should the model read, and how often?"
    },
    {
      "p": "The obvious answer is to keep only the best pages. It runs into trouble at once, because nobody can say what “best” means for trillions of tokens. The first attempts were hand-written rules about line length, punctuation and bad words. They are fast, but they miss dull or empty prose, and they break things: C4's rule against curly braces threw out most code."
    },
    {
      "p": "What works is to point instead of define. Collect a small set of pages you like, take a random sample of the web, and train a tiny classifier to tell them apart. It is a poor judge of any single page, but it is cheap enough to score the whole crawl. If no such set exists, let a strong language model rate a few hundred thousand pages, and train the small classifier to imitate it. Both versions only measure resemblance. Whatever your examples leave out, the filter throws out."
    },
    {
      "p": "Copies are a different problem, because no single page looks wrong. One 61-word blurb appears 61,036 times in C4, and a model that keeps seeing the same text learns to recite it. You can't compare a billion pages with each other: that is about \\(5 \\times 10^{17}\\) pairs. Hashing avoids the comparison. For exact duplicates, a hash or a <strong>Bloom filter</strong> checks membership in linear time: Dolma uses a \\(10^{-6}\\) false-positive rate (saving \\(10^{-15}\\) for test-data removal) to fit each paragraph in under 4 bytes. For near-duplicates there is <strong>MinHash</strong>, built so two pages agree about as often as they overlap. If they share 80% of their phrases, about 80% of their MinHashes match, and <strong>LSH</strong> compares only pages that match on several at once."
    },
    {
      "p": "Now you have a small, clean pile, and it hides the least obvious trap. Say your best source has 10B tokens. You give it half of a run of 1T tokens, which sounds reasonable, and the model reads it <strong>50 times</strong>. Up to about four passes, repeated text is nearly as good as new text. Far beyond that, the model memorizes and stops learning. So the best filter depends on how long you train. A strict one wins a short experiment and then starves the real run."
    },
    {
      "p": "The fix is to count passes, not percentages. Put a cap on how often each source is read. If small test runs choose the mixture, shrink every source by the same factor as the run, so that the test suffers the same repetition as the real thing. Then a mixture that looks good in the small run has a fair chance of holding up in the large one."
    },
    {
      "p": "Some text barely exists on the web, such as long worked reasoning or an agent fixing a bug step by step. For that, a stronger model writes the examples. This moves the problem: the student picks up its teacher's mistakes, and checking the work needs software that installs and tests that run, which most repositories don't offer."
    },
    {
      "callout": "Every step here swaps a question nobody can answer (is this page good?) for one a computer can answer cheaply: does it resemble my examples, have I seen it before, how many times will I read it? The price is that you inherit the gaps in those questions, so you still have to read samples of what you kept and what you threw away.",
      "kind": "insight"
    }
  ]
});
