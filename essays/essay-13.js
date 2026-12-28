/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(13, {
  "read": 3,
  "blocks": [
    {
      "p": "What is a language model trained on? The usual answer is “the whole Internet.” It sounds as if the text were already lying there, waiting to be read. Yet the companies that publish every detail of their architecture say almost nothing about their data. If the answer were that simple, there would be nothing to hide."
    },
    {
      "p": "Start with what a program can reach. The web is a set of live servers, and a crawler sees only what they agree to send. Facebook wants a login. Discord shows its messages only after clicks. Newspapers have paywalls. More and more sites also ask crawlers to stay away: in one year, up to April 2024, the best-maintained sites in a common training set closed off about 28% of their text."
    },
    {
      "p": "What does come back is raw HTML, mostly menus, ads, and cookie banners around a little prose. Common Crawl, a non-profit, has collected over 300 billion such pages and also offers a ready-made plain-text version. That version is convenient, and the menus are still in it. The DCLM project trained the same model on the same pages and swapped Common Crawl's plain text for HTML extractors like <code>trafilatura</code> or the ~8× faster <code>resiliparse</code>. The benchmark score rose from 20.7 to about 24. A step that looks like plumbing turned out to matter as much as a modeling idea."
    },
    {
      "p": "Clean text still has to be chosen, and here the methods have changed. Early teams wrote rules by hand. Google's C4 dropped every page with a curly brace, which removed stray code from web pages and also nearly all the programming a model could learn from. Today the common method is to train a small classifier on examples of good text and let it score every page. DCLM kept 3.8 trillion tokens out of 240 trillion, and models trained on them beat those trained on rule-filtered data. Teams then add sources the web covers badly: code from GitHub, papers from arXiv, questions and answers from StackExchange."
    },
    {
      "p": "The first price is text thrown away. Such a classifier drops about 90% of what it sees, and its idea of “good” is whatever its examples looked like. Newer pipelines, such as Nemotron-CC, have a language model rewrite weak pages to win some of them back."
    },
    {
      "p": "The second price is legal. In the US, almost everything on the web is under copyright from the moment it is written, so using it takes a license or an argument for fair use. In 2025 two federal judges accepted that argument for training on books, each on the facts of one case. One of them also held that keeping a library of pirated books was not fair use, and Anthropic agreed to pay $1.5 billion to settle. How you got the data is judged separately from what you did with it."
    },
    {
      "p": "Could you avoid the question and use only openly licensed text? CommonPile tried, with 8 TB of it. The resulting model is about as good as Llama 2 at the same size, which is respectable and well behind today's best. The supply ran short: some sources had to be repeated up to 16 times."
    },
    {
      "callout": "A training set is the result of many choices: what you could reach, how you extracted it, what you threw away, and what you had the right to keep. Those choices shape the model at least as much as its architecture, and they are the part that labs keep quiet about.",
      "kind": "key"
    }
  ]
});
