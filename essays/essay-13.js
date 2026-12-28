/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(13, {
  "read": 4,
  "blocks": [
    {
      "p": "In 2016 somebody put a recipe for lentil soup on the web. Ten years later a language model knows how to make lentil soup. How did it get from one place to the other? People say a model is \"trained on the internet\", as if the internet were a book you could take down from a shelf. Follow the one page and you'll see how many people had to do something first, and how many could have stopped it."
    },
    {
      "p": "First a program has to fetch it. A crawler keeps a list of addresses, visits one, saves the page, adds the links it found, and goes on. Most teams don't run their own. They use Common Crawl, a non-profit that publishes a new crawl about once a month; the one from April 2026 holds 2.19 billion pages. Our recipe may not be among them. It might sit behind a login, or in an app where nothing appears until you click. Or the site may have a file called <code>robots.txt</code> that asks crawlers to stay away. Many more ask than used to. In about one year, up to April 2024, sites holding 28% of the text from the most important maintained sources in one well-known collection <a href=\"https://arxiv.org/abs/2407.14933\" target=\"_blank\" rel=\"noopener\">shut out at least one major AI crawler completely</a>."
    },
    {
      "p": "Suppose it was fetched. What we have now is a file full of menus, cookie notices, and \"you may also like\", with some lentils in the middle. A program must guess which part is the recipe. This sounds like a chore nobody would write about, so somebody measured it. They built the same training set twice, changing only this step. With the crude text that Common Crawl supplies, the resulting model scored 20.7 on a set of tests. With a good extractor it scored 24.5. (They then chose one that got 24.1, because it ran eight times faster and they had a mountain to get through.)"
    },
    {
      "p": "Next, somebody decides whether lentil soup is worth reading about, which is the next chapter. One open project ran a filter that threw away about 90% of what it had. Its idea of a good page decided whether the recipe got through."
    },
    {
      "p": "Other shelves have their own surprises. You'd think code would be easy, since it's all there on GitHub. One project collected 51.8 billion files, and after it dropped exact copies there were 5.28 billion. Nine files in ten were something it already had. Wikipedia is clean and generously publishes full copies of itself. But the copies are made on a schedule anyone can predict. Edit a page just before the snapshot, and it doesn't matter that a volunteer repairs it ten minutes later. The copy has your version forever. The people who <a href=\"https://arxiv.org/abs/2302.10149\" target=\"_blank\" rel=\"noopener\">worked this out</a> estimated that about 6.5% of the documents could be tampered with this way."
    },
    {
      "p": "So far we've asked whether we <em>can</em> use the page. <em>May</em> we? Whoever wrote that recipe page owns the words they wrote, though not the fact that lentils need salt. In the United States, using someone's words without permission has to pass a test called fair use, and as of December 2026 the picture is unfinished. Two trial judges have accepted training on books, each on the facts in front of them. One of those authors' groups lost because it brought no evidence that its sales would suffer, and the judge said that others with better evidence could win. An appeals court ruled against a company that trained a legal search tool on a competitor's summaries, and said it wasn't deciding about generative AI. No appeals court has decided about generative AI yet."
    },
    {
      "p": "One lesson does stand out. In one of the two book cases the judge found the <em>training</em> fair, and still found that keeping a library of pirated copies was not. That part ended in a settlement of $1.5 billion, approved in July 2026. How you got the book and what you did with it are two separate questions, and you can win one and lose the other."
    },
    {
      "p": "Could you avoid all this and use only text that is openly licensed or in the public domain? Someone tried. They gathered 8 TB of it, and their model of 7 billion parameters did about as well as the Llama models of 2023 of the same size. That's better than many people expected. The trouble is quantity. To reach 2 trillion tokens they had to read some sources up to 16 times, and big models now read 15 trillion or more."
    },
    {
      "p": "You would think that all this would be written up carefully when a model is released. Usually you get a sentence or two. The architecture is described down to the last multiplication, and the data is \"a mixture of publicly available sources\". Partly that's competition, and partly, I suppose, lawyers. But it means that when two models differ, the most likely reason is often the one you can't look up."
    },
    {
      "callout": "Every arrow between the live page and the training set is a decision somebody made. When a model is good at something odd, or bad at something easy, ask what happened to those pages on the way.",
      "kind": "key"
    }
  ]
});
