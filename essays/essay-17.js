/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(17, {
  "read": 4,
  "blocks": [
    {
      "p": "How would you describe a photograph to somebody who can't see it, if you could only send them 576 cards, and each card could hold a list of about a thousand numbers? It isn't a riddle. It is quite exactly the job of a program that lets a language model see."
    },
    {
      "p": "The model takes a sequence of vectors. It doesn't care where they come from. So cut the picture into small squares, 14 pixels on a side, and turn each square into a vector. A picture 336 pixels square gives 24 rows of 24, which is 576. Line them up, put them in front of the question, and the language model reads them as if they were words in a rather strange language."
    },
    {
      "p": "Have we lost anything? Count. The picture is 336 × 336 pixels with three colors, 338,688 numbers. The cards hold 576 × 1,024, or 589,824. There's room to spare! So the cutting isn't what loses the small print. Two other things do. One is shrinking the photograph to 336 pixels before cutting it, which we'll come back to. The other is the schooling."
    },
    {
      "p": "You have to teach the program that writes the cards, and the cheapest teacher is the web, which has hundreds of millions of pictures with captions. So play a matching game. Take a large batch of pictures and their captions, tens of thousands of them, shuffle, and ask the program to pair them up. That's <strong>CLIP</strong>. It worked astonishingly well. Without ever using the labels of the standard image test, it scored as well as a network trained on more than a million of them."
    },
    {
      "p": "Think about what you need for the matching game. You need to know there's a dog and a beach. You don't need to know there are seven dogs, because the caption says \"dogs at the beach\". You don't need to know which one is on the left, or what the sign says. Nobody rewards it for keeping those, so it's free to drop them. When a vision model miscounts chairs, it may well be reporting faithfully what was on the cards. (Not always: sometimes the answer is on the cards and the language model fails to use it.) Newer encoders add other exercises to the matching game to hold on to more of the detail."
    },
    {
      "p": "The rest of the machine is smaller than you'd expect. Take an encoder somebody has already trained and a language model somebody has already trained, and put a little translator between them that turns one's vectors into the other's. In one large open model the language model has 72.7 billion parameters, the eye 0.4 billion, and the translator 0.07. Train the translator first and then the whole thing on questions about pictures. Nearly all the knowledge was there already."
    },
    {
      "p": "What about the small print? You need more cards. At first people shrank every picture to one fixed size, and a page of text turned to fog. Then they cut large pictures into tiles, each at full resolution, with a small overview so the model wouldn't get lost. That works, but a tile border may run through the middle of a word. The common way now is to train the eye on pictures of any size, and then merge each 2 by 2 block of squares into one card. In one current family a card covers 32 by 32 pixels, so a picture 1,024 on a side is 1,024 cards."
    },
    {
      "p": "And every card costs what a word costs. In a model of 8 billion parameters, that single picture takes up 151 MB of the KV cache, the luggage of chapter 10, about as much as a page of text. It gets serious with video. One popular model, whose cards cover 28 by 28 pixels, allows 16,384 of them for a whole clip. For one minute that's 273 per second, a decent little picture. For ten minutes it's 27 per second, a thumbnail about 145 pixels on a side. If your model missed what happened at 7:42, that may be why."
    },
    {
      "p": "So far the model only looks. Could it draw? One idea was to use a fixed dictionary of 8,192 little picture pieces, so that an image becomes 1,024 entries from the dictionary and the model can write them like words. It's elegant: one kind of symbol, one way of training. But each entry carries only 13 bits, so the whole picture is squeezed 473-fold, and small lettering comes back as scribble. Letting the model work on continuous patches instead gave better pictures for less than a third of the computing."
    },
    {
      "p": "There's a real puzzle underneath. To <em>understand</em> a picture you want to forget the exact shade of every pixel. To <em>draw</em> one you need it. Must one model have two kinds of eyes? People have built it both ways, and as far as I can tell the question is open."
    },
    {
      "callout": "The model sees the cards and never sees the picture. When it gets something wrong, ask first whether the answer was on the cards: were there enough of them, and did anyone teach the eye to write it down?",
      "kind": "insight"
    }
  ]
});
