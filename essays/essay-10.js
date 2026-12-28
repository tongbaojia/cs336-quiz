/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(10, {
  "read": 4,
  "blocks": [
    {
      "p": "You ask a model a question, and the answer comes out a word at a time, like somebody typing. Is it done that way for effect? No. To choose the next word, the model must know the last one it wrote. It really does write one, look at it, and think again from the top."
    },
    {
      "p": "What does a word cost? Take Llama 2 13B on one H100. The weights are 26 GB, and every one of them is used for every word. The memory delivers 3.35 TB a second. So \\(26/3350\\) of a second, about 8 milliseconds, just to carry the weights past the arithmetic. The arithmetic itself takes almost no time, as we saw with the cook."
    },
    {
      "p": "Since the weights are going by anyway, let more people use them. With 64 conversations at once, each word takes three times as long, and there are 64 of them, so the chip turns out about 21 times as many words. Why not 640, then? Because each conversation has luggage."
    },
    {
      "p": "To write the next word the model looks back at all the earlier ones. It would be silly to work those out again each time, so it keeps two vectors per word per layer and carries them along. (Unlike the notebook of chapter 4, this pile grows with every word.) That is the <strong>KV cache</strong>. For this model it's 0.84 GB for a conversation of 1,024 tokens. Times 64, that's 54 GB. Add 26 for the weights and you have 80 GB, which is all there is. All 80 must go past for every word, instead of 26, and there is your three times. The machine is full, and what filled it was mostly the luggage. And each conversation brings its own, so more company doesn't make this part any cheaper."
    },
    {
      "p": "You can work out for yourself what people have been doing for the last few years. You make the luggage smaller. Let several attention heads share one set of these vectors, which is grouped-query attention. Or keep one short summary per word and unfold it when needed: DeepSeek's version stores 576 numbers where the plain method stores 32,768, and its authors report no loss in quality. For very long texts, merge the vectors of neighboring words, which shrinks the pile, and then read only a small part of the pile for each new word. DeepSeek-V4 does both, and <a href=\"https://arxiv.org/abs/2606.19348\" target=\"_blank\" rel=\"noopener\">reports</a> a cache one tenth the size of its predecessor's at a million tokens. You can also store the weights themselves in 8 bits, or 4, and carry less past the arithmetic each time. Each of these throws something away, so each has to be tested to see whether anyone misses it."
    },
    {
      "p": "The next trick throws nothing away, and at first it looks like cheating. Checking a guess is much cheaper than making one, because the big model can check several words in one pass, in parallel. So let a small, quick model guess the next few words. But if we use the small model's words, don't we get the small model's writing? Let's see. Suppose there are two possible words. The big model wants <em>cat</em> 60% of the time and <em>dog</em> 40%. The small one says <em>cat</em> 90% and <em>dog</em> 10%."
    },
    {
      "p": "It says <em>cat</em> too often, so when it says <em>cat</em>, accept only two times in three. That gives \\(0.9\\times\\tfrac23=0.6\\). When it says <em>dog</em>, always accept: 0.1. The remaining 0.3 of the time we threw away a <em>cat</em>, and then we choose <em>dog</em>. Total for <em>dog</em>: 0.1 + 0.3 = 0.4. Sixty and forty, exactly what the big model wanted! The guesser can be as foolish as you like and the result is still right. A poor guesser only makes you slower. This is <strong>speculative decoding</strong>. It helps most when the chip has time to spare, and with a full batch it hasn't much. A recent system from DeepSeek <a href=\"https://arxiv.org/abs/2607.05147\" target=\"_blank\" rel=\"noopener\">decides from moment to moment</a> how many guesses are worth checking, given how busy the machine is."
    },
    {
      "p": "The rest is running a good restaurant. Seat a new party as soon as a chair is free, without waiting for the whole room to finish. Don't reserve a table for twenty for someone who may come alone; early systems did, and only 20 to 38% of the reserved memory was ever used. If two parties start with the same order, cook it once. And don't let a huge order hold up everyone's coffee: many services now read prompts on one set of machines and write answers on another."
    },
    {
      "callout": "Training is mostly held up by arithmetic. Writing one word at a time is held up by carrying things, first the weights and then the luggage. For almost any idea in serving, ask what it stops you from carrying.",
      "kind": "insight"
    }
  ]
});
