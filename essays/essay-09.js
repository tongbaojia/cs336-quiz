/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(9, {
  "read": 3,
  "blocks": [
    {
      "p": "Handed 10,000 B200s for a month, you cannot afford to tune your final model directly. Loss falls as a <strong>power law</strong> in compute — a straight line on log–log axes — and a straight line is something you can <em>extrapolate</em>. Fit it across a handful of cheap small runs spanning orders of magnitude, and you can predict the loss of a frontier model before burning a single megawatt-hour on it."
    },
    {
      "p": "The honest form keeps an irreducible floor: \\(L(X) = L_{\\infty} + (X_0/X)^{\\alpha}\\), where \\(L_{\\infty}\\) is the data entropy no model can beat; omit it and a line fitted to small runs extrapolates straight through the floor. Neural exponents \\(\\alpha\\) are small: ~0.05 to 0.1 in Kaplan's floorless fits, and ~0.35 in Chinchilla's refit with a floor. Either is far gentler than a textbook parametric estimator's \\(1/n\\) rate — intuitively echoing nonparametric \\(n^{-1/d}\\) estimation in a high intrinsic dimension."
    },
    {
      "p": "Tie compute to parameters and tokens with \\(C \\approx 6ND\\), and a fixed budget forces a trade: one huge undertrained model, or a smaller one fed more data? The most reliable measurement is <strong>IsoFLOP profiles</strong> (Chinchilla Method 2): fix several compute budgets \\(C_k\\), sweep model size \\(N\\) with \\(D = C_k/(6N)\\), locate the bottom of each U-shaped valley \\(N^{*}(C_k)\\), and fit power laws to the minima. Unlike fragile joint parametric fits — Besiroglu et al. (2024) caught early-stopping bias in Chinchilla's published Method 3 — IsoFLOPs are harder to fool, and transfer cleanly to diffusion models and MoEs."
    },
    {
      "math": "L(X) = L_{\\infty} + \\left(\\frac{X_0}{X}\\right)^{\\alpha}, \\qquad C \\approx 6ND, \\qquad N^{*}, D^{*} \\propto C^{0.5} \\;\\;(\\text{Chinchilla: } D^{*} \\approx 20\\,N^{*})"
    },
    {
      "p": "Why did Kaplan (2020) urge pouring compute into model size (\\(N^{*} \\propto C^{0.73}\\)) while Chinchilla (2022) found that both should scale equally (\\(N^{*}, D^{*} \\propto C^{0.5}\\), a scale-invariant <strong>\\(D^{*} \\approx 20\\,N^{*}\\)</strong>)? <strong>Small-scale confounders.</strong> Hoffmann et al. blamed Kaplan's unmatched cosine decay schedule, but Porian et al. (2024) reproduced both laws and found cosine decay alone barely moves the exponent (0.60 → 0.57). What tilted the slope toward giant models was omitting output-layer FLOPs from \\(C\\), running a fixed warmup too long for small budgets, and skipping per-scale tuning of batch size, learning rate, and Adam's \\(\\beta_2\\) (which recovers 0.50 even without decay). Pearce &amp; Song (2024) add that counting non-embedding rather than total parameters bends the same Chinchilla surface locally from 0.51 to 0.78 on small models. Repeat data past ~4 epochs, hold a strict filter fixed as compute grows, or confuse smooth perplexity with noisy downstream accuracy, and a careless fit misleads you just as fast."
    },
    {
      "p": "And once you nail the law, production immediately breaks it — on purpose. Chinchilla minimizes <strong>training</strong> FLOPs while ignoring <strong>inference</strong>. A heavily used model spends far more compute answering users than it ever spent training, so labs deliberately <strong>over-train</strong> smaller models to make serving cheap: from GPT-3 (~2 tokens/param) and Chinchilla (20) to Llama 2 70B (29), Mistral 7B (110 by the lecture's count; Mistral never published its token total), and <strong>Llama 3 70B at ~215 tokens/param</strong>."
    },
    {
      "callout": "Scaling laws are empirical regularities, not laws of nature — and their deepest move is economic. They don't make the big run cheaper; they turn an irreversible one-shot bet into a derisked regression, as long as your experimental hygiene is airtight and you never trust the line across an untested regime shift.",
      "kind": "insight"
    }
  ]
});
