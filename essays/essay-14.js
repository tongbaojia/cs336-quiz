/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(14, {
  "read": 3,
  "blocks": [
    {
      "p": "Estimate, score, keep. You cannot read trillions of web tokens, so you never judge quality directly — you <em>estimate</em> closeness to a small <strong>target</strong> set \\(T\\) over a giant <strong>raw</strong> pool \\(R\\) using a cheap proxy. Filtering unifies language ID, quality, and toxicity into one template with three workhorses: a generative \\(n\\)-gram <strong>KenLM</strong> scoring \\(p_T(x)\\) (watch the classic bug: <code>kenlm.score()</code> returns \\(\\log_{10} p\\), not \\(\\ln p\\)), a discriminative linear <strong>fastText</strong> classifier scoring \\(p(T\\mid x)\\) over averaged word embeddings and hashed \\(n\\)-grams, or <strong>DSIR</strong> importance-resampling by \\(p_T(x)/p_R(x)\\). You buy quality with throughput, not parameters."
    },
    {
      "p": "And 'quality' is a treacherous word. A quality classifier has no idea what quality is — it just pushes raw text to <em>look like your chosen reference</em> \\(T\\), quietly importing that reference's blind spots as policy. Crank the threshold and you over-filter: Nemotron-CC showed FineWeb-Edu and DCLM discard <strong>~90%</strong> of the data, which starves long runs; even a language-ID filter can quietly drop dialects of English. Worse, the right cutoff is <em>scale-dependent</em>: short runs want razor-strict quality, while longer runs need volume, even at lower quality. Nemotron-CC wins tokens back with classifier ensembles and synthetic rephrasing; GPT-3 had already softened the cutoff itself, keeping documents stochastically with a Pareto draw so some low scorers survive."
    },
    {
      "p": "Then <strong>deduplication</strong>, which Lee et al. showed is close to a free win: the same or better accuracy in fewer training steps, less verbatim memorization, less train/test leakage — one wedding-product blurb appears <strong>61,036 times</strong> in C4. Comparing all pairs is quadratic, so the whole game is hashing to linear time. Exact dedup groups by hash or tracks seen items in a <strong>Bloom filter</strong> (one-sided error; Dolma's \\(f = 10^{-15}\\) needs only ~9 bytes per paragraph at the optimal number of hashes). For fuzzy near-duplicates, <strong>MinHash</strong> turns Jaccard similarity \\(J(A,B)\\) into exact hash-collision probability, and <strong>LSH</strong> splits \\(n = b\\cdot r\\) hashes into \\(b\\) bands of \\(r\\) rows to sharpen it into the S-curve \\(1 - (1 - s^r)^b\\) around threshold \\(s^\\star \\approx (1/b)^{1/r}\\)."
    },
    {
      "p": "After filtering and dedup comes <strong>domain mixing</strong> — and a quiet trap: hidden epoching. Give a 50% weight to a scarce 10B high-quality pool inside a 1T-token run and you silently train <strong>50 epochs</strong> on it, overfitting hard. Remedies turn mixing from vibes into measurement: <strong>UniMax</strong> caps maximum epochs per source; <strong>RegMix</strong> fits a regressor over small proxy mixtures to predict eval loss; and <strong>simulated epoching</strong> downsamples every pool proportionally so small proxy runs feel the same repetition pressure as the final run."
    },
    {
      "p": "When human text runs thin at post-training, the pipeline flips from harvesting to <strong>synthesis</strong>. Spring 2026 highlights how trajectories are manufactured from environments and strong teachers: <strong>OpenThoughts</strong> (1.2M reasoning examples, where QwQ-32B beat DeepSeek-R1 as a teacher — a stronger model is not automatically a better teacher), <strong>SWE-smith</strong> (injecting bugs into 128 GitHub repos to mint 50K coding tasks), and <strong>SWE-Zero</strong> (300K agent trajectories that need no repo-specific execution environment), an idea since scaled to 12M trajectories on <strong>SWE-rebench-v2</strong> tasks."
    },
    {
      "callout": "None of this is glamorous, and that is the point. DCLM's fastText filter beats hand-tuned heuristics, dedup pays for itself, mixing reallocates compute for free, and synthetic trajectories now fuel the reasoning frontier. Estimate, score, keep — and when the web runs out, synthesize. The model you ship is mostly the data pipeline you chose to build.",
      "kind": "insight"
    }
  ]
});
