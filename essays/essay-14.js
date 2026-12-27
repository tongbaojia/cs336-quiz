/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(14, {
  "read": 3,
  "blocks": [
    {
      "p": "Raw crawls do not arrive as text. Before any filter runs, a pipeline has to flatten two-dimensional HTML pages and PDFs into token streams. Rule-based HTML extractors (<code>resiliparse</code>, <code>trafilatura</code>, <code>jusText</code>) are fast enough for whole crawls, and DCLM showed that the extractor choice visibly moves downstream accuracy. PDFs take even more machinery yet pay off disproportionately: <strong>FinePDFs</strong> pulled more than 3T tokens out of files making up only ~0.6% of Common Crawl by refetching truncated files (25.6% of PDFs were cut off at the 1&nbsp;MB limit) and routing scans to a vision-language model (RolmOCR) while sending embedded-text files to Docling on CPUs."
    },
    {
      "p": "Next come language ID, quality filtering and toxicity filtering, which are all instances of one problem: given a small <strong>target</strong> set \\(T\\) and a huge <strong>raw</strong> pool \\(R\\), find the subset \\(T' \\subseteq R\\) that looks like \\(T\\) at negligible cost per token. Two scorers do most of the work: a generative \\(n\\)-gram <strong>KenLM</strong> scoring perplexity under \\(p_T(x)\\) (watch the classic bug: <code>kenlm.score()</code> returns \\(\\log_{10} p\\), so compute <code>10 ** (-score / n)</code>), and a discriminative linear <strong>fastText</strong> classifier scoring \\(p(T\\mid x)\\) over averaged word embeddings and hashed \\(n\\)-grams. The target set \\(T\\) can be an existing corpus (Wikipedia citations for LLaMA, OpenHermes-2.5 and ELI5 for DCLM) or a sample rated by a strong model from a prompt (<strong>phi-1</strong> used GPT-4 on 100K Python files, lifting HumanEval from 12.19% at 96K steps to 17.68% in 36K steps)."
    },
    {
      "p": "'Quality' is a treacherous word. A classifier knows only how to separate its positives from its negatives, so choosing \\(T\\) turns its blind spots into policy. Worse, no threshold is optimal across compute scales. FineWeb-Edu and DCLM discard roughly <strong>90%</strong> of their input; strict filtering wins a short run, yet a longer run rereads that narrow pool and overfits while a looser, larger pool finishes with lower loss. GPT-3 softened the cutoff itself, keeping pages stochastically via a Pareto draw so lower scorers still contribute diversity."
    },
    {
      "p": "<strong>Deduplication</strong> is close to a free win. Lee et al. showed it reaches equal or better accuracy in fewer steps, cuts verbatim memorization about 10-fold and trims train–test leakage (4.6% of C4 validation docs had a near-duplicate in train, and one 61-word wedding blurb appeared <strong>61,036 times</strong>). Comparing all pairs is quadratic, so hashing buys linear time: group by fast non-cryptographic hashes for exact copies, track streams with a <strong>Bloom filter</strong> (Dolma's \\(f = 10^{-15}\\) needs ~9 bytes per paragraph), and catch near-duplicates with <strong>MinHash</strong> (\\(\\Pr[h(A)=h(B)]=J(A,B)\\)) plus <strong>LSH</strong>, splitting \\(n = b\\cdot r\\) hashes into \\(b\\) bands of \\(r\\) rows to produce the S-curve \\(1 - (1 - s^r)^b\\) with threshold \\(s^\\star \\approx (1/b)^{1/r}\\)."
    },
    {
      "p": "With clean sources in hand, <strong>data mixing</strong> hides a quiet trap: silent epoching. Giving 50% weight to a scarce 10B high-quality pool inside a 1T-token run silently trains <strong>50 epochs</strong> on it. <strong>UniMax</strong> caps epochs per source; <strong>RegMix</strong> and <strong>Olmix</strong> train small proxy models across mixtures and fit a regressor to predict eval loss; and <strong>simulated epoching</strong> shrinks every source pool proportionally with the proxy run so small-scale sweeps feel the exact repetition pressure of the final run."
    },
    {
      "p": "For post-training, the pipeline shifts from harvesting web text to <strong>synthetic data</strong> built from environments, tasks and teacher models. <strong>OpenThoughts3</strong> (1.2M reasoning examples) showed that a few strong prompt sources beat mixing dozens, sampling 16 answers per prompt helps, and a stronger benchmark model can be a worse teacher (QwQ-32B beat DeepSeek-R1). In software engineering, building executable repo environments is the bottleneck: <strong>SWE-smith</strong> injects bugs into 128 repos (50K tasks), <strong>SWE-rebench</strong> automates dependency setup across 3.4K repos (21K tasks), and <strong>SWE-Zero</strong> skips execution altogether for 300K trajectories before fine-tuning on 13K executed ones (SWE-Hero, reaching 62.2% on SWE-bench Verified), an approach scaled to 12M mid-training trajectories in <strong>SWE-ZERO-12M</strong>."
    },
    {
      "callout": "None of this is glamorous, and that is the point. Extraction changes downstream accuracy, fastText filters beat hand-tuned rules, dedup pays for itself, mixing prevents silent overfitting and synthetic trajectories drive post-training. Estimate, score, deduplicate, mix, and when the web runs thin, synthesize: the model you ship is mostly the data pipeline you chose to build.",
      "kind": "insight"
    }
  ]
});
