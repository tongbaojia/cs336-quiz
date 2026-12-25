/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(11, {
  "read": 3,
  "blocks": [
    {
      "p": "Chinchilla hands you the optimal parameter/token split, then walks out before the hard part: what width, what learning rate, what batch — and how to afford the sweep that answers them. The public recipes that came after it (Cerebras-GPT, MiniCPM, DeepSeek) are about exactly that: the engineering layer the labs actually run."
    },
    {
      "p": "First, hyperparameters drift with scale, and you cannot tune at the target size. <strong>μP</strong> rescales initialization and per-layer learning rates (for Adam, hidden LR scales as \\(\\Theta(1/n_{\\mathrm{in}})\\)) so activations and their post-step feature updates both stay \\(\\Theta(1)\\) at every width — pinning the optimal base LR in place. Tune on a narrow proxy, transfer zero-shot to a far wider model. It only governs width, not critical batch size, and learnable RMSNorm gains or strong decoupled weight decay (0.1) still break it. DeepSeek skips μP altogether and fits empirical drift laws for \\(\\eta^*(C)\\) and \\(B^*(C)\\) directly."
    },
    {
      "p": "Second, running a Chinchilla grid with cosine schedules is ruinously expensive: cosine ties the whole curve to a fixed terminal step \\(T\\), so every token budget needs its own from-scratch run — turning an \\(O(n)\\) sweep into \\(O(n^2)\\). The fix is <strong>WSD</strong> (warmup–stable–decay): train <em>one</em> long constant-LR trunk, save checkpoints along the plateau, and branch cheap ~10% decay tails at each target budget \\(D_i\\). You cut sweep cost toward \\(O(n)\\) and gain a natural slot to anneal in your cleanest data."
    },
    {
      "p": "Third, Chinchilla assumes infinite fresh tokens; real corpora run dry. The <strong>data-constrained</strong> law shows repetition is nearly free up to ~4 epochs, then returns decay, and no amount of repetition is worth more than ~16.4× the unique tokens (\\(R_D^* \\approx 15.4\\)). Past one epoch you must feed <em>effective</em> data \\(D'\\) into the scaling formula — otherwise your extrapolation is optimistic fiction."
    },
    {
      "p": "Fourth, the economic punch. Chinchilla minimizes <em>training</em> compute \\(6ND\\), but a shipped model's lifetime bill is \\(C_{\\mathrm{total}} \\approx 6ND + 2ND_{\\mathrm{inf}}\\). Add serving volume and the optimum slides to smaller \\(N\\), more tokens: Llama 3 8B trained on 15T tokens — <strong>1,875 tokens/param</strong>, ~94× Chinchilla's 20:1. Even the training-compute optimum is no constant: published fits span 20:1 (Chinchilla), 39:1 (Llama 3 IsoFLOP), 96:1 (Hunyuan active params), and 192:1 (MiniCPM). And the frontier keeps moving: Spring 2026 added <strong>Muon</strong> (orthogonalizing 2-D hidden-weight momentum matrices via ~5 Newton–Schulz iterations, which are plain matmuls; Kimi K2 was trained with it), reminding us that fair optimizer comparisons require retuning LR and weight decay across <em>both</em> compute \\(C\\) and \\(D/N\\)."
    },
    {
      "callout": "20:1 was never a law of nature — it is the training-compute optimum for one data mix, one architecture and one optimizer. Tune small and transfer with μP, reuse a WSD trunk, count effective epochs, and over-train on purpose for serving economics. Some departures from textbook Chinchilla are recipes that moved that optimum; the rest are labs optimizing the bill they will actually pay — and even today, nobody has a mature joint scaling law tying pretraining, SFT, and RLVR together. State the objective before you call a model 'optimal.'",
      "kind": "insight"
    }
  ]
});
