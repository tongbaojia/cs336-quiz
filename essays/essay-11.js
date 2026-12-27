/* CS336 Companion essay (math: \(..\)/\[..\]; $ is literal). */
registerEssay(11, {
  "read": 3,
  "blocks": [
    {
      "p": "Chinchilla hands you the optimal parameter/token split, then walks out before the hard part: what width, what learning rate, what batch, what optimizer — and how to afford the sweep that answers them. The public scaling recipes that followed it (MiniCPM, DeepSeek, Qwen, StepFun, Kimi K2) are about exactly that: the engineering layer labs actually run."
    },
    {
      "p": "First, running a Chinchilla grid with cosine schedules is ruinously expensive: cosine ties the whole curve to a fixed horizon \\(T\\), so every token budget needs its own from-scratch run, turning an \\(O(n)\\) sweep into \\(O(n^2)\\). The fix is <strong>WSD</strong> (warmup–stable–decay): train <em>one</em> long constant-LR trunk, save checkpoints along the plateau, and branch cheap ~10% decay tails at each target budget \\(D_i\\). You cut sweep cost toward \\(O(n)\\), match cosine's final loss, and gain a natural cooldown slot to anneal in your cleanest data."
    },
    {
      "p": "Second, hyperparameters drift with scale, and two philosophies handle the drift. <strong>μP</strong> rescales initialization and per-layer learning rates (for Adam, hidden LR scales as \\(\\Theta(1/n_{\\mathrm{in}})\\)) so activations and one-step feature updates both stay \\(\\Theta(1)\\) at every width — pinning the optimal base LR in place so you tune narrow and transfer wide. It governs width, not critical batch size, and learnable RMSNorm gains, Lion, or strong decoupled weight decay (0.1) break it. DeepSeek and StepFun skip μP and fit empirical drift directly: StepFun's <strong>Step Law</strong> finds a smooth convex basin with \\(B^*(D) = 0.58\\,D^{0.571}\\) and \\(\\eta^*(N, D) = 1.79\\,N^{-0.713}D^{0.307}\\), where the positive \\(D\\) exponent comes from co-scaling \\(B^*\\) and turns fragile under WSD."
    },
    {
      "p": "Third, optimizer comparisons are full of scale traps. Matrix preconditioners like <strong>Muon</strong> (which approximately orthogonalizes 2-D momentum matrices via ~5 tensor-core-native Newton–Schulz matmuls, skipping Shampoo and SOAP's second-order buffers) look dramatic on tiny speedruns, yet controlled sweeps show their edge over well-tuned AdamW shrinking from ~1.4&times; at 130M to ~1.1&times; at 1.2B. Kimi K2's 1T-parameter MuonClip run proves Muon works at frontier scale, without a matched 1T AdamW ablation to settle the gap. Meanwhile, Marin/Delphi showed a spotless small-scale fit diverging at \\(10^{23}\\) FLOPs — a reminder to retune LR and weight decay independently and test across both \\(C\\) and \\(D/N\\)."
    },
    {
      "p": "Fourth, real corpora and real serving bills bend textbook Chinchilla. Under the <strong>data-constrained</strong> law, repetition is nearly free up to ~4 epochs (~93% of fresh tokens), then decays toward a ceiling of ~16.4&times; unique tokens (\\(R_D^* \\approx 15.4\\)); past one epoch you must feed <em>effective</em> data \\(D'\\) into the fit. And because a deployed model's lifetime bill is \\(C_{\\mathrm{total}} \\approx 6ND + 2ND_{\\mathrm{inf}}\\), heavy traffic shifts the optimum to smaller \\(N\\), more tokens: Llama 3 8B trained on 15T tokens — <strong>1,875 tokens/param</strong>, ~94&times; Chinchilla's 20:1. Even the training-compute optimum spans 20:1 (Chinchilla), 39:1 (Llama 3), 96:1 (Hunyuan active params), and 96–192:1 (MiniCPM)."
    },
    {
      "callout": "20:1 was never a law of nature: it is the training-compute optimum for one data mix, one architecture, and one optimizer. Reuse a WSD trunk, either pin LR with μP or fit the drift locally, check optimizers across compute and D/N, count effective epochs, and over-train on purpose for serving economics. And remember the open gap: nobody yet has a mature joint scaling law tying pretraining, SFT, and RLVR together. State the objective before you call a model 'optimal.'",
      "kind": "insight"
    }
  ]
});
