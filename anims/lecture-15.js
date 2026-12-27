/* Animations for Lecture 15. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line, dot } = window.CS336.animKit;
  const sum = xs => xs.reduce((a, b) => a + b, 0);
  const signed = v => (Math.abs(v) < 0.05 ? "0" : (v < 0 ? "−" : "+") + Math.abs(v).toFixed(1));
  const pct = v => `${Math.round(v * 100)}%`;
  const num = v => v.toLocaleString("en-US");

  // ---------- the loss mask over an agent trace ----------
  const TRACE = [
    { who: "system", n: 900, wide: "You are a coding agent. Tools: read, edit, bash, todowrite …", slim: "rules and tool list" },
    { who: "user", n: 20, wide: "The test for parse_date fails. Please fix it.", slim: "“fix the test”" },
    { who: "assistant", n: 60, own: true, wide: "I'll look at the code first. → todowrite(…), read(dates.py)", slim: "→ read(dates.py)" },
    { who: "tool", n: 630, wide: "def parse_date(s): … the whole file", slim: "the whole file" },
    { who: "assistant", n: 90, own: true, wide: "The month is off by one. → edit(dates.py, …), bash(pytest)", slim: "→ edit(…), bash(…)" },
    { who: "tool", n: 20, wide: "1 passed in 0.03s", slim: "1 passed" },
    { who: "assistant", n: 40, own: true, wide: "Fixed: months now start at 1, and the test passes.", slim: "“Fixed: …”" },
  ];
  const total = sum(TRACE.map(t => t.n)), own = sum(TRACE.filter(t => t.own).map(t => t.n)), PER = 10;

  ANIMS.lossmask = {
    title: "The loss mask on an agent trace: read everything, learn from your own turns",
    note: "A made-up trace with round token counts. Real agent traces are longer, often with hundreds of turns, and the masked share is usually larger. The token that ends each assistant turn is trained too, because the model has to learn when to stop.",
    size: narrow => (narrow ? [340, 404] : [680, 346]),
    steps(_, narrow) {
      const cols = narrow ? 22 : 44, cw = narrow ? 11.6 : 12, ch = narrow ? 10 : 14, gap = 3, gx = 11;
      const rowH = narrow ? 29 : 28, top = 26, gy = top + 7 * rowH + 20, chip = narrow ? 70 : 84;
      const say = [
        `The trace opens with the system prompt and the tool list: ${TRACE[0].n} tokens. Each square is ${PER} tokens. The model reads them all, and gray means they add nothing to the loss.`,
        "The user asks for a fix. This is also input, so it is masked as well.",
        "The first assistant turn: a sentence, a to-do list and a call to read a file. These are tokens the model will have to write itself, so all of them carry loss, the tool call included.",
        "The tool returns the file: 630 tokens the model reads and did not write. They stay in the context for every later turn, with no loss.",
        "Second assistant turn: an edit and a test run. The loss teaches which call to make <em>given</em> the file it has just read.",
        "The test result comes back, and it is masked too.",
        `The last assistant turn ends the trace. Of ${num(total)} tokens, ${own} carry loss: ${(100 * own / total).toFixed(1)}%.`,
        `Without the mask, ${pct(1 - own / total)} of the loss would come from text others wrote, and the model would practice inventing file contents and user messages. Mid-training does train on every token; the final SFT round usually does not.`,
      ];
      return say.map((s, t) => {
        const shown = Math.min(t + 1, TRACE.length), all = t === TRACE.length, items = [];
        const heads = narrow ? [["h1", 10, "start", "turn"], ["h3", 330, "end", "tokens"]] : [["h1", 11, "start", "turn"], ["h3", 580, "end", "tokens"], ["h4", 668, "end", "in the loss"]];
        heads.forEach(([id, x, a, l]) => items.push(text(id, x, 12, l, { size: 11, a })));
        let at = 0;
        TRACE.slice(0, shown).forEach((r, i) => {
          const y = top + i * rowH, on = r.own || all, cls = r.own ? "solid c1" : all ? "c2" : "off";
          items.push(box(`who${i}`, narrow ? 10 : 11, y, chip, rowH - 6, cls, r.who, { size: 12 }));
          items.push(text(`say${i}`, (narrow ? 18 : 22) + chip, y + (rowH - 6) / 2, narrow ? r.slim : r.wide, { size: 12, a: "start", cls: "mono" }));
          items.push(text(`n${i}`, narrow ? 330 : 580, y + (rowH - 6) / 2, num(r.n), { size: 12, a: "end" }));
          if (!narrow) items.push(text(`t${i}`, 668, y + (rowH - 6) / 2, on ? num(r.n) : "0", { size: 12, a: "end", cls: on ? (r.own ? "strong c1" : "strong c2") : "" }));
          for (let k = 0; k < r.n / PER; k++, at++) {
            items.push(box(`s${at}`, gx + (at % cols) * (cw + gap), gy + Math.floor(at / cols) * (ch + gap), cw, ch, cls, null, { r: 2, from: i === t ? (i ? `who${i - 1}` : undefined) : undefined }));
          }
        });
        const read = sum(TRACE.slice(0, shown).map(r => r.n)), hit = all ? total : sum(TRACE.slice(0, shown).filter(r => r.own).map(r => r.n));
        const yb = gy + Math.ceil(total / PER / cols) * (ch + gap) + (narrow ? 14 : 16);
        items.push(text("read", 11, yb, `read: ${num(read)}`, { a: "start" }));
        items.push(text("hit", narrow ? 330 : 668, yb, `in the loss: ${num(hit)}`, { a: "end", cls: all ? "strong c2" : hit ? "strong c1" : "strong" }));
        return { say: s, items };
      });
    },
  };

  // ---------- one toy preference problem, solved twice ----------
  // Four possible answers to one prompt. wins[i][j]: how often labelers preferred i to j.
  const NAMES = ["A", "B", "C", "D"], KIND = ["short and right", "right but wordy", "vague", "long, confident, wrong"];
  const REF = [0.25, 0.4, 0.3, 0.05], BETA = 0.5, GUESS = 1.1;
  const pairs1 = [[0, 1, 7, 3], [0, 2, 8, 2], [1, 2, 7, 3]], pairs2 = [[0, 1, 7, 3], [0, 3, 9, 1], [1, 3, 8, 2]];
  const sigma = z => 1 / (1 + Math.exp(-z));
  const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = sum(e); return e.map(x => x / s); };
  // Bradley-Terry by gradient ascent; the scores are centered over the answers that were compared.
  function fit(pairs) {
    const ids = [...new Set(pairs.flatMap(p => [p[0], p[1]]))], r = [0, 0, 0, 0], n = sum(pairs.map(p => p[2] + p[3]));
    for (let k = 0; k < 4000; k++) {
      const g = [0, 0, 0, 0];
      pairs.forEach(([i, j, a, b]) => { const e = a - (a + b) * sigma(r[i] - r[j]); g[i] += e; g[j] -= e; });
      g.forEach((v, i) => { r[i] += 4 * v / n; });
    }
    const mean = sum(ids.map(i => r[i])) / ids.length;
    return r.map((v, i) => (ids.includes(i) ? v - mean : null));
  }
  const tilt = r => softmax(REF.map((p, i) => Math.log(p) + r[i] / BETA));
  const kl = p => sum(p.map((v, i) => (v > 0 ? v * Math.log(v / REF[i]) : 0)));
  const tally = pairs => NAMES.map((_, i) => pairs.reduce(([w, n], [a, b, x, y]) => (a === i ? [w + x, n + x + y] : b === i ? [w + y, n + x + y] : [w, n]), [0, 0]));
  const truth = () => fit(pairs1.concat(pairs2));                     // what labelers think, once all four were compared
  const beats = p => { const u = truth(); return sum(p.map((a, i) => a * sum(REF.map((b, j) => b * sigma(u[i] - u[j]))))); };

  function loop() {
    const r1 = fit(pairs1).map(v => (v == null ? GUESS : v)), p1 = tilt(r1), r2 = truth(), p2 = tilt(r2);
    return { r1, p1, r2, p2, s1: [3, 4, 3, 0], s2: [5, 2, 0, 3], t1: tally(pairs1), t2: tally(pairs1.concat(pairs2)) };
  }

  ANIMS.rlhfloop = {
    title: "The RLHF loop: the policy finds the reward model's blind spot, and new labels close it",
    note: "A toy with one prompt and four possible answers. The samples and votes are made up; the scores are Bradley-Terry fits, and each new policy is π_ref · exp(r/β) / Z with β = 0.5. The first score of D is assumed: it stands for a reward model that likes long, confident text. The percentage at the bottom uses the final scores as the truth. A real policy moves by many PPO or DPO steps.",
    size: narrow => (narrow ? [340, 448] : [680, 340]),
    steps(_, narrow) {
      const m = loop();
      const st = [
        { p: REF, on: -1, round: 1, say: "The SFT model can give four answers to this prompt. It favors B. D, long, confident and wrong, comes up 5% of the time." },
        { p: REF, on: 0, round: 1, s: m.s1, say: "Round 1, sample. Ten answers come out of the model. D is rare, so it does not appear." },
        { p: REF, on: 1, round: 1, s: m.s1, w: m.t1, say: "Compare. Labelers see A, B and C in pairs, ten votes per pair. A wins 15 of its 20 votes. Nobody has judged D." },
        { p: REF, on: 2, round: 1, s: m.s1, w: m.t1, r: m.r1, say: `Fit the reward model. A, B and C get scores that match the votes. D gets a score as well, ${signed(m.r1[3])}, and that one is a guess based on how D looks.` },
        { p: m.p1, on: 3, round: 1, s: m.s1, w: m.t1, r: m.r1, say: `Optimize. A rises to ${pct(m.p1[0])}, but D jumps from 5% to ${pct(m.p1[3])}: the policy has found the place where the reward model is wrong. The KL penalty is all that holds D back.` },
        { p: m.p1, on: 0, round: 2, s: m.s2, r: m.r1, w: m.t1, say: "Round 2, sample from the new policy. D now shows up 3 times in 10. The policy has carried its own mistake to the labelers." },
        { p: m.p1, on: 1, round: 2, s: m.s2, w: m.t2, r: m.r1, say: "Compare again: 30 more votes. D loses 17 of its 20." },
        { p: m.p1, on: 2, round: 2, s: m.s2, w: m.t2, r: m.r2, say: `Refit on all 60 votes. D's score drops from ${signed(m.r1[3])} to ${signed(m.r2[3])}.` },
        { p: m.p2, on: 3, round: 2, s: m.s2, w: m.t2, r: m.r2, say: `Optimize again. A reaches ${pct(m.p2[0])} and D is down to ${(100 * m.p2[3]).toFixed(1)}%. The KL is about what it was after round 1, but labelers now prefer the model to the SFT model ${pct(beats(m.p2))} of the time, up from ${pct(beats(m.p1))}.` },
      ];
      const names = ["sample", "compare", "fit reward", "optimize"];
      return st.map((f, t) => {
        const items = [], bw = narrow ? 73 : 104, bg = narrow ? 8 : 26, x0 = narrow ? 12 : 170;
        items.push(text("round", narrow ? 12 : 16, narrow ? 12 : 26, f.on < 0 ? "Start" : `Round ${f.round}`, { a: "start", cls: "strong", size: 14 }));
        const by = narrow ? 26 : 13;
        names.forEach((n, i) => {
          items.push(box(`phase${i}`, x0 + i * (bw + bg), by, bw, 26, i === f.on ? "solid c1" : "plain", n, { size: 12 }));
          if (i && !narrow) items.push(line(`go${i}`, x0 + i * (bw + bg) - bg + 3, by + 13, x0 + i * (bw + bg) - 3, by + 13, { head: "end" }));
        });
        const top = narrow ? 86 : 84, rh = narrow ? 78 : 52;
        const px = narrow ? 12 : 184, pu = narrow ? 200 : 230;            // probability bars
        const sx = narrow ? 18 : 408, wx = narrow ? 180 : 530, rx = narrow ? 290 : 612, ru = narrow ? 26 : 34;
        if (!narrow) [["hp", px, "start", "probability (dashed: SFT model)"], ["hs", sx - 5, "start", "10 samples"], ["hw", wx, "middle", "votes won"], ["hr", rx, "middle", "reward score"]].forEach(([id, x, a, l]) => items.push(text(id, x, 62, l, { size: 11, a })));
        else [["hp", px, "start", "probability (dashed: SFT model)"], ["hs", 14, "start", ""], ["hr", rx, "middle", "reward"]].forEach(([id, x, a, l]) => l && items.push(text(id, x, 68, l, { size: 11, a })));
        NAMES.forEach((n, i) => {
          const y = top + i * rh, bad = i === 3, col = bad ? "c3" : "c1";
          if (narrow) items.push(text(`name${i}`, 12, y, `${n}  ${KIND[i]}`, { a: "start", size: 12, cls: "strong" }));
          else {
            items.push(text(`name${i}`, 16, y + 8, n, { a: "start", cls: "strong" }));
            items.push(text(`kind${i}`, 34, y + 8, KIND[i], { a: "start", size: 12 }));
          }
          const yb = narrow ? y + 12 : y - 3, h = 22;
          items.push(box(`ref${i}`, px, yb, Math.max(2, REF[i] * pu), h, "ghost"));
          items.push(box(`p${i}`, px, yb, Math.max(2, f.p[i] * pu), h, `solid ${col}`));
          items.push(text(`pv${i}`, px + Math.max(f.p[i], REF[i]) * pu + 6, yb + h / 2, f.p[i] < 0.01 ? `${(100 * f.p[i]).toFixed(1)}%` : pct(f.p[i]), { a: "start", size: 12 }));
          const ym = narrow ? y + 49 : y + 8;
          if (f.s) for (let k = 0; k < f.s[i]; k++) items.push(dot(`d${f.round}.${i}.${k}`, sx + k * 15, ym, 5.5, `solid ${col}`, null, { from: `p${i}` }));
          if (f.w) items.push(text(`w${i}`, wx, ym, (narrow ? "won " : "") + (f.w[i][1] ? `${f.w[i][0]} of ${f.w[i][1]}` : "0 of 0"), { size: 12, cls: f.w[i][1] ? "" : "c3" }));
          const yr = narrow ? y + 23 : y + 8;
          items.push(line(`ax${i}`, rx, yr - 13, rx, yr + 13));
          if (f.r) {
            const v = f.r[i], w = Math.max(2, Math.abs(v) * ru), guess = bad && f.r === m.r1;
            items.push(box(`r${i}`, v < 0 ? rx - w : rx, yr - 9, w, 18, guess ? "ghost" : "c2"));
            items.push(text(`rv${i}`, v < 0 ? rx + 6 : rx - 6, yr, guess ? `${signed(v)}?` : signed(v), { a: v < 0 ? "start" : "end", size: 12, cls: guess ? "c3" : "" }));
          }
        });
        const yb = narrow ? 432 : 318;
        items.push(text("kl", narrow ? 12 : 16, yb, `KL from the SFT model: ${kl(f.p).toFixed(2)}`, { a: "start", size: narrow ? 12 : 13 }));
        items.push(text("win", narrow ? 328 : 664, yb, narrow ? `beats SFT: ${pct(beats(f.p))}` : `labelers prefer it to the SFT model: ${pct(beats(f.p))}`, { a: "end", size: narrow ? 12 : 13, cls: "strong" }));
        return { say: f.say, items };
      });
    },
  };

  // ---------- DPO on the same votes ----------
  function dpo() {
    const pairs = pairs1.concat(pairs2), n = sum(pairs.map(p => p[2] + p[3])), z = REF.map(Math.log), lr = 4, frames = {};
    const state = () => {
      const p = softmax(z), h = p.map((v, i) => BETA * Math.log(v / REF[i]));
      const loss = -sum(pairs.map(([i, j, a, b]) => a * Math.log(sigma(h[i] - h[j])) + b * Math.log(sigma(h[j] - h[i])))) / n;
      return { p, h, loss };
    };
    for (let k = 0; k <= 400; k++) {
      frames[k] = state();
      // The gradient on log π(i) is β times the weights of the pairs i is in; the softmax makes them sum to 0.
      const h = frames[k].h, g = [0, 0, 0, 0];
      pairs.forEach(([i, j, a, b]) => { const e = BETA * (a * sigma(h[j] - h[i]) - b * sigma(h[i] - h[j])); g[i] += e; g[j] -= e; });
      g.forEach((v, i) => { z[i] += lr * v / n; });
    }
    return frames;
  }

  ANIMS.dpostep = {
    title: "DPO on the same votes: no reward model, no sampling, the same policy",
    note: "The four answers and 60 votes from the loop above, β = 0.5, plain gradient descent with learning rate 4 on one score per answer. A neural network shares weights between answers, so a real DPO run and a real RLHF run do not land on the same spot.",
    size: narrow => (narrow ? [340, 370] : [680, 316]),
    steps(_, narrow) {
      const f = dpo(), target = tilt(truth()), D = 3, A = 0;
      const at = [0, 0, 1, 10, 400, 400];
      const say = [
        "Start with π equal to π_ref. The implied reward is β log(π/π_ref), so every answer scores 0, every pair is a coin flip, and the loss is ln 2 = 0.693. The votes are the same 60 as in the loop.",
        "Take one vote, A over D. DPO raises log π(A) and lowers log π(D). Both pushes are β times σ(implied reward of D − implied reward of A) = 0.5 × 0.5 = 0.25.",
        `One step on all 60 votes. A gains, D loses, and the implied rewards leave zero. The policy itself is the reward model now. Loss ${f[1].loss.toFixed(3)}.`,
        `Ten steps. The weight on “A over D” has dropped from 0.50 to ${sigma(f[10].h[D] - f[10].h[A]).toFixed(2)}: a pair that is ranked right pushes less. Loss ${f[10].loss.toFixed(3)}.`,
        `Converged at loss ${f[400].loss.toFixed(3)}. It can't reach 0, because labelers disagree: B beat A in 6 of 20 votes, for example. Those votes pull against the other 14, and the pushes now cancel.`,
        `The dashed outlines are the policy at the end of the RLHF loop: ${target.map((v, i) => `${NAMES[i]} ${v < 0.01 ? (100 * v).toFixed(1) + "%" : pct(v)}`).join(", ")}. DPO got there with one supervised loss. It still needed votes on D, and a fixed data set only has them if somebody sampled D.`,
      ];
      return say.map((s, t) => {
        const c = f[at[t]], items = [], last = t === say.length - 1;
        const top = narrow ? 58 : 50, rh = narrow ? 58 : 50, px = narrow ? 12 : 184, pu = narrow ? 190 : 210, rx = narrow ? 290 : 560, ru = narrow ? 26 : 50;
        items.push(text("hp", px, 14, "probability", { size: 11, a: "start" }));
        items.push(text("hr", rx, 14, narrow ? "β log(π/π_ref)" : "implied reward: β log(π/π_ref)", { size: 11 }));
        NAMES.forEach((n, i) => {
          const y = top + i * rh, col = i === D ? "c3" : "c1", yb = narrow ? y + 2 : y - 11, h = 22;
          if (narrow) items.push(text(`name${i}`, 12, y - 11, `${n}  ${KIND[i]}`, { a: "start", size: 12, cls: "strong" }));
          else {
            items.push(text(`name${i}`, 16, y, n, { a: "start", cls: "strong" }));
            items.push(text(`kind${i}`, 34, y, KIND[i], { a: "start", size: 12 }));
          }
          items.push(box(`p${i}`, px, yb, Math.max(2, c.p[i] * pu), h, `solid ${col}`));
          if (last) items.push(box(`goal${i}`, px - 3, yb - 3, Math.max(2, target[i] * pu) + 6, h + 6, "ghost"));
          items.push(text(`pv${i}`, px + c.p[i] * pu + 10, yb + h / 2, c.p[i] < 0.01 ? `${(100 * c.p[i]).toFixed(1)}%` : pct(c.p[i]), { a: "start", size: 12 }));
          if (t === 1 && (i === A || i === D)) items.push(text(`push${i}`, px + c.p[i] * pu + 48, yb + h / 2, i === A ? "push +0.25" : "push −0.25", { a: "start", cls: i === A ? "strong c1" : "strong c3", size: 12 }));
          const v = c.h[i], w = Math.max(2, Math.abs(v) * ru), yr = yb + h / 2;
          items.push(line(`ax${i}`, rx, yr - 13, rx, yr + 13));
          if (Math.abs(v) > 1e-6) items.push(box(`r${i}`, v < 0 ? rx - w : rx, yr - 9, w, 18, "c2"));
          items.push(text(`rv${i}`, v < -0.05 ? rx + 6 : rx - 6, yr, signed(v), { a: v < -0.05 ? "start" : "end", size: 12 }));
        });
        const yl = narrow ? 306 : 266, lw = narrow ? 316 : 648, x = narrow ? 12 : 16, full = 0.693147;
        items.push(text("lossl", x, yl, `loss ${c.loss.toFixed(3)}`, { a: "start", cls: "strong" }));
        items.push(text("steps", x + lw, yl, `${at[t] === 400 ? "converged" : at[t] === 1 ? "1 step" : `${at[t]} steps`}`, { a: "end" }));
        items.push(box("lossall", x, yl + 14, lw, 16, "off"));
        items.push(box("loss", x, yl + 14, lw * c.loss / full, 16, "c4"));
        return { say: s, items };
      });
    },
  };
})();
