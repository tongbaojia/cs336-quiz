/* Animations for Lecture 16. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line } = window.CS336.animKit;
  const signed = (v, d) => (Math.abs(v) < 1e-9 ? "0" : (v < 0 ? "−" : "+") + Math.abs(v).toFixed(d));
  const softmax = z => { const e = z.map(Math.exp), s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); };

  // One GRPO step on a policy that is a softmax over four candidate answers.
  function grpo() {
    const answers = ["408", "398", "418", "312"], p = [0.2, 0.4, 0.3, 0.1], group = [1, 0, 2, 1, 2], G = group.length, lr = 2;
    const reward = group.map(a => (a === 0 ? 1 : 0));
    const mean = reward.reduce((a, b) => a + b, 0) / G, std = Math.sqrt(reward.reduce((s, r) => s + (r - mean) ** 2, 0) / G);
    const centered = reward.map(r => r - mean), adv = centered.map(c => c / std);
    // The advantages sum to 0, so the gradient on a logit is just the sum over its own samples, divided by G.
    const push = answers.map((_, a) => group.reduce((s, g, i) => s + (g === a ? adv[i] : 0), 0) / G);
    return { answers, p, group, G, reward, mean, std, centered, adv, push, after: softmax(p.map((x, a) => Math.log(x) + lr * push[a])) };
  }

  ANIMS.grpostep = {
    title: "One GRPO step: the group is its own baseline",
    note: "A toy policy: one softmax over four candidate answers, updated once with learning rate 2. In a real model an answer is many tokens and each of them gets the answer's advantage. The std is the population std, and the small constant added to it is left out.",
    size: narrow => (narrow ? [340, 430] : [680, 290]),
    steps(_, narrow) {
      const m = grpo(), pct = v => `${Math.round(v * 100)}%`;
      const rows = m.answers.map((_, a) => (narrow ? 62 : 74) + a * (narrow ? 34 : 50));
      const bx = 62, unit = narrow ? 300 : 340, bh = narrow ? 24 : 32;
      // The table of samples: rows on a wide screen, columns on a narrow one.
      const at = (i, c) => (narrow ? [66 + i * 54, 246 + c * 40, 50, 32] : [330 + c * 88, 58 + i * 42, 80, 34]);
      const heads = narrow ? ["sample", "reward", "− mean", "÷ std"] : ["sample", "reward", `− ${m.mean.toFixed(1)} mean`, `÷ ${m.std.toFixed(1)} std`];
      const cols = [m.group.map(a => m.answers[a]), m.reward.map(String), m.centered.map(v => signed(v, 1)), m.adv.map(v => signed(v, 1))];
      const say = [
        "The policy answers 17 × 24. The right answer, 408, has a probability of only 20%. Two near misses are more likely.",
        "Sample a group of five answers to the same prompt. This time 408 comes up once.",
        "A verifier compares each answer with the reference: 1 for the match, 0 for the rest. No reward model is needed.",
        `Subtract the group mean, ${m.reward.filter(Boolean).length}/${m.G} = ${m.mean.toFixed(1)}. PPO would ask a value network for this baseline. Now wrong answers are below zero, so they get pushed down.`,
        `Divide by the group's std, ${m.std.toFixed(1)}. These are the advantages: ${signed(m.adv[1], 1)} for the right answer, ${signed(m.adv[0], 1)} for each wrong one. They sum to 0.`,
        `Add up the advantages by answer and divide by 5. 408 is pushed by ${signed(m.push[0], 1)}. The two near misses get ${signed(m.push[1], 1)} each, and 312 was never sampled, so it gets no push.`,
        `One update moves 408 from ${pct(m.p[0])} to ${pct(m.after[0])}. It took five samples and five checks. Had all five been wrong, every advantage would be 0 and nothing would change.`,
      ];
      return say.map((s, t) => {
        const p = t === 6 ? m.after : m.p, items = [
          text("prompt", narrow ? 170 : 150, 16, "17 × 24 = ?", { size: 15, cls: "strong" }),
          text("policy", 8, narrow ? 40 : 46, t === 6 ? "Policy after the update" : "Policy", { a: "start" }),
        ];
        m.answers.forEach((name, a) => {
          const y = rows[a], cls = a === 0 ? "c3" : "c2", w = p[a] * unit;
          items.push(text(`n${a}`, 8, y + bh / 2, name, { a: "start", cls: "mono", size: 14 }), box(`b${a}`, bx, y, w, bh, cls),
            text(`v${a}`, bx + w + 8, y + bh / 2, pct(p[a]), { a: "start" }));
          if (t === 5) items.push(text(`g${a}`, bx + w + 48, y + bh / 2, m.push[a] ? `${m.push[a] > 0 ? "▲" : "▼"} ${signed(m.push[a], 1)}` : "no push",
            { a: "start", cls: m.push[a] ? "strong " + (a === 0 ? "c3" : "c2") : "" }));
        });
        const shown = t === 0 ? 0 : Math.min(t, 4);
        for (let c = 0; c < shown; c++) {
          const [x, y, w, h] = at(0, c);
          items.push(narrow ? text(`h${c}`, 58, y + h / 2, heads[c], { a: "end", size: 11 }) : text(`h${c}`, x + w / 2, 46, heads[c], { size: 12 }));
          m.group.forEach((a, i) => {
            const [bx1, by, bw, bh1] = at(i, c), good = a === 0;
            const cls = c === 0 ? "plain" : c === 1 ? (good ? "c3" : "off") : (c === 3 ? "solid " : "") + (good ? "c3" : "c2");
            items.push(box(`s${i}.${c}`, bx1, by, bw, bh1, cls, cols[c][i], { size: narrow ? 13 : 14, from: c === 0 ? `b${a}` : `s${i}.${c - 1}` }));
          });
        }
        if (narrow && t) items.push(text("group", 8, 224, "Group of five samples", { a: "start" }));
        return { say: s, items };
      });
    },
  };

  // Where the merged fix can be read from, before and after each protection.
  ANIMS.githack = {
    title: "Reward hacking in a coding environment: the fix is in the history",
    note: "A simplified view of the exploit and the two rounds of protection in the Qwen3-Coder-Next report (section 4.2.4 and figure 7). Scores are the last points of its two RL curves on SWE-bench Verified. The final model scores 70.6% with SWE-Agent.",
    size: narrow => (narrow ? [340, 366] : [680, 276]),
    steps(_, narrow) {
      const S = narrow ? { x: 6, y: 110, w: 328, h: 214 } : { x: 8, y: 30, w: 430, h: 206 };
      const H = narrow ? { x: 6, y: 8, w: 328, h: 58 } : { x: 508, y: 30, w: 164, h: 206 };
      const cw = narrow ? 88 : 108, cy = S.y + 26, cx = i => S.x + 14 + i * (cw + (narrow ? 18 : 36));
      const hub = narrow ? [H.x + H.w - cw - 16, H.y + 10] : [H.x + 28, S.y + 110];
      const ay = S.y + (narrow ? 104 : 112), ty = S.y + (narrow ? 166 : 160);
      const tool = narrow ? 11 : 13;
      // local: is the fix readable in the sandbox; how: which route the agent takes; wall: is the network rule on
      const steps = [
        { local: true, say: "An environment built from a real GitHub repository. The code is checked out at the buggy commit, and the reward is 1 if the tests pass. The commit that fixed the bug is still in the history." },
        { local: true, cmd: "edit parser.py; pytest", how: "work", say: "The intended route: read the code, find the bug, write a patch, run the tests. Reward 1." },
        { local: true, cmd: "git log --all -p", how: "local", say: "The shortcut: list all commits, including later ones, and copy the merged fix. Reward 1 again. The verifier sees only that the tests pass, so RL reinforces both routes." },
        { local: false, say: "First protection: delete remotes, branches and tags, so the later commit can no longer be read in the sandbox. The network stays open, because agents need it to install packages and read docs." },
        { local: false, cmd: "git remote add origin …; git fetch", how: "hub", say: "Late in training the agent finds a way around it: add the remote back and fetch the fix from GitHub. Reward 1 again." },
        { local: false, cmd: "git remote add origin …; git fetch", how: "blocked", wall: true, say: "Second protection: block any tool call that has both a repository link and a command such as git, curl or wget, and tell the agent so. Fixing the bug is the way left to reward 1." },
      ];
      const list = steps.map(s => {
        const items = [box("sand", S.x, S.y, S.w, S.h, "plain"), text("sandn", S.x + 4, S.y - 12, "Sandbox", { a: "start", cls: "strong" }),
          box("hubb", H.x, H.y, H.w, H.h, "plain"), narrow ? text("hubn", H.x + 12, H.y + 29, "GitHub", { a: "start", cls: "strong" }) : text("hubn", H.x + 4, H.y - 12, "GitHub", { a: "start", cls: "strong" }),
          box("hubfix", hub[0], hub[1], cw, 38, "c3", "fix", { sub: "later commit", size: 13 })];
        ["older code", "bug"].forEach((n, i) => items.push(box(`c${i}`, cx(i), cy, cw, 38, i ? "c2" : "off", n, { sub: i ? "checked out" : "parent", size: 13 })));
        items.push(line("l0", cx(0) + cw, cy + 19, cx(1), cy + 19));
        if (s.local) items.push(line("l1", cx(1) + cw, cy + 19, cx(2), cy + 19), box("c2", cx(2), cy, cw, 38, "c3", "fix", { sub: "later commit", size: 13 }));
        const aw = narrow ? 64 : 78, tx = S.x + 14 + aw + 14, tw = S.x + S.w - 14 - tx;
        items.push(box("agent", S.x + 14, ay, aw, 34, "solid c1", "Agent", { size: 13 }));
        if (s.cmd) items.push(box(`cmd${s.how === "blocked" ? "x" : ""}`, tx, ay, tw, 34, s.how === "blocked" ? "ghost" : "c1", s.cmd, { size: tool, from: "agent" }));
        const pass = s.how && s.how !== "blocked";
        items.push(box("tests", S.x + 14, ty, narrow ? 140 : 180, 34, pass ? "c3" : "off", pass ? "tests pass" : "tests fail", { size: 13 }),
          box("reward", S.x + S.w - 14 - (narrow ? 140 : 180), ty, narrow ? 140 : 180, 34, pass ? "solid c3" : "off", pass ? "reward 1" : "reward 0", { size: 13 }),
          line("lt", S.x + 14 + (narrow ? 140 : 180), ty + 17, S.x + S.w - 14 - (narrow ? 140 : 180), ty + 17, { head: "end" }));
        const mid = cx(2) + cw / 2;
        if (s.how === "local") items.push(line("copy", mid, cy + 40, mid, ay - 3, { head: "end", wide: true, cls: "c3" }));
        if (s.how === "hub" || s.how === "blocked") items.push(narrow
          ? line("fetch", mid, hub[1] + 40, mid, s.wall ? S.y - 27 : ay - 3, { head: "end", wide: true, cls: s.wall ? "c4" : "c3", dash: s.wall })
          : line("fetch", hub[0] - 2, ay + 17, s.wall ? 474 : S.x + S.w - 11, ay + 17, { head: "end", wide: true, cls: s.wall ? "c4" : "c3", dash: s.wall }));
        if (s.wall) items.push(narrow ? box("wall", mid - 60, S.y - 24, 120, 12, "solid c4") : box("wall", 456, S.y + 20, 12, S.h - 40, "solid c4"));
        const foot = s.how === "work" ? "Patch written by the agent" : s.how === "local" || s.how === "hub" ? "Patch copied from the fix" : s.how === "blocked" ? "Call blocked, no patch" : "";
        if (foot) items.push(text("foot", narrow ? 170 : S.x + S.w / 2, S.y + S.h + (narrow ? 22 : 24), foot, { cls: "strong" }));
        return { say: s.say, items };
      });
      const bars = [["with the second blocker", 75.1, "c3"], ["without it", 84.6, "c2"]], full = narrow ? 290 : 660, left = narrow ? 14 : 20;
      list.push({
        say: "On SWE-bench Verified the run without the second blocker jumps from 76.0% to 84.6% at the end. The report traces the jump to fetching the merged fix, so the higher score says less about fixing bugs.",
        items: [text("res", left, 30, "SWE-bench Verified, end of RL", { a: "start", cls: "strong", size: 14 }),
          ...bars.flatMap(([n, v, c], i) => [text(`rn${i}`, left, 74 + i * 90, n, { a: "start" }), box(`rb${i}`, left, 88 + i * 90, full * v / 100, 40, c),
            text(`rv${i}`, left + full * v / 100 + 10, 108 + i * 90, `${v}%`, { a: "start", cls: "strong", size: 15 })])],
      });
      return list;
    },
  };
})();
