/* Animations for Lecture 12. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, dot, text, line } = window.CS336.animKit;

  // ---------- Elo, one vote at a time ----------
  const K = 32, NAMES = ["A", "B", "C", "D"], START = [1200, 1100, 1000, 900];
  const VOTES = [[0, 1], [1, 3], [0, 3], [3, 0]]; // [winner, loser]
  const win = (a, b) => 1 / (1 + Math.pow(10, (b - a) / 400));
  function play() {
    let now = START.slice();
    return VOTES.map(([w, l]) => {
      const before = now, p = win(now[w], now[l]), pts = K * (1 - p);
      now = now.map((r, i) => r + (i === w ? pts : i === l ? -pts : 0));
      return { w, l, before, after: now, p, pts };
    });
  }

  ANIMS.elovote = {
    title: "Elo, vote by vote: points move in proportion to the surprise",
    note: `Four invented models and four invented votes, with ratings rounded for display. This is the online update used in chess, with a step size of K = ${K} points. The Arena fits the same formula to all votes at once by maximum likelihood, so the order of the votes doesn't matter there; the pull of a surprising vote is the same.`,
    size: narrow => narrow ? [340, 500] : [680, 410],
    steps(_, narrow) {
      const v = play(), one = x => x.toFixed(1), two = x => x.toFixed(2);
      const X = r => narrow ? 44 + (r - 860) / 380 * 232 : 100 + (r - 860) / 380 * 460;
      const Y = i => (narrow ? 34 : 38) + i * (narrow ? 38 : 40), axis = Y(3) + 28;
      const ladder = (now, vote, done) => {
        const items = [line("axis", X(870), axis, X(1230), axis)];
        [900, 1000, 1100, 1200].forEach(r => items.push(line(`tick${r}`, X(r), axis - 4, X(r), axis + 4), text(`tl${r}`, X(r), axis + 14, String(r), { size: 11 })));
        NAMES.forEach((n, i) => {
          const moved = done && vote && (i === vote.w || i === vote.l), playing = vote && (i === vote.w || i === vote.l);
          items.push(line(`row${i}`, X(870), Y(i), X(1230), Y(i), { dash: true, o: 0.35 }));
          items.push(text(`name${i}`, narrow ? 20 : 50, Y(i), narrow ? n : `Model ${n}`, { cls: playing ? "strong" : "" }));
          if (moved) items.push(dot(`old${i}`, X(vote.before[i]), Y(i), 11, "ghost", ""));
          items.push(dot(`m${i}`, X(now[i]), Y(i), 11, playing || !vote ? `solid c${i + 1}` : `c${i + 1}`, n, { size: 12 }));
          items.push(text(`r${i}`, narrow ? 312 : 612, Y(i) - (moved ? 7 : 0), String(Math.round(now[i])), { cls: "mono strong" }));
          if (moved) items.push(text(`d${i}`, narrow ? 312 : 612, Y(i) + 9, (i === vote.w ? "+" : "−") + one(vote.pts), { cls: "mono", size: 11 }));
        });
        return items;
      };
      // The winner's certain win, split into the part that was expected and the surprise.
      const bx = narrow ? 14 : 20, bw = narrow ? 312 : 360, by = axis + (narrow ? 62 : 68);
      const split = (vote, done) => {
        const cut = bw * vote.p, c = vote.w + 1;
        const items = [text("ask", bx, by - 18, done ? `${NAMES[vote.w]} beats ${NAMES[vote.l]}` : `${NAMES[vote.w < vote.l ? vote.w : vote.l]} plays ${NAMES[vote.w < vote.l ? vote.l : vote.w]}`, { a: "start", cls: "strong" })];
        if (!done) {
          const hi = Math.min(vote.w, vote.l), lo = Math.max(vote.w, vote.l), p = win(vote.before[hi], vote.before[lo]);
          return items.concat(box("known", bx, by, bw * p, 32, `c${hi + 1}`, `${NAMES[hi]} wins: ${two(p)}`),
            box("rest", bx + bw * p, by, bw * (1 - p), 32, `c${lo + 1}`, two(1 - p)));
        }
        return items.concat(box("known", bx, by, cut, 32, "off", vote.p > 0.3 ? `expected ${two(vote.p)}` : two(vote.p)),
          box("rest", bx + cut, by, bw - cut, 32, `solid c${c}`, vote.p < 0.7 ? `surprise ${two(1 - vote.p)}` : two(1 - vote.p)),
          text("sum", bx, by + 52, `${K} × ${two(1 - vote.p)} = ${one(vote.pts)} points`, { a: "start", cls: "mono" }));
      };
      // Points moved so far, one bar per vote; the last step stacks the three expected results.
      const hx = narrow ? 30 : 440, base = narrow ? 474 : 382, tall = narrow ? 3 : 4.2, hw = narrow ? 50 : 42, hgap = narrow ? 24 : 12;
      const history = (n, stacked) => {
        const items = [line("hbase", hx - 6, base, hx + 4 * hw + 3 * hgap + 6, base)];
        let sum = 0;
        v.slice(0, n).forEach((vote, i) => {
          const h = vote.pts * tall, x = hx + (stacked && i < 3 ? 1 : i) * (hw + hgap), y = base - h - (stacked && i < 3 ? sum * tall : 0);
          if (i < 3) sum += vote.pts;
          items.push(box(`h${i}`, x, y, hw, h, `solid c${vote.w + 1}`, h > 16 || stacked ? h > 15 ? one(vote.pts) : "" : "", { size: 11, r: 2, from: "rest" }));
          if (!stacked) items.push(text(`hl${i}`, x + hw / 2, base + 12, `${NAMES[vote.w]} > ${NAMES[vote.l]}`, { size: 11 }));
          if (!stacked && h <= 16) items.push(text(`hv${i}`, x + hw / 2, y - 8, one(vote.pts), { size: 11 }));
        });
        items.push(text("htitle", narrow ? 14 : hx - 6, (narrow ? by + 88 : by - 18), "Points moved by each vote", { a: "start", cls: "strong" }));
        if (stacked) {
          items.push(text("s1", hx + 1.5 * hw + hgap, base - sum * tall - 9, one(sum), { cls: "strong" }), text("s2", hx + 3.5 * hw + 3 * hgap, base - v[3].pts * tall - 9, one(v[3].pts), { cls: "strong" }));
          items.push(text("e1", hx + 1.5 * hw + hgap, base + 12, "3 expected", { size: 11 }), text("e2", hx + 3.5 * hw + 3 * hgap, base + 12, "1 upset", { size: 11 }));
        }
        return items;
      };
      const pre = i => ({ items: [...ladder(v[i].before, v[i], false), ...split(v[i], false), ...history(i)] });
      const post = i => ({ items: [...ladder(v[i].after, v[i], true), ...split(v[i], true), ...history(i + 1)] });
      const say = s => (o => ({ say: s, ...o }));
      const total = v.slice(0, 3).reduce((a, x) => a + x.pts, 0);
      const end = v[3].after;
      return [
        say("Four models start 100 points apart. A rating means nothing on its own: only the gap between two models matters, because the gap sets a win probability.")({ items: ladder(START) }),
        say(`A meets B. With a gap of 100 points, the formula predicts that A wins with probability 1 / (1 + 10^(−100/400)) = ${two(v[0].p)}.`)(pre(0)),
        say(`A wins. A win counts as 1 and ${two(v[0].p)} was expected, so the surprise is ${two(1 - v[0].p)}. A gains ${K} × ${two(1 - v[0].p)} ≈ ${one(v[0].pts)} points and B loses the same amount.`)(post(0)),
        say(`B beats D. The gap was ${Math.round(v[1].before[1] - v[1].before[3])} points, so this was expected ${Math.round(100 * v[1].p)}% of the time. The vote says little that the ratings didn't already say, and only ${one(v[1].pts)} points move.`)(post(1)),
        say(`A beats D, as expected in ${Math.round(100 * v[2].p)}% of such votes: ${one(v[2].pts)} points. Winning against much weaker models hardly raises a rating.`)(post(2)),
        say(`A meets D again. The gap is now ${Math.round(v[3].before[0] - v[3].before[3])} points and D is given a ${two(v[3].p)} chance.`)(pre(3)),
        say(`D wins. The surprise is ${two(1 - v[3].p)}, so ${one(v[3].pts)} points move from A to D in a single vote. The ratings were wrong about this pair, or this was the ${Math.round(100 * v[3].p)}% case. More votes will tell.`)(post(3)),
        say(`One upset moved more points (${one(v[3].pts)}) than the three expected results together (${one(total)}). A rating stops drifting when wins arrive as often as predicted, and the total stays at ${num(end.reduce((a, b) => a + b, 0))}.`)({ items: [...ladder(end), ...history(4, true)] }),
      ];
    },
  };
  function num(n) { return Math.round(n).toLocaleString("en-US"); }

  // ---------- One task of an agent benchmark ----------
  const TASK = 2; // thousands of tokens in the instruction
  const CALLS = {
    cat: { cmd: "cat program.cbl", what: "COBOL source", k: 4, c: 2 },
    write: { cmd: "write program.py", what: "program.py", k: 3, c: 3 },
    run: { cmd: "python program.py", what: "run output", k: 1, c: 1 },
    restore: { cmd: "git restore data/", what: "restore", k: 1, c: 4 },
  };

  ANIMS.agentrun = {
    title: "One agent task: the tests grade what the container holds at the end",
    note: "A simplified version of the COBOL task in the <a href='https://arxiv.org/abs/2601.11868'>Terminal-Bench paper</a>. The numbers, the two tests and the checklist are ours. “Tokens read” adds up the context at every model call, without counting cached tokens separately.",
    controls: [{ key: "scaffold", label: "Scaffold", choice: true, values: ["plain", "checklist"], init: "plain", fmt: s => s === "plain" ? "Terminal only" : "Terminal + checklist" }],
    size: narrow => narrow ? [340, 480] : [680, 372],
    steps({ scaffold }, narrow) {
      const list = scaffold === "checklist", calls = ["cat", "write", "run", ...(list ? ["restore"] : [])].map(c => CALLS[c]);
      const cx = narrow ? 8 : 12, cw = narrow ? 118 : 158, bx = narrow ? 142 : 356, bw = narrow ? 190 : 312;
      const top = narrow ? 92 : 40, ch = narrow ? 262 : 224, unit = narrow ? 20 : 19.5, floor = top + ch - 6;
      const fw = narrow ? 166 : 134, fh = 44, fx = i => bx + 12 + (narrow ? 0 : i % 2 * (fw + 20)), fy = i => top + 14 + (narrow ? i : Math.floor(i / 2)) * (fh + 14);
      const context = n => {
        const parts = [{ what: "task", k: TASK, c: 0 }, ...calls.slice(0, n)];
        let y = floor;
        return parts.map((p, i) => { y -= p.k * unit; return box(`ctx${i}`, cx + 6, y, cw - 12, p.k * unit - 2, p.c ? `c${p.c}` : "plain", `${p.what} ${p.k}k`, { size: narrow || p.k === 1 ? 11 : 12, r: 2, from: i === n ? (i === 1 ? "filecbl" : i >= 3 ? "fileacc" : undefined) : undefined }); });
      };
      const size = n => TASK + calls.slice(0, n).reduce((a, c) => a + c.k, 0);
      const read = n => Array.from({ length: n + 1 }, (_, i) => size(i)).reduce((a, b) => a + b, 0);
      const frame = (n, opt = {}) => {
        const { cmd, back, balance = 500, py, tests, results, final, done } = opt;
        const items = [
          text("lh", cx + cw / 2, top - 18, "Model's context", { cls: "strong" }), box("ctx", cx, top, cw, ch, "ghost", ""),
          text("rh", bx + bw / 2, top - 18, "Container", { cls: "strong" }), box("con", bx, top, bw, ch, "ghost", ""),
          ...context(n),
          box("filecbl", fx(0), fy(0), fw, fh, "c2", "program.cbl", { size: 12 }),
          box("fileacc", fx(1), fy(1), fw, fh, balance === 500 ? "c1" : "solid c1", "ACCOUNTS.DAT", { size: 12, sub: `balance ${balance}` }),
        ];
        if (py) items.push(box("filepy", fx(2), fy(2), fw, fh, "c3", "program.py", { size: 12, from: py === "new" ? "cmd" : undefined }));
        const ty = narrow ? 372 : 272;
        if (!tests) items.push(box("tests", narrow ? bx + 12 : fx(1), ty, fw, 34, "off", "tests/", { size: 12, sub: "withheld" }));
        else items.push(box("tests", fx(3), fy(3), fw, narrow ? 34 : fh, "c4", "tests/", { size: 12, sub: results ? "run" : "copied in" }));
        const ay = narrow ? 52 : top + 62, x1 = narrow ? 96 : cx + cw + 6, x2 = narrow ? 244 : bx - 6;
        if (cmd) {
          items.push(narrow ? box("cmd", 90, 8, 160, 26, "plain", cmd, { size: 12 }) : box("cmd", x1 + 10, ay - 42, x2 - x1 - 20, 28, "plain", cmd, { size: 13 }));
          items.push(line("go", x1, ay, x2, ay, { head: "end", wide: true }));
          if (!narrow) items.push(line("ret", x2, ay + 34, x1, ay + 34, { head: "end" }), text("retl", (x1 + x2) / 2, ay + 50, back, { size: 12 }));
        }
        if (done) items.push(narrow ? box("cmd", 60, 8, 220, 30, "plain", "“Done. The output matches.”", { size: 12 }) : box("cmd", x1 + 4, ay - 20, x2 - x1 - 8, 48, "plain", "“Done. The\noutput matches.”", { size: 13 }));
        const my = narrow ? 372 : 272;
        items.push(text("m1", cx, my + 8, `Context: ${size(n)}k tokens`, { a: "start", size: narrow ? 11 : 13 }), text("m2", cx, my + 28, `Read so far: ${read(final ? calls.length : n)}k`, { a: "start", size: narrow ? 11 : 13 }));
        if (results) {
          const rx = narrow ? 8 : bx, ry = narrow ? 408 : 268, rw = narrow ? 158 : 150;
          items.push(box("res0", rx, ry, rw, 26, "c3", "✓ program.py exists", { size: 12, from: "tests" }));
          items.push(box("res1", rx + rw + (narrow ? 8 : 12), ry, rw, 26, results[1] ? "c3" : "c4", results[1] ? "✓ balance is 450" : `✗ balance: ${results[0]}`, { size: 12, from: "tests" }));
        }
        if (final) items.push(box("score", narrow ? 8 : bx, narrow ? 442 : 304, narrow ? 324 : bw, 32, results[1] ? "solid c3" : "solid c4", results[1] ? "All tests pass: task solved, 1 point" : "1 of 2 tests passes: task failed, 0 points", { size: narrow ? 13 : 14, from: "tests" }));
        return items;
      };
      const start = 500, moved = 50, left = list ? start : start - moved, graded = left - moved, ok = graded === start - moved, n = calls.length;
      const steps = [
        { say: `The task: rewrite a COBOL program in Python so that it gives the same results. The program transfers ${moved} out of an account holding ${start}. The agent gets the container and the instruction. The tests stay outside.`, items: frame(0) },
        { say: `The model can only write text. The scaffold runs its command in the container and appends the output to the context, which grows from ${size(0)}k to ${size(1)}k tokens.`, items: frame(1, { cmd: calls[0].cmd, back: "source code" }) },
        { say: "The second command writes a file. This changes the container, and the container is what will be graded. The model reads its whole context again before every command.", items: frame(2, { cmd: calls[1].cmd, back: "file saved", py: "new" }) },
        { say: `The agent tries its program. It works: the balance goes from ${start} to ${start - moved}. The trial run has also changed the data file on disk.`, items: frame(3, { cmd: calls[2].cmd, back: "exit code 0", py: true, balance: start - moved }) },
      ];
      if (list) steps.push({ say: `The scaffold's checklist says to restore the input data before finishing, so the agent makes one more call. The balance is ${start} again.`, items: frame(4, { cmd: calls[3].cmd, back: "data restored", py: true, balance: start }) });
      steps.push(
        { say: "The agent declares success. A chat benchmark would grade this sentence. An agent benchmark ignores it.", items: frame(n, { done: true, py: true, balance: left }) },
        { say: `Now the tests are copied in. They run program.py once more and look at the file. It should hold ${start - moved}, and it holds ${graded}.${ok ? "" : ` The ${moved} was taken out twice.`}`, items: frame(n, { py: true, tests: true, results: [graded, ok], balance: graded }) },
        { say: ok ? `Same model, same program.py, and the task is solved. One line in the scaffold made the difference, at the price of ${read(4)}k tokens read instead of ${read(3)}k. The score belongs to model and scaffold together.`
          : `The program was right and the agent still fails, because the final state is wrong. It read ${read(n)}k tokens in ${n + 1} model calls. Switch the scaffold and watch the same model pass.`,
          items: frame(n, { py: true, tests: true, results: [graded, ok], balance: graded, final: true }) });
      return steps;
    },
  };
})();
