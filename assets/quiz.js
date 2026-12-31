/* CS336 Companion — embedded quiz engine.
   mountQuiz(rootEl, lectureId, questions): renders a self-contained quiz that
   persists the attempt + latest score to progress, with Exam/Practice modes.
   The daily quiz passes "daily" as the id, its own title, what its retry button says and does,
   and onSave, called after every change.
   Options are shuffled per attempt; saved answers always hold the original option index. */
(function () {
  "use strict";
  const C = window.CS336;
  const LETTERS = ["A", "B", "C", "D", "E"];

  // Mulberry32: small seeded generator, so an attempt keeps its option order across reloads.
  function rng(seed) {
    return () => {
      seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffled(n, seed) {
    const order = Array.from({ length: n }, (_, i) => i), rand = rng(seed);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    return order;
  }
  const newSeed = () => Math.floor(Math.random() * 4294967296);

  function mountQuiz(root, lecId, questions, { title = "Check yourself", retryLabel = "Retry quiz", onRetry, onSave } = {}) {
    const TOTAL = questions.length;
    const sig = C.quizSig(questions);
    C.countAnswers(lecId, questions); // an attempt saved before answers were counted
    const prevQuiz = (C.getLec(lecId).quiz) || {};
    const saved = prevQuiz.sig === sig ? prevQuiz : {};
    const state = {
      answers: saved.answers || {},
      seed: saved.seed || newSeed(),
      mode: prevQuiz.mode || "exam",
      submitted: !!saved.submitted,
    };
    state.view = state.submitted ? "results" : "quiz";
    state.idx = Math.max(0, questions.findIndex(q => state.answers[q.id] === undefined));

    const orderOf = q => shuffled(q.options.length, C.hash(String(q.id), state.seed));
    const letterOf = (q, i) => LETTERS[orderOf(q).indexOf(i)];

    function persist() {
      const prev = (C.getLec(lecId).quiz) || {};
      // During a retry the previous finished score stands until this attempt is finished.
      const last = state.submitted ? { score: countCorrect(), total: TOTAL } : C.quizLast(lecId);
      const quiz = Object.assign({}, prev, {
        sig, answers: state.answers, seed: state.seed, mode: state.mode, submitted: state.submitted, total: TOTAL, last,
        counted: prev.sig === sig ? prev.counted : [],
      });
      delete quiz.best;
      C.setLec(lecId, { quiz });
      C.countAnswers(lecId, questions);
      if (onSave) onSave();
    }
    function countAnswered() { return questions.filter(q => state.answers[q.id] !== undefined).length; }
    function countCorrect() { return questions.filter(q => state.answers[q.id] === q.answer).length; }
    function feedbackOn(q) { return state.submitted || (state.mode === "practice" && state.answers[q.id] !== undefined); }
    function statusOf(q) {
      const a = state.answers[q.id];
      if (a === undefined) return "empty";
      if (feedbackOn(q)) return a === q.answer ? "correct" : "incorrect";
      return "answered";
    }

    // Rendering replaces the markup, so put focus back or the keyboard shortcuts stop working.
    function render(focusSel) {
      root.innerHTML = state.view === "results" ? resultsHtml() : questionHtml();
      wire();
      C.renderMath(root);
      if (focusSel) {
        const el = root.querySelector(focusSel) || root.querySelector(".qcard");
        if (el) el.focus({ preventScroll: true });
      }
    }

    function questionHtml() {
      const q = questions[state.idx];
      const fb = feedbackOn(q);
      const chosen = state.answers[q.id];
      const opts = orderOf(q).map((i, pos) => {
        let cls = "qopt", mark = "";
        if (fb) {
          cls += " locked";
          if (i === q.answer) { cls += " correct"; mark = `<span class="mark">${i === chosen ? "Correct" : "Answer"}</span>`; }
          else if (i === chosen) { cls += " incorrect"; mark = '<span class="mark">Your answer</span>'; }
        } else if (i === chosen) cls += " selected";
        return `<button type="button" class="${cls}" data-opt="${i}" aria-pressed="${i === chosen}"${fb ? ' aria-disabled="true"' : ""}><span class="key">${LETTERS[pos]}</span><span class="txt">${q.options[i]}</span>${mark}</button>`;
      }).join("");

      let explain = "";
      if (fb) {
        const right = chosen === q.answer;
        const cls = chosen === undefined ? "" : (right ? "good" : "bad");
        const lbl = chosen === undefined ? "Skipped" : (right ? "Correct" : "Not quite");
        explain = `<div class="qexplain ${cls}" role="status"><div class="lbl">${lbl}. The answer is ${letterOf(q, q.answer)}.</div>${q.explain}</div>`;
      }
      const [right, wrong] = (fb && C.getTally()[C.tallyKey(lecId, q)]) || [0, 0];
      const record = right + wrong ? `<span>So far: ${right} right, ${wrong} wrong</span>` : "";
      const isLast = state.idx === TOTAL - 1;
      const forward = !isLast ? `<button type="button" class="btn" data-act="next">Next</button>`
        : state.submitted ? `<button type="button" class="btn primary" data-act="results">See results</button>`
        : `<button type="button" class="btn primary" data-act="finish">Finish quiz</button>`;

      return head() + palette() + `
        <div class="qcard" tabindex="-1">
          <div class="qmeta"><span>Question ${state.idx + 1} of ${TOTAL}</span><span>${C.esc(q.section || "")}</span>${record}</div>
          <p class="qtext">${q.q}</p>
          <div class="qopts">${opts}</div>
          ${explain}
          <div class="qnav">
            <button type="button" class="btn" data-act="prev" ${state.idx === 0 ? "disabled" : ""}>Previous</button>
            <span class="hint"><kbd>A</kbd>–<kbd>${LETTERS[q.options.length - 1]}</kbd> to answer, <kbd>←</kbd> <kbd>→</kbd> to move</span>
            ${forward}
          </div>
        </div>`;
    }

    function resultsHtml() {
      const score = countCorrect(), pct = Math.round(score / TOTAL * 100);
      const wrong = questions.filter(q => state.answers[q.id] !== q.answer);
      const line = (cls, label, text) => `<div class="line ${cls}"><span>${label}</span><span>${text}</span></div>`;
      const review = wrong.map(q => {
        const a = state.answers[q.id];
        const yours = a === undefined ? line("na", "Skipped", "") : line("you", "Your answer", q.options[a]);
        return `<div class="rev"><p class="q">${q.q}</p>${yours}${line("ok", "Correct", q.options[q.answer])}<div class="why">${q.explain}</div></div>`;
      }).join("");
      return head() + `
        <div class="qcard qresults" tabindex="-1">
          <div class="qr-score">${score} / ${TOTAL}<small>${pct}%</small></div>
          <div class="vsub">${wrong.length ? `${wrong.length} to review below.` : "Every question correct."}</div>
          <div class="qnav">
            <button type="button" class="btn" data-act="back">Back to questions</button>
            <button type="button" class="btn primary" data-act="retry">${retryLabel}</button>
          </div>
          <div class="review-list">${review}</div>
        </div>`;
    }

    function head() {
      const btn = (m, label, tip) => `<button type="button" data-mode="${m}" title="${tip}" class="${state.mode === m ? "active" : ""}" aria-pressed="${state.mode === m}">${label}</button>`;
      return `<div class="qbhead"><h2>${title}</h2>${state.submitted ? "" : `
        <div class="seg" role="group" aria-label="Quiz mode">
          ${btn("exam", "Exam", "Answers are revealed when you finish")}${btn("practice", "Practice", "Each answer is revealed as you go")}
        </div>`}</div>`;
    }
    function palette() {
      const dots = questions.map((q, i) => {
        const st = statusOf(q), here = i === state.idx;
        return `<button type="button" class="pdot ${st}${here ? " current" : ""}" data-jump="${i}" aria-label="Question ${i + 1}, ${st === "empty" ? "not answered" : st}"${here ? ' aria-current="true"' : ""}>${i + 1}</button>`;
      }).join("");
      const sc = (state.mode === "practice" || state.submitted) ? `, ${countCorrect()} correct` : "";
      return `<div class="qpalette">${dots}</div><div class="hint">${countAnswered()} of ${TOTAL} answered${sc}</div>`;
    }

    function wire() {
      root.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => { state.mode = b.dataset.mode; persist(); render(`[data-mode="${state.mode}"]`); });
      root.querySelectorAll("[data-jump]").forEach(b => b.onclick = () => goTo(+b.dataset.jump));
      root.querySelectorAll("[data-opt]").forEach(b => b.onclick = () => select(+b.dataset.opt));
      root.querySelectorAll("[data-act]").forEach(b => b.onclick = () => act(b.dataset.act));
    }
    function goTo(i) {
      if (i < 0 || i >= TOTAL) return;
      state.view = "quiz"; state.idx = i;
      render(".qcard");
    }
    function select(i) {
      const q = questions[state.idx];
      if (feedbackOn(q)) return;
      state.answers[q.id] = i;
      persist();
      render(`[data-opt="${i}"]`);
    }
    function act(a) {
      if (a === "retry" && onRetry) return onRetry();
      if (a === "prev") return goTo(state.idx - 1);
      if (a === "next") return goTo(state.idx + 1);
      if (a === "back") return goTo(Math.max(0, questions.findIndex(q => state.answers[q.id] !== q.answer)));
      if (a === "finish") { state.submitted = true; state.view = "results"; persist(); }
      else if (a === "results") state.view = "results";
      else if (a === "retry") { Object.assign(state, { answers: {}, seed: newSeed(), submitted: false, view: "quiz", idx: 0 }); persist(); }
      render(".qcard");
      root.parentElement.scrollIntoView({ block: "start" });
    }

    // keyboard (only while focus is inside this quiz)
    root.addEventListener("keydown", (e) => {
      if (state.view === "results" || e.metaKey || e.ctrlKey || e.altKey) return;
      const order = orderOf(questions[state.idx]);
      const k = e.key.toLowerCase();
      const pos = k.length === 1 ? Math.max("abcde".indexOf(k), "12345".indexOf(k)) : -1;
      if (pos >= 0 && pos < order.length) select(order[pos]);
      else if (e.key === "ArrowRight") goTo(state.idx + 1);
      else if (e.key === "ArrowLeft") goTo(state.idx - 1);
      else return;
      e.preventDefault();
    });

    render();
  }

  C.mountQuiz = mountQuiz;
})();
