/* CS336 Companion — daily quiz.
   Ten questions from the lecture quizzes, no two from the same lecture. Progress keeps it next to the
   lectures under "daily": { date, ids, seen, quiz }. */
(function () {
  "use strict";
  const C = window.CS336;
  // Questions per unit, roughly by how many lectures each has.
  const QUOTA = { "Basics": 2, "Systems": 3, "Scaling laws": 1, "Data": 2, "Alignment": 2 };

  const SHOW = 10; // missed questions listed

  // Lecture quizzes number their questions from 1, so here an id is "lecture-question".
  const bank = {}, lecIds = {}; // question by id; ids by lecture
  C.CATALOG.filter(c => C.quizTotal(c.id)).forEach(c => {
    const from = `<div class="qfrom">From <a href="lecture.html?id=${c.id}">${C.lecName(c.id)}: ${C.esc(c.title)}</a></div>`;
    lecIds[c.id] = window.LECTURES[c.id].quiz.map(q => {
      const id = `${c.id}-${q.id}`;
      bank[id] = Object.assign({}, q, { id, lec: c.id, explain: q.explain + from });
      return id;
    });
  });

  function shuffle(list) {
    for (let i = list.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [list[i], list[j]] = [list[j], list[i]];
    }
    return list;
  }

  // Lectures seen least go first, and a question comes back only after the rest of its lecture has been seen.
  function draw(at = new Date().toISOString()) {
    const { ids: old, seen: before = [], quiz } = C.getLec("daily");
    const done = quiz && quiz.submitted ? old : [], seen = new Set(before.concat(done)), ids = [];
    const share = lec => lecIds[lec].filter(id => seen.has(id)).length / lecIds[lec].length;
    for (const unit in QUOTA) {
      const lecs = shuffle(C.CATALOG.filter(c => c.unit === unit && lecIds[c.id]).map(c => c.id));
      lecs.sort((a, b) => share(a) - share(b)).slice(0, QUOTA[unit]).forEach(lec => {
        let fresh = lecIds[lec].filter(id => !seen.has(id));
        if (!fresh.length) {
          lecIds[lec].forEach(id => seen.delete(id));
          fresh = lecIds[lec].filter(id => !done.includes(id));
        }
        ids.push(shuffle(fresh)[0]);
      });
    }
    // The old attempt goes; its score stays until this one is finished.
    C.setLec("daily", { at, date: new Date().toDateString(), ids: shuffle(ids), seen: [...seen], quiz: quiz && { mode: quiz.mode, last: quiz.last } });
  }

  // A new day brings new questions, unless a quiz is still half done.
  function isCurrent() {
    const { date, ids, quiz } = C.getLec("daily");
    if (!ids || !ids.every(id => bank[id])) return false;
    const halfDone = quiz && !quiz.submitted && Object.keys(quiz.answers || {}).length > 0;
    return date === new Date().toDateString() || !!halfDone;
  }

  // A quiz drawn just by opening the page is dated midnight, so syncing prefers one already started today elsewhere.
  function midnight() {
    const day = new Date(new Date().setHours(0, 0, 0, 0)), last = new Date(C.getLec("daily").at || 0);
    return new Date(Math.max(day, +last + 1)).toISOString();
  }

  function mount() {
    const block = document.getElementById("dailyquiz"), root = document.createElement("div");
    block.replaceChildren(root);
    C.mountQuiz(root, "daily", C.getLec("daily").ids.map(id => bank[id]), {
      title: "Today's questions",
      onSave: showRecord,
      retryLabel: "Draw 10 new questions",
      onRetry() {
        draw();
        mount();
        block.querySelector(".qcard").focus({ preventScroll: true });
        block.scrollIntoView({ block: "start" });
      },
    });
  }

  // Where the answers so far went wrong, by lecture and by question.
  function showRecord() {
    const tally = Object.entries(C.getTally()).filter(([id]) => bank[id]);
    const byLec = {};
    tally.forEach(([id, [right, wrong]]) => {
      const n = byLec[bank[id].lec] = byLec[bank[id].lec] || { lec: bank[id].lec, right: 0, total: 0 };
      n.right += right; n.total += right + wrong;
    });
    const lecs = Object.values(byLec).sort((a, b) => a.right / a.total - b.right / b.total || b.total - a.total);
    const answers = lecs.reduce((n, l) => n + l.total, 0);
    const missed = tally.filter(([, n]) => n[1]).sort(([, a], [, b]) => b[1] - a[1] || a[0] - b[0]);
    const row = ({ lec, right, total }) => `
      <a class="wk-row" href="lecture.html?id=${lec}">
        <span class="wk-name">${C.lecCode(lec)} ${C.esc(C.catalogEntry(lec).title)}</span>
        <span class="wk-bar"><i style="width:${100 * right / total}%"></i></span>
        <span class="wk-n">${right} of ${total} right</span>
      </a>`;
    const miss = ([id, [right, wrong]]) => `
      <div class="rev"><p class="q">${bank[id].q}</p>
        <div class="qfrom">${wrong} wrong, ${right} right. ${C.esc(bank[id].section)}, <a href="lecture.html?id=${bank[id].lec}">${C.lecName(bank[id].lec)}</a></div>
      </div>`;
    const el = document.getElementById("record");
    el.innerHTML = `<h2>Your weak spots</h2>` + (!answers
      ? `<p class="vsub">Nothing to show yet. Answers count once they are marked, here and in the lecture quizzes.</p>`
      : `<p class="vsub">Weakest lecture first, from ${answers} answer${answers > 1 ? "s" : ""} to ${tally.length} of ${Object.keys(bank).length} questions, here and in the lecture quizzes. Skipped questions don't count.</p>
        <div class="wk">${lecs.map(row).join("")}</div>
        ${missed.length ? `<h3>${missed.length > SHOW ? `Most missed questions, ${SHOW} of ${missed.length}` : "Missed questions"}</h3>${missed.slice(0, SHOW).map(miss).join("")}` : ""}`);
    C.renderMath(el);
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("daily").innerHTML = `
      <div class="daily">
        <div class="lechead">
          <h1>Daily Quiz</h1>
          <div class="overview">Ten questions a day from the ${Object.keys(bank).length} in the lecture quizzes, each from a different lecture and spread over all five units. When you finish, you can draw another ten.</div>
        </div>
        <div class="quizblock" id="dailyquiz"></div>
        <section class="record" id="record"></section>
        <section class="sync" id="sync" hidden></section>
      </div>`;
    if (!isCurrent()) draw(midnight());
    mount();
    // Finished quizzes from before answers were counted.
    Object.keys(lecIds).forEach(id => C.countAnswers(id, window.LECTURES[id].quiz));
    showRecord();
  });
})();
