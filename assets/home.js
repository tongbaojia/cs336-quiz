/* CS336 Companion — homepage */
(function () {
  "use strict";
  const C = window.CS336;
  let activeUnit = "All";

  function lectureRow(c) {
    const has = C.hasContent(c.id);
    const guest = c.type === "guest";
    const kbLink = c.kbHref || "";
    const prog = C.getLec(c.id);
    const last = C.quizLast(c.id);
    const kind = c.type === "exec" ? "Code lecture" : c.type === "slides" ? "Slides" : "Guest";
    const mins = has && window.LECTURES[c.id].estMinutes ? `${window.LECTURES[c.id].estMinutes} min read` : "";
    const hay = [c.title, c.by, c.unit, kind, c.kicker || "", c.extra ? "extra 2025" : "l" + c.id + " lecture " + c.id].concat(c.topics || []).join(" ").toLowerCase();

    const state = guest ? (kbLink ? "Notes only" : "No materials")
      : (last ? `<b title="Latest quiz score">${last.score} / ${last.total}</b>` : "") + (prog.read ? "Read" : "Not read");
    const inner = `
      <span class="num">${c.type === "guest" && !C.lectureMeta(c.id) ? "\u2013" : C.lecNum(c.id)}</span>
      <div>
        <h3>${C.esc(c.title)}</h3>
        ${c.kicker ? `<div class="kick">${C.esc(c.kicker)}</div>` : ""}
        <div class="topics">${C.esc((c.topics || []).slice(0, 4).join(", "))}</div>
      </div>
      <div class="by">${C.esc(c.by)}<span>${[kind, mins].filter(Boolean).join(", ")}</span></div>
      <div class="state">${state}</div>`;

    const href = guest ? kbLink : (has ? `lecture.html?id=${c.id}` : "");
    const attrs = `class="lcard" data-unit="${C.esc(c.unit)}" data-search="${C.esc(hay)}"`;
    return href ? `<a ${attrs} href="${href}">${inner}</a>` : `<div ${attrs}>${inner}</div>`;
  }

  // One tick per lecture: half full once read, full once the quiz is finished too.
  function progressStrip(content) {
    return content.map(c => {
      const read = C.getLec(c.id).read, quizzed = !!C.quizLast(c.id);
      const label = `${C.lecName(c.id)}, ${c.title}: ${read ? "read" : "not read"}, quiz ${quizzed ? "done" : "not done"}`;
      return `<a class="${C.UNIT_CLASS[c.unit]}" style="--fill:${50 * read + 50 * quizzed}%" href="lecture.html?id=${c.id}" title="${C.esc(label)}" aria-label="${C.esc(label)}"></a>`;
    }).join("");
  }

  function render() {
    const content = C.CATALOG.filter(c => c.type !== "guest");
    const readCount = content.filter(c => C.getLec(c.id).read).length;
    const scores = content.map(c => C.quizLast(c.id)).filter(Boolean);
    const daily = C.quizLast("daily");
    let avg = null;
    if (scores.length) {
      avg = Math.round(scores.reduce((a, s) => a + s.score / s.total, 0) / scores.length * 100);
    }

    const next = content.find(c => C.hasContent(c.id) && !C.getLec(c.id).read) || content.find(c => C.hasContent(c.id));
    const allRead = readCount === content.length;
    const continueBtn = next
      ? `<a class="btn primary" href="lecture.html?id=${next.id}">${allRead ? "Revisit" : (readCount ? "Continue" : "Start")} ${C.lecName(next.id).toLowerCase()}</a>`
      : "";

    document.getElementById("dash").innerHTML = `
      <div class="dash-row">
        <div class="stats">
          <span><b>${readCount}</b> of ${content.length} lectures read</span>
          <span><b>${scores.length}</b> ${scores.length === 1 ? "quiz" : "quizzes"} finished</span>
          ${avg == null ? "" : `<span><b>${avg}%</b> average latest score</span>`}
          ${daily ? `<span><b>${daily.score} / ${daily.total}</b> latest daily quiz</span>` : ""}
        </div>
        <div class="dash-actions">
          ${readCount || scores.length || daily ? `<button type="button" class="btn ghost" id="resetBtn">Reset progress</button>` : ""}
          ${continueBtn}
        </div>
      </div>
      <div class="strip">${progressStrip(content)}</div>
      <p class="strip-key">One bar per lecture, colored by unit. Reading fills the first half and finishing the quiz fills the rest.</p>`;

    const unitTabs = ["All"].concat(C.UNITS).map(u =>
      `<button type="button" class="unit-tab${u === activeUnit ? " active" : ""}" data-unit-tab="${C.esc(u)}" aria-pressed="${u === activeUnit}">${C.esc(u)}</button>`
    ).join("");

    const unitsHtml = C.UNITS.map(u => {
      const cs = C.CATALOG.filter(c => c.unit === u);
      if (!cs.length) return "";
      const cards = cs.map(lectureRow).join("");
      const unitKb = C.UNIT_KB[u]
        ? `<a class="unit-kb-link" href="kb.html#doc=${encodeURIComponent(C.UNIT_KB[u])}">Unit synthesis</a>`
        : "";
      return `<section class="unit-block" data-unit-block="${C.esc(u)}"><div class="unit"><span class="unit-dot ${C.UNIT_CLASS[u]}"></span><h2>${C.esc(u)}</h2><span class="ucount">${cs.length} lecture${cs.length > 1 ? "s" : ""}</span>${unitKb}</div>${cards}</section>`;
    }).join("");

    const typed = document.getElementById("lecSearch") ? document.getElementById("lecSearch").value : "";
    document.getElementById("units").innerHTML = `
      <div class="home-controls">
        <div class="unit-tabs" role="group" aria-label="Filter by unit">${unitTabs}</div>
        <input class="home-search" id="lecSearch" type="search" placeholder="Filter by title, topic or instructor" aria-label="Filter lectures" />
      </div>
      ${unitsHtml}
      <div class="no-results" id="noResults" hidden>No lectures match that filter.</div>`;

    const rb = document.getElementById("resetBtn");
    if (rb) rb.onclick = () => { if (confirm(`Clear all reading + quiz progress${C.synced() ? ", on every synced device" : ""}?`)) { C.resetProgress(); render(); } };

    const search = document.getElementById("lecSearch");
    search.value = typed;
    search.oninput = filter;
    search.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !e.isComposing) {
        search.value = "";
        filter();
      }
    });

    document.querySelectorAll(".unit-tab").forEach(btn => {
      btn.onclick = () => {
        activeUnit = btn.dataset.unitTab;
        document.querySelectorAll(".unit-tab").forEach(b => {
          const isAct = b === btn;
          b.classList.toggle("active", isAct);
          b.setAttribute("aria-pressed", isAct);
        });
        filter();
      };
    });
    filter();
  }

  function filter() {
    const q = document.getElementById("lecSearch").value.trim().toLowerCase();
    let visible = 0;
    document.querySelectorAll(".lcard").forEach(card => {
      const uMatch = activeUnit === "All" || card.getAttribute("data-unit") === activeUnit;
      const qMatch = !q || (card.getAttribute("data-search") || "").indexOf(q) !== -1;
      const show = uMatch && qMatch;
      card.hidden = !show;
      if (show) visible++;
    });
    document.querySelectorAll(".unit-block").forEach(block => {
      const any = Array.from(block.querySelectorAll(".lcard")).some(c => !c.hidden);
      block.hidden = !any;
    });
    document.getElementById("noResults").hidden = visible > 0;
  }

  document.addEventListener("DOMContentLoaded", render);
  // Back from a lecture can bring this page back as it was left, before the new progress.
  window.addEventListener("pageshow", (e) => { if (e.persisted) render(); });
})();
