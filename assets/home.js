/* CS336 Companion — homepage */
(function () {
  "use strict";
  const C = window.CS336;
  let activeUnit = "All";

  function scoreClass(best, total) {
    if (best == null || !total) return "";
    const p = best / total;
    return p >= 0.8 ? "good" : p >= 0.5 ? "mid" : "low";
  }

  function lectureCard(c) {
    const has = C.hasContent(c.id);
    const guest = c.type === "guest";
    const meta = C.lectureMeta ? C.lectureMeta(c.id) : null;
    const kbLink = c.kbHref || (meta && meta.kb ? `kb.html#doc=${encodeURIComponent(meta.kb)}` : "");
    const prog = C.getLec(c.id);
    const best = C.quizBest(c.id), total = C.quizTotal(c.id);
    const done = prog.read && best != null;
    const statusCls = done ? "done" : prog.read ? "read" : "";
    const statusTxt = done ? "Completed" : prog.read ? "Read" : "Not started";
    const topics = (c.topics || []).slice(0, 4).map(t => `<span class="chip">${C.esc(t)}</span>`).join("");
    const est = has && window.LECTURES[c.id].estMinutes
      ? `${window.LECTURES[c.id].estMinutes} min read`
      : (c.badgeText || (guest ? "No public materials" : ""));
    const scoreBadge = best != null ? `<span class="scorebadge ${scoreClass(best, total)}">Quiz ${best}/${total}</span>` : "";
    const unitCls = C.UNIT_CLASS[c.unit] || "guest";
    const typeLabel = c.type === "exec" ? "code lecture" : c.type === "slides" ? "slides" : (c.editionTag || "guest");
    const typeChip = `<span class="tag ${unitCls}">${typeLabel}</span>`;
    const hay = [c.title, c.by, c.unit, typeLabel, c.kicker || "", "l" + c.id, "lecture " + c.id].concat(c.topics || []).join(" ").toLowerCase();

    const miniLinks = [];
    if (meta && meta.kb && !guest) miniLinks.push(`<span class="card-meta-pill">KB</span>`);
    if (meta && meta.asn) miniLinks.push(`<span class="card-meta-pill asn">${C.esc(meta.asn.split(":")[0])}</span>`);
    if (meta && (meta.v25 || meta.v26)) miniLinks.push(`<span class="card-meta-pill vid">Video</span>`);

    const inner = `
      <div class="top">
        <div class="top-main">
          <div class="num-row">
            <span class="num">${C.esc(c.label || ("Lecture " + c.id))}</span>
            ${scoreBadge}
          </div>
          <h3>${C.esc(c.title)}</h3>
        </div>
        ${typeChip}
      </div>
      <div class="by">${C.esc(c.by)}</div>
      <div class="topics">${topics}</div>
      ${miniLinks.length ? `<div class="card-pills">${miniLinks.join("")}</div>` : ""}
      <div class="foot">
        <span class="est">${C.esc(est)}</span>
        ${has
          ? `<span class="statusdot ${statusCls}"><span class="d"></span>${statusTxt}</span>`
          : (kbLink ? `<span class="statusdot read"><span class="d"></span>Open KB notes \u2192</span>` : `<span class="statusdot"><span class="d"></span>No materials</span>`)}
      </div>`;

    if (has && !guest) return `<a class="lcard unit-${unitCls}" data-unit="${C.esc(c.unit)}" data-search="${C.esc(hay)}" href="lecture.html?id=${c.id}">${inner}</a>`;
    if (kbLink && guest) return `<a class="lcard unit-${unitCls} guest-live" data-unit="${C.esc(c.unit)}" data-search="${C.esc(hay)}" href="${kbLink}">${inner}</a>`;
    return `<div class="lcard unit-${unitCls} locked" data-unit="${C.esc(c.unit)}" data-search="${C.esc(hay)}">${inner}</div>`;
  }

  function render() {
    const content = C.CATALOG.filter(c => c.type !== "guest");
    const readCount = content.filter(c => C.getLec(c.id).read).length;
    const attempted = content.filter(c => C.quizBest(c.id) != null);
    let avg = null;
    if (attempted.length) {
      const fracs = attempted.map(c => C.quizBest(c.id) / Math.max(1, C.quizTotal(c.id)));
      avg = Math.round(fracs.reduce((a, b) => a + b, 0) / fracs.length * 100);
    }
    const overall = Math.round(readCount / content.length * 100);

    const next = content.find(c => C.hasContent(c.id) && !C.getLec(c.id).read) || content.find(c => C.hasContent(c.id));
    const allRead = readCount === content.length;
    const continueBtn = next
      ? `<a class="btn primary continue" href="lecture.html?id=${next.id}">${allRead ? "Revisit" : (readCount ? "Continue" : "Start")} \u2192 Lecture ${next.id}</a>`
      : "";

    document.getElementById("dash").innerHTML = `
      <div class="ring" style="--p:${overall}"><div class="inner"><div class="pct">${overall}%</div><div class="lbl">read</div></div></div>
      <div class="stats">
        <div class="s"><b>${readCount}</b> / ${content.length} lectures read</div>
        <div class="s"><b>${attempted.length}</b> quizzes attempted</div>
        <div class="s">avg quiz score <b>${avg == null ? "\u2014" : avg + "%"}</b></div>
        ${continueBtn}
        <button class="btn ghost reset" id="resetBtn">Reset progress</button>
      </div>`;

    const unitTabs = ["All"].concat(C.UNITS).map(u =>
      `<button type="button" class="unit-tab${u === activeUnit ? " active" : ""}" data-unit-tab="${C.esc(u)}" role="tab" aria-selected="${u === activeUnit}">${C.esc(u)}</button>`
    ).join("");

    const unitsHtml = C.UNITS.map(u => {
      const cs = C.CATALOG.filter(c => c.unit === u);
      if (!cs.length) return "";
      const cards = cs.map(lectureCard).join("");
      const unitKb = C.UNIT_KB && C.UNIT_KB[u]
        ? `<a class="unit-kb-link" href="kb.html#doc=${encodeURIComponent(C.UNIT_KB[u])}">Unit synthesis &rarr;</a>`
        : "";
      return `<section class="unit-block" data-unit-block="${C.esc(u)}"><div class="unit"><span class="unit-dot unit-dot-${C.UNIT_CLASS[u] || "guest"}"></span><h2>${C.esc(u)}</h2><div class="rule"></div>${unitKb}<span class="ucount">${cs.length} lecture${cs.length > 1 ? "s" : ""}</span></div><div class="grid">${cards}</div></section>`;
    }).join("");

    const isMac = /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || "");
    const modKey = isMac ? "\u2318K" : "Ctrl K";

    document.getElementById("units").innerHTML = `
      <div class="home-controls">
        <input class="home-search" id="lecSearch" type="search" placeholder="Filter lectures \u2014 title, topic, instructor, insight\u2026" aria-label="Filter lectures" />
        <button type="button" class="shortcut-hint" id="homeJumpHint" title="Open global command palette">
          Press <kbd>/</kbd> or <kbd>${modKey}</kbd> to jump anywhere
        </button>
      </div>
      <div class="unit-tabs" role="tablist" aria-label="Filter by unit">${unitTabs}</div>
      ${unitsHtml}
      <div class="no-results" id="noResults" style="display:none">No lectures match that filter.</div>`;

    const rb = document.getElementById("resetBtn");
    if (rb) rb.onclick = () => { if (confirm("Clear all reading + quiz progress?")) { C.resetProgress(); render(); } };

    const hintBtn = document.getElementById("homeJumpHint");
    if (hintBtn) hintBtn.onclick = () => { if (C.openPalette) C.openPalette(); };

    const search = document.getElementById("lecSearch");
    if (search) {
      search.oninput = () => filter(search.value.trim().toLowerCase());
      search.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && search.value) {
          search.value = "";
          filter("");
        }
      });
    }

    document.querySelectorAll(".unit-tab").forEach(btn => {
      btn.onclick = () => {
        activeUnit = btn.dataset.unitTab;
        document.querySelectorAll(".unit-tab").forEach(b => {
          const isAct = b === btn;
          b.classList.toggle("active", isAct);
          b.setAttribute("aria-selected", isAct ? "true" : "false");
        });
        filter(search ? search.value.trim().toLowerCase() : "");
      };
    });
    filter("");
  }

  function filter(q) {
    let visible = 0;
    document.querySelectorAll(".lcard").forEach(card => {
      const uMatch = activeUnit === "All" || card.getAttribute("data-unit") === activeUnit;
      const qMatch = !q || (card.getAttribute("data-search") || "").indexOf(q) !== -1;
      const show = uMatch && qMatch;
      card.style.display = show ? "" : "none";
      if (show) visible++;
    });
    document.querySelectorAll(".unit-block").forEach(block => {
      const any = Array.from(block.querySelectorAll(".lcard")).some(c => c.style.display !== "none");
      block.style.display = any ? "" : "none";
    });
    const nr = document.getElementById("noResults");
    if (nr) nr.style.display = visible ? "none" : "block";
  }

  document.addEventListener("DOMContentLoaded", render);
})();
