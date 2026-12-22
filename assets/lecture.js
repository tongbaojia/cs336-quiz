/* CS336 Companion — lecture page renderer */
(function () {
  "use strict";
  const C = window.CS336;

  function qp(name) { return new URLSearchParams(location.search).get(name); }

  function navLink(id, dir) {
    const c = C.catalogEntry(id);
    if (!c || c.type === "guest" || !C.hasContent(id)) return `<span></span>`;
    return `<a class="${dir}" href="lecture.html?id=${id}"><div class="dir">${dir === "prev" ? "\u2190 Previous" : "Next \u2192"}</div><div class="ttl">L${String(id).padStart(2, "0")} \u00b7 ${C.esc(c.title)}</div></a>`;
  }

  function render() {
    const id = parseInt(qp("id"), 10);
    const cat = C.catalogEntry(id);
    const L = window.LECTURES[id];
    const root = document.getElementById("lec");

    if (!cat || !L) {
      root.innerHTML = `<div class="notfound"><h1>Lecture not found</h1><p>This lecture isn't available yet. <a href="index.html">Back to all lectures</a></p></div>`;
      return;
    }
    document.title = `Lecture ${id}: ${cat.title} · CS336 Companion`;

    const sections = L.sections || [];
    const tocItems = sections.map(s => `<a href="#${s.id}" data-sec="${s.id}">${C.esc(s.title)}</a>`).join("")
      + `<a href="#quiz" data-sec="quiz">Check yourself</a>`;

    const sectionsHtml = sections.map(s =>
      `<section class="section" id="${s.id}"><h2><a class="hanchor" href="#${s.id}" data-anchor="${s.id}" aria-label="Copy link to this section">#</a>${C.esc(s.title)}</h2>${C.renderBlocks(s.blocks)}</section>`
    ).join("");

    const takeaways = (L.takeaways && L.takeaways.length)
      ? `<div class="takeaways"><h2>Key takeaways</h2><ol>${L.takeaways.map(t => `<li>${t}</li>`).join("")}</ol></div>` : "";
    const refs = (L.references && L.references.length)
      ? `<div class="refs"><h3>References</h3><ul>${L.references.map(r => `<li>\u2022 ${r.url ? `<a href="${r.url}" target="_blank" rel="noopener">${C.esc(r.label)}</a>` : C.esc(r.label)}</li>`).join("")}</ul></div>` : "";

    const switcher = `<select class="lec-switch" id="lecSwitch" aria-label="Jump to another lecture">`
      + C.UNITS.filter(u => u !== "Guest").map(u => {
          const opts = C.CATALOG.filter(c => c.unit === u && c.type !== "guest")
            .map(c => `<option value="${c.id}"${c.id === id ? " selected" : ""}>Lecture ${c.id} \u2014 ${C.esc(c.title)}</option>`).join("");
          return opts ? `<optgroup label="${C.esc(u)}">${opts}</optgroup>` : "";
        }).join("")
      + `</select>`;

    const meta = C.lectureMeta ? C.lectureMeta(id) : null;
    const resPills = [];
    if (meta && meta.kb) resPills.push(`<a class="res-pill kb" href="kb.html#doc=${encodeURIComponent(meta.kb)}">KB Deep Dive &rarr;</a>`);
    resPills.push(`<a class="res-pill essay" href="book.html#l-${id}">The Why Essay &rarr;</a>`);
    if (meta && meta.v25) resPills.push(`<a class="res-pill" href="${meta.v25}" target="_blank" rel="noopener">S2025 Video &#8599;</a>`);
    if (meta && meta.v26) resPills.push(`<a class="res-pill" href="${meta.v26}" target="_blank" rel="noopener">S2026 Video &#8599;</a>`);
    if (meta && meta.src) resPills.push(`<a class="res-pill" href="${meta.src}" target="_blank" rel="noopener">${cat.type === "exec" ? "Source .py" : "Slides PDF"} &#8599;</a>`);
    if (meta && meta.asnUrl) resPills.push(`<a class="res-pill asn" href="${meta.asnUrl}" target="_blank" rel="noopener">${C.esc(meta.asn.split(":")[0])} &#8599;</a>`);
    const resourcesBar = resPills.length ? `<div class="res-bar" aria-label="Quick resources">${resPills.join("")}</div>` : "";

    const connChip = (n, kind) => {
      const cls = kind === "prereq" ? "kb-pill prereq" : "kb-pill next";
      if (n === 18) return `<a class="${cls}" href="kb.html#doc=lectures%2F18-guest-dan-fu-inference-2026.md">S2026 L18 \u00b7 Dan Fu</a>`;
      const cc = C.catalogEntry(n);
      return cc ? `<a class="${cls}" href="lecture.html?id=${n}">L${String(n).padStart(2, "0")} \u00b7 ${C.esc(cc.title)}</a>` : "";
    };
    const connBox = meta ? `
      <div class="kb-graph-box lec-conn">
        <div class="kb-gb-head">
          <h3>Cross-Lecture Connections</h3>
          <div class="kb-gb-links">
            ${meta.kb ? `<a href="kb.html#doc=${encodeURIComponent(meta.kb)}" class="chip cyan">KB Notes &rarr;</a>` : ""}
            <a href="kb.html#doc=dependency-graph.md" class="chip accent">Interactive DAG &rarr;</a>
          </div>
        </div>
        <div class="kb-gb-grid">
          <div>
            <div class="kb-gb-lbl prereq">&larr; Prerequisites</div>
            <div class="kb-pills">${meta.prereqs.length ? meta.prereqs.map(n => connChip(n, "prereq")).join("") : `<span class="kb-muted">Entry lecture</span>`}</div>
          </div>
          <div>
            <div class="kb-gb-lbl next">Feeds into &rarr;</div>
            <div class="kb-pills">${meta.next.length ? meta.next.map(n => connChip(n, "next")).join("") : `<span class="kb-muted">Capstone lecture</span>`}</div>
          </div>
        </div>
      </div>` : "";

    root.innerHTML = `
      <aside class="toc">
        <div class="tlabel">On this page</div>
        <nav id="tocnav">${tocItems}</nav>
        <div class="progress-mini">
          <div class="bar"><span id="readbar"></span></div>
          <div class="t" id="readpct">0% read</div>
          <button class="btn" id="readBtn" style="width:100%;margin-top:10px">Mark as read</button>
        </div>
      </aside>
      <article class="article">
        <div class="lechead">
          <div class="crumb"><a href="index.html">All lectures</a> <span>/</span> <span class="tag ${C.UNIT_CLASS[cat.unit]}">${C.esc(cat.unit)}</span> ${switcher}</div>
          <h1>${C.esc(cat.title)}</h1>
          <div class="submeta">
            <span>${C.esc(cat.by)}</span><span>\u00b7</span>
            <span>${cat.type === "exec" ? "Executable lecture" : "Slides"}</span>
            ${L.estMinutes ? `<span>\u00b7</span><span>${L.estMinutes} min read</span>` : ""}
            ${C.quizTotal(id) ? `<span>\u00b7</span><span>${C.quizTotal(id)}-question quiz</span>` : ""}
          </div>
          ${resourcesBar}
          ${L.overview ? `<div class="overview">${L.overview}</div>` : ""}
          ${cat.kicker ? `<a class="essay-link" href="book.html#l-${id}"><span class="el-kick">\u201c${C.esc(cat.kicker)}\u201d</span> <span class="el-go">Read the essay \u2192</span></a>` : ""}
        </div>
        ${sectionsHtml}
        ${takeaways}
        ${connBox}
        ${refs}
        <div class="quizblock" id="quiz"><div id="quizmount"></div></div>
        <div class="lecnav-wrap">
          <div class="lecnav">${navLink(id - 1, "prev")}${navLink(id + 1, "next")}</div>
          <div class="navhint">Tip: press <kbd>[</kbd> / <kbd>]</kbd> to move between lectures \u00b7 <kbd>\u2318K</kbd> to jump anywhere \u00b7 hover a heading to copy its link</div>
        </div>
      </article>`;

    C.renderMath(root);
    if (C.enhanceCode) C.enhanceCode(root);
    setupNav(id);

    // quiz
    if (L.quiz && L.quiz.length) {
      C.mountQuiz(document.getElementById("quizmount"), id, L.quiz, refreshReadUI);
    } else {
      document.getElementById("quiz").innerHTML = `<div class="qbhead"><h2>Check yourself</h2></div><p class="b-p">No quiz for this lecture yet.</p>`;
    }

    setupReadTracking(id);
    setupScrollSpy();
    if (C.updateReadProgress) C.updateReadProgress();
  }

  // ---- mark-as-read + reading progress ----
  function setupReadTracking(id) {
    const btn = document.getElementById("readBtn");
    function paint() {
      const read = C.getLec(id).read;
      btn.textContent = read ? "\u2713 Read" : "Mark as read";
      btn.classList.toggle("primary", read);
    }
    btn.onclick = () => { const read = !C.getLec(id).read; C.setLec(id, { read }); paint(); };
    paint();

    // auto-mark when user scrolls past ~85% of the article
    let autoMarked = false;
    function onScroll() {
      const doc = document.documentElement;
      const scrolled = (window.scrollY + window.innerHeight) / Math.max(1, doc.scrollHeight);
      const pct = Math.min(100, Math.round(scrolled * 100));
      const bar = document.getElementById("readbar");
      const lbl = document.getElementById("readpct");
      if (bar) bar.style.width = pct + "%";
      if (lbl) lbl.textContent = pct + "% scrolled";
      if (!autoMarked && scrolled > 0.85 && !C.getLec(id).read) {
        autoMarked = true; C.setLec(id, { read: true }); paint();
      }
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }
  function refreshReadUI() { /* hook for quiz->progress; homepage reads on next load */ }

  function goLec(n) {
    const c = C.catalogEntry(n);
    if (c && c.type !== "guest" && C.hasContent(n)) location.href = "lecture.html?id=" + n;
  }

  // ---- nav QoL: lecture switcher, heading anchor-copy, [ / ] keyboard ----
  function setupNav(id) {
    const sw = document.getElementById("lecSwitch");
    if (sw) sw.onchange = () => goLec(parseInt(sw.value, 10));

    document.querySelectorAll(".hanchor").forEach(a => {
      a.onclick = (e) => {
        e.preventDefault();
        const sec = a.dataset.anchor;
        const url = location.origin + location.pathname + location.search + "#" + sec;
        history.replaceState(null, "", location.pathname + location.search + "#" + sec);
        const t = document.getElementById(sec);
        if (t) t.scrollIntoView({ behavior: "smooth" });
        if (C.copyText) C.copyText(url);
        if (C.toast) C.toast("Section link copied");
      };
    });

    if (!window.__lecKeys) {
      window.__lecKeys = true;
      document.addEventListener("keydown", (e) => {
        if (C.isPaletteOpen && C.isPaletteOpen()) return;
        const tag = (e.target.tagName || "").toLowerCase();
        if (tag === "input" || tag === "select" || tag === "textarea" || e.target.isContentEditable) return;
        if (e.metaKey || e.ctrlKey || e.altKey) return;
        const cur = parseInt(new URLSearchParams(location.search).get("id"), 10);
        if (e.key === "[") { goLec(cur - 1); e.preventDefault(); }
        else if (e.key === "]") { goLec(cur + 1); e.preventDefault(); }
      });
    }
  }

  // ---- TOC scrollspy ----
  function setupScrollSpy() {
    const links = Array.from(document.querySelectorAll("#tocnav a"));
    const map = {};
    links.forEach(a => map[a.dataset.sec] = a);
    const targets = links.map(a => document.getElementById(a.dataset.sec)).filter(Boolean);
    if (!("IntersectionObserver" in window) || !targets.length) return;
    const obs = new IntersectionObserver((entries) => {
      entries.forEach(e => {
        if (e.isIntersecting) {
          links.forEach(a => a.classList.remove("active"));
          if (map[e.target.id]) map[e.target.id].classList.add("active");
        }
      });
    }, { rootMargin: "-15% 0px -70% 0px", threshold: 0 });
    targets.forEach(t => obs.observe(t));
  }

  document.addEventListener("DOMContentLoaded", render);
})();
