/* CS336 Companion — lecture page renderer */
(function () {
  "use strict";
  const C = window.CS336;

  function qp(name) { return new URLSearchParams(location.search).get(name); }

  function navLink(id, dir) {
    if (!id) return `<span></span>`;
    const c = C.catalogEntry(id);
    return `<a class="${dir}" href="lecture.html?id=${id}"><div class="dir">${dir === "prev" ? "Previous" : "Next"}</div><div class="ttl">${C.lecCode(id)} \u00b7 ${C.esc(c.title)}</div></a>`;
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
    document.title = `${C.lecName(id)}: ${cat.title} · CS336 Companion`;

    const sections = L.sections || [];
    const comic = (C.COMICS || []).find(b => b.id === id);
    const comicLinks = sec => {
      const ps = comic ? comic.pages.filter(p => p.section === sec) : [];
      return ps.length ? `<p class="sec-comic">Cartoon: ${ps.map(p => `<a href="comics.html?book=${id}#${p.name}">${C.esc(p.title)}</a>`).join(", ")}</p>` : "";
    };
    const tocItems = sections.map(s => `<a href="#${s.id}" data-sec="${s.id}">${C.esc(s.title)}</a>`).join("")
      + `<a href="#quiz" data-sec="quiz">Check yourself</a>`;

    const sectionsHtml = sections.map(s =>
      `<section class="section" id="${s.id}"><h2><a class="hanchor" href="#${s.id}" data-anchor="${s.id}" aria-label="Copy link to this section">#</a>${C.esc(s.title)}</h2>${C.renderBlocks(s.blocks)}${comicLinks(s.id)}</section>`
    ).join("");

    const takeaways = (L.takeaways && L.takeaways.length)
      ? `<div class="takeaways"><h2>Key takeaways</h2><ol>${L.takeaways.map(t => `<li>${t}</li>`).join("")}</ol></div>` : "";
    const refs = (L.references && L.references.length)
      ? `<div class="refs"><h3>References</h3><ul>${L.references.map(r => `<li>${r.url ? `<a href="${r.url}" target="_blank" rel="noopener">${C.esc(r.label)}</a>` : C.esc(r.label)}</li>`).join("")}</ul></div>` : "";

    const switcher = `<select class="lec-switch" id="lecSwitch" aria-label="Jump to another lecture">`
      + C.UNITS.filter(u => u !== "Guest").map(u => {
          const opts = C.CATALOG.filter(c => c.unit === u && c.type !== "guest")
            .map(c => `<option value="${c.id}"${c.id === id ? " selected" : ""}>${C.lecName(c.id)} \u2014 ${C.esc(c.title)}</option>`).join("");
          return opts ? `<optgroup label="${C.esc(u)}">${opts}</optgroup>` : "";
        }).join("")
      + `</select>`;

    const meta = C.lectureMeta ? C.lectureMeta(id) : null;
    const resPills = [];
    if (meta && meta.kb) resPills.push(`<a href="kb.html#doc=${encodeURIComponent(meta.kb)}">Knowledge Base notes</a>`);
    resPills.push(`<a href="book.html#l-${id}">Essay</a>`);
    if (comic) resPills.push(`<a href="comics.html?book=${id}">Cartoon book</a>`);
    if (meta && meta.v26) resPills.push(`<a href="${meta.v26}" target="_blank" rel="noopener">Video</a>`);
    else if (meta && meta.v25) resPills.push(`<a href="${meta.v25}" target="_blank" rel="noopener">2025 video</a>`);
    if (meta && meta.src) resPills.push(`<a href="${meta.src}" target="_blank" rel="noopener">${cat.type === "exec" ? "Source code" : "Slides (PDF)"}</a>`);
    if (meta && meta.asnUrl) resPills.push(`<a href="${meta.asnUrl}" target="_blank" rel="noopener">${C.esc(meta.asn.split(":")[0])}</a>`);
    const resourcesBar = resPills.length ? `<div class="res-bar" aria-label="Quick resources">${resPills.join("")}</div>` : "";

    const connChip = (n, kind) => {
      const cls = kind === "prereq" ? "kb-pill prereq" : "kb-pill next";
      if (n === 18) return `<a class="${cls}" href="kb.html#doc=lectures%2F18-guest-dan-fu-inference-2026.md">L18 \u00b7 Dan Fu</a>`;
      const cc = C.catalogEntry(n);
      return cc ? `<a class="${cls}" href="lecture.html?id=${n}">${C.lecCode(n)} \u00b7 ${C.esc(cc.title)}</a>` : "";
    };
    const connBox = meta ? `
      <div class="kb-graph-box lec-conn">
        <div class="kb-gb-head">
          <h3>Where this lecture fits</h3>
          <div class="kb-gb-links">
            <a href="kb.html#doc=dependency-graph.md" class="chip">Dependency map</a>
          </div>
        </div>
        <div class="kb-gb-grid">
          <div>
            <div class="kb-gb-lbl prereq">Builds on</div>
            <div class="kb-pills">${meta.prereqs.length ? meta.prereqs.map(n => connChip(n, "prereq")).join("") : `<span class="kb-muted">Entry lecture</span>`}</div>
          </div>
          <div>
            <div class="kb-gb-lbl next">Leads to</div>
            <div class="kb-pills">${meta.next.length ? meta.next.map(n => connChip(n, "next")).join("") : `<span class="kb-muted">Last stop on this path</span>`}</div>
          </div>
        </div>
      </div>` : "";

    root.innerHTML = `
      <aside class="toc">
        <div class="tlabel">On this page</div>
        <nav id="tocnav">${tocItems}</nav>
        <div class="progress-mini">
          <button type="button" class="btn" id="readBtn">Mark as read</button>
        </div>
      </aside>
      <article class="article">
        <div class="lechead">
          <div class="crumb"><a href="index.html">All lectures</a> <span>/</span> <span class="tag ${C.UNIT_CLASS[cat.unit]}">${C.esc(cat.unit)}</span> ${switcher}</div>
          <h1>${C.esc(cat.title)}</h1>
          <div class="submeta">
            <span>${C.esc(cat.by)}</span>
            <span>${cat.extra ? "Extra, from Spring 2025" : cat.type === "exec" ? "Code lecture" : "Slides"}</span>
            ${L.estMinutes ? `<span>${L.estMinutes} min read</span>` : ""}
            ${C.quizTotal(id) ? `<span>${C.quizTotal(id)}-question quiz</span>` : ""}
          </div>
          ${resourcesBar}
          ${L.overview ? `<div class="overview">${L.overview}</div>` : ""}
        </div>
        ${sectionsHtml}
        ${takeaways}
        ${connBox}
        ${refs}
        <div class="quizblock" id="quiz"><div id="quizmount"></div></div>
        <div class="lecnav-wrap">
          <div class="lecnav">${navLink(C.lecStep(id, -1), "prev")}${navLink(C.lecStep(id, 1), "next")}</div>
          <div class="navhint"><kbd>[</kbd> and <kbd>]</kbd> move between lectures. Hover a heading to copy its link.</div>
        </div>
      </article>`;

    C.renderMath(root);
    C.mountCharts(root);
    C.mountAnims(root);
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
      btn.textContent = read ? "Marked as read" : "Mark as read";
      btn.setAttribute("aria-pressed", !!read);
    }
    btn.onclick = () => { const read = !C.getLec(id).read; C.setLec(id, { read }); paint(); };
    paint();

    // auto-mark when user scrolls past ~85% of the article
    let autoMarked = false;
    function onScroll() {
      const doc = document.documentElement;
      const scrolled = (window.scrollY + window.innerHeight) / Math.max(1, doc.scrollHeight);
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
        if (e.key === "[") { goLec(C.lecStep(cur, -1)); e.preventDefault(); }
        else if (e.key === "]") { goLec(C.lecStep(cur, 1)); e.preventDefault(); }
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
