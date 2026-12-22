/* CS336 Companion — "The Why" narrative book page (EN / 简体中文) */
(function () {
  "use strict";
  const C = window.CS336;
  const ZH = C.BOOK_ZH;
  const LKEY = "cs336_book_lang";

  function curLang() {
    const q = new URLSearchParams(location.search).get("lang");
    if (q === "zh" || q === "en") return q;
    try { const s = localStorage.getItem(LKEY); if (s === "zh" || s === "en") return s; } catch (e) {}
    return "en";
  }
  function setLang(lang) {
    try { localStorage.setItem(LKEY, lang); } catch (e) {}
    const u = new URL(location.href);
    u.searchParams.set("lang", lang);
    history.replaceState(null, "", u);
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    render();
    window.scrollTo({ top: 0 });
  }

  function estimateReadMins(E, zh) {
    if (E && typeof E.read === "number" && E.read > 0) return E.read;
    if (!E || !E.blocks || !E.blocks.length) return 2;
    const text = E.blocks.map(b => {
      if (!b) return "";
      if (b.p) return b.p;
      if (b.callout) return b.callout;
      if (b.list) return b.list.join(" ");
      if (b.quote) return b.quote;
      return "";
    }).join(" ").replace(/<[^>]+>/g, " ");
    if (zh) {
      const chars = text.replace(/\s+/g, "").length;
      return Math.max(1, Math.round(chars / 380));
    }
    const words = text.trim().split(/\s+/).filter(Boolean).length;
    return Math.max(1, Math.round(words / 210));
  }

  function chapter(id, zh) {
    const cat = C.catalogEntry(id);
    if (!cat) return "";
    const meta = C.lectureMeta ? C.lectureMeta(id) : null;
    const num = String(id).padStart(2, "0");
    const title = zh ? (ZH.titles[id] || cat.title) : cat.title;
    const kickText = zh ? (ZH.kickers[id] || cat.kicker) : cat.kicker;
    const kicker = kickText ? `<div class="kicker">${C.esc(kickText)}</div>` : "";
    const E = zh ? C.getEssayZh(id) : C.getEssay(id);
    const mins = estimateReadMins(E, zh);
    const readChip = `<span class="chip read-chip">${zh ? `~${mins} ${ZH.ui.minRead || "分钟"}` : `~${mins} min`}</span>`;
    const guestChip = cat.type === "guest"
      ? `<span class="tag guest">${C.esc(cat.editionTag || "S2026 Guest")}</span>`
      : "";
    const pending = zh ? "中文版即将上线。" : "Essay coming soon.";
    const body = (E && E.blocks && E.blocks.length)
      ? `<div class="essay">${C.renderBlocks(E.blocks)}</div>`
      : `<p class="pending">${pending}</p>`;

    const actions = [];
    if (cat.type !== "guest" && id >= 1 && id <= 17) {
      const lecTxt = zh ? ZH.ui.openLecture : "Open full lecture + quiz \u2192";
      actions.push(`<a class="cfoot-link primary-link" href="lecture.html?id=${id}">${lecTxt}</a>`);
    }
    const kbPath = (meta && meta.kb) ? meta.kb : null;
    if (kbPath) {
      const kbTxt = zh ? (ZH.ui.kbDeepDive || "知识库精析 →") : "KB Deep Dive \u2192";
      actions.push(`<a class="cfoot-link kb-link-btn" href="kb.html#doc=${encodeURIComponent(kbPath)}">${kbTxt}</a>`);
    } else if (cat.kbHref) {
      const kbTxt = zh ? (ZH.ui.kbDeepDive || "知识库精析 →") : "KB Deep Dive \u2192";
      actions.push(`<a class="cfoot-link kb-link-btn" href="${cat.kbHref}">${kbTxt}</a>`);
    }
    if (cat.type === "guest" && meta && meta.v26) {
      const vidTxt = zh ? (ZH.ui.watchGuest || "观看 S2026 特邀讲座 ↗") : "Watch S2026 Guest Lecture \u2197";
      actions.push(`<a class="cfoot-link ext-link" href="${meta.v26}" target="_blank" rel="noopener">${vidTxt}</a>`);
    }
    const link = actions.length ? `<div class="cfoot">${actions.join("")}</div>` : "";

    return `<section class="chapter" id="l-${id}">
        <div class="chead">
          <span class="cnum">${num}</span>
          <h3>${C.esc(title)}</h3>
          <div class="chead-meta">${guestChip}${readChip}</div>
        </div>
        ${kicker}${body}${link}
      </section>`;
  }

  let activeObserver = null;

  function render() {
    const root = document.getElementById("book");
    const lang = curLang();
    const zh = lang === "zh";
    const partName = p => zh ? (ZH.parts[p.part] ? ZH.parts[p.part].name : p.name) : p.name;
    const partBlurb = p => zh ? (ZH.parts[p.part] ? ZH.parts[p.part].blurb : p.blurb) : p.blurb;
    const chTitle = id => {
      const cat = C.catalogEntry(id);
      return zh ? (ZH.titles[id] || (cat ? cat.title : "")) : (cat ? cat.title : "");
    };
    const cnNum = { "I": "一", "II": "二", "III": "三", "IV": "四", "V": "五", "VI": "六", "VII": "七" };
    const partLabel = p => zh ? ("第" + (cnNum[p.part] || p.part) + "部分") : ("Part " + p.part);

    const tocParts = C.BOOK_PARTS.map(p =>
      `<div class="tlabel" style="margin-top:14px">${partLabel(p)} \u00b7 ${C.esc(partName(p))}</div>` +
      p.ids.map(id => `<a href="#l-${id}" data-sec="l-${id}">${String(id).padStart(2, "0")} \u00b7 ${C.esc(chTitle(id))}</a>`).join("")
    ).join("");

    const parts = C.BOOK_PARTS.map(p =>
      `<div class="part" id="part-${p.part}">
        <div class="pnum">${partLabel(p)}</div>
        <h2>${C.esc(partName(p))}</h2>
        <p class="pblurb">${C.esc(partBlurb(p))}</p>
        <div class="prule"></div>
      </div>` + p.ids.map(id => chapter(id, zh)).join("")
    ).join("");

    const hero = zh ? {
      eyebrow: ZH.ui.eyebrow,
      h1: `${C.esc(ZH.ui.h1a)}<span class="grad">${C.esc(ZH.ui.h1b)}</span>`,
      intro: ZH.ui.intro, credit: ZH.ui.credit,
    } : {
      eyebrow: "The Why \u00b7 18-chapter companion read",
      h1: `Language modeling, <span class="grad">explained</span>`,
      intro: "The lecture pages tell you <em>what</em> and <em>how</em>. This is the other half: short, punchy chapters on <em>why</em> a modern language model is built the way it is \u2014 why we tokenize, why the matmul is the only operation that matters, why a 100B-parameter model is mostly a memory-movement problem, and where full-stack inference innovation is taking us next. The equations are the punchlines.",
      credit: "Adapted with credit from <a href='https://platers.github.io/cs336-feynman/index.html' target='_blank' rel='noopener'><b>The CS336 Lectures \u2014 A Study Book in the Feynman Tradition</b></a> (platers.github.io). The chapter spines are borrowed; the prose here is rewritten for concision \u2014 thought-provoking, no filler. Built on Stanford CS336 (Hashimoto &amp; Liang, plus Dan Fu S2026).",
    };

    const backText = zh ? ZH.ui.back : "Back";
    const backTtl = zh ? ZH.ui.backTtl : "All lectures & quizzes";
    const tocLabel = zh ? ZH.ui.tocLabel : "The Why";

    const stackBanner = `
      <a class="bookbanner kb-banner whole-stack-banner" href="kb.html#doc=big-picture.md">
        <div class="bb-l">
          <div class="eyebrow">${zh ? ZH.ui.wholeStackEyebrow : "Whole-Stack Map \u00b7 Knowledge Base"}</div>
          <h3>${zh ? ZH.ui.wholeStackTitle : "See all 18 lectures as one connected stack"}</h3>
          <p>${zh ? ZH.ui.wholeStackDesc : "Jump to the Big Picture architecture map, interactive prerequisite DAG, formula cheat sheet, Assignments 1\u20135, and 2025 vs. 2026 deltas."}</p>
        </div>
        <div class="bb-go">${zh ? ZH.ui.wholeStackCta : "Open Big Picture \u2192"}</div>
      </a>`;

    root.innerHTML = `
      <aside class="toc">
        <div class="tlabel">${tocLabel}</div>
        <nav id="tocnav">${tocParts}</nav>
      </aside>
      <article class="article">
        <div class="book-hero">
          <div class="book-hero-top">
            <div class="eyebrow">${hero.eyebrow}</div>
            <div class="segmented" id="langToggle" role="group" aria-label="Language">
              <button type="button" data-lang="en" class="${zh ? "" : "active"}" aria-pressed="${!zh}">EN</button>
              <button type="button" data-lang="zh" class="${zh ? "active" : ""}" aria-pressed="${zh}">\u4e2d\u6587</button>
            </div>
          </div>
          <h1>${hero.h1}</h1>
          <p>${hero.intro}</p>
          <div class="credit">${hero.credit}</div>
        </div>
        ${parts}
        ${stackBanner}
        <div class="lecnav"><a href="index.html"><div class="dir">\u2190 ${backText}</div><div class="ttl">${backTtl}</div></a><span></span></div>
      </article>`;

    document.querySelectorAll("#langToggle button").forEach(b =>
      b.onclick = () => { if (b.dataset.lang !== lang) setLang(b.dataset.lang); });

    C.renderMath(root);
    if (C.enhanceCode) C.enhanceCode(root);
    setupScrollSpy();
    if (C.updateReadProgress) C.updateReadProgress();
    if (location.hash) {
      const t = document.getElementById(location.hash.slice(1));
      if (t) t.scrollIntoView();
    }
  }

  function setupScrollSpy() {
    if (activeObserver) { activeObserver.disconnect(); activeObserver = null; }
    const links = Array.from(document.querySelectorAll("#tocnav a"));
    const map = {};
    links.forEach(a => map[a.dataset.sec] = a);
    const targets = links.map(a => document.getElementById(a.dataset.sec)).filter(Boolean);
    if (!("IntersectionObserver" in window) || !targets.length) return;
    activeObserver = new IntersectionObserver((entries) => {
      entries.forEach(e => {
        if (e.isIntersecting) {
          links.forEach(a => a.classList.remove("active"));
          if (map[e.target.id]) map[e.target.id].classList.add("active");
        }
      });
    }, { rootMargin: "-14% 0px -74% 0px", threshold: 0 });
    targets.forEach(t => activeObserver.observe(t));
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.documentElement.lang = curLang() === "zh" ? "zh-CN" : "en";
    render();
  });
})();
