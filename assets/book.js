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
    // Stay on the chapter being read; the two languages differ in length.
    const here = document.querySelector("#tocnav a.active");
    const past = document.getElementById("l-1").getBoundingClientRect().top < 200;
    render();
    if (here && past) document.getElementById(here.dataset.sec).scrollIntoView({ behavior: "instant" });
    else window.scrollTo({ top: 0, behavior: "instant" });
  }

  function chapter(id, zh) {
    const cat = C.catalogEntry(id);
    const meta = C.lectureMeta(id);
    const num = C.lecNum(id);
    const title = zh ? ZH.titles[id] : cat.title;
    const kicker = zh ? ZH.kickers[id] : cat.kicker;
    const E = zh ? C.getEssayZh(id) : C.getEssay(id);
    const guestChip = cat.type === "guest" ? `<span class="tag guest">Guest</span>` : "";

    const actions = [];
    if (cat.type !== "guest") {
      const lecTxt = zh ? ZH.ui.openLecture : "Lecture guide and quiz";
      actions.push(`<a href="lecture.html?id=${id}">${lecTxt}</a>`);
    }
    actions.push(`<a href="kb.html#doc=${encodeURIComponent(meta.kb)}">${zh ? ZH.ui.kbDeepDive : "Knowledge Base notes"}</a>`);
    if (cat.type === "guest") {
      const vidTxt = zh ? ZH.ui.watchGuest : "Watch the lecture";
      actions.push(`<a href="${meta.v26}" target="_blank" rel="noopener">${vidTxt}</a>`);
    }

    return `<section class="chapter" id="l-${id}">
        <div class="chead">
          <span class="cnum">${num}</span>
          <h3>${C.esc(title)}</h3>
          <div class="chead-meta">${guestChip}${E ? `<span class="chip">${zh ? `约 ${E.read} ${ZH.ui.minRead}` : `${E.read} min`}</span>` : ""}</div>
        </div>
        <div class="kicker">${C.esc(kicker)}</div>
        <div class="essay">${E ? C.renderBlocks(E.blocks, zh) : `<p class="pending">${zh ? "这一章没有加载成功，请刷新页面。" : "This chapter didn't load. Try reloading the page."}</p>`}</div>
        <div class="cfoot">${actions.join("")}</div>
      </section>`;
  }

  let spy = null;

  function render() {
    const root = document.getElementById("book");
    const lang = curLang();
    const zh = lang === "zh";
    const partName = p => zh ? ZH.parts[p.part].name : p.name;
    const partBlurb = p => zh ? ZH.parts[p.part].blurb : p.blurb;
    const chTitle = id => zh ? ZH.titles[id] : C.catalogEntry(id).title;
    const cnNum = { "I": "一", "II": "二", "III": "三", "IV": "四", "V": "五", "VI": "六", "VII": "七" };
    const partLabel = p => zh ? ("第" + cnNum[p.part] + "部分") : ("Part " + p.part);

    const tocParts = C.BOOK_PARTS.map(p =>
      `<div class="tlabel part-gap">${partLabel(p)} \u00b7 ${C.esc(partName(p))}</div>` +
      p.ids.map(id => `<a href="#l-${id}" data-sec="l-${id}">${C.lecNum(id)} \u00b7 ${C.esc(chTitle(id))}</a>`).join("")
    ).join("");

    const parts = C.BOOK_PARTS.map(p =>
      `<div class="part" id="part-${p.part}">
        <div class="pnum">${partLabel(p)}</div>
        <h2>${C.esc(partName(p))}</h2>
        <p class="pblurb">${C.esc(partBlurb(p))}</p>
      </div>` + p.ids.map(id => chapter(id, zh)).join("")
    ).join("");

    const hero = zh ? {
      h1: ZH.ui.h1a + ZH.ui.h1b,
      intro: ZH.ui.intro, credit: ZH.ui.credit,
    } : {
      h1: "Why language models are built this way",
      intro: "The lecture pages tell you <em>what</em> and <em>how</em>. This part is about <em>why</em>. Each chapter starts from something small enough to work out yourself: a cook with a slow pantry, four people passing notes, a recipe on its way from the web into a model. From there it goes on to what today's models do, why the older way made sense at the time, and what nobody knows yet.",
      credit: "The content follows Stanford CS336, Spring 2026 (Percy Liang and Tatsu Hashimoto, with a guest lecture by Dan Fu). The extra chapter on policy gradients follows a 2025 lecture. Recent models and studies are described as of December 2026. The habit of explaining through small situations, and an early draft of this text, owe a debt to <a href='https://platers.github.io/cs336-feynman/index.html' target='_blank' rel='noopener'><b>The CS336 Lectures \u2014 A Study Book in the Feynman Tradition</b></a> (platers.github.io). The chapters here have since been written afresh.",
    };

    const backText = zh ? ZH.ui.back : "Back";
    const backTtl = zh ? ZH.ui.backTtl : "All lectures & quizzes";
    const tocLabel = zh ? ZH.ui.tocLabel : "The Why";

    const stackBanner = `
      <a class="bookbanner whole-stack-banner" href="kb.html#doc=big-picture.md">
        <h2>${zh ? ZH.ui.wholeStackTitle : "Every lecture as one stack"}</h2>
        <p>${zh ? ZH.ui.wholeStackDesc : "The architecture map, the lecture dependency graph, a formula sheet, Assignments 1\u20135, and what changed from 2025 to 2026."}</p>
        <span class="bb-go">${zh ? ZH.ui.wholeStackCta : "Open the big picture"}</span>
      </a>`;

    root.innerHTML = `
      <aside class="toc">
        <div class="tlabel">${tocLabel}</div>
        <nav id="tocnav" aria-label="${tocLabel}">${tocParts}</nav>
      </aside>
      <article class="article">
        <div class="book-hero">
          <div class="book-hero-top">
            <div class="seg" id="langToggle" role="group" aria-label="Language">
              <button type="button" data-lang="en" lang="en" class="${zh ? "" : "active"}" aria-pressed="${!zh}">EN</button>
              <button type="button" data-lang="zh" lang="zh-CN" class="${zh ? "active" : ""}" aria-pressed="${zh}">\u4e2d\u6587</button>
            </div>
          </div>
          <h1>${hero.h1}</h1>
          <p>${hero.intro}</p>
          <div class="credit">${hero.credit}</div>
        </div>
        ${parts}
        ${stackBanner}
        <div class="lecnav"><a href="index.html"><div class="dir">${backText}</div><div class="ttl">${backTtl}</div></a><span></span></div>
      </article>`;

    document.querySelectorAll("#langToggle button").forEach(b =>
      b.onclick = () => { if (b.dataset.lang !== lang) setLang(b.dataset.lang); });

    C.renderMath(root);
    C.enhanceCode(root);
    if (spy) spy.disconnect();
    spy = C.scrollSpy(Array.from(document.querySelectorAll("#tocnav a")), a => a.dataset.sec);
    C.updateReadProgress();
    if (location.hash) {
      const t = document.getElementById(location.hash.slice(1));
      if (t) t.scrollIntoView();
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.documentElement.lang = curLang() === "zh" ? "zh-CN" : "en";
    render();
  });
})();
