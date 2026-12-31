/* CS336 Companion — shared quality-of-life helpers:
   toast, clipboard copy, code-block copy, back-to-top, top reading progress bar, scrollspy,
   [ and ] keys, and global Command Palette (⌘K / Ctrl+K / /). */
(function () {
  "use strict";
  const C = window.CS336;

  let toastTimer = null;
  function toast(msg) {
    let el = document.getElementById("cs-toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "cs-toast";
      el.className = "cs-toast";
      el.setAttribute("role", "status");
      el.setAttribute("aria-live", "polite");
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 1800);
  }

  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); return true; }
    catch (e) {
      const back = document.activeElement, ta = document.createElement("textarea");
      ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.focus(); ta.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (e2) {}
      ta.remove();
      back.focus({ preventScroll: true });
      return ok;
    }
  }

  // Add a "Copy" button to every code block under root
  function enhanceCode(root) {
    root.querySelectorAll(".b-code").forEach(block => {
      if (block.querySelector(".code-copy")) return;
      const bar = block.querySelector(".lang");
      const pre = block.querySelector("pre");
      if (!bar || !pre) return;
      const btn = document.createElement("button");
      btn.className = "code-copy";
      btn.type = "button";
      const zh = document.documentElement.lang.startsWith("zh");
      const label = zh ? "复制" : "Copy";
      btn.textContent = label;
      btn.setAttribute("aria-label", zh ? "复制代码" : "Copy code to clipboard");
      btn.onclick = async () => {
        const ok = await copyText(pre.textContent);
        btn.textContent = zh ? (ok ? "已复制" : "复制失败") : (ok ? "Copied" : "Failed");
        setTimeout(() => { btn.textContent = label; }, 1300);
      };
      bar.appendChild(btn);
    });
  }

  function mountBackToTop() {
    const b = document.createElement("button");
    b.id = "cs-top"; b.className = "cs-top"; b.type = "button";
    b.lang = "en";
    b.setAttribute("aria-label", "Back to top");
    b.innerHTML = "\u2191";
    b.onclick = () => window.scrollTo(0, 0);
    document.body.appendChild(b);
    const onScroll = () => b.classList.toggle("show", window.scrollY > 560);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // ---- Top reading progress hairline (#cs-read-progress) ----
  function updateReadProgress() {
    const bar = document.getElementById("cs-read-progress");
    if (!bar) return;
    const doc = document.documentElement;
    const max = Math.max(1, doc.scrollHeight - window.innerHeight);
    const pct = Math.max(0, Math.min(100, (window.scrollY / max) * 100));
    bar.style.width = pct.toFixed(2) + "%";
  }

  function mountReadProgress() {
    if (document.body.dataset.progress !== "1") return;
    const bar = document.createElement("div");
    bar.id = "cs-read-progress";
    bar.setAttribute("aria-hidden", "true");
    document.body.prepend(bar);
    window.addEventListener("scroll", updateReadProgress, { passive: true });
    window.addEventListener("resize", updateReadProgress, { passive: true });
    updateReadProgress();
  }

  // ---- Scrollspy: mark the contents link whose target is near the top of the window ----
  function scrollSpy(links, targetOf) {
    const byTarget = new Map(links.map(a => [document.getElementById(targetOf(a)), a]));
    const obs = new IntersectionObserver((entries) => {
      entries.forEach(e => {
        if (e.isIntersecting) links.forEach(a => a.classList.toggle("active", a === byTarget.get(e.target)));
      });
    }, { rootMargin: "-14% 0px -74% 0px", threshold: 0 });
    byTarget.forEach((a, t) => { if (t) obs.observe(t); });
    return obs;
  }

  const isField = el => /^(INPUT|SELECT|TEXTAREA)$/.test(el.tagName) || el.isContentEditable;

  // [ and ] go to the previous and next page: step(-1) or step(1).
  function onStepKeys(step) {
    document.addEventListener("keydown", (e) => {
      if (paletteOpen || isField(e.target) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "[") step(-1);
      else if (e.key === "]") step(1);
    });
  }

  // ---- Global Command Palette (⌘K / Ctrl+K / /) ----
  function buildPaletteItems() {
    const items = [];

    // 1. Lectures
    C.CATALOG.forEach(c => {
      const isGuest = c.type === "guest";
      const href = isGuest ? (c.kbHref || "kb.html#doc=big-picture.md") : "lecture.html?id=" + c.id;
      const badge = isGuest ? "Guest" : C.lecCode(c.id);
      const sub = [c.unit, c.by].concat((c.topics || []).slice(0, 3)).filter(Boolean).join(" · ");
      const search = [
        "lecture", c.extra ? "extra" : "l" + c.id, C.lecCode(c.id),
        c.title, c.by, c.unit, c.kicker || "",
        (c.topics || []).join(" ")
      ].join(" ").toLowerCase();
      items.push({
        kind: "lecture",
        group: "Lectures",
        badge,
        title: c.title,
        sub,
        href,
        search,
      });
    });

    // 2. "The Why" chapters
    C.BOOK_PARTS.forEach(p => {
      p.ids.forEach(id => {
        const c = C.catalogEntry(id), zhTitle = C.BOOK_ZH.titles[id] || "", zhKick = C.BOOK_ZH.kickers[id] || "";
        const badge = c.extra ? "Extra" : "Ch " + C.lecNum(id);
        const title = c.title;
        const sub = `Part ${p.part}: ${p.name}` + (c.kicker ? ` · ${c.kicker}` : "");
        const search = [
          "the why", "book", "essay", "chapter", "ch" + id, "l" + id,
          title, zhTitle, c.kicker || "", zhKick, p.name, c.by, (c.topics || []).join(" ")
        ].join(" ").toLowerCase();
        items.push({
          kind: "book",
          group: "The Why · Essays",
          badge,
          title,
          zhTitle,
          sub,
          href: `book.html#l-${id}`,
          search,
        });
      });
    });

    // 3. All Knowledge Base docs (uses full window.CS336_KB when loaded, plus core KB_CATALOG everywhere)
    const seenKb = new Set();
    const kbLive = window.CS336_KB && window.CS336_KB.docs ? window.CS336_KB.docs : null;

    C.KB_CATALOG.forEach(doc => {
      seenKb.add(doc.path);
      const liveDoc = kbLive && kbLive[doc.path];
      let extraSearch = doc.keywords || "";
      if (liveDoc && liveDoc.md) {
        // Index headings from the live KB doc for snappy concept search
        const heads = (liveDoc.md.match(/^#{1,3}\s+.+$/gm) || []).slice(0, 14).join(" ");
        extraSearch += " " + heads + " " + (liveDoc.title || "");
      }
      items.push({
        kind: "kb",
        group: "Knowledge Base",
        badge: "KB",
        title: doc.label,
        sub: `${doc.group} · ${doc.path}`,
        href: `kb.html#doc=${encodeURIComponent(doc.path)}`,
        search: ["kb", "knowledge base", doc.label, doc.group, doc.path, extraSearch].join(" ").toLowerCase(),
      });
    });

    // Include any extra docs present in window.CS336_KB that weren't in KB_CATALOG
    if (kbLive) {
      Object.keys(kbLive).forEach(path => {
        if (seenKb.has(path)) return;
        const d = kbLive[path];
        items.push({
          kind: "kb",
          group: "Knowledge Base",
          badge: "KB",
          title: (d && d.title) || path,
          sub: path,
          href: `kb.html#doc=${encodeURIComponent(path)}`,
          search: ["kb", path, (d && d.title) || ""].join(" ").toLowerCase(),
        });
      });
    }

    items.push({
      kind: "quiz",
      group: "Daily Quiz",
      badge: "Quiz",
      title: "Daily Quiz",
      sub: "Ten questions from all five units",
      href: "daily.html",
      search: "daily quiz test yourself questions practice exam",
    });

    C.COMICS.forEach(b => {
      b.pages.forEach((p, i) => items.push({
        kind: "comic",
        group: "Cartoon Books",
        badge: "C" + C.lecNum(b.id),
        title: p.title,
        sub: i ? b.title : `${b.title} · the whole lecture in one strip`,
        href: `comics.html?book=${b.id}${i ? "#" + p.name : ""}`,
        search: ["cartoon", "comic", p.title, b.title, b.gist, p.caption.replace(/<[^>]*>/g, "")].join(" ").toLowerCase(),
      }));
    });

    return items;
  }

  function scoreMatch(item, tokens, raw) {
    if (!raw) return 1;
    const titleL = `${item.title} ${item.zhTitle || ""}`.toLowerCase();
    const badgeL = item.badge.toLowerCase();
    const hay = item.search;
    let score = 0;

    // Every token must match either substring or ordered fuzzy subsequence
    for (const tok of tokens) {
      const idxT = titleL.indexOf(tok);
      const idxB = badgeL.indexOf(tok);
      const idxH = hay.indexOf(tok);
      if (idxB === 0) score += 90;
      else if (idxT === 0) score += 80;
      else if (idxT > 0) score += 50;
      else if (idxH >= 0) score += 24;
      else {
        // Fuzzy subsequence against title + badge
        const target = badgeL + " " + titleL;
        let ti = 0, qi = 0;
        while (ti < target.length && qi < tok.length) {
          if (target[ti] === tok[qi]) qi++;
          ti++;
        }
        if (qi === tok.length) score += 10;
        else return 0;
      }
    }
    if (titleL.includes(raw)) score += 35;
    if (badgeL === raw) score += 60;
    return score;
  }

  let paletteOpen = false;
  let paletteEl = null;
  let paletteItems = null;
  let filteredItems = [];
  let activeIdx = 0;
  let returnFocus = null;

  function ensurePalette() {
    if (paletteEl) return paletteEl;
    const backdrop = document.createElement("div");
    backdrop.id = "cs-cmd-backdrop";
    backdrop.className = "cmd-backdrop";
    backdrop.lang = "en";
    backdrop.setAttribute("role", "dialog");
    backdrop.setAttribute("aria-modal", "true");
    backdrop.setAttribute("aria-label", "Quick jump command palette");
    backdrop.innerHTML = `
      <div class="cmd-modal" role="document">
        <div class="cmd-input-row">
          <span class="cmd-search-ico" aria-hidden="true">\u2315</span>
          <input id="cs-cmd-input" class="cmd-input" type="text" autocomplete="off" spellcheck="false"
            placeholder="Jump to any lecture, chapter, concept, or KB doc\u2026"
            aria-label="Search CS336 Companion" role="combobox" aria-expanded="true" aria-autocomplete="list" aria-controls="cs-cmd-list" />
          <kbd class="cmd-esc">ESC</kbd>
        </div>
        <div class="cmd-meta-bar">
          <span id="cs-cmd-count" role="status"></span>
          <span class="cmd-chips" role="group" aria-label="Show">
            <button type="button" class="cmd-filter active" data-kind="all" aria-pressed="true">All</button>
            <button type="button" class="cmd-filter" data-kind="lecture" aria-pressed="false">Lectures</button>
            <button type="button" class="cmd-filter" data-kind="book" aria-pressed="false">The Why</button>
            <button type="button" class="cmd-filter" data-kind="comic" aria-pressed="false">Cartoons</button>
            <button type="button" class="cmd-filter" data-kind="kb" aria-pressed="false">KB</button>
          </span>
        </div>
        <div class="cmd-list" id="cs-cmd-list" role="listbox" aria-label="Results"></div>
        <div class="cmd-foot">
          <span><kbd>\u2191</kbd><kbd>\u2193</kbd> navigate</span>
          <span><kbd>\u21B5</kbd> open</span>
          <span><kbd>esc</kbd> close</span>
        </div>
      </div>`;
    document.body.appendChild(backdrop);
    paletteEl = backdrop;

    let activeKind = "all";
    const input = backdrop.querySelector("#cs-cmd-input");
    const list = backdrop.querySelector("#cs-cmd-list");
    const countEl = backdrop.querySelector("#cs-cmd-count");

    function renderList() {
      const raw = input.value.trim().toLowerCase();
      const tokens = raw ? raw.split(/\s+/).filter(Boolean) : [];
      const pool = paletteItems.filter(it => activeKind === "all" || it.kind === activeKind);

      if (!raw) {
        // Curated quick defaults: top lectures, top KB hubs, and book chapters
        if (activeKind === "all") {
          const kbTop = pool.filter(i => i.kind === "kb").slice(0, 6);
          const lecTop = pool.filter(i => i.kind === "lecture").slice(0, 8);
          const bookTop = pool.filter(i => i.kind === "book").slice(0, 4);
          filteredItems = kbTop.concat(pool.filter(i => i.kind === "quiz"), lecTop, bookTop);
        } else {
          filteredItems = pool.slice(0, 24);
        }
      } else {
        filteredItems = pool
          .map(it => ({ it, s: scoreMatch(it, tokens, raw) }))
          .filter(x => x.s > 0)
          .sort((a, b) => b.s - a.s)
          .slice(0, 28)
          .map(x => x.it);
      }

      if (activeIdx >= filteredItems.length) activeIdx = 0;

      countEl.textContent = raw
        ? `${filteredItems.length} match${filteredItems.length === 1 ? "" : "es"}`
        : `${pool.length} destinations · type to filter`;

      if (!filteredItems.length) {
        list.innerHTML = `<div class="cmd-empty">No matching lectures, chapters, or KB documents.</div>`;
        input.removeAttribute("aria-activedescendant");
        return;
      }

      let lastGroup = "";
      const out = [];
      filteredItems.forEach((it, idx) => {
        if (!raw && it.group !== lastGroup) {
          lastGroup = it.group;
          out.push(`<div class="cmd-ghead" role="presentation">${C.esc(it.group)}</div>`);
        }
        out.push(
          `<a class="cmd-item${idx === activeIdx ? " active" : ""}" id="cs-cmd-${idx}" data-idx="${idx}" href="${C.esc(it.href)}" tabindex="-1" role="option" aria-selected="${idx === activeIdx}">` +
          `<span class="cmd-badge">${C.esc(it.badge)}</span>` +
          `<span class="cmd-text"><span class="cmd-title">${C.esc(it.title)}${it.zhTitle ? ` · <span lang="zh-CN">${C.esc(it.zhTitle)}</span>` : ""}</span><span class="cmd-sub">${C.esc(it.sub)}</span></span>` +
          `<span class="cmd-go" aria-hidden="true">\u21B5</span>` +
          `</a>`
        );
      });
      list.innerHTML = out.join("");
      input.setAttribute("aria-activedescendant", `cs-cmd-${activeIdx}`);

      list.querySelectorAll(".cmd-item").forEach(a => {
        // Not mouseenter: that also fires when the list changes under a pointer at rest.
        a.addEventListener("mousemove", () => {
          activeIdx = Number(a.dataset.idx);
          syncActive();
        });
        a.addEventListener("click", (e) => {
          if (e.metaKey || e.ctrlKey || e.shiftKey) return;
          e.preventDefault();
          openItem(filteredItems[Number(a.dataset.idx)]);
        });
      });
    }

    function syncActive() {
      input.setAttribute("aria-activedescendant", `cs-cmd-${activeIdx}`);
      list.querySelectorAll(".cmd-item").forEach(a => {
        const isAct = Number(a.dataset.idx) === activeIdx;
        a.classList.toggle("active", isAct);
        a.setAttribute("aria-selected", isAct ? "true" : "false");
        if (isAct) a.scrollIntoView({ block: "nearest" });
      });
    }

    function openItem(item) {
      if (!item) return;
      closePalette();
      // On the page already: move within it, which keeps the rest of its address (?lang=zh)
      const currentFile = (location.pathname.split("/").pop() || "index.html").toLowerCase();
      const [targetFile, targetHash] = item.href.split("#");
      if (targetHash && targetFile.toLowerCase() === currentFile) {
        location.hash = "#" + targetHash;
        const el = document.getElementById(targetHash);
        if (el) el.scrollIntoView(); // the hash may be the same as before
        return;
      }
      location.href = item.href;
    }

    input.addEventListener("input", () => { activeIdx = 0; renderList(); });
    input.addEventListener("keydown", (e) => {
      if (e.isComposing) return;
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (filteredItems.length) { activeIdx = (activeIdx + 1) % filteredItems.length; syncActive(); }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (filteredItems.length) { activeIdx = (activeIdx - 1 + filteredItems.length) % filteredItems.length; syncActive(); }
      } else if (e.key === "Enter") {
        e.preventDefault();
        openItem(filteredItems[activeIdx]);
      }
    });

    backdrop.querySelectorAll(".cmd-filter").forEach(btn => {
      btn.onclick = () => {
        activeKind = btn.dataset.kind;
        backdrop.querySelectorAll(".cmd-filter").forEach(b => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-pressed", b === btn);
        });
        activeIdx = 0;
        renderList();
        input.focus();
      };
    });

    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closePalette();
    });
    // Tab goes round the field and the filters; the results are reached with the arrow keys.
    backdrop.addEventListener("keydown", (e) => {
      if (e.key !== "Tab") return;
      e.preventDefault();
      const stops = [input, ...backdrop.querySelectorAll(".cmd-filter")];
      stops[(stops.indexOf(document.activeElement) + (e.shiftKey ? -1 : 1) + stops.length) % stops.length].focus();
    });

    backdrop._render = renderList;
    return backdrop;
  }

  function openPalette() {
    returnFocus = document.activeElement;
    paletteItems = buildPaletteItems();
    const el = ensurePalette();
    const input = el.querySelector("#cs-cmd-input");
    input.value = "";
    activeIdx = 0;
    el.classList.add("open");
    paletteOpen = true;
    document.body.classList.add("cmd-open");
    el._render();
    requestAnimationFrame(() => input.focus());
  }

  function closePalette() {
    paletteEl.classList.remove("open");
    paletteOpen = false;
    document.body.classList.remove("cmd-open");
    returnFocus.focus({ preventScroll: true });
  }

  function wirePaletteShortcuts() {
    const trigger = document.getElementById("cmdTrigger");
    trigger.addEventListener("click", openPalette);

    // Platform-friendly shortcut badge (Ctrl+K on non-Mac)
    const isMac = /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || "");
    if (!isMac) {
      trigger.querySelector("kbd").textContent = "Ctrl K";
      trigger.setAttribute("aria-label", "Search (Ctrl K)");
    }

    document.addEventListener("keydown", (e) => {
      // Cmd+K or Ctrl+K always toggles
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (paletteOpen) closePalette();
        else openPalette();
        return;
      }
      if (paletteOpen && e.key === "Escape" && !e.isComposing) {
        e.preventDefault();
        closePalette();
        return;
      }
      // "/" opens when not focused in a form field
      if (!paletteOpen && e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey) {
        if (isField(e.target)) return;
        e.preventDefault();
        openPalette();
      }
    });
  }

  C.toast = toast;
  C.copyText = copyText;
  C.enhanceCode = enhanceCode;
  C.updateReadProgress = updateReadProgress;
  C.scrollSpy = scrollSpy;
  C.onStepKeys = onStepKeys;

  document.addEventListener("DOMContentLoaded", () => {
    mountBackToTop();
    mountReadProgress();
    wirePaletteShortcuts();
  });
})();
