/* CS336 Companion — Interactive Knowledge Base Explorer
   Features: Live Mermaid v11 rendering (with source toggle + offline fallback),
   3-column layout with right-hand On-this-page scrollspy TOC, Interactive Lecture
   Dependency Graph Explorer, Prev/Next doc navigation + [ / ] shortcuts, mobile picker. */
(function () {
  "use strict";
  const KB = window.CS336_KB;
  const C = window.CS336, esc = C.esc;

  const DOCS = C.KB_CATALOG;
  const NAV_GROUPS = [...new Set(DOCS.map(d => d.group))].map(g => ({ label: g.replace(/^KB /, ""), items: DOCS.filter(d => d.group === g) }));

  function labelFor(path) {
    const hit = DOCS.find(d => d.path === path);
    return hit ? hit.label : KB.docs[path].title;
  }

  const docHref = (path, sec) => `kb.html#doc=${encodeURIComponent(path)}` + (sec ? `&sec=${encodeURIComponent(sec)}` : "");

  // GitHub's rule for heading anchors, so the same links work there. Runs of hyphens count as one.
  function slugOf(heading) {
    const plain = heading.replace(/\[([^\]]+)\]\([^)]*\)/g, "$1").toLowerCase();
    return plain.replace(/[^\p{L}\p{N}_ -]/gu, "").replace(/[ -]+/g, "-");
  }

  function resolveRel(basePath, target) {
    const stack = basePath.split("/").slice(0, -1);
    for (const p of target.split("/")) {
      if (!p || p === ".") continue;
      if (p === "..") stack.pop();
      else stack.push(p);
    }
    return stack.join("/");
  }

  function inlineMd(text, currentPath) {
    const tokens = [];
    const stash = (html) => {
      const id = "\x00T" + tokens.length + "\x00";
      tokens.push(html);
      return id;
    };

    let s = text;
    s = s.replace(/\$\$([^$]+)\$\$/g, (_, m) => stash("\\[" + esc(m) + "\\]"));
    s = s.replace(/`([^`]+)`/g, (_, c) => stash("<code>" + esc(c) + "</code>"));
    // A closing "$" followed by a digit is a price ("$3-$4"), not math.
    s = s.replace(/\$([^\s$][^$]*?[^\s$]|[^\s$])\$(?!\d)/g, (_, m) => stash("\\(" + esc(m) + "\\)"));

    s = esc(s);

    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
      const trimmed = url.trim().split(/\s+/)[0];
      if (/^https?:\/\//i.test(trimmed)) {
        return `<a href="${trimmed}" target="_blank" rel="noopener">${label}</a>`;
      }
      const [filePart, anchor] = trimmed.split("#");
      const rel = filePart ? resolveRel(currentPath, filePart) : currentPath;
      const sec = anchor && anchor.replace(/-+/g, "-");
      if (KB.docs[rel]) return `<a href="${docHref(rel, sec)}"${filePart ? "" : ` data-sec="${sec}"`}>${label}</a>`;
      if (rel === "graph.json" || rel === "index.json") {
        return `<a href="kb/${rel}" target="_blank" rel="noopener">${label}</a>`;
      }
      return `<span class="kb-deadref" title="${trimmed}">${label}</span>`;
    });

    s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

    return s.replace(/\x00T(\d+)\x00/g, (_, i) => tokens[Number(i)]);
  }

  // List items render their own lines through here too, sharing slugCounts so heading ids stay unique.
  function renderMarkdown(lines, currentPath, slugCounts) {
    const ITEM = /^(\s*)([-*]|\d+\.)\s+/;
    const indentOf = line => line.search(/\S/); // -1 for a blank line

    function isTableSep(line) {
      return /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line.trim());
    }
    function splitRow(line) {
      let t = line.trim();
      if (t.startsWith("|")) t = t.slice(1);
      if (t.endsWith("|") && !t.endsWith("\\|")) t = t.slice(0, -1);
      return t.split(/(?<!\\)\|/).map(c => c.replace(/\\\|/g, "|").trim());
    }
    function uniqueSlug(txt) {
      const base = slugOf(txt), n = slugCounts[base] = (slugCounts[base] || 0) + 1;
      return n > 1 ? `${base}-${n - 1}` : base;
    }

    // The lines of the list item at `from`: its own text, then everything indented further than its marker.
    function itemLines(lines, from) {
      const [marker, indent] = lines[from].match(ITEM);
      let to = from + 1, last = from;
      while (to < lines.length && (indentOf(lines[to]) < 0 || indentOf(lines[to]) > indent.length)) {
        if (indentOf(lines[to]) >= 0) last = to;
        to++;
      }
      const rest = lines.slice(from + 1, last + 1);
      const dent = Math.min(...rest.map(indentOf).filter(n => n >= 0));
      return [lines[from].slice(marker.length), ...rest.map(l => l.slice(dent))];
    }

    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];

      if (!line.trim()) { i++; continue; }

      const fence = line.match(/^```([a-zA-Z0-9_-]*)/);
      if (fence) {
        const lang = (fence[1] || "text").toLowerCase();
        i++;
        const buf = [];
        while (i < lines.length && !lines[i].startsWith("```")) {
          buf.push(lines[i]);
          i++;
        }
        i++;
        if (lang === "mermaid") {
          out.push(
            `<div class="kb-mermaid-card">` +
            `<div class="kb-mermaid-hdr">` +
              `<span class="kb-m-label">Diagram</span>` +
              `<div class="kb-m-actions">` +
                `<span class="chip kb-m-status">Source</span>` +
                `<button type="button" class="code-copy kb-m-toggle" hidden>View source</button>` +
                `<button type="button" class="code-copy kb-m-copy">Copy</button>` +
              `</div>` +
            `</div>` +
            `<div class="kb-mermaid-stage" hidden></div>` +
            `<pre class="kb-mermaid-src">${esc(buf.join("\n"))}</pre>` +
            `</div>`
          );
        } else {
          out.push(`<div class="b-code"><div class="lang">${esc(lang)}</div><pre>${esc(buf.join("\n"))}</pre></div>`);
        }
        continue;
      }

      if (line.trim() === "$$") {
        i++;
        const buf = [];
        while (i < lines.length && lines[i].trim() !== "$$") {
          buf.push(lines[i]);
          i++;
        }
        i++;
        out.push(`<div class="b-math">\\[${esc(buf.join("\n"))}\\]</div>`);
        continue;
      }

      if (/^---+$/.test(line.trim())) {
        out.push(`<hr class="kb-hr" />`);
        i++;
        continue;
      }

      const h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h) {
        const lvl = h[1].length;
        const txt = h[2].trim();
        const slug = uniqueSlug(txt);
        out.push(`<h${lvl} id="${slug}" class="kb-h${lvl}">${inlineMd(txt, currentPath)}</h${lvl}>`);
        i++;
        continue;
      }

      if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const head = splitRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes("|") && lines[i].trim() !== "") {
          rows.push(splitRow(lines[i]));
          i++;
        }
        out.push(
          `<div class="b-table"><table><thead><tr>${head.map(c => `<th>${inlineMd(c, currentPath)}</th>`).join("")}</tr></thead>` +
          `<tbody>${rows.map(r => `<tr>${r.map(c => `<td>${inlineMd(c, currentPath)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
        );
        continue;
      }

      if (line.startsWith(">")) {
        const buf = [];
        while (i < lines.length && lines[i].startsWith(">")) {
          buf.push(lines[i].replace(/^>\s?/, ""));
          i++;
        }
        let html = "", inList = false;
        buf.forEach((l, k) => {
          const item = /^[-*]\s+/.test(l);
          if (item !== inList) html += item ? '<ul class="b-ul">' : "</ul>";
          else if (k && !item) html += "<br/>";
          html += item ? `<li class="b-li">${inlineMd(l.replace(/^[-*]\s+/, ""), currentPath)}</li>` : inlineMd(l, currentPath);
          inList = item;
        });
        out.push(`<blockquote class="b-quote">${html}${inList ? "</ul>" : ""}</blockquote>`);
        continue;
      }

      const item = line.match(ITEM);
      if (item) {
        const indent = item[1].length, ordered = /\d/.test(item[2]);
        const items = [];
        while (i < lines.length) {
          const m = lines[i].match(ITEM);
          if (!m || m[1].length !== indent || /\d/.test(m[2]) !== ordered) break;
          const body = itemLines(lines, i);
          items.push(renderMarkdown(body, currentPath, slugCounts).replace(/^<p class="b-p">([^]*?)<\/p>/, (_, text) => text));
          i += body.length;
          while (i + 1 < lines.length && !lines[i].trim()) i++;
        }
        const lis = items.map(it => `<li class="b-li">${it}</li>`).join(""), first = parseInt(item[2], 10);
        out.push(ordered ? `<ol class="b-ol"${first > 1 ? ` start="${first}"` : ""}>${lis}</ol>` : `<ul class="b-ul">${lis}</ul>`);
        continue;
      }

      const pbuf = [line];
      i++;
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        !/^(#{1,4}\s|```|\$\$|---+$|>|\s*[-*]\s+|\s*\d+\.\s+)/.test(lines[i]) &&
        !(lines[i].includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1]))
      ) {
        pbuf.push(lines[i]);
        i++;
      }
      out.push(`<p class="b-p">${inlineMd(pbuf.join(" "), currentPath)}</p>`);
    }

    return out.join("\n");
  }

  // ---- Live Mermaid v11 Vector Rendering ----
  let mermaidRunToken = 0;

  // Diagram colours come from the page's own tokens, so they follow the theme.
  function initMermaid() {
    const css = getComputedStyle(document.documentElement);
    const v = name => css.getPropertyValue(name).trim();
    try {
      window.mermaid.initialize({
        startOnLoad: false,
        theme: "base",
        darkMode: document.documentElement.dataset.theme === "dark",
        securityLevel: "loose",
        fontFamily: "Inter, sans-serif",
        flowchart: { curve: "basis", padding: 14, nodeSpacing: 34, rankSpacing: 42, useMaxWidth: true },
        themeVariables: {
          background: v("--bg"),
          primaryColor: v("--surface"),
          primaryTextColor: v("--ink"),
          primaryBorderColor: v("--rule-strong"),
          secondaryColor: v("--surface"),
          secondaryTextColor: v("--ink-2"),
          secondaryBorderColor: v("--rule-strong"),
          tertiaryColor: v("--bg"),
          tertiaryTextColor: v("--ink-2"),
          tertiaryBorderColor: v("--rule"),
          lineColor: v("--faint"),
          textColor: v("--ink"),
          mainBkg: v("--surface"),
          nodeBorder: v("--rule-strong"),
          clusterBkg: v("--bg"),
          clusterBorder: v("--rule"),
          titleColor: v("--muted"),
          edgeLabelBackground: v("--bg"),
          fontSize: "13px",
        },
      });
    } catch (e) {}
  }

  // About 3 MB, so only a page with a diagram fetches it. Resolves to null when it can't be loaded.
  let mermaidLoad = null;
  function loadMermaid() {
    return mermaidLoad = mermaidLoad || new Promise(resolve => {
      const tag = document.createElement("script");
      tag.src = "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js";
      tag.onload = () => resolve(window.mermaid);
      tag.onerror = () => { mermaidLoad = null; resolve(null); };
      document.head.append(tag);
    });
  }

  async function renderMermaidBlocks(root) {
    const cards = Array.from(root.querySelectorAll(".kb-mermaid-card"));
    if (!cards.length) return;

    // Always wire Copy button immediately (works even offline)
    cards.forEach(card => {
      const pre = card.querySelector(".kb-mermaid-src");
      const copyBtn = card.querySelector(".kb-m-copy");
      copyBtn.onclick = async () => {
        const ok = await C.copyText(pre.textContent);
        copyBtn.textContent = ok ? "Copied" : "Failed";
        C.toast(ok ? "Mermaid source copied" : "Copy failed");
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1300);
      };
    });

    const token = ++mermaidRunToken;
    const m = await loadMermaid();
    if (!m || token !== mermaidRunToken) return;
    // Mermaid sizes boxes from measured text, so the font has to be there first.
    await document.fonts.load("13px Inter").catch(() => {});
    if (token !== mermaidRunToken) return;
    initMermaid();

    for (let idx = 0; idx < cards.length; idx++) {
      if (token !== mermaidRunToken) return;
      const card = cards[idx];
      const pre = card.querySelector(".kb-mermaid-src");
      const stage = card.querySelector(".kb-mermaid-stage");
      const toggleBtn = card.querySelector(".kb-m-toggle");
      const statusChip = card.querySelector(".kb-m-status");

      const src = pre.textContent.trim();
      const uid = `cs336-m-${token}-${idx}`;
      try {
        const { svg } = await m.render(uid, src);
        if (token !== mermaidRunToken) return;
        stage.innerHTML = svg;
        stage.hidden = false;
        pre.hidden = true;
        statusChip.hidden = true;
        toggleBtn.hidden = false;
        toggleBtn.textContent = "View source";
        toggleBtn.onclick = () => {
          const showingSrc = !pre.hidden;
          pre.hidden = showingSrc;
          stage.hidden = !showingSrc;
          toggleBtn.textContent = showingSrc ? "View source" : "View diagram";
        };
      } catch (err) {
        // Graceful fallback: keep formatted <pre> visible and clean up any stray error node
        const stray = document.getElementById("d" + uid);
        if (stray) stray.remove();
        stage.hidden = true;
        pre.hidden = false;
      }
    }
  }

  // ---- Interactive Lecture Dependency Graph Explorer ----
  const UNIT_LABEL = {
    "Basics": "Unit 1 · Basics", "Systems": "Unit 2 · Systems", "Scaling laws": "Unit 3 · Scaling Laws",
    "Data": "Unit 4 · Eval & Data", "Alignment": "Unit 5 · Alignment", "Guest": "Frontier · Guest",
  };
  const LECTURES = C.CATALOG.filter(c => C.lectureMeta(c.id)).map(c => {
    const { kb, prereqs, next } = C.lectureMeta(c.id), node = KB.graph.nodes.find(n => n.path === kb);
    return { id: c.id, code: C.lecCode(c.id), title: c.title, unit: c.unit, kbPath: kb, prereqs, next, inDeg: node.in_degree, outDeg: node.out_degree };
  });
  const lectureById = id => LECTURES.find(l => l.id === id);

  function renderGraphExplorerHtml() {
    const cols = C.UNITS.map(u => {
      const cards = LECTURES.filter(l => l.unit === u).map(l =>
        `<a class="gx-node" data-gx-id="${l.id}" href="${docHref(l.kbPath)}">` +
          `<div class="gx-nhead"><span class="gx-code">${l.code}</span><span class="gx-deg" title="Builds on / leads to">${l.prereqs.length}\u2192${l.next.length}</span></div>` +
          `<div class="gx-ntitle">${esc(l.title)}</div>` +
        `</a>`
      ).join("");
      return `<div class="gx-col" data-gx-col="${u}"><div class="gx-col-hdr"><span class="unit-dot ${C.UNIT_CLASS[u]}"></span>${esc(UNIT_LABEL[u])}</div><div class="gx-nodes">${cards}</div></div>`;
    }).join("");

    return `
      <section class="gx-panel" id="kbGraphExplorer" aria-label="Interactive Lecture Dependency Explorer">
        <div class="gx-top">
          <h2 class="gx-title">Which lectures depend on which</h2>
          <div class="gx-legend">
            <span class="gx-leg"><i class="dot"></i>Selected</span>
            <span class="gx-leg"><i class="dot prereq"></i>Builds on</span>
            <span class="gx-leg"><i class="dot next"></i>Leads to</span>
          </div>
        </div>
        <div class="gx-filters" role="group" aria-label="Filter by unit">
          ${["All"].concat(C.UNITS).map((u, i) => `<button type="button" class="unit-tab${i ? "" : " active"}" data-gx-filter="${u}" aria-pressed="${!i}">${u}</button>`).join("")}
        </div>
        <div class="gx-grid">${cols}</div>
        <div class="gx-status" id="gxStatus" role="status">Point at a lecture to see what it builds on (blue) and what it leads to (green). Click to open its notes.</div>
      </section>`;
  }

  function wireGraphExplorer(root) {
    const panel = root.querySelector("#kbGraphExplorer");
    if (!panel) return;
    const nodes = Array.from(panel.querySelectorAll(".gx-node"));
    const cols = Array.from(panel.querySelectorAll(".gx-col"));
    const status = panel.querySelector("#gxStatus");
    const defaultMsg = status.textContent;

    function highlight(id) {
      const lec = lectureById(id);
      const preSet = new Set(lec.prereqs);
      const nextSet = new Set(lec.next);
      panel.classList.add("has-focus");
      nodes.forEach(n => {
        const nid = Number(n.dataset.gxId);
        n.classList.toggle("is-self", nid === id);
        n.classList.toggle("is-prereq", preSet.has(nid));
        n.classList.toggle("is-next", nextSet.has(nid));
        n.classList.toggle("is-dim", nid !== id && !preSet.has(nid) && !nextSet.has(nid));
      });
      const fmt = arr => arr.length ? arr.map(C.lecCode).join(", ") : "None";
      status.innerHTML =
        `<strong>${lec.code} \u00b7 ${esc(lec.title)}</strong>` +
        `<span class="gx-st-pre">Builds on (${lec.prereqs.length}): ${fmt(lec.prereqs)}</span>` +
        `<span class="gx-st-next">Leads to (${lec.next.length}): ${fmt(lec.next)}</span>` +
        `<span>Notes linked from ${lec.inDeg} pages, linking to ${lec.outDeg}</span>`;
    }

    function clearHighlight() {
      panel.classList.remove("has-focus");
      nodes.forEach(n => n.classList.remove("is-self", "is-prereq", "is-next", "is-dim"));
      status.textContent = defaultMsg;
    }

    nodes.forEach(n => {
      const id = Number(n.dataset.gxId);
      n.addEventListener("mouseenter", () => highlight(id));
      n.addEventListener("focus", () => highlight(id));
      n.addEventListener("mouseleave", clearHighlight);
      n.addEventListener("blur", clearHighlight);
    });

    panel.querySelectorAll("[data-gx-filter]").forEach(btn => {
      btn.onclick = () => {
        const unit = btn.dataset.gxFilter;
        panel.querySelectorAll("[data-gx-filter]").forEach(b => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-pressed", b === btn);
        });
        cols.forEach(c => { c.hidden = unit !== "All" && c.dataset.gxCol !== unit; });
        clearHighlight();
      };
    });
  }

  // ---- Connected Knowledge Graph Card (bottom of every KB page) ----
  function renderConnectedGraph(activePath, lecId) {
    const edges = KB.graph.edges;
    const incoming = edges.filter(e => e.target === activePath).map(e => e.source);
    const outgoing = edges.filter(e => e.source === activePath).map(e => e.target);

    const pills = (arr) => arr.length
      ? arr.map(p => `<a class="kb-pill" href="${docHref(p)}">${esc(labelFor(p))}</a>`).join("")
      : `<span class="kb-muted">None</span>`;

    // For lecture docs, lead with the prerequisite and downstream lectures
    let depStrip = "";
    const lec = lectureById(lecId);
    if (lec) {
      const depPills = (ids, cls) => ids.length
        ? ids.map(lectureById).map(l => `<a class="kb-pill ${cls}" href="${docHref(l.kbPath)}">${l.code} \u00b7 ${esc(l.title)}</a>`).join("")
        : `<span class="kb-muted">${cls === "prereq" ? "Entry lecture" : "Capstone / frontier"}</span>`;
      depStrip = `
        <div class="kb-gb-grid kb-gb-deps">
          <div>
            <div class="kb-gb-lbl prereq">Builds on (${lec.prereqs.length})</div>
            <div class="kb-pills">${depPills(lec.prereqs, "prereq")}</div>
          </div>
          <div>
            <div class="kb-gb-lbl next">Leads to (${lec.next.length})</div>
            <div class="kb-pills">${depPills(lec.next, "next")}</div>
          </div>
        </div>`;
    }

    return `
      <div class="kb-graph-box">
        <div class="kb-gb-head">
          <h3>Related pages</h3>
          <div class="kb-gb-links">
            ${activePath !== "dependency-graph.md" ? `<a class="chip" href="kb.html#doc=dependency-graph.md">Dependency map</a>` : ""}
          </div>
        </div>
        ${depStrip}
        <div class="kb-gb-grid">
          <div>
            <div class="kb-gb-lbl">Linked from (${incoming.length})</div>
            <div class="kb-pills">${pills(incoming)}</div>
          </div>
          <div>
            <div class="kb-gb-lbl">Links to (${outgoing.length})</div>
            <div class="kb-pills">${pills(outgoing)}</div>
          </div>
        </div>
      </div>`;
  }

  // ---- Prev / Next KB Doc Navigation ----
  function renderPrevNext(activePath) {
    const idx = DOCS.findIndex(d => d.path === activePath);
    const link = (d, cls, dir) => d
      ? `<a class="${cls}" href="${docHref(d.path)}"><div class="dir">${dir}</div><div class="ttl">${esc(d.label)}</div></a>`
      : `<span></span>`;
    return `
      <div class="lecnav-wrap">
        <div class="lecnav">${link(DOCS[idx - 1], "prev", "Previous")}${link(DOCS[idx + 1], "next", "Next")}</div>
        <div class="navhint"><kbd>[</kbd> and <kbd>]</kbd> move between pages.</div>
      </div>`;
  }

  function stepDoc(delta) {
    const target = DOCS[DOCS.findIndex(d => d.path === currentDoc()) + delta];
    if (target) location.href = docHref(target.path);
  }

  // ---- Right-hand "On this page" Mini-TOC with Scrollspy ----
  let tocObserver = null;

  function renderMiniToc(view) {
    const tocEl = document.getElementById("kbToc");
    if (tocObserver) { tocObserver.disconnect(); tocObserver = null; }

    const headings = Array.from(view.querySelectorAll(".kb-article h2.kb-h2, .kb-article h3.kb-h3"));
    if (!headings.length) {
      tocEl.innerHTML = "";
      return;
    }

    const linksHtml = headings.map(h => {
      const isH3 = h.tagName === "H3";
      const plain = h.cloneNode(true);
      plain.querySelectorAll(".katex-mathml").forEach(m => m.remove()); // KaTeX repeats its source here
      const txt = plain.textContent.trim();
      return `<a class="kb-toc-link${isH3 ? " is-h3" : ""}" href="${docHref(currentDoc(), h.id)}" data-sec="${h.id}">${esc(txt)}</a>`;
    }).join("");

    tocEl.innerHTML = `
      <div class="kb-toc-inner">
        <div class="tlabel">On this page</div>
        <nav aria-label="On this page">${linksHtml}</nav>
      </div>`;

    const links = Array.from(tocEl.querySelectorAll(".kb-toc-link"));
    links[0].classList.add("active");
    // The last headings never reach the top of the window, so a click marks its link itself.
    links.forEach(a => a.addEventListener("click", () => links.forEach(x => x.classList.toggle("active", x === a))));
    tocObserver = C.scrollSpy(links, a => a.dataset.sec);
  }

  // ---- Sidebar & Mobile Picker ----
  function renderSidebar(activePath) {
    const q = document.getElementById("kbSearch").value.trim().toLowerCase();
    const nav = document.getElementById("kbNav");
    const html = NAV_GROUPS.map(g => {
      const items = g.items.filter(it => {
        if (!q) return true;
        return it.label.toLowerCase().includes(q)
          || it.path.toLowerCase().includes(q)
          || KB.docs[it.path].md.toLowerCase().includes(q);
      });
      if (!items.length) return "";
      const links = items.map(it =>
        `<a class="kb-link${it.path === activePath ? " active" : ""}"${it.path === activePath ? ` aria-current="page"` : ""} href="${docHref(it.path)}">${esc(it.label)}</a>`
      ).join("");
      return `<div class="kb-group"><div class="kb-glabel">${esc(g.label)}</div>${links}</div>`;
    }).join("");
    nav.innerHTML = html || `<div class="kb-empty">No matching KB documents.</div>`;
  }

  function syncMobilePicker(activePath) {
    const sel = document.getElementById("kbMobileSelect");
    if (!sel.options.length) {
      sel.innerHTML = NAV_GROUPS.map(g =>
        `<optgroup label="${esc(g.label)}">` +
        g.items.map(it => `<option value="${esc(it.path)}">${esc(it.label)}</option>`).join("") +
        `</optgroup>`
      ).join("");
      sel.addEventListener("change", () => { location.href = docHref(sel.value); });
    }
    sel.value = activePath;
  }

  // Notes renamed when the site moved to the 2026 schedule; old links still open them.
  const RENAMED = {
    "lectures/04-mixture-of-experts.md": "lectures/04-attention-alternatives-moe.md",
    "lectures/07-parallelism-basics.md": "lectures/08-parallelism-at-scale.md",
    "lectures/08-parallelism-implementation.md": "lectures/07-parallelism-in-code.md",
    "lectures/17-alignment-policy-gradients.md": "lectures/20-policy-gradients-2025.md",
    "lectures/19-guest-qwen-llama-status.md": "lectures/19-guests-without-recordings.md",
  };

  function currentHashParams() {
    const decode = s => { try { return decodeURIComponent(s); } catch (e) { return s; } }; // throws on a cut-off "%E0"
    const hash = location.hash.replace(/^#/, "");
    const docM = hash.match(/(?:^|&)doc=([^&]+)/);
    const secM = hash.match(/(?:^|&)sec=([^&]+)/);
    const asked = docM ? decode(docM[1]) : "big-picture.md", p = RENAMED[asked] || asked;
    return {
      path: KB.docs[p] ? p : "big-picture.md",
      sec: secM ? decode(secM[1]) : null,
    };
  }

  function currentDoc() { return currentHashParams().path; }

  function renderDoc() {
    const { path, sec } = currentHashParams();
    renderSidebar(path);
    syncMobilePicker(path);

    // Close mobile sidebar drawer on navigation
    const side = document.getElementById("kbSide");
    const toggle = document.getElementById("kbMobileToggle");
    side.classList.remove("mobile-open");
    toggle.setAttribute("aria-expanded", "false");

    const view = document.getElementById("kbView");
    document.title = `${labelFor(path)} · Knowledge Base · CS336 Companion`;

    const lecMatch = path.match(/^lectures\/(\d{2})-/);
    const lecId = lecMatch ? parseInt(lecMatch[1], 10) : null;
    const quizBtn = lecId && C.catalogEntry(lecId).type !== "guest"
      ? `<a class="btn primary" href="lecture.html?id=${lecId}">Guide and quiz</a>`
      : "";
    const essayBtn = lecId && C.lectureMeta(lecId)
      ? `<a class="btn" href="book.html#l-${lecId}">Essay</a>`
      : "";

    let bodyHtml = renderMarkdown(KB.docs[path].md.split("\n"), path, {});
    if (path === "dependency-graph.md") bodyHtml = bodyHtml.replace("</h1>", tag => tag + renderGraphExplorerHtml());

    view.innerHTML = `
      <div class="kb-topbar">
        <div class="kb-crumb">
          <a href="kb.html#doc=big-picture.md">KB</a> <span>/</span> <span>${esc(path)}</span>
        </div>
        <div class="kb-actions">
          ${quizBtn}
          ${essayBtn}
          <a class="btn" href="kb/${esc(path)}" target="_blank" rel="noopener">Raw .md</a>
        </div>
      </div>
      <article class="kb-article">${bodyHtml}</article>
      ${renderConnectedGraph(path, lecId)}
      ${renderPrevNext(path)}
    `;

    C.renderMath(view);
    C.enhanceCode(view);
    wireGraphExplorer(view);
    renderMiniToc(view);
    renderMermaidBlocks(view);

    const target = sec && document.getElementById(sec);
    if (target) target.scrollIntoView({ behavior: "instant" });
    else window.scrollTo({ top: 0, behavior: "instant" });
    C.updateReadProgress();
  }

  document.addEventListener("DOMContentLoaded", () => {
    const search = document.getElementById("kbSearch");
    search.addEventListener("input", () => renderSidebar(currentDoc()));

    const mobileToggle = document.getElementById("kbMobileToggle");
    const side = document.getElementById("kbSide");
    mobileToggle.addEventListener("click", () => {
      const open = side.classList.toggle("mobile-open");
      mobileToggle.setAttribute("aria-expanded", open);
      if (open) search.focus();
    });

    // A link within the page scrolls and leaves the address alone, so Back returns to the last document.
    document.getElementById("kbRoot").addEventListener("click", (e) => {
      const a = e.target.closest("a[data-sec]"), target = a && document.getElementById(a.dataset.sec);
      if (!target || e.metaKey || e.ctrlKey || e.shiftKey) return;
      e.preventDefault();
      target.scrollIntoView();
    });

    C.onStepKeys(stepDoc);
    document.addEventListener("cs-theme", () => renderMermaidBlocks(document.getElementById("kbView")));
    window.addEventListener("hashchange", () => {
      renderDoc();
      // The link just followed may have been redrawn; carry on from the document, not the top of the page.
      if (document.activeElement === document.body) document.getElementById("kbView").focus({ preventScroll: true });
    });
    renderDoc();
  });
})();
