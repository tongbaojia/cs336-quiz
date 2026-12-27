/* CS336 Companion — Interactive Knowledge Base Explorer
   Features: Live Mermaid v11 rendering (with source toggle + offline fallback),
   3-column layout with right-hand On-this-page scrollspy TOC, Interactive Lecture
   Dependency Graph Explorer, Prev/Next doc navigation + [ / ] shortcuts, mobile picker. */
(function () {
  "use strict";
  const KB = window.CS336_KB || { docs: {}, graph: { nodes: [], edges: [] }, meta: {} };
  const C = window.CS336;

  const NAV_GROUPS = [
    {
      label: "Overview & Maps",
      items: [
        { path: "big-picture.md", label: "Big Picture" },
        { path: "dependency-graph.md", label: "Dependency Graph" },
        { path: "concepts.md", label: "Concepts A\u2013Z" },
        { path: "formulas.md", label: "Formulas & Constants" },
        { path: "assignments.md", label: "Assignments 1\u20135" },
        { path: "editions-2025-vs-2026.md", label: "2025 vs 2026 Delta" },
        { path: "README.md", label: "KB README" },
      ],
    },
    {
      label: "Unit Syntheses",
      items: [
        { path: "units/01-basics.md", label: "Unit 1 \u00b7 Basics" },
        { path: "units/02-systems.md", label: "Unit 2 \u00b7 Systems" },
        { path: "units/03-scaling-laws.md", label: "Unit 3 \u00b7 Scaling Laws" },
        { path: "units/04-data.md", label: "Unit 4 \u00b7 Eval & Data" },
        { path: "units/05-alignment.md", label: "Unit 5 \u00b7 Alignment" },
      ],
    },
    {
      label: "Lectures",
      items: [
        { path: "lectures/01-overview-tokenization.md", label: "L01 \u00b7 Overview & Tokenization" },
        { path: "lectures/02-pytorch-resource-accounting.md", label: "L02 \u00b7 PyTorch & Resource Acct." },
        { path: "lectures/03-architectures-hyperparameters.md", label: "L03 \u00b7 Architectures & HPs" },
        { path: "lectures/04-attention-alternatives-moe.md", label: "L04 \u00b7 Attention Alternatives & MoE" },
        { path: "lectures/05-gpus.md", label: "L05 \u00b7 GPUs & TPUs" },
        { path: "lectures/06-kernels-triton.md", label: "L06 \u00b7 Kernels & Triton" },
        { path: "lectures/07-parallelism-in-code.md", label: "L07 \u00b7 Parallelism in Code" },
        { path: "lectures/08-parallelism-at-scale.md", label: "L08 \u00b7 Parallelism at Scale" },
        { path: "lectures/09-scaling-laws-basics.md", label: "L09 \u00b7 Scaling Laws Basics" },
        { path: "lectures/10-inference.md", label: "L10 \u00b7 Inference" },
        { path: "lectures/11-scaling-laws-details.md", label: "L11 \u00b7 Scaling Laws Details" },
        { path: "lectures/12-evaluation.md", label: "L12 \u00b7 Evaluation" },
        { path: "lectures/13-data-curation.md", label: "L13 \u00b7 Data I \u2014 Sources" },
        { path: "lectures/14-data-processing.md", label: "L14 \u00b7 Data II \u2014 Filtering" },
        { path: "lectures/15-alignment-sft-rlhf.md", label: "L15 \u00b7 SFT & RLHF" },
        { path: "lectures/16-alignment-rlvr.md", label: "L16 \u00b7 RLVR & Reasoning" },
        { path: "lectures/17-multimodal.md", label: "L17 \u00b7 Multimodal Models" },
        { path: "lectures/20-policy-gradients-2025.md", label: "Extra \u00b7 Policy Gradients" },
        { path: "lectures/18-guest-dan-fu-inference-2026.md", label: "L18 \u00b7 Guest: Dan Fu" },
        { path: "lectures/19-guests-without-recordings.md", label: "Guests Without Recordings" },
      ],
    },
  ];

  const FLAT_DOCS = [];
  NAV_GROUPS.forEach(g => g.items.forEach(it => FLAT_DOCS.push({ path: it.path, label: it.label, group: g.label })));

  function labelFor(path) {
    const hit = FLAT_DOCS.find(i => i.path === path);
    if (hit) return hit.label;
    return (KB.docs[path] && KB.docs[path].title) || path;
  }

  function resolveRel(basePath, target) {
    if (!target || /^(https?:|mailto:|#)/i.test(target)) return null;
    const clean = target.split("#")[0];
    if (!clean) return null;
    const baseParts = basePath.split("/");
    baseParts.pop();
    const parts = baseParts.concat(clean.split("/"));
    const stack = [];
    for (const p of parts) {
      if (!p || p === ".") continue;
      if (p === "..") stack.pop();
      else stack.push(p);
    }
    return stack.join("/");
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function inlineMd(text, currentPath) {
    const tokens = [];
    const stash = (html) => {
      const id = "\x00T" + tokens.length + "\x00";
      tokens.push(html);
      return id;
    };

    let s = String(text);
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
      if (trimmed.startsWith("#")) {
        return `<a href="${trimmed}" class="kb-inpage-anchor" data-anchor-target="${esc(trimmed.slice(1))}">${label}</a>`;
      }
      const [filePart, anchorPart] = trimmed.split("#");
      const rel = resolveRel(currentPath, filePart);
      if (rel && KB.docs[rel]) {
        const href = `kb.html#doc=${encodeURIComponent(rel)}` + (anchorPart ? `&sec=${encodeURIComponent(anchorPart.replace(/-+/g, "-"))}` : "");
        return `<a href="${href}" class="kb-xref">${label}</a>`;
      }
      if (rel === "graph.json" || rel === "index.json") {
        return `<a href="kb/${rel}" target="_blank" rel="noopener">${label}</a>`;
      }
      return `<span class="kb-deadref" title="${esc(trimmed)}">${label}</span>`;
    });

    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

    return s.replace(/\x00T(\d+)\x00/g, (_, i) => tokens[Number(i)]);
  }

  function renderMarkdown(md, currentPath) {
    const lines = String(md).replace(/\r\n/g, "\n").split("\n");
    const out = [];
    const slugCounts = {};
    let mermaidIdx = 0;
    let i = 0;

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
      let base = txt.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "sec";
      slugCounts[base] = (slugCounts[base] || 0) + 1;
      return slugCounts[base] > 1 ? `${base}-${slugCounts[base]}` : base;
    }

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
          const mid = ++mermaidIdx;
          out.push(
            `<div class="kb-mermaid-card" data-mermaid-idx="${mid}">` +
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

      if (/^\s*[-*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*[-*]\s+/, ""));
          i++;
          while (i < lines.length && /^\s{2,}\S/.test(lines[i]) && !/^\s*[-*]\s+/.test(lines[i])) {
            items[items.length - 1] += " " + lines[i].trim();
            i++;
          }
        }
        out.push(`<ul class="b-ul">${items.map(it => `<li class="b-li">${inlineMd(it, currentPath)}</li>`).join("")}</ul>`);
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*\d+\.\s+/, ""));
          i++;
        }
        out.push(`<ol class="b-ol">${items.map(it => `<li class="b-li">${inlineMd(it, currentPath)}</li>`).join("")}</ol>`);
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

  function waitForMermaid(maxMs) {
    return new Promise(resolve => {
      if (window.mermaid) return resolve(window.mermaid);
      const start = Date.now();
      const iv = setInterval(() => {
        if (window.mermaid) { clearInterval(iv); resolve(window.mermaid); }
        else if (Date.now() - start >= maxMs) { clearInterval(iv); resolve(null); }
      }, 100);
    });
  }

  async function renderMermaidBlocks(root) {
    const cards = Array.from(root.querySelectorAll(".kb-mermaid-card"));
    if (!cards.length) return;

    // Always wire Copy button immediately (works even offline)
    cards.forEach(card => {
      const pre = card.querySelector(".kb-mermaid-src");
      const copyBtn = card.querySelector(".kb-m-copy");
      if (copyBtn && pre) {
        copyBtn.onclick = async () => {
          const ok = C.copyText ? await C.copyText(pre.textContent) : false;
          copyBtn.textContent = ok ? "Copied" : "Failed";
          if (C.toast) C.toast(ok ? "Mermaid source copied" : "Copy failed");
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1300);
        };
      }
    });

    const token = ++mermaidRunToken;
    const m = await waitForMermaid(2800);
    if (!m || token !== mermaidRunToken) return;
    // Mermaid sizes boxes from measured text, so the font has to be there first.
    if (document.fonts) await document.fonts.load("13px Inter").catch(() => {});
    if (token !== mermaidRunToken) return;
    initMermaid();

    for (let idx = 0; idx < cards.length; idx++) {
      if (token !== mermaidRunToken) return;
      const card = cards[idx];
      const pre = card.querySelector(".kb-mermaid-src");
      const stage = card.querySelector(".kb-mermaid-stage");
      const toggleBtn = card.querySelector(".kb-m-toggle");
      const statusChip = card.querySelector(".kb-m-status");
      if (!pre || !stage) continue;

      const src = pre.textContent.trim();
      const uid = `cs336-m-${token}-${idx}`;
      try {
        const result = await m.render(uid, src);
        if (token !== mermaidRunToken) return;
        const svg = typeof result === "string" ? result : (result && result.svg);
        if (!svg) continue;
        stage.innerHTML = svg;
        stage.hidden = false;
        pre.hidden = true;
        card.classList.add("is-rendered");
        if (statusChip) statusChip.hidden = true;
        if (toggleBtn) {
          toggleBtn.hidden = false;
          toggleBtn.textContent = "View source";
          toggleBtn.onclick = () => {
            const showingSrc = !pre.hidden;
            pre.hidden = showingSrc;
            stage.hidden = !showingSrc;
            toggleBtn.textContent = showingSrc ? "View source" : "View diagram";
          };
        }
      } catch (err) {
        // Graceful fallback: keep formatted <pre> visible and clean up any stray error node
        const stray = document.getElementById("d" + uid);
        if (stray && stray.parentNode) stray.parentNode.removeChild(stray);
        stage.hidden = true;
        pre.hidden = false;
      }
    }
  }

  // ---- Interactive Lecture Dependency Graph Explorer (all 18 lectures) ----
  const UNIT_ORDER = [
    { key: "Basics",       label: "Unit 1 · Basics",       cls: "basics" },
    { key: "Systems",      label: "Unit 2 · Systems",      cls: "systems" },
    { key: "Scaling laws", label: "Unit 3 · Scaling Laws", cls: "scaling" },
    { key: "Data",         label: "Unit 4 · Eval & Data",  cls: "data" },
    { key: "Alignment",    label: "Unit 5 · Alignment",    cls: "alignment" },
    { key: "Guest",        label: "Frontier · Guest",cls: "guest" },
  ];

  function buildLectureGraphData() {
    const graphNodes = (KB.graph && KB.graph.nodes) || [];
    const byPath = {};
    graphNodes.forEach(n => { byPath[n.path] = n; });

    const lectures = (C.CATALOG || []).filter(c => C.lectureMeta(c.id)).map(c => {
      const meta = (C.lectureMeta && C.lectureMeta(c.id)) || {};
      const kbPath = meta.kb || (c.kbHref ? decodeURIComponent(c.kbHref.replace(/^kb\.html#doc=/, "")) : "");
      const gnode = byPath[kbPath] || {};
      return {
        id: c.id,
        code: C.lecCode(c.id),
        title: c.title,
        unit: c.unit,
        unitCls: (C.UNIT_CLASS && C.UNIT_CLASS[c.unit]) || "guest",
        kbPath,
        prereqs: Array.isArray(meta.prereqs) ? meta.prereqs.slice() : [],
        next: Array.isArray(meta.next) ? meta.next.slice() : [],
        inDeg: gnode.in_degree || 0,
        outDeg: gnode.out_degree || 0,
      };
    });

    // Ensure symmetric prereq <-> next consistency across all lectures
    const byId = {};
    lectures.forEach(l => { byId[l.id] = l; });
    lectures.forEach(l => {
      l.prereqs.forEach(pid => {
        if (byId[pid] && !byId[pid].next.includes(l.id)) byId[pid].next.push(l.id);
      });
      l.next.forEach(nid => {
        if (byId[nid] && !byId[nid].prereqs.includes(l.id)) byId[nid].prereqs.push(l.id);
      });
    });
    lectures.forEach(l => {
      l.prereqs.sort((a, b) => a - b);
      l.next.sort((a, b) => a - b);
    });
    return { lectures, byId };
  }

  function renderGraphExplorerHtml() {
    const { lectures } = buildLectureGraphData();
    const filters = [{ key: "All", label: "All" }].concat(
      UNIT_ORDER.map(u => ({ key: u.key, label: u.key }))
    );

    const cols = UNIT_ORDER.map(u => {
      const items = lectures.filter(l => l.unit === u.key);
      if (!items.length) return "";
      const cards = items.map(l =>
        `<a class="gx-node unit-${l.unitCls}" data-gx-id="${l.id}" data-gx-unit="${esc(l.unit)}" href="kb.html#doc=${encodeURIComponent(l.kbPath)}">` +
          `<div class="gx-nhead"><span class="gx-code">${l.code}</span><span class="gx-deg" title="Builds on / leads to">${l.prereqs.length}\u2192${l.next.length}</span></div>` +
          `<div class="gx-ntitle">${esc(l.title)}</div>` +
        `</a>`
      ).join("");
      return `<div class="gx-col" data-gx-col="${esc(u.key)}"><div class="gx-col-hdr"><span class="unit-dot ${u.cls}"></span>${esc(u.label)}</div><div class="gx-nodes">${cards}</div></div>`;
    }).join("");

    return `
      <section class="gx-panel" id="kbGraphExplorer" aria-label="Interactive Lecture Dependency Explorer">
        <div class="gx-top">
          <div>
            <h2 class="gx-title">Which lectures depend on which</h2>
          </div>
          <div class="gx-legend">
            <span class="gx-leg"><i class="dot"></i>Selected</span>
            <span class="gx-leg"><i class="dot prereq"></i>Builds on</span>
            <span class="gx-leg"><i class="dot next"></i>Leads to</span>
          </div>
        </div>
        <div class="gx-filters" role="tablist" aria-label="Filter units">
          ${filters.map((f, idx) => `<button type="button" class="unit-tab${idx === 0 ? " active" : ""}" data-gx-filter="${esc(f.key)}">${esc(f.label)}</button>`).join("")}
        </div>
        <div class="gx-grid">${cols}</div>
        <div class="gx-status" id="gxStatus">Point at a lecture to see what it builds on (blue) and what it leads to (green). Click to open its notes.</div>
      </section>`;
  }

  function wireGraphExplorer(root) {
    const panel = root.querySelector("#kbGraphExplorer");
    if (!panel) return;
    const { byId } = buildLectureGraphData();
    const nodes = Array.from(panel.querySelectorAll(".gx-node"));
    const cols = Array.from(panel.querySelectorAll(".gx-col"));
    const status = panel.querySelector("#gxStatus");
    const defaultMsg = status ? status.textContent : "";

    function highlight(id) {
      const lec = byId[id];
      if (!lec) return clearHighlight();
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
      if (status) {
        const fmt = arr => arr.length ? arr.map(C.lecCode).join(", ") : "None";
        status.innerHTML =
          `<strong>${lec.code} \u00b7 ${esc(lec.title)}</strong>` +
          `<span class="gx-st-pre">Builds on (${lec.prereqs.length}): ${fmt(lec.prereqs)}</span>` +
          `<span class="gx-st-next">Leads to (${lec.next.length}): ${fmt(lec.next)}</span>` +
          `<span class="gx-st-deg">Notes linked from ${lec.inDeg} pages, linking to ${lec.outDeg}</span>`;
      }
    }

    function clearHighlight() {
      panel.classList.remove("has-focus");
      nodes.forEach(n => n.classList.remove("is-self", "is-prereq", "is-next", "is-dim"));
      if (status) status.textContent = defaultMsg;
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
        panel.querySelectorAll("[data-gx-filter]").forEach(b => b.classList.toggle("active", b === btn));
        cols.forEach(c => {
          c.style.display = (unit === "All" || c.dataset.gxCol === unit) ? "" : "none";
        });
        clearHighlight();
      };
    });
  }

  // ---- Connected Knowledge Graph Card (bottom of every KB page) ----
  function renderConnectedGraph(activePath, lecId) {
    const edges = (KB.graph && KB.graph.edges) || [];
    const incoming = edges.filter(e => e.target === activePath).map(e => e.source);
    const outgoing = edges.filter(e => e.source === activePath).map(e => e.target);

    const pills = (arr) => arr.length
      ? arr.map(p => `<a class="kb-pill" href="kb.html#doc=${encodeURIComponent(p)}">${esc(labelFor(p))}</a>`).join("")
      : `<span class="kb-muted">None</span>`;

    // For lecture docs, lead with the prerequisite and downstream lectures
    let depStrip = "";
    if (lecId && C.lectureMeta(lecId)) {
      const { byId } = buildLectureGraphData();
      const lec = byId[lecId];
      if (lec) {
        const depPills = (ids, cls) => ids.length
          ? ids.map(n => {
              const target = byId[n];
              return target
                ? `<a class="kb-pill ${cls}" href="kb.html#doc=${encodeURIComponent(target.kbPath)}">${target.code} \u00b7 ${esc(target.title)}</a>`
                : "";
            }).join("")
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
    const idx = FLAT_DOCS.findIndex(d => d.path === activePath);
    if (idx < 0) return "";
    const prev = idx > 0 ? FLAT_DOCS[idx - 1] : null;
    const next = idx < FLAT_DOCS.length - 1 ? FLAT_DOCS[idx + 1] : null;
    const prevHtml = prev
      ? `<a class="prev" href="kb.html#doc=${encodeURIComponent(prev.path)}"><div class="dir">Previous</div><div class="ttl">${esc(prev.label)}</div></a>`
      : `<span></span>`;
    const nextHtml = next
      ? `<a class="next" href="kb.html#doc=${encodeURIComponent(next.path)}"><div class="dir">Next</div><div class="ttl">${esc(next.label)}</div></a>`
      : `<span></span>`;
    return `
      <div class="lecnav-wrap">
        <div class="lecnav">${prevHtml}${nextHtml}</div>
        <div class="navhint"><kbd>[</kbd> and <kbd>]</kbd> move between pages.</div>
      </div>`;
  }

  function stepDoc(delta) {
    const path = currentDoc();
    const idx = FLAT_DOCS.findIndex(d => d.path === path);
    if (idx < 0) return;
    const target = FLAT_DOCS[idx + delta];
    if (target) location.hash = "#doc=" + encodeURIComponent(target.path);
  }

  // ---- Right-hand "On this page" Mini-TOC with Scrollspy ----
  let tocObserver = null;

  function renderMiniToc(view) {
    const tocEl = document.getElementById("kbToc");
    if (!tocEl) return;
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
      return `<a class="kb-toc-link${isH3 ? " is-h3" : ""}" href="#${esc(h.id)}" data-toc-id="${esc(h.id)}">${esc(txt)}</a>`;
    }).join("");

    tocEl.innerHTML = `
      <div class="kb-toc-inner">
        <div class="tlabel">On this page</div>
        <nav id="kbTocNav">${linksHtml}</nav>
      </div>`;

    const links = Array.from(tocEl.querySelectorAll(".kb-toc-link"));
    const map = {};
    links.forEach(a => {
      map[a.dataset.tocId] = a;
      a.addEventListener("click", (e) => {
        // Scroll smoothly WITHOUT overwriting #doc=... in location.hash!
        e.preventDefault();
        const target = document.getElementById(a.dataset.tocId);
        if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
        links.forEach(x => x.classList.remove("active"));
        a.classList.add("active");
      });
    });

    if (links[0]) links[0].classList.add("active");

    if ("IntersectionObserver" in window) {
      tocObserver = new IntersectionObserver((entries) => {
        entries.forEach(e => {
          if (e.isIntersecting && map[e.target.id]) {
            links.forEach(a => a.classList.remove("active"));
            map[e.target.id].classList.add("active");
          }
        });
      }, { rootMargin: "-14% 0px -74% 0px", threshold: 0 });
      headings.forEach(h => tocObserver.observe(h));
    }
  }

  // ---- Sidebar & Mobile Picker ----
  function renderSidebar(activePath, query) {
    const q = (query || "").trim().toLowerCase();
    const nav = document.getElementById("kbNav");
    const html = NAV_GROUPS.map(g => {
      const items = g.items.filter(it => {
        if (!q) return true;
        const doc = KB.docs[it.path];
        return it.label.toLowerCase().includes(q)
          || it.path.toLowerCase().includes(q)
          || (doc && doc.md.toLowerCase().includes(q));
      });
      if (!items.length) return "";
      const links = items.map(it =>
        `<a class="kb-link${it.path === activePath ? " active" : ""}" href="kb.html#doc=${encodeURIComponent(it.path)}">${esc(it.label)}</a>`
      ).join("");
      return `<div class="kb-group"><div class="kb-glabel">${esc(g.label)}</div>${links}</div>`;
    }).join("");
    nav.innerHTML = html || `<div class="kb-empty">No matching KB documents.</div>`;
  }

  function syncMobilePicker(activePath) {
    const sel = document.getElementById("kbMobileSelect");
    if (!sel) return;
    if (!sel.options.length) {
      sel.innerHTML = NAV_GROUPS.map(g =>
        `<optgroup label="${esc(g.label)}">` +
        g.items.map(it => `<option value="${esc(it.path)}">${esc(it.label)}</option>`).join("") +
        `</optgroup>`
      ).join("");
      sel.addEventListener("change", () => {
        if (sel.value) location.hash = "#doc=" + encodeURIComponent(sel.value);
      });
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
    const hash = (location.hash || "").replace(/^#/, "");
    const docM = hash.match(/(?:^|&)doc=([^&]+)/);
    const secM = hash.match(/(?:^|&)sec=([^&]+)/);
    const asked = docM ? decodeURIComponent(docM[1]) : "big-picture.md", p = RENAMED[asked] || asked;
    return {
      path: KB.docs[p] ? p : "big-picture.md",
      sec: secM ? decodeURIComponent(secM[1]) : null,
    };
  }

  function currentDoc() { return currentHashParams().path; }

  function renderDoc() {
    const { path, sec } = currentHashParams();
    const doc = KB.docs[path];
    const search = document.getElementById("kbSearch");
    renderSidebar(path, search ? search.value : "");
    syncMobilePicker(path);

    // Close mobile sidebar drawer on navigation
    const side = document.getElementById("kbSide");
    const toggle = document.getElementById("kbMobileToggle");
    if (side && side.classList.contains("mobile-open")) {
      side.classList.remove("mobile-open");
      if (toggle) toggle.setAttribute("aria-expanded", "false");
    }

    const view = document.getElementById("kbView");
    if (!doc) {
      view.innerHTML = `<div class="notfound"><h1>Document not found</h1></div>`;
      return;
    }

    document.title = `${labelFor(path)} · Knowledge Base · CS336 Companion`;

    const lecMatch = path.match(/^lectures\/(\d{2})-/);
    const lecId = lecMatch ? parseInt(lecMatch[1], 10) : null;
    const quizBtn = (lecId && lecId !== 18 && C.lectureMeta(lecId))
      ? `<a class="btn primary" href="lecture.html?id=${lecId}">Guide and quiz</a>`
      : "";
    const essayBtn = (lecId && C.lectureMeta(lecId))
      ? `<a class="btn" href="book.html#l-${lecId}">Essay</a>`
      : "";

    const bodyHtml = renderMarkdown(doc.md, path);
    const graphExplorer = path === "dependency-graph.md" ? renderGraphExplorerHtml() : "";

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
      ${graphExplorer}
      <article class="kb-article">${bodyHtml}</article>
      ${renderConnectedGraph(path, lecId)}
      ${renderPrevNext(path)}
    `;

    // Wire in-page markdown anchors smoothly so they never clobber #doc=...
    view.querySelectorAll(".kb-inpage-anchor").forEach(a => {
      a.addEventListener("click", (e) => {
        const target = document.getElementById(a.dataset.anchorTarget);
        if (target) {
          e.preventDefault();
          target.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    });

    C.renderMath(view);
    if (C.enhanceCode) C.enhanceCode(view);
    wireGraphExplorer(view);
    renderMiniToc(view);
    renderMermaidBlocks(view);

    if (sec) {
      const target = document.getElementById(sec);
      if (target) target.scrollIntoView({ behavior: "instant", block: "start" });
      else window.scrollTo({ top: 0, behavior: "instant" });
    } else {
      window.scrollTo({ top: 0, behavior: "instant" });
    }
    if (C.updateReadProgress) C.updateReadProgress();
  }

  document.addEventListener("DOMContentLoaded", () => {
    const search = document.getElementById("kbSearch");
    if (search) {
      search.addEventListener("input", () => renderSidebar(currentDoc(), search.value));
    }

    const mobileToggle = document.getElementById("kbMobileToggle");
    const side = document.getElementById("kbSide");
    if (mobileToggle && side) {
      mobileToggle.addEventListener("click", () => {
        const open = side.classList.toggle("mobile-open");
        mobileToggle.setAttribute("aria-expanded", open ? "true" : "false");
        if (open && search) search.focus();
      });
    }

    document.addEventListener("keydown", (e) => {
      if (C.isPaletteOpen && C.isPaletteOpen()) return;
      const tag = (e.target && e.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "select" || tag === "textarea" || (e.target && e.target.isContentEditable)) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "[") { stepDoc(-1); e.preventDefault(); }
      else if (e.key === "]") { stepDoc(1); e.preventDefault(); }
    });

    document.addEventListener("cs-theme", () => renderMermaidBlocks(document.getElementById("kbView")));
    window.addEventListener("hashchange", renderDoc);
    renderDoc();
  });
})();
