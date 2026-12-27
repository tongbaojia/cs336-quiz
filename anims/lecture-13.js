/* Animations for Lecture 13. See assets/anims.js for how a definition works. */
(function () {
  "use strict";
  const { ANIMS, box, text, line } = window.CS336.animKit;

  // ---------- a crawl, one page at a time ----------
  // col, row: the place in the drawing. same: a second URL for a page we already have.
  const WEB = {
    A: { url: "a.org", col: 0, row: 1, links: ["B", "C"], words: 40 },
    B: { url: "a.org/post", col: 0, row: 2, links: ["A"], words: 300 },
    C: { url: "b.com", col: 1, row: 1, links: ["D", "E", "F"], words: 120 },
    D: { url: "a.org/post?r=2", col: 1, row: 2, links: ["A"], words: 300, same: "B" },
    E: { url: "news.com", col: 2, row: 1, links: ["G"], words: 500, robots: false },
    F: { url: "chat.app", col: 2, row: 2, links: [], words: 0 },
    G: { url: "news.com/a", col: 2, row: 0, links: [], words: 900 },
  };
  const CRAWL_SAY = {
    A: "Pop a.org and check its robots.txt: allowed. Download it and save the raw response. Its two links are new, so both join the queue.",
    B: "Pop the next URL. This page links only to a.org, which has been seen already, so nothing is added. Without that check a crawler would go in circles.",
    C: "b.com brings three new URLs. The crawler learns that a page exists only when some page it has downloaded links to it.",
    D: "This is the same article as a.org/post under a second URL. The seen list compares URLs, not content, so the copy is downloaded and saved again.",
    E: "The robots.txt of news.com says no, and a polite crawler obeys. The page is never opened, so its link to news.com/a is never found either.",
    F: "chat.app downloads without trouble, but the response is an empty shell: the messages load only after a login and a few clicks. The queue is now empty.",
  };

  // Breadth-first, as in the lecture: pop a URL, download it, add its links to the queue.
  function crawl() {
    const st = { queue: ["A"], seen: ["A"], saved: [], refused: [], read: [] };
    const shot = extra => ({ ...Object.fromEntries(Object.entries(st).map(([k, v]) => [k, v.slice()])), ...extra });
    const frames = [shot({ now: null })];
    while (st.queue.length) {
      const now = st.queue.shift(), p = WEB[now];
      if (p.robots === false) st.refused.push(now);
      else {
        st.saved.push(now);
        p.links.forEach(l => { st.read.push(now + l); if (!st.seen.includes(l)) { st.seen.push(l); st.queue.push(l); } });
      }
      frames.push(shot({ now }));
    }
    return frames;
  }

  ANIMS.webcrawl = {
    title: "A crawl: seven pages on the web, three texts at the end",
    note: "Invented pages. A real crawler runs thousands of these loops at once, spreads its requests over many hosts, and comes back to pages that change.",
    size: narrow => narrow ? [340, 446] : [680, 262],
    steps(_, narrow) {
      const nw = narrow ? 94 : 96, nh = 34, colGap = narrow ? 25 : 28, rowGap = narrow ? 26 : 38, x0 = 4, y0 = narrow ? 30 : 34;
      const nx = c => x0 + c * (nw + colGap), ny = r => y0 + r * (nh + rowGap);
      const lw = narrow ? 94 : 92, lx = i => narrow ? nx(i) : 384 + i * (lw + 8), ly = narrow ? 238 : 34, lh = 28, slot = i => ly + i * (lh + 6);
      // An arrow between two page boxes, cut at their edges; pairs that link both ways sit side by side.
      const arrow = (a, b, opt) => {
        const p = WEB[a], q = WEB[b], both = q.links.includes(a) ? 12 * Math.sign(q.row - p.row) : 0;
        const ax = nx(p.col) + nw / 2 + both, ay = ny(p.row) + nh / 2, bx = nx(q.col) + nw / 2 + both, by = ny(q.row) + nh / 2;
        const dx = bx - ax, dy = by - ay, reach = pad => Math.min((nw / 2 + pad) / Math.abs(dx || 1e-9), (nh / 2 + pad) / Math.abs(dy || 1e-9));
        const s = reach(2), e = 1 - reach(4);
        return line(`l${a}${b}`, ax + dx * s, ay + dy * s, ax + dx * e, ay + dy * e, { head: "end", ...opt });
      };
      const frames = crawl(), last = frames[frames.length - 1];
      const draw = (f, phase, stage) => {
        const items = [text("phase", 4, 14, phase, { a: "start", size: 14, cls: "strong" })];
        f.read.forEach(k => items.push(arrow(k[0], k[1], k[0] === f.now ? { cls: "c4", wide: true } : {})));
        if (f.refused.length) items.push(arrow("E", "G", { dash: true }));
        Object.keys(WEB).forEach(k => {
          const cls = f.refused.includes(k) ? "c3" : f.saved.includes(k) ? "solid c1" : f.queue.includes(k) ? "c1" : "ghost";
          items.push(box(`n${k}`, nx(WEB[k].col), ny(WEB[k].row), nw, nh, cls, WEB[k].url, { size: 12 }));
        });
        ["Queue", "WARC file", "Text"].forEach((h, i) => items.push(text(`h${i}`, lx(i) + lw / 2, ly - 16, h, { cls: "strong" })));
        // A URL keeps one shape on its way from the queue into the file.
        f.queue.forEach((k, i) => items.push(box(`t${k}`, lx(0), slot(i), lw, lh, "c1", WEB[k].url, { size: 11.5, from: `n${k}` })));
        f.saved.forEach((k, i) => {
          items.push(box(`t${k}`, lx(1), slot(i), lw, lh, "solid c1", WEB[k].url, { size: 11.5 }));
          if (!stage) return;
          const p = WEB[k], drop = stage > 1 && (p.same || !p.words);
          items.push(box(`x${k}`, lx(2), slot(i), lw, lh, drop ? "off" : p.words ? "c2" : "off", drop ? p.words ? "copy" : "empty" : `${p.words} words`, { size: 12, from: `t${k}` }));
        });
        const words = f.saved.reduce((s, k) => s + (stage > 1 && WEB[k].same ? 0 : WEB[k].words), 0);
        const kept = f.saved.filter(k => WEB[k].words && !WEB[k].same).length;
        const tally = `${f.seen.length} URL${f.seen.length > 1 ? "s" : ""} found, ${f.saved.length} downloaded` + (stage > 1 ? `, ${kept} texts kept` : "");
        items.push(text("tally", narrow ? 170 : lx(0), narrow ? 434 : 226, tally, { a: narrow ? "middle" : "start" }));
        if (stage) items.push(text("words", narrow ? 170 : lx(0), narrow ? 414 : 246, `${words} words of text`, { a: narrow ? "middle" : "start" }));
        return items;
      };
      const lost = Object.keys(WEB).filter(k => !last.seen.includes(k)).length;
      const kept = last.saved.filter(k => WEB[k].words && !WEB[k].same);
      const sum = ks => ks.reduce((s, k) => s + WEB[k].words, 0);
      return frames.map(f => ({
        say: f.now ? CRAWL_SAY[f.now] : "Seven pages (dashed: the crawler doesn't know them yet). The queue starts with one seed URL. Common Crawl starts with hundreds of millions.",
        items: draw(f, f.now ? "Pop " + WEB[f.now].url + (f.refused.includes(f.now) ? ": refused" : "") : "Seed", 0),
      })).concat([
        { say: `Each saved response is turned from HTML into text: ${sum(last.saved)} words. Two records hold the same ${WEB.D.words} words, and one holds none.`, items: draw({ ...last, now: null }, "HTML to text", 1) },
        { say: `Dedup leaves ${kept.length} texts and ${sum(kept)} words from ${Object.keys(WEB).length} pages. One page was refused, ${lost === 1 ? "one" : lost} was never found, one was an app and one was a copy.`, items: draw({ ...last, now: null }, "Remove duplicates", 2) },
      ]);
    },
  };

  // ---------- one page, two extractors ----------
  // want: a reader would call this part of the article. linked: words inside links.
  const PAGE = [
    { t: "Home  Shop  Blog  Log in", tag: "menu", words: 5, linked: 5 },
    { t: "How to brew green tea", tag: "title", words: 5, linked: 0, want: true, head: true },
    { t: "Boiling water is too hot…", tag: "paragraph", words: 60, linked: 3, want: true },
    { t: "Let the leaves open first…", tag: "paragraph", words: 45, linked: 0, want: true },
    { t: "75 °C, 2 minutes, 3 grams", tag: "table", words: 6, linked: 0, want: true },
    { t: "Related: eight more posts", tag: "link list", words: 24, linked: 24 },
    { t: "We and our 214 partners…", tag: "cookie notice", words: 30, linked: 2 },
  ];
  const LINKED = 1 / 3, LONG = 20;
  // A simplified jusText: judge each block by its links, then its length, then its neighbors.
  function judge() {
    const v = PAGE.map(b => b.linked / b.words > LINKED ? "links" : b.words >= LONG ? "long" : "short");
    const good = i => v[i] === "long";
    return v.map((k, i) => ({ rule: k, keep: k === "long" || k === "short" && good(i + 1) && (PAGE[i].head || good(i - 1)) }));
  }
  const words = bs => bs.reduce((s, b) => s + b.words, 0);

  ANIMS.htmltext = {
    title: "From HTML to text: the extractor picks what the model reads",
    note: "An invented page, and a simplified version of the rules in <a href='https://github.com/miso-belica/jusText'>jusText</a>. Real extractors have more rules, but they fail in the same two ways.",
    size: narrow => narrow ? [340, 392] : [680, 388],
    steps(_, narrow) {
      const verdict = judge(), n = PAGE.length;
      const h = 36, gap = 6, top = 54, y = i => top + i * (h + gap);
      const pw = narrow ? 164 : 240, px = 4, ow = narrow ? 78 : 104, o1 = narrow ? 176 : 436, o2 = narrow ? 260 : 564;
      const mw = [274, 360];
      const all = words(PAGE), wanted = words(PAGE.filter(b => b.want)), rule = PAGE.filter((_, i) => verdict[i].keep);
      const got = words(rule), right = words(rule.filter(b => b.want)), pct = (a, b) => `${Math.round(100 * a / b)}%`;
      const cls = b => b.want ? "c2" : "plain";
      const draw = s => {
        const items = [text("hp", px + pw / 2, 34, "The page", { cls: "strong" })];
        PAGE.forEach((b, i) => {
          const measure = narrow && s >= 2 ? `${b.words} words, ${pct(b.linked, b.words)} linked` : b.tag;
          items.push(box(`p${i}`, px, y(i), pw, h, cls(b), b.t, { sub: measure, size: narrow ? 11.5 : 13 }));
          if (!narrow && s >= 2) items.push(text(`w${i}`, mw[0] + 8, y(i) + h / 2, `${b.words}`, {}), text(`k${i}`, mw[1], y(i) + h / 2, pct(b.linked, b.words), {}));
          if (s >= 1) items.push(box(`a${i}`, o1, y(i), ow, h, cls(b), `${b.words} words`, { size: narrow ? 11.5 : 13, from: `p${i}` }));
          const known = s >= 3 && verdict[i].rule === "links" || s >= 4 && verdict[i].rule === "long" || s >= 5;
          if (known) items.push(verdict[i].keep ? box(`b${i}`, o2, y(i), ow, h, cls(b), `${b.words} words`, { size: narrow ? 11.5 : 13, from: `p${i}` })
            : box(`b${i}`, o2, y(i), ow, h, "ghost", "dropped", { size: narrow ? 11.5 : 12, from: `p${i}` }));
        });
        if (!narrow && s >= 2) items.push(text("hw", mw[0] + 8, 34, "Words", { cls: "strong" }), text("hk", mw[1], 34, "In links", { cls: "strong" }));
        if (s >= 1) items.push(text("ha", o1 + ow / 2, 34, "Strip tags", { cls: "strong" }), text("ta", o1 + ow / 2, y(n) + 10, `${all} words`, { cls: "strong" }), text("ra", o1 + ow / 2, y(n) + 28, `${pct(wanted, all)} article`, { size: 12 }));
        if (s >= 2) items.push(text("hb", o2 + ow / 2, 34, "Block rules", { cls: "strong" }));
        if (s >= 5) items.push(text("tb", o2 + ow / 2, y(n) + 10, `${got} words`, { cls: "strong" }), text("rb", o2 + ow / 2, y(n) + 28, `${pct(right, got)} article`, { size: 12 }));
        items.push(text("phase", px, 12, ["One page, seven blocks", "Extractor 1", "Extractor 2: measure", "Extractor 2: links", "Extractor 2: length", "Extractor 2: neighbors", "Two texts from one page"][s], { a: "start", size: 14, cls: "strong" }));
        return items;
      };
      return [
        `A page is a list of blocks. A reader wants the four blue ones, ${wanted} words. The other three hold ${all - wanted} words of menu, links and legal notice.`,
        `The simplest extractor deletes the tags and keeps every word: ${all} words, and only ${pct(wanted, all)} of them are the article. Text made this way repeats the same menus on every page of a site.`,
        "The second extractor decides block by block. It counts two things in the HTML: how many words a block has, and how many of them sit inside links.",
        "Rule 1: if more than a third of the words are links, drop the block. The menu and the link list go.",
        `Rule 2: keep the blocks that are left if they have at least ${LONG} words. Both paragraphs stay. So does the cookie notice, which looks like prose to this rule.`,
        "Rule 3: short blocks follow their neighbors. The title sits above a kept paragraph and stays. The table is next to a dropped block and goes, although it held the recipe.",
        `The rules raise the share of article text from ${pct(wanted, all)} to ${pct(right, got)} and lose ${wanted - right} words that mattered. Both files are called the text of this page. Which one is better is settled by training on each.`,
      ].map((say, s) => ({ say, items: draw(s) }));
    },
  };
})();
