/* CS336 Companion — cartoon books: the shelf (comics.html) and the reader (comics.html?book=4#moe) */
(function () {
  "use strict";
  const C = window.CS336;
  const BOOKS = C.COMICS || [];
  const root = document.getElementById("comics");
  const attr = s => C.esc(s).replace(/"/g, "&quot;");
  const img = name => `assets/comics/${name}.avif`;
  const num = C.lecNum;

  function shelf() {
    const pages = BOOKS.reduce((n, b) => n + b.pages.length, 0);
    const card = (b, i) => `
      <a class="cb-card" href="comics.html?book=${b.id}">
        <img src="assets/comics/thumb/${b.pages[0].name}.avif" alt="" width="480" height="270"${i > 5 ? ` loading="lazy"` : ""} />
        <span class="cb-num">${C.lecName(b.id)} · ${b.pages.length} ${b.pages.length === 1 ? "page" : "pages"}</span>
        <h3>${C.esc(b.title)}</h3>
        <p>${C.esc(b.gist)}</p>
      </a>`;
    let i = 0;
    // Unit headings only once there are enough books to fill the rows under them.
    const shelves = BOOKS.length < 12 ? `<div class="cb-shelf">${BOOKS.map(card).join("")}</div>` : C.UNITS.map(u => {
      const books = BOOKS.filter(b => (C.catalogEntry(b.id) || {}).unit === u);
      if (!books.length) return "";
      return `<div class="unit ${C.UNIT_CLASS[u]}"><span class="unit-dot"></span><h2>${C.esc(u)}</h2></div>
        <div class="cb-shelf">${books.map(b => card(b, i++)).join("")}</div>`;
    }).join("");
    // A first page named *-gist (or without a section) is the strip that tells the whole lecture.
    const strips = BOOKS.every(b => !b.pages[0].section || /-gist$/.test(b.pages[0].name));
    root.innerHTML = `
      <div class="hero">
        <h1>Cartoon Books</h1>
        <p>${strips
          ? "One short picture book per lecture. The first page tells the whole lecture in one strip; each page after it takes a single hard idea and acts it out."
          : "Short picture books to go with the lectures. Each page takes a single hard idea and acts it out."}</p>
        <div class="meta"><span class="chip">${BOOKS.length} books</span><span class="chip">${pages} pages</span></div>
      </div>
      ${shelves}
      <div class="foot-note">The pictures are AI-generated from hand-specified sketches. They simplify on purpose, and the captions say where; the lecture guides have the exact version.</div>`;
  }

  function reader(b) {
    const k = BOOKS.indexOf(b), lec = C.catalogEntry(b.id);
    document.title = `${b.title} · Cartoon Books · CS336 Companion`;
    const nav = (n, dir) => n
      ? `<a class="${dir}" href="comics.html?book=${n.id}"><div class="dir">${dir === "prev" ? "Previous" : "Next"}</div><div class="ttl">${C.esc(n.title)}</div></a>`
      : `<span></span>`;
    const pages = b.pages.map((p, i) => `
      <figure class="cb-page" id="${p.name}">
        <h2>${C.esc(p.title)}</h2>
        <a href="${img(p.name)}" target="_blank" rel="noopener" title="Open full size"><img src="${img(p.name)}" alt="${attr(p.alt)}" width="1344" height="756"${i ? ` loading="lazy"` : ""} /></a>
        <figcaption><p>${p.caption}</p>${p.section ? `<a class="cb-src" href="lecture.html?id=${b.id}#${p.section}">Read the section</a>` : ""}</figcaption>
      </figure>`).join("");
    const opts = BOOKS.map(x => `<option value="${x.id}"${x === b ? " selected" : ""}>${num(x.id)} — ${C.esc(x.title)}</option>`).join("");
    root.innerHTML = `
      <article class="cb-book">
        <div class="lechead">
          <div class="crumb"><a href="comics.html">Cartoon Books</a> <span>/</span> <span class="tag ${C.UNIT_CLASS[lec.unit]}">${C.esc(lec.unit)}</span>
            <select class="lec-switch" id="bookSwitch" aria-label="Jump to another book">${opts}</select></div>
          <h1>${C.esc(b.title)}</h1>
          <p class="cb-gist">${C.esc(b.gist)}</p>
          <div class="res-bar"><a href="lecture.html?id=${b.id}">${C.lecName(b.id)}: ${C.esc(lec.title)}</a><a href="lecture.html?id=${b.id}#quiz">Quiz</a><a href="book.html#l-${b.id}">Essay</a></div>
        </div>
        ${pages}
        <div class="lecnav">${nav(BOOKS[k - 1], "prev")}${nav(BOOKS[k + 1], "next")}</div>
        <div class="navhint"><kbd>[</kbd> and <kbd>]</kbd> move between books. Click a picture to open it full size.</div>
      </article>`;
    C.renderMath(root);
    document.getElementById("bookSwitch").onchange = e => { location.href = `comics.html?book=${e.target.value}`; };
    document.addEventListener("keydown", e => {
      if (e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
      const to = e.key === "[" ? BOOKS[k - 1] : e.key === "]" ? BOOKS[k + 1] : null;
      if (to) location.href = `comics.html?book=${to.id}`;
    });
    // The page is built after load, so the browser's own jump to #page has already missed.
    const target = location.hash && document.getElementById(location.hash.slice(1));
    if (target) target.scrollIntoView();
  }

  // Wait for the deferred KaTeX scripts, so captions with formulas render.
  document.addEventListener("DOMContentLoaded", () => {
    const want = new URLSearchParams(location.search).get("book");
    const book = BOOKS.find(b => String(b.id) === want);
    if (want && !book) root.innerHTML = `<div class="notfound"><h1>Book not found</h1><p><a href="comics.html">Back to all cartoon books</a></p></div>`;
    else if (book) reader(book);
    else shelf();
  });
})();
