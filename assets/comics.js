/* CS336 Companion — cartoon books: the shelf (comics.html) and the reader (comics.html?book=4#moe) */
(function () {
  "use strict";
  const C = window.CS336;
  const BOOKS = C.COMICS;
  const root = document.getElementById("comics");
  const img = name => `assets/comics/${name}.avif`;

  function shelf() {
    const pages = BOOKS.reduce((n, b) => n + b.pages.length, 0);
    const card = (b, i) => `
      <a class="cb-card" href="comics.html?book=${b.id}">
        <img src="assets/comics/thumb/${b.pages[0].name}.avif" alt="" width="480" height="270"${i > 5 ? ` loading="lazy"` : ""} />
        <span class="cb-num">${C.lecName(b.id)} · ${b.pages.length} pages</span>
        <h3>${C.esc(b.title)}</h3>
        <p>${C.esc(b.gist)}</p>
      </a>`;
    let i = 0;
    const shelves = C.UNITS.map(u => {
      const books = BOOKS.filter(b => C.catalogEntry(b.id).unit === u);
      if (!books.length) return "";
      return `<div class="unit ${C.UNIT_CLASS[u]}"><span class="unit-dot"></span><h2>${C.esc(u)}</h2></div>
        <div class="cb-shelf">${books.map(b => card(b, i++)).join("")}</div>`;
    }).join("");
    root.innerHTML = `
      <div class="hero">
        <h1>Cartoon Books</h1>
        <p>One short picture book per lecture. The first page tells the whole lecture in one strip; each page after it takes a single hard idea and acts it out.</p>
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
        <a href="${img(p.name)}" target="_blank" rel="noopener" title="Open full size"><img src="${img(p.name)}" alt="${C.esc(p.alt)}" width="1344" height="756"${i ? ` loading="lazy"` : ""} /></a>
        <figcaption><p>${p.caption}</p>${p.section ? `<a class="cb-src" href="lecture.html?id=${b.id}#${p.section}">Read the section</a>` : ""}</figcaption>
      </figure>`).join("");
    const opts = BOOKS.map(x => `<option value="${x.id}"${x === b ? " selected" : ""}>${C.lecNum(x.id)} — ${C.esc(x.title)}</option>`).join("");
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
    document.getElementById("bookSwitch").onchange = e => {
      const to = e.target.value;
      e.target.value = b.id; // so that Back finds the switcher on this book again
      location.href = `comics.html?book=${to}`;
    };
    C.onStepKeys(by => { if (BOOKS[k + by]) location.href = `comics.html?book=${BOOKS[k + by].id}`; });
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
