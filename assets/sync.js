/* CS336 Companion — optional sync.
   Keeps progress as progress.json in a private GitHub repository the reader owns, so several browsers share it.
   Off until a repository and token are entered on the Daily Quiz page. Both stay in this browser. */
(function () {
  "use strict";
  const C = window.CS336;
  const SKEY = "cs336_sync", FILE = "progress.json", API = "https://api.github.com/repos/";
  const SAVE_DELAY = 4000, STALE = 60000; // ms

  function settings() { try { return JSON.parse(localStorage.getItem(SKEY)); } catch (e) { return null; } }
  function setSettings(s) {
    try { s ? localStorage.setItem(SKEY, JSON.stringify(s)) : localStorage.removeItem(SKEY); } catch (e) {}
  }
  C.synced = () => !!settings();

  // ---- merge ----
  const later = (a, b) => ((a || "") > (b || "") ? a : b);
  // What is left of one side after a reset made on the other.
  function afterReset(p, reset) {
    if (!reset || p.reset === reset) return p;
    return {
      log: (p.log || []).filter(([when]) => when > reset),
      lectures: Object.fromEntries(Object.entries(p.lectures).filter(([, r]) => (later(r.at, r.readAt) || "") > reset)),
    };
  }
  // The newer record wins; "read" has its own date. Undated ones are from before syncing: keep whatever was done.
  function mergeLec(a, b) {
    if (!a || !b) return a || b;
    const undated = !a.at && !b.at, own = undated ? a.quiz && !(b.quiz && b.quiz.submitted) : (a.at || "") > (b.at || "");
    const rec = Object.assign({}, own ? a : b), readAt = later(a.readAt, b.readAt);
    rec.read = (a.readAt || "") === (b.readAt || "") ? a.read || b.read : (a.readAt === readAt ? a : b).read;
    if (readAt) rec.readAt = readAt;
    return rec;
  }
  // Ties go to b, the synced copy.
  function merge(a, b) {
    const reset = later(a.reset, b.reset);
    a = afterReset(a, reset); b = afterReset(b, reset);
    const lectures = {}, log = new Map();
    Object.keys(Object.assign({}, a.lectures, b.lectures)).forEach(id => { lectures[id] = mergeLec(a.lectures[id], b.lectures[id]); });
    (a.log || []).concat(b.log || []).forEach(entry => log.set(`${entry[0]} ${entry[1]}`, entry));
    const p = { edition: 2026, lectures, log: [...log.keys()].sort().map(k => log.get(k)) };
    if (reset) p.reset = reset;
    return p;
  }
  C.mergeProgress = merge;
  // Same text for the same progress, whatever the order of keys or answers.
  const text = p => JSON.stringify(merge(p, p), (k, v) =>
    v && typeof v === "object" && !Array.isArray(v) ? Object.fromEntries(Object.entries(v).sort(([x], [y]) => (x < y ? -1 : 1))) : v);

  // ---- GitHub ----
  async function github(s, path, options = {}) {
    let res;
    try {
      res = await fetch(API + s.repo + path, Object.assign({
        cache: "no-store", headers: { Authorization: `Bearer ${s.token}`, Accept: "application/vnd.github+json" },
      }, options));
    } catch (e) { throw new Error("GitHub can't be reached. Your answers are saved here and will sync later."); }
    if (res.status === 401) throw new Error("GitHub refused the token. It may have expired.");
    return res;
  }
  const encode = str => btoa(unescape(encodeURIComponent(str)));
  const decode = b64 => decodeURIComponent(escape(atob(b64)));

  // One round: fetch, merge, save here, then save there if there is anything new. Returns whether this browser got something new.
  async function round(s) {
    let changed = false;
    for (let tries = 0; tries < 4; tries++) {
      const got = await github(s, `/contents/${FILE}`);
      if (!got.ok && got.status !== 404) throw new Error(`GitHub answered with error ${got.status}.`);
      const file = got.ok ? await got.json() : null;
      const remote = file ? JSON.parse(decode(file.content)) : null;
      const local = C.loadProgress(), merged = remote ? merge(local, remote) : local;
      if (text(merged) !== text(local)) { quiet = true; C.saveProgress(merged); quiet = false; changed = true; }
      if (remote && text(merged) === text(remote)) return changed;
      const right = (merged.log || []).filter(e => e[2]).length;
      const put = await github(s, `/contents/${FILE}`, {
        method: "PUT",
        body: JSON.stringify({ message: `${(merged.log || []).length} answers, ${right} right`, content: encode(text(merged) + "\n"), sha: file ? file.sha : undefined }),
      });
      if (put.ok) return changed;
      if (put.status === 403 || put.status === 404) throw new Error("The token can't write to this repository. It needs read and write access to Contents.");
      if (put.status !== 409 && put.status !== 422) throw new Error(`GitHub answered with error ${put.status}.`);
      // Another browser saved in between: start over from its copy.
    }
    throw new Error("Another browser is saving at the same time. Try again in a moment.");
  }

  let quiet = false, timer = 0, running = null, lastSync = 0, error = "";
  // show: reload the page if another browser had something new.
  async function sync(show) {
    clearTimeout(timer); timer = 0;
    while (running) await running;
    const s = settings();
    if (!s) return;
    let changed = false;
    running = (async () => {
      try { changed = await round(s); error = ""; lastSync = Date.now(); }
      catch (e) { error = e.message; }
    })();
    await running;
    running = null;
    if (changed && show) location.reload();
    else paint();
  }
  document.addEventListener("cs336:saved", () => {
    if (quiet || !settings()) return;
    clearTimeout(timer);
    timer = setTimeout(sync, SAVE_DELAY);
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) { if (timer) sync(); }
    else if (settings() && Date.now() - lastSync > STALE) sync(true);
  });

  // ---- settings, on the Daily Quiz page ----
  function paint() {
    const el = document.getElementById("sync"), s = settings();
    if (!el) return;
    const problem = error ? `<p class="bad" role="alert">${C.esc(error)}</p>` : "";
    if (s) {
      const when = lastSync ? `Synced at ${new Date(lastSync).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}` : error ? "Not synced" : "Syncing";
      el.innerHTML = `
        <p role="status">${when} with <a href="https://github.com/${C.esc(s.repo)}">${C.esc(s.repo)}</a>.</p>${problem}
        <button type="button" class="btn" data-sync="now">Sync now</button>
        <button type="button" class="btn ghost" data-sync="off">Disconnect</button>`;
      el.querySelector('[data-sync="now"]').onclick = () => sync(true);
      el.querySelector('[data-sync="off"]').onclick = () => { setSettings(null); error = ""; paint(); };
      return;
    }
    el.innerHTML = `
      <details><summary>Sync between devices</summary>
        <p>Progress normally stays in this browser. To share it between your own devices, keep it in a private GitHub repository.
          You need a <a href="https://github.com/settings/personal-access-tokens/new?name=CS336+sync&expires_in=366&contents=write">fine-grained token</a>
          for that one repository, with read and write access to Contents. The token is stored in this browser and sent only to GitHub.</p>
        <form>
          <label>Repository<input name="repo" placeholder="owner/name" required pattern="[\\w.\\-]+/[\\w.\\-]+" autocapitalize="off" autocomplete="off" spellcheck="false" /></label>
          <label>Token<input name="token" type="password" required autocomplete="off" /></label>
          <button class="btn">Connect</button>
        </form>
        <div data-problem></div>
      </details>`;
    const form = el.querySelector("form");
    form.onsubmit = async e => {
      e.preventDefault();
      const next = { repo: form.repo.value.trim(), token: form.token.value.trim() };
      const button = form.querySelector("button"), fail = msg => { el.querySelector("[data-problem]").innerHTML = `<p class="bad" role="alert">${C.esc(msg)}</p>`; };
      button.disabled = true;
      try {
        const res = await github(next, "");
        if (!res.ok) fail("The token can't see this repository. Check the name and which repositories the token covers.");
        else if (!(await res.json()).private) fail("This repository is public. Use a private one.");
        else { setSettings(next); error = ""; paint(); await sync(true); }
      } catch (err) { fail(err.message); }
      button.disabled = false;
    };
  }

  document.addEventListener("DOMContentLoaded", () => { paint(); sync(true); });
})();
