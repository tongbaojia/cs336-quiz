/* CS336 Companion — optional sync.
   Shares progress between browsers through a small helper on the reader's own computer, which keeps it in a private
   git repository. Off, and nothing is contacted, until daily.html#sync is opened once in this browser. */
(function () {
  "use strict";
  const C = window.CS336;
  const SKEY = "cs336_sync", HELPER = "http://127.0.0.1:8336/";
  const SAVE_DELAY = 4000, STALE = 60000; // ms

  const isOn = () => { try { return localStorage.getItem(SKEY) === "on"; } catch (e) { return false; } };
  function turn(on) { try { on ? localStorage.setItem(SKEY, "on") : localStorage.removeItem(SKEY); } catch (e) {} }
  C.synced = isOn;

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

  // ---- helper ----
  async function helper(options) {
    let res;
    try { res = await fetch(HELPER, Object.assign({ cache: "no-store" }, options)); }
    catch (e) { throw new Error("The sync helper isn't answering. It may not be running, or this browser may be blocking it. Your answers are saved here and will sync later."); }
    if (res.status === 409) return null;
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(`The sync helper reported a problem: ${body.error || res.status}`);
    return body;
  }

  // One round: read, merge, save here, then save there if there is anything new. Returns whether this browser got something new.
  async function round() {
    let changed = false;
    for (let tries = 0; tries < 4; tries++) {
      // Two copies when this computer and another both saved while apart.
      const { copies, split, base, pushed: sent } = await helper();
      const remote = copies.length ? copies.reduce(merge) : null;
      const local = C.loadProgress(), merged = remote ? merge(local, remote) : local;
      if (text(merged) !== text(local)) { quiet = true; C.saveProgress(merged); quiet = false; changed = true; }
      if (remote && !split && text(merged) === text(remote)) { pushed = sent; return changed; }
      const log = merged.log || [];
      const saved = await helper({
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ base, message: `${log.length} answers, ${log.filter(e => e[2]).length} right`, progress: JSON.parse(text(merged)) }),
      });
      if (saved) { pushed = saved.pushed; return changed; }
      // Another browser saved in between: start over from its copy.
    }
    throw new Error("Another browser is saving at the same time. Try again in a moment.");
  }

  let quiet = false, pushed = false, timer = 0, running = null, lastSync = 0, error = "";
  // show: reload the page if another browser had something new.
  async function sync(show) {
    clearTimeout(timer); timer = 0;
    while (running) await running;
    if (!isOn()) return;
    let changed = false;
    running = (async () => {
      try { changed = await round(); error = ""; lastSync = Date.now(); }
      catch (e) { error = e.message; }
    })();
    await running;
    running = null;
    if (changed && show) location.reload();
    else paint();
  }
  document.addEventListener("cs336:saved", () => {
    if (quiet || !isOn()) return;
    clearTimeout(timer);
    timer = setTimeout(sync, SAVE_DELAY);
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) { if (timer) sync(); }
    else if (isOn() && Date.now() - lastSync > STALE) sync(true);
  });

  // ---- status, on the Daily Quiz page ----
  function paint() {
    const el = document.getElementById("sync");
    if (!el) return;
    el.hidden = !isOn();
    if (el.hidden) return;
    const time = new Date(lastSync).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    const status = error ? "Not synced." : !lastSync ? "Syncing." : pushed ? `Synced at ${time}.` : `Saved on this computer at ${time}. GitHub can't be reached, so it will go there later.`;
    el.innerHTML = `
      <p role="status">${status}</p>${error ? `<p class="bad" role="alert">${C.esc(error)}</p>` : ""}
      <button type="button" class="btn" data-sync="now">Sync now</button>
      <button type="button" class="btn ghost" data-sync="off">Stop syncing this browser</button>`;
    el.querySelector('[data-sync="now"]').onclick = () => sync(true);
    el.querySelector('[data-sync="off"]').onclick = () => { turn(false); error = ""; paint(); };
  }

  function start() {
    if (document.getElementById("sync") && location.hash === "#sync") {
      turn(true);
      history.replaceState(null, "", location.pathname);
    }
    paint();
    sync(true);
  }
  document.addEventListener("DOMContentLoaded", start);
  window.addEventListener("hashchange", start);
})();
