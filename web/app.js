import { Film, h, num, secs, clock, short, norm, onMind } from "./film.js";

const $ = s => document.querySelector(s);
const root = document.documentElement;
const S = { state: null, film: null, id: null, next: 0, open: false, live: false, playing: false, speed: 1, view: "story", focus: null, hover: null, pick: null, token: 0 };
const SPEEDS = [1, 2, 4, 8, 16];
const MODES = { alone: "one agent, nothing hidden", battle: "the same task, in separate rooms", team: "the first one leads and can ask the others" };
const MARK = new Set(["ctx", "run", "ask", "answer", "check", "dream0", "done"]);

// ---------------------------------------------------------------- talking to the box
const KEY = new URLSearchParams(location.search).get("k"); // sent along too, for browsers that refuse the cookie
async function api(path, body, quiet = body === undefined ? 10 : 40) { // give up after this many seconds without a byte
  const headers = KEY ? { "x-key": KEY } : {}, stop = new AbortController(), parts = [];
  let r, timer;
  const alive = () => { clearTimeout(timer); timer = setTimeout(() => stop.abort(), quiet * 1000); };
  alive();
  try {
    r = await fetch("/api/" + path, { signal: stop.signal, ...(body === undefined ? { headers } : { method: "POST", headers: { ...headers, "content-type": "application/json" }, body: JSON.stringify(body) }) });
    for (const from = r.body.getReader(); ;) {
      alive();
      const { done, value } = await from.read();
      if (done) break;
      parts.push(value);
    }
  } catch {
    throw new Error(stop.signal.aborted ? "The machine did not answer in time." : "The machine cannot be reached. Is the notebook still open?");
  } finally { clearTimeout(timer); }
  const text = await new Blob(parts).text();
  if (r.ok) return { headers: r.headers, text, json: () => JSON.parse(text) };
  let msg = `The machine answered ${r.status}.`;
  try { msg = JSON.parse(text).error || msg; } catch { /* not JSON */ }
  throw Object.assign(new Error(msg), { status: r.status });
}
let toastT;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg; t.hidden = false;
  clearTimeout(toastT); toastT = setTimeout(() => { t.hidden = true; }, 5000);
}
const attempt = fn => async (...a) => { try { return await fn(...a); } catch (e) { toast(e.message); } };

async function refresh() {
  S.state = (await api("state")).json();
  drawRuns(); drawFoot();
  if (!roster.length) drawRoster(); // until the models are there
  if ($("#ready > div").childElementCount !== (S.state.tasks || []).length + 1) drawReady();
  if (S.film) bar();
}

// ---------------------------------------------------------------- the sidebar
const day = s => { const d = new Date(s * 1000); return new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime(); };
function dayName(t) {
  const today = day(Date.now() / 1000), n = Math.round((today - t) / 864e5);
  return n <= 0 ? "Today" : n === 1 ? "Yesterday" : new Date(t).toLocaleDateString("en-GB", { day: "numeric", month: "long" });
}
function outcome(r) {
  if (r.status === "running") return "running";
  if (r.score) {
    const won = r.actors.filter((_, n) => r.score["abcdefgh"[n]]?.ok);
    if (r.actors.length > 1 && r.mode === "battle") return won.length === r.actors.length ? "all passed" : won.length ? won.map(a => a.name).join(", ") + " passed" : "none passed";
    return won.length ? "passed" : "failed";
  }
  if (r.status === "failed") return "gave up";
  return r.status === "stopped" ? "stopped" : r.seconds ? secs(r.seconds) : "";
}
const rows = new Map(); // one row per run, kept and updated in place, so a click is never lost to a redraw
function rowOf(r) {
  let a = rows.get(r.id);
  if (!a) {
    const rm = h("button", "rm", "Delete");
    rm.onclick = attempt(async e => {
      e.preventDefault(); e.stopPropagation();
      if (!rm.dataset.sure) { rm.dataset.sure = 1; rm.textContent = "Really?"; setTimeout(() => { rm.textContent = "Delete"; delete rm.dataset.sure; }, 3000); return; }
      await api(`runs/${r.id}/delete`, {});
      if (S.id === r.id) location.hash = "";
      S.state.runs = S.state.runs.filter(q => q.id !== r.id); drawRuns();
      refresh().catch(() => {});
    });
    a = h("a", "", h("span", "", r.title), h("small"), rm);
    a.href = "#" + r.id; a.title = r.title;
    rows.set(r.id, a);
  }
  const names = [...new Set(r.actors.map(a => short(a.model).replace(/^Qwen/, "") + ({ deepseek: " on DeepSeek", sakana: " on Sakana" }[a.harness] || "")))].join(r.mode === "battle" ? " vs " : ", ");
  const line = [names, outcome(r)].filter(Boolean).join(", ");
  if (a.children[1].textContent !== line) a.children[1].textContent = line;
  a.classList.toggle("on", r.id === S.id);
  return a;
}
function drawRuns() {
  const want = [];
  let last;
  for (const r of S.state.runs) {
    const d = day(r.created);
    if (d !== last) { want.push(dayName(d)); last = d; }
    want.push(rowOf(r));
  }
  if (!S.state.runs.length) want.push("Everything you run is kept here.");
  const key = want.map(w => typeof w === "string" ? w : w.hash).join();
  if (key === S.runsKey) return;
  S.runsKey = key;
  const box = $("#runs"), top = box.scrollTop;
  box.replaceChildren(...want.map(w => typeof w === "string" ? h("h3", "", w) : w));
  box.scrollTop = top;
}
function drawFoot() {
  const s = S.state, p = $("#where");
  p.replaceChildren();
  if (s.engine_error) p.append("The models are not answering. Run the second cell of the notebook again. ");
  else if (s.gpu) p.append(`${s.gpu.replace("NVIDIA ", "")}, ${s.mem?.[0]} of ${Math.round(s.mem?.[1])} GB. `);
  p.append(s.store_error ? `Not saving to Hugging Face: ${s.store_error}` : s.store ? "Every run is saved to your private Hugging Face." : "Runs stay on this machine.");
}

// ---------------------------------------------------------------- asking
let mode = "alone", roster = [];
const models = () => S.state?.models || [];
function drawRoster() {
  const M = models(), box = $("#roster");
  for (const b of $("#modes").querySelectorAll("button")) b.setAttribute("aria-checked", b.dataset.m === mode);
  $("#modehint").textContent = MODES[mode];
  if (!M.length) { box.replaceChildren(h("div", "row", "Waiting for the models to load.")); return; }
  if (!roster.length) roster = M.map(m => ({ model: m.id, harness: "bare" }));
  while (mode !== "alone" && roster.length < 2) roster.push({ model: M[roster.length % M.length].id, harness: "bare" });
  const shown = mode === "alone" ? roster.slice(0, 1) : roster;
  const pick = (val, opts, set, label) => {
    const s = h("select");
    s.setAttribute("aria-label", label);
    for (const [v, t, off] of opts) { const o = h("option", "", t); o.value = v; o.disabled = !!off; s.append(o); }
    s.value = val; s.onchange = () => set(s.value);
    return s;
  };
  box.replaceChildren(...shown.map((r, n) => {
    const out = h("button", "", "Remove"); out.type = "button";
    out.onclick = () => { roster.splice(n, 1); drawRoster(); };
    const speed = M.find(m => m.id === r.model)?.speed;
    const row = h("div", "row",
      pick(r.model, M.map(m => [m.id, short(m.id)]), v => { r.model = v; drawRoster(); }, "Model"), h("span", "role", "on"),
      pick(r.harness, S.state.harnesses.map(x => [x.id, x.name + (x.ready ? "" : " (not installed)"), !x.ready]), v => { r.harness = v; }, "Harness"),
      mode === "team" ? h("span", "role", n ? "helps" : "leads") : null, speed ? h("span", "role pace", `${speed < 10 ? speed.toFixed(0) : Math.round(speed)} tokens a second`) : null, mode !== "alone" && shown.length > 2 ? out : null);
    return row;
  }));
  if (mode !== "alone" && roster.length < 6) {
    const b = h("button", "add", "Add another"); b.type = "button";
    b.onclick = () => { roster.push({ model: M[roster.length % M.length].id, harness: "bare" }); drawRoster(); };
    box.append(b);
  }
}
function drawReady() {
  $("#ready > div").replaceChildren(...(S.state.tasks || []).map(t => {
    const b = h("button", "", h("b", "", t.title), h("span", "", t.task));
    b.onclick = () => begin({ ready: t.id });
    return b;
  }), (() => {
    const b = h("button", "", h("b", "", "A ball in a box"), h("span", "", "Not a language model but a small world model. It watches a ball, learns to guess the next moment, and sometimes dreams with its eyes closed."));
    b.onclick = attempt(async () => { b.disabled = true; try { location.hash = (await api("ball", {})).json().id; refresh(); } finally { b.disabled = false; } });
    return b;
  })());
}
let beginning = false;
const begin = attempt(async extra => {
  if (beginning) return; // one click, one run
  const b = $("#go .main");
  beginning = b.disabled = true; b.textContent = "Beginning"; $("#err").textContent = "";
  try {
    const actors = mode === "alone" ? roster.slice(0, 1) : roster;
    const r = (await api("runs", { mode, actors, thinking: $("#thinking").checked, dream: $("#dream").checked, ...extra })).json();
    if (extra.task) $("#task").value = "";
    location.hash = r.id;
    refresh().catch(() => {});
  } finally { beginning = b.disabled = false; b.textContent = "Begin"; }
});

// ---------------------------------------------------------------- opening a run
/** A link can point at a run, or at one word in it: #run or #run@line */
function open(hash = location.hash) {
  const [id, line] = hash.slice(1).split("@");
  if (id && id === S.id && S.film?.ticks.length) return line ? moveTo(+line) : go(S.film.ticks.length - 1, { jump: true, live: S.open });
  return show(id || null, line && +line);
}
function moveTo(line) {
  const t = S.film.ticks.find(t => t.A && t.ev.i >= line);
  if (!t) return go(S.film.ticks.length - 1, { jump: true });
  S.focus = t.A;
  go(t.i, { ghost: true, jump: true });
}
async function show(id, line) {
  const token = ++S.token;
  Object.assign(S, { id, film: null, next: 0, open: true, live: true, playing: false, focus: null, hover: null, pick: null });
  document.body.classList.remove("open");
  $("#ask").hidden = $("#menu2").hidden = !!id;
  for (const q of ["#film", "#mind", "#time"]) $(q).hidden = !id;
  if (S.state) drawRuns();
  if (!id) { $("#task").focus(); return; }
  $("#cols").replaceChildren(); $("#cols").classList.remove("ghost");
  $("#title").textContent = S.state?.runs.find(r => r.id === id)?.title || "";
  setView("story");
  const f = S.film = new Film($("#cols"));
  f.oncontext = t => { inspect(t); setView("context"); };
  f.onfile = (A, path, t) => { S.path = path; S.focus = A; inspect(t); setView("files"); };
  let first = true, bad = 0;
  while (token === S.token) {
    let r, text;
    try {
      r = await api(`runs/${id}/log?n=${S.next}&wait=${first ? 0 : 8}`, undefined, first ? 10 : 14);
      text = r.text;
      bad = 0;
    } catch (e) {
      if (token !== S.token) return;
      if (e.status === 404) { toast(e.message); location.hash = ""; return; }
      if (e.status === 401) { toast(e.message); return; }
      if (++bad === 2) toast(`${e.message} Trying again.`);
      await new Promise(z => setTimeout(z, Math.min(8000, 500 * 2 ** bad)));
      continue;
    }
    if (token !== S.token) return;
    const was = f.ticks.length;
    for (const l of text.split("\n")) if (l) f.add(JSON.parse(l));
    S.next = +r.headers.get("x-next");
    const open = r.headers.get("x-open") === "1", more = S.next < +r.headers.get("x-total");
    if (was === 0 && f.ticks.length) { began(f); }
    if (f.ticks.length !== was) S.dirty = true;
    if (first && !more) {
      first = false;
      S.live = open;
      if (line) moveTo(line); else { f.seek(f.ticks.length - 1); land(); S.dirty = true; }
    }
    if (open !== S.open || !more) { const ended = S.open && !open; S.open = open; bar(); if (ended) refresh().catch(() => {}); }
    if (!open && !more) { await new Promise(z => { S.wake = z; }); } // finished: sleep until someone says or reads something
  }
}
function began(f) {
  $("#title").textContent = f.meta.title;
  document.body.classList.toggle("solo", f.order.length === 1);
  document.body.classList.toggle("worlds", f.meta.mode === "world");
  S.focus = f.order[0];
  for (const A of f.order) A.head.addEventListener("click", () => { S.focus = A; S.pick = null; S.dirty = true; });
}

// ---------------------------------------------------------------- moving through time
function go(i, how = {}) {
  const f = S.film;
  if (!f) return;
  S.pick = how.pick || null;
  S.live = !!how.live;
  if (!how.play) S.playing = false;
  $("#cols").classList.toggle("ghost", !!how.ghost);
  f.seek(i);
  const here = `#${S.id}` + (how.ghost ? `@${f.ticks[i]?.ev.i}` : "");
  if (location.hash !== here) history.replaceState(null, "", here);
  if (how.jump) { for (const A of f.order) A.follow = true; land(); } else if (!how.still) f.scroll();
  S.dirty = true;
  bar();
}
/** Blocks off screen only have a guessed height, so settle over a few frames. */
function land(n = 4) { S.film?.scroll(true); if (n) requestAnimationFrame(() => land(n - 1)); }
/** Look at one moment without folding away what came after it. */
function inspect(tick, pick) { if (tick.A) S.focus = tick.A; go(tick.i, { ghost: true, still: true, pick }); }

function play() {
  const f = S.film;
  if (!f) return;
  if (S.playing) { S.playing = false; bar(); return; }
  if (f.cur >= f.ticks.length - 1) go(0, { jump: true });
  S.playing = true; S.live = false; S.pick = null;
  $("#cols").classList.remove("ghost");
  for (const A of f.order) A.follow = true;
  S.at = f.ticks[Math.max(0, f.cur)].rt;
  bar();
}
let then = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(100, now - then); then = now;
  const f = S.film;
  if (!f || !f.ticks.length) return;
  const end = f.ticks.length - 1;
  if (S.playing) {
    S.at += dt * S.speed;
    const i = f.atTime(S.at);
    if (i !== f.cur) { f.seek(i); f.scroll(); S.dirty = true; }
    if (i >= end) { S.playing = false; S.live = S.open; bar(); }
  } else if (S.live && f.cur < end) { // catch up gently, so words arrive one by one
    f.seek(f.cur + Math.max(1, Math.ceil((end - f.cur) / 14)));
    f.scroll(); S.dirty = true;
  }
  if (S.dirty && now - (S.drawn || 0) > 70) { S.dirty = false; S.drawn = now; draw(); }
}
function step(d, big) {
  const f = S.film, A = S.focus;
  if (!f || !A) return;
  let t = f.last(A, f.cur), n = t ? t.n + d : 0;
  while (A.ticks[n] && !(big ? MARK.has(A.ticks[n].k) : A.ticks[n].rec || A.ticks[n].k === "run" || A.ticks[n].k === "read" || A.ticks[n].k === "world")) n += d;
  t = A.ticks[Math.max(0, Math.min(n, A.ticks.length - 1))];
  A.follow = true;
  go(t.i, { ghost: true });
}

// ---------------------------------------------------------------- drawing
function draw() {
  heads();
  for (const A of S.film.order) if (A.frame) world(A);
  mind(); reel();
  if (S.view !== "story") sheet();
}
function bar() {
  $("#play").textContent = S.playing ? "Pause" : "Play";
  $("#live").hidden = !S.open; $("#live").classList.toggle("on", S.live);
  $("#stop").hidden = !S.open;
  if (!S.open) { $("#stop").disabled = false; $("#stop").textContent = "Stop"; }
  const f = S.film, to = f?.meta?.mode;
  $("#saytext").placeholder = to === "battle" ? "Say something more to all of them" : to === "team" ? `Say something more to ${f.order[0].name}` : "Say something more";
  $("#say").hidden = S.open || !S.state?.runs.find(r => r.id === S.id)?.alive;
  S.dirty = true;
}
function heads() {
  const f = S.film, many = f.order.length > 1;
  for (const A of f.order) {
    A.col.classList.toggle("on", A === S.focus && many);
    const st = f.status(A), bits = [...(Array.isArray(st) ? st : [st])];
    const over = f.cur >= f.ticks.length - 1 && !S.open;
    let tok = 0, turns = 0, t = A.now;
    while (t && !t.rec) t = A.ticks[t.n - 1];
    if (t) { tok = t.rec.n + 1; turns = t.rec.C.turn; }
    const el = [...bits];
    if (tok) el.push(`${bits[0] ? ", " : ""}${num(tok)} tokens, ${turns} turn${turns === 1 ? "" : "s"}`);
    if (over && f.meta.mode === "battle") {
      const b = h("button", "", f.crown === A.id ? "your winner" : "pick as winner");
      if (f.crown === A.id) b.className = "on";
      b.onclick = attempt(async e => { e.stopPropagation(); await api(`runs/${S.id}/crown`, { a: A.id }); f.crown = A.id; S.dirty = true; });
      el.push(b);
    }
    A.st.replaceChildren(...el);
    if (many) {
      let at = A.now;
      while (at?.side) at = A.ticks[at.n - 1];
      const m = moment(A, at);
      A.ml.textContent = m ? thoughts(A, m).slice(0, 5).map(w => w.w).join("  ") : "";
    }
  }
}

/** One step of a world model: its guess beside the truth, in the same ink. */
function world(A) {
  const t = S.film.page(A);
  if (!t) return;
  const e = t.ev, see = h("pre");
  if (e.see !== undefined) [...e.see].forEach((c, n) => { const b = e.bits?.[n] ?? 0; see.append(h("span", "s" + (b < 0.3 ? 0 : b < 1 ? 1 : b < 2.5 ? 2 : b < 5 ? 3 : 4) + (c.trim() ? " solid" : b > 1 ? " gone" : ""), c)); });
  A.frame.replaceChildren(
    h("figure", "", h("figcaption", "", e.dream ? `dreams, step ${e.dream}` : "expects"), h("pre", "", e.expect ?? "")),
    h("figure", e.dream ? "shut" : "", h("figcaption", "", e.dream ? "eyes closed" : "sees"), e.dream ? h("pre", "", (e.expect ?? "").replace(/[^\n]/g, " ")) : see));
}

/** Everything known about one instant of one agent. */
function moment(A, tick, pick) {
  if (pick) {
    const C = pick.C, rows = [], near = [];
    for (let p = pick.pos; p > pick.pos - 24 && p >= 0; p--) {
      const l = C.lens[p];
      if (l) rows.push({ ids: l[0], conf: l[1], age: pick.pos - p });
      if (pick.pos - p < 12) near.push(C.ids[p]);
    }
    return { reading: true, C, pos: pick.pos, id: pick.id, bits: pick.bits, rows, near, n: C.start };
  }
  let t = tick;
  const work = !t?.side;
  while (t && ((!t.rec && t.k !== "read") || (work && t.side))) t = A.ticks[t.n - 1];
  if (!t) return null;
  if (t.k === "read") {
    const C = A.calls[t.ev.c], pos = t.ev.at + t.ev.bits.length - 1;
    return moment(A, null, { C, pos, id: C.ids[pos], bits: C.bits[pos] });
  }
  const rec = t.rec, rows = [], near = [];
  for (let q = rec.q; q > rec.q - 24 && q >= 0; q--) {
    const r = rec.C.said[q];
    if (r.ev.lens) rows.push({ ids: r.ev.lens, conf: r.ev.conf, age: rec.q - q });
    if (rec.q - q < 14) near.push(r.id);
  }
  return { rec, C: rec.C, pos: rec.pos, id: rec.id, bits: rec.bits, rows, near, n: rec.n };
}
function thoughts(A, m) {
  const info = S.film.models[A.model];
  if (!info || !m.rows.length) return [];
  const now = new Set(m.near.map(i => norm(S.film.word(i))).filter(Boolean));
  // a word split across tokens is still a word just said
  for (const w of S.film.text([...m.near].reverse()).toLowerCase().split(/[^\p{L}']+/u)) if (w.length > 2) now.add(w);
  return onMind(S.film, m.rows, 0, info.layers, now);
}
const seen = w => w.replace(/[\p{Co}\p{Cn}\p{Cc}\ufffd]/gu, c => c === "\n" || c === "\t" ? c : "\u25e6").replace(/\n/g, "\u21b5").replace(/\t/g, "\u21e5").replace(/^ /, "\u00b7") || "\u00b7";
const pct = p => p >= 0.995 ? "100%" : p >= 0.1 ? `${Math.round(p * 100)}%` : `${(p * 100).toFixed(1)}%`;

function mind() {
  const f = S.film, A = S.hover?.A || S.focus;
  if (!A) return;
  const src = S.hover || {};
  if (A.steps) return worldMind(A);
  let at = f.last(A, f.cur);
  if (S.live || S.playing || f.cur === f.ticks.length - 1) while (at?.side) at = A.ticks[at.n - 1]; // side talk only when you point at it
  const m = src.tick || src.pick ? moment(A, src.tick, src.pick) : moment(A, at, S.pick);
  S.moment = m; S.momentA = A;
  const info = f.models[A.model] || { layers: [] };
  $("#mindtitle").textContent = (f.order.length > 1 ? `On ${A.name}'s mind` : "On its mind") + (m?.reading ? " while reading" : "");
  $("#mind").classList.toggle("blank", !m);
  if (!m) { $("#words").replaceChildren(h("li", "none", over(f, A) ? "It never got to think." : "Nothing yet.")); return; }

  // words it is holding but not saying
  const T = thoughts(A, m).slice(0, 7), top = T[0]?.s || 1;
  $("#words").replaceChildren(...T.map(w => {
    const later = (A.saidAt.get(w.key) || []).find(n => n > m.n);
    const li = h("li", "", w.w, w.han ? h("i", "", w.han) : null, later !== undefined ? h("small", "", later - m.n === 1 ? "says it next" : `says it ${num(later - m.n)} tokens later`) : null);
    li.style.opacity = (0.35 + 0.65 * Math.sqrt(w.s / top)).toFixed(2);
    return li;
  }));

  // from the last layer down
  const L = info.layers, lens = m.rows[0]?.age === 0 ? m.rows[0] : null;
  $("#lenskind").textContent = info.lens ? `${info.lens}, ${info.depth} layers` : "";
  const rows = [h("div", "top", h("span", "", m.reading ? "reads" : "says"), h("b", "", seen(f.word(m.id))))];
  if (lens) for (let l = L.length - 1; l >= 0; l--) {
    const per = lens.ids.length / L.length, words = h("span");
    for (let r = 0; r < Math.min(per, 4); r++) {
      const id = lens.ids[l * per + r], g = f.gloss(id), e = h("em", "", seen(f.word(id)).replace(/^\u00b7(?=.)/, ""), g ? h("u", "", g) : null);
      e.style.color = r ? "var(--i55)" : `color-mix(in srgb, var(--ink) ${Math.round(58 + 0.42 * Math.min(100, lens.conf[l] * 2))}%, var(--paper))`;
      words.append(e);
    }
    rows.push(h("div", "", h("span", "", String(L[l])), words));
  }
  $("#layers").replaceChildren(...rows);

  // the road not taken
  const alt = $("#alts"), head = alt.previousElementSibling;
  if (m.reading) {
    head.textContent = "Was it expecting this word?";
    const p = m.bits === undefined ? null : 2 ** -m.bits;
    alt.replaceChildren(p === null ? "Nothing came before it." : p > 0.5 ? `Yes. It gave it ${pct(p)}.` : p > 0.05 ? `Partly. It gave it ${pct(p)}.` : `No. It gave it ${p < 0.001 ? "less than 0.1%" : pct(p)}.`);
  } else {
    head.textContent = "What it could have said";
    const list = m.rec.ev.alt.slice(0, 5);
    if (!list.some(([i]) => i === m.id)) list.push([m.id, m.rec.ev.p]);
    alt.replaceChildren(...list.map(([id, p]) => {
      const i = h("i"); i.style.width = `${Math.max(1, p * 100)}%`;
      return h("div", id === m.id ? "" : "no", h("span", "", seen(f.word(id))), i, h("span", "", pct(p)));
    }));
  }

  // in sentences
  const can = !!info.reader, D = (A.deep || []).filter(d => d.c === m.C.c);
  const near = D.filter(d => d.pos <= m.pos).sort((a, b) => b.pos - a.pos)[0];
  $("#deepgo").hidden = !can; $("#mind").classList.toggle("noreader", !can);
  if (!can) $("#deep").textContent = `No one has trained a sentence reader for ${short(A.model)} that works.`;
  else if (near) {
    const away = m.pos - near.pos;
    $("#deep").replaceChildren(near.text, h("small", "", `Layer ${near.layer}, ${away ? `read ${num(away)} tokens earlier` : "read at this word"}. Another model's description of the vector, so take it as a hint, not a quote.`));
  } else $("#deep").textContent = S.reading === m.C.c ? "Being read, one word at a time in between the model's own. That takes a minute or two." : "Not read yet.";

  // how full is its head
  const said = m.rec ? m.pos - m.C.n + 1 : 0, all = m.C.n + said, win = f.meta.window || 32768;
  $("#ctxline").textContent = `Sees ${num(all)} tokens, room for ${num(win)}`;
  const seg = (n, a) => { const i = h("i"); i.style.width = `${n / win * 100}%`; i.style.opacity = a; return i; };
  $("#ctxbar").replaceChildren(seg(m.C.from, .35), seg(m.C.n - m.C.from, .65), seg(said, 1));
}

const over = (f, A) => !S.open && f.cur >= f.ticks.length - 1 && !A.said.length;
function worldMind(A) {
  $("#mind").classList.remove("blank");
  $("#mindtitle").textContent = "What probes read in its hidden state";
  let t = S.film.page(A);
  while (t && !t.ev.mind) { do t = A.ticks[t.n - 1]; while (t && t.k !== "world"); }
  $("#words").replaceChildren(...(t?.ev.mind || []).map(([w, s]) => { const li = h("li", "", w); li.style.opacity = (0.3 + 0.7 * s).toFixed(2); return li; }));
}

// ---- the whole run as one strip
let ink = "#fff", pap = "#000";
function colours() { const c = getComputedStyle(document.body); ink = c.color; pap = c.backgroundColor; S.dirty = true; }
const LANE = 20;
function reel() {
  const f = S.film, box = $("#reel"), c = box.firstElementChild, W = box.clientWidth, n = f.order.length, H = n * LANE + (n - 1) * 3;
  if (!W) return;
  const q = devicePixelRatio || 1;
  if (c.width !== Math.round(W * q) || c.height !== Math.round(H * q)) { c.width = Math.round(W * q); c.height = Math.round(H * q); c.style.height = H + "px"; }
  const g = c.getContext("2d"), end = Math.max(1, f.rt);
  g.setTransform(q, 0, 0, q, 0, 0); g.clearRect(0, 0, W, H); g.fillStyle = ink;
  const at = S.playing ? S.at : f.cur >= 0 ? f.ticks[f.cur].rt : 0, now = Math.min(W - 1, at / end * (W - 2));
  f.order.forEach((A, r) => {
    const y = r * (LANE + 3), sum = new Float32Array(Math.ceil(W / 2) + 1), cnt = new Uint16Array(sum.length), loud = new Uint8Array(sum.length);
    for (const t of A.ticks) {
      const x = Math.floor(t.rt / end * (W - 2) / 2);
      if (t.rec) { sum[x] += t.bits; cnt[x]++; if (t.rec.mode !== "thinks") loud[x] = 1; }
      else if (t.k === "world" && t.bits !== undefined) { sum[x] += t.bits / 4; cnt[x]++; loud[x] = 1; }
    }
    for (let x = 0; x < sum.length; x++) {
      if (!cnt[x]) continue;
      const v = Math.min(1, sum[x] / cnt[x] / 1.6), past = x * 2 <= now;
      g.globalAlpha = (past ? 1 : .3) * (loud[x] ? 1 : .55);
      const hh = 1.5 + v * (LANE - 6);
      g.fillRect(x * 2, y + LANE - 4 - hh, 1.4, hh);
    }
    for (const t of A.ticks) { // a line under the strip while a command runs, a full stroke where something failed
      const x = t.rt / end * (W - 2);
      if (t.k === "run" && t.ev.start) { g.globalAlpha = x <= now ? 1 : .3; g.fillRect(x, y + LANE - 2, 4, 2); }
      if (t.fail) { g.globalAlpha = x <= now ? 1 : .3; g.fillRect(x, y, 2, LANE); }
    }
  });
  g.globalAlpha = 1; g.fillStyle = pap; g.fillRect(now - 2, 0, 5, H); g.fillStyle = ink; g.fillRect(now, 0, 1, H);
  box.setAttribute("aria-valuemax", f.ticks.length); box.setAttribute("aria-valuenow", f.cur);
}
function tipAt(x) {
  const f = S.film, W = $("#reel").clientWidth, tip = $("#tip");
  const i = f.atTime(x / W * f.rt), t = f.ticks[Math.max(0, i)];
  let A = t.A || S.focus, u = f.last(A, i);
  while (u && !u.rec && u.k !== "run") u = A.ticks[u.n - 1];
  let txt = "";
  if (u?.rec) txt = `${({ thinks: "thinks", says: "says" })[u.rec.mode] || "acts"}: ` + f.text(u.rec.C.said.slice(Math.max(0, u.rec.q - 14), u.rec.q + 6).map(r => r.id)).replace(/\s+/g, " ").trim();
  else if (A.steps) txt = S.film.status({ ...A, now: f.last(A, i) });
  else if (u) txt = u.ev.start ? "runs: " + u.ev.cmd.slice(0, 100) : u.ev.code ? "it failed" : "the result is back";
  tip.textContent = `${clock(t.t / 1000)}  ${f.order.length > 1 ? A.name + " " : ""}${txt}`;
  tip.hidden = false;
  tip.style.left = `${Math.max(120, Math.min(W - 120, x))}px`;
}

// ---------------------------------------------------------------- the other three ways to look
function setView(v) {
  S.view = v;
  for (const b of $("#views").children) b.setAttribute("aria-selected", b.dataset.v === v);
  $("#sheet").hidden = v === "story";
  S.sheetKey = null; S.dirty = true;
  if (S.film && v === "story") land();
}
function sheet() {
  const f = S.film, A = S.focus, box = $("#sheet");
  if (!A) return;
  if (S.view === "context") {
    let t = f.last(A, f.cur);
    while (t && !t.rec && t.k !== "ctx" && t.k !== "read") t = A.ticks[t.n - 1];
    const C = t && (t.rec ? t.rec.C : A.calls[t.ev.c]);
    if (!C) { box.replaceChildren(h("p", "lead", "It has not been shown anything yet.")); return; }
    const said = t.rec ? t.rec.q + 1 : 0;
    const key = `c${A.id}${C.c}`;
    if (S.sheetKey !== key) {
      S.sheetKey = key;
      box.replaceChildren(h("p", "lead", `This is all ${A.name === undefined ? "it" : "the model"} can see, exactly as the harness wrapped it. Pale parts it had already read on an earlier turn, dark parts are new.`));
      let i = 0;
      while (i < C.ids.length) {
        let e = i + 1;
        while (e < C.ids.length && f.word(C.ids[e]) !== "<|im_start|>") e++;
        const role = f.word(C.ids[i]) === "<|im_start|>" ? f.word(C.ids[i + 1]) : "";
        const cut = Math.max(i, Math.min(e, C.from));
        const pre = h("pre");
        if (cut > i) { const o = h("span", "s0", f.text(C.ids.slice(i, cut))); pre.append(o); }
        if (cut < e) pre.append(f.text(C.ids.slice(cut, e)));
        box.append(h("div", "seg", h("div", "v", role), pre));
        i = e;
      }
      S.tailSpan = h("span"); box.lastElementChild.lastElementChild.append(S.tailSpan);
      requestAnimationFrame(() => { box.scrollTop = box.scrollHeight; });
    }
    S.tailSpan.textContent = f.text(C.said.slice(0, said).map(r => r.id));
  } else if (S.view === "wire") {
    const key = "w" + A.id;
    if (S.sheetKey !== key) {
      S.sheetKey = key; S.wireN = 0;
      box.replaceChildren(h("p", "lead", "Everything that passed between the harness, the model and the machine, in order. Click a line to unfold it."), h("div", "wire"));
    }
    const w = box.lastElementChild;
    while (S.wireN < A.wire.length) {
      const e = A.wire[S.wireN++], c = h("div", "c2", e.text);
      c.onclick = () => c.classList.toggle("open");
      const row = h("div", "row", h("div", "c0", clock(e.tick.t / 1000)), h("div", "c0", e.who), c);
      row.i = e.tick.i; w.append(row);
    }
    for (const r of w.children) r.classList.toggle("x", r.i > f.cur);
    if (S.live || S.playing) box.scrollTop = box.scrollHeight;
  } else {
    const now = new Map(Object.entries(f.meta.files || {}).filter(([, v]) => v !== null).map(([p, text]) => [p, { path: p, text, given: true }]));
    for (const B of f.meta.mode === "team" ? f.order : [A]) for (const e of B.files) if (e.tick.i <= f.cur) e.op === "gone" ? now.delete(e.path) : now.set(e.path, e);
    const list = [...now.values()], cur = now.get(S.path) || list.at(-1);
    const key = "f" + A.id + list.map(e => e.path + (e.tick?.i ?? "")).join() + cur?.path;
    if (S.sheetKey === key) return;
    S.sheetKey = key;
    if (!cur) { box.replaceChildren(h("p", "lead", "The folder is empty at this moment.")); return; }
    const nav = h("nav", "", ...list.map(e => { const b = h("button", e === cur ? "on" : "", e.path); b.onclick = () => { S.path = e.path; S.dirty = true; }; return b; }));
    const marks = cur.marks || [], pre = h("pre", "", ...(cur.text ?? `(${num(cur.size || 0)} bytes, not text)`).split("\n").map((l, n) =>
      h("span", "ln" + (cur.given || marks.some(([a, b]) => n >= a && n < b) ? cur.given ? "" : " new" : ""), l || " ")));
    box.replaceChildren(h("p", "lead", cur.given ? `${cur.path}, as it was given.` : `${cur.path} at this moment. Marked lines are the ones just changed.`), h("div", "files", nav, pre));
  }
}

// ---------------------------------------------------------------- hands on the machine
function wire() {
  for (const b of document.querySelectorAll("#papers button")) b.onclick = () => { localStorage.paper = root.dataset.paper = b.dataset.p; colours(); };
  $("#new").onclick = () => { if (location.hash) location.hash = ""; else show(null); };
  for (const b of document.querySelectorAll(".menu")) b.onclick = e => { e.stopPropagation(); document.body.classList.toggle("open"); };
  $("#stage").addEventListener("click", () => document.body.classList.remove("open"));
  $("#modes").onclick = e => { if (e.target.dataset.m) { mode = e.target.dataset.m; drawRoster(); } };
  $("#hascheck").onchange = e => { $("#check").hidden = !e.target.checked; if (e.target.checked) $("#check").focus(); };
  $("#form").onsubmit = e => {
    e.preventDefault();
    const task = $("#task").value.trim();
    if (!task) { $("#err").textContent = "Write a task first, or pick one below."; $("#task").focus(); return; }
    begin({ task, check: $("#hascheck").checked ? $("#check").value : "" });
  };
  $("#task").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#form").requestSubmit(); } };
  $("#views").onclick = e => { if (e.target.dataset.v) setView(e.target.dataset.v); };
  $("#play").onclick = play;
  $("#live").onclick = () => { S.playing = false; for (const A of S.film.order) A.follow = true; go(S.film.ticks.length - 1, { live: true, jump: true }); };
  $("#stop").onclick = attempt(async () => {
    const b = $("#stop"); b.disabled = true; b.textContent = "Stopping";
    try { await api(`runs/${S.id}/stop`, {}); } catch (e) { b.disabled = false; b.textContent = "Stop"; throw e; }
  });
  // a button that was clicked should not swallow the space bar afterwards
  document.addEventListener("click", e => { if (e.detail) e.target.closest?.("#film button, #time button")?.blur(); });
  $("#speed").onclick = () => { S.speed = SPEEDS[(SPEEDS.indexOf(S.speed) + 1) % SPEEDS.length]; $("#speed").textContent = S.speed + "x"; };
  $("#ctxline").onclick = () => setView("context");
  $("#say").onsubmit = attempt(async e => {
    e.preventDefault();
    const text = $("#saytext").value.trim();
    if (!text) return;
    await api(`runs/${S.id}/say`, { text });
    $("#saytext").value = ""; S.live = S.open = true; bar(); S.wake?.(); refresh();
  });
  $("#deepgo").onclick = attempt(async () => {
    const m = S.moment, A = S.momentA, b = $("#deepgo");
    if (!m) return;
    b.disabled = true; b.textContent = "Reading"; S.reading = m.C.c; S.dirty = true;
    try { await api(`runs/${S.id}/read`, { a: A.id, c: m.C.c, pos: m.pos }); S.wake?.(); }
    finally { b.disabled = false; b.textContent = "Read this moment"; S.reading = null; S.dirty = true; }
  });

  // point at a word to see the mind behind it, click to stay there
  const cols = $("#cols"), recOf = e => e.target.closest?.("span[data-k]")?.rec;
  const src = (r, el) => {
    if (r.said) return { A: r.tick.A, tick: r.tick };
    return r.read ? { A: r.tick.A, pick: r } : null;
  };
  cols.addEventListener("mouseover", e => { const r = recOf(e); if (r && !S.playing) { S.hover = src(r); S.dirty = true; } });
  cols.addEventListener("mouseout", () => { if (S.hover) { S.hover = null; S.dirty = true; } });
  cols.addEventListener("click", e => {
    const r = recOf(e);
    if (!r || getSelection().toString()) return;
    if (r.said) inspect(r.tick);
    else if (r.read) inspect(r.C.reads.find(t => r.pos >= t.ev.at && r.pos < t.ev.at + t.ev.bits.length) || r.C.tick, r);
  });

  // the strip
  const re = $("#reel");
  const x = e => Math.max(0, Math.min(re.clientWidth, e.clientX - re.getBoundingClientRect().left));
  let held = false;
  re.onpointerdown = e => { held = true; re.setPointerCapture(e.pointerId); go(S.film.atTime(x(e) / re.clientWidth * S.film.rt), { jump: true }); };
  re.onpointermove = e => { if (!S.film?.ticks.length) return; tipAt(x(e)); if (held) go(S.film.atTime(x(e) / re.clientWidth * S.film.rt), { jump: true }); };
  re.onpointerup = re.onpointercancel = () => { held = false; };
  re.onpointerleave = () => { $("#tip").hidden = true; };

  addEventListener("keydown", e => {
    if (!S.film || e.target.matches("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === " " && !e.target.matches("button, a")) { e.preventDefault(); play(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); step(1, e.shiftKey); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); step(-1, e.shiftKey); }
    else if (e.key === "Home") go(0, { jump: true });
    else if (e.key === "End") go(S.film.ticks.length - 1, { jump: true, live: S.open });
    else if (e.key === "Escape") setView("story");
  });
  addEventListener("resize", () => { S.dirty = true; });
  addEventListener("hashchange", () => open());
}

wire(); colours();
requestAnimationFrame(frame);
open();
(async () => { // ask how things are, every five seconds, one question at a time
  for (let bad = 0; ; await new Promise(z => setTimeout(z, bad && !S.state ? 1000 : 5000))) {
    if (document.hidden && S.state) continue;
    try { await refresh(); if (bad || !S.film) bar(); bad = 0; }
    catch (e) { if (++bad > 1 || !S.state) $("#where").textContent = e.status === 401 ? e.message : `${e.message} Trying again.`; }
  }
})();
window.BW = S; // for the curious
