// A film is a log turned into something you can scrub.
// Every line of the log becomes one tick. Every tick knows which pieces of the
// page it puts there. Moving the cursor only shows or hides pieces, so going
// back in time costs the same as going forward, and live is just the last tick.

export const h = (tag, cls, ...kids) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  for (const k of kids) if (k != null) e.append(k);
  return e;
};
export const num = n => n.toLocaleString("en-US");
export const secs = s => s < 59.95 ? `${Math.round(s * 10) / 10} s` : `${Math.floor(Math.round(s) / 60)} min ${Math.round(s) % 60} s`;
export const clock = s => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`.replace(":60.0", ":59.9");
export const short = m => (m || "").split("/").pop();

const ROLE = { bare: "Bare", deepseek: "DeepSeek Harness", sakana: "Sakana Code" };
const GAP = 700;           // silences longer than this are cut in the replay
const SAID = [0.12, 0.6, 1.5, 3];
const READ = [0.4, 2, 5, 9];
const level = (bits, cut) => { let i = 0; while (i < 4 && bits >= cut[i]) i++; return i; };

/** Is this unfinished command in the middle of a heredoc? The harness asks the same question. */
function inFile(code) {
  let until = null;
  for (const line of code.split("\n")) {
    if (until !== null) { if (line.trim() === until) until = null; }
    else until = line.match(/<<-?\s*(['"]?)([A-Za-z_]\w*)\1/)?.[2] ?? null;
  }
  return until !== null;
}

const td = new TextDecoder();
const unhex = s => Uint8Array.from(s.match(/../g) || [], b => parseInt(b, 16));

export class Film {
  constructor(cols, onseek) {
    this.cols = cols; this.onseek = onseek;
    this.voc = {}; this.ticks = []; this.actors = {}; this.order = [];
    this.meta = null; this.rt = 0; this.lastT = 0; this.cur = -1; this.models = {}; this.turns = [];
  }

  // ---- words
  word(id) { const v = this.voc[id]; return v === undefined ? "" : typeof v === "string" ? v : v[0]; }
  gloss(id) { const v = this.voc[id]; return Array.isArray(v) ? v[1] : ""; }
  text(ids) {
    let out = "", held = [];
    const flush = () => { if (held.length) { out += td.decode(Uint8Array.from(held)); held = []; } };
    for (const i of ids) {
      const w = this.word(i);
      if (w[0] === "\0") held.push(...unhex(w.slice(1))); else { flush(); out += w; }
    }
    flush();
    return out;
  }

  // ---- one line of the log
  add(ev) {
    if (ev.k === "voc") { Object.assign(this.voc, ev.v); return; }
    const gap = this.ticks.length ? Math.max(0, ev.t - this.lastT) : 0;
    this.lastT = ev.t;
    this.rt += Math.min(gap, GAP);
    const A = this.actors[ev.a];
    const tick = { i: this.ticks.length, t: ev.t, rt: this.rt, k: ev.k, A, ev, els: [] };
    this.ticks.push(tick);
    if (A) { tick.n = A.ticks.length; A.ticks.push(tick); }
    const f = this["on_" + ev.k];
    if (f) f.call(this, ev, tick, A);
    tick.side = !!(ev.c && A?.calls[ev.c]?.T.side);
    for (const e of tick.els) e.classList.add("x");
  }

  on_begin(ev) {
    this.meta = ev;
    for (const m of ev.models || []) this.models[m.id] = m;
    for (const c of ev.actors) {
      const A = { ...c, ticks: [], calls: {}, talks: [], T: null, said: [], reads: [], files: [], wire: [], sents: [], saidAt: new Map() };
      if (c.harness === "world") A.steps = [];
      const st = h("span", "st"), ml = h("div", "ml"), scroll = h("div", "scroll");
      const head = h("header", "", h("b", "nm", c.name), h("span", "", A.steps ? c.model : `${short(c.model)} on ${ROLE[c.harness] || c.harness}`), st, ml);
      A.col = h("section", "col", head, scroll);
      A.head = head; A.st = st; A.ml = ml; A.shown = new Set(); A.scroll = scroll;
      A.follow = true;
      scroll.addEventListener("wheel", e => { if (e.deltaY < 0) A.follow = false; }, { passive: true });
      scroll.addEventListener("touchmove", () => { A.follow = false; }, { passive: true });
      scroll.addEventListener("scroll", () => {
        if (!A.follow && A.tail && A.tail.getBoundingClientRect().bottom < scroll.getBoundingClientRect().bottom) A.follow = true;
      }, { passive: true });
      if (A.steps) scroll.before(A.frame = h("div", "world")); // pinned above its notes
      this.actors[c.id] = A; this.order.push(A); this.cols.append(A.col);
    }
    if (ev.mode !== "world") this.sent(ev.mode === "team" ? [this.order[0]] : this.order, this.ticks.at(-1), ev.task);
  }
  /** Your words are on the page the moment you send them. When the model reads them,
   *  the same words in its own ink take their place. */
  sent(who, tick, text) {
    for (const A of who) {
      if (A.T) A.T.block = null;
      const T = A.T; A.T = null;
      const bl = this.open(A, tick, "you");
      A.T = T;
      bl.t.append(text.trim());
      A.pending = bl.b;
      A.sents.push({ i: tick.i, b: bl.b });
    }
  }

  // ---- blocks
  open(A, tick, verb, cls = verb) {
    const t = h("div", "t"), b = h("div", `b ${cls}`, h("div", "v", verb), t);
    (A.T?.box || A.scroll).append(b);
    tick.els.push(b);
    const bl = { b, t, verb, cls, n: 0, tick };
    if (A.T) A.T.block = bl;
    return bl;
  }
  line(A, tick, verb, ...kids) {
    const bl = this.open(A, tick, verb, "line");
    bl.t.append(...kids);
    if (A.T) A.T.block = null;
    return bl;
  }
  token(bl, id, tick, rec, lv, extra = "") {
    const w = this.word(id);
    let s;
    if (w[0] === "\0") { // part of a character: join it to its neighbours
      const p = bl.partial;
      if (p) {
        p.bytes.push(...unhex(w.slice(1)));
        p.s.textContent = td.decode(Uint8Array.from(p.bytes));
        rec.el = p.s;
        return p.s;
      }
      s = h("span", "s" + lv + extra);
      bl.partial = { s, bytes: [...unhex(w.slice(1))] };
    } else {
      bl.partial = null;
      s = h("span", "s" + lv + extra, bl.n ? w : w.replace(/^\s+/, ""));
    }
    s.dataset.k = "";
    s.rec = rec; rec.el = s; rec.tick = tick;
    bl.t.append(s);
    bl.n++;
    tick.els.push(s);
    return s;
  }
  fold(bl, max) {
    if (bl.t.childNodes.length < max || bl.more) return;
    bl.b.classList.add("long");
    bl.more = h("button", "more", "Show all");
    bl.more.onclick = () => { const on = bl.b.classList.toggle("long"); bl.more.textContent = on ? "Show all" : "Show less"; };
    bl.b.append(bl.more);
  }

  // ---- the harness hands over a conversation
  on_ctx(ev, tick, A) {
    // a harness may hold several conversations with the same model; each has its own memory and its own place on the page
    const T = A.talks[ev.side || 0] ||= { side: ev.side || 0, ctx: [], said: [], turns: 0, block: null, mode: "says" };
    const before = T.ctx.concat(T.said);
    const ids = before.slice(0, ev.same).concat(ev.ids);
    const lost = before.length - ev.same;
    T.ctx = ids; T.said = []; T.turns++;
    const C = A.calls[ev.c] = { c: ev.c, T, ids, from: ev.same, tick, bits: {}, lens: {}, reads: [], said: [], start: A.said.length - 1, n: ids.length, turn: Object.keys(A.calls).length + 1 };
    A.T = T;
    if (T.side && T.turns === 1) {
      const all = h("button", "", "show all of it"), box = h("div", "aside short");
      all.onclick = () => { all.textContent = box.classList.toggle("short") ? "show all of it" : "show less"; };
      this.line(A, tick, "harness", "asks the same model something else on the side, ", all);
      A.scroll.append(box); tick.els.push(box);
      T.box = box;
    }
    A.wire.push({ tick, who: "to model", text: `turn ${C.turn}: ${ev.msgs} messages, ${num(ev.n)} tokens (${num(ev.kept)} already in memory)` +
      (ev.tools?.length ? `, tools: ${ev.tools.join(", ")}` : ", no tools") + Object.entries(ev.params || {}).map(([k, v]) => `, ${k} ${v}`).join("") });
    if (T.turns > 1 && lost > 12) {
      this.line(A, tick, "harness", `rewrote ${num(lost)} tokens of the history before handing it back`);
    }
    // cut the new part into who said what
    const segs = [];
    let seg = null, i = 0, role = ev.same ? "assistant" : null;
    while (i < ev.ids.length) {
      const w = this.word(ev.ids[i]);
      if (w === "<|im_start|>") {
        let r = ""; i++;
        while (i < ev.ids.length && !this.word(ev.ids[i]).includes("\n")) r += this.word(ev.ids[i++]);
        role = r.trim(); i++;
        seg = role === "system" || role === "user" ? { role, a: i, ids: [] } : null;
        if (seg) segs.push(seg);
        continue;
      }
      if (w === "<|im_end|>") { seg = null; role = null; i++; continue; }
      if (role === "user" && w === "<tool_response>") { seg = { role: "world", a: i + 1, ids: [] }; segs.push(seg); i++; continue; }
      if (w === "</tool_response>") { seg = role === "user" ? { role, a: i + 1, ids: [] } : null; if (seg) segs.push(seg); i++; continue; }
      if (seg) seg.ids.push(ev.ids[i]);
      i++;
    }
    const tail = ids.slice(-12).map(x => this.word(x)).join("");
    T.mode = tail.lastIndexOf("<think>") > tail.lastIndexOf("</think>") ? "thinks" : "says";
    T.block = null;
    for (const s of segs) {
      const txt = this.text(s.ids).trim();
      if (!txt) continue;
      if (s.role === "system") {
        const go = h("button", "", "read them");
        go.onclick = () => this.oncontext?.(tick);
        const tools = ev.tools?.length ? ` and ${ev.tools.length} tools` : "";
        this.line(A, tick, "harness", `gives it ${num(s.ids.length)} tokens of instructions${tools}, `, go);
        continue;
      }
      let verb = "sees";
      if (s.role === "user") verb = this.isYou(A, txt) ? "you" : A.asker && !C.asked ? (C.asked = true, A.asker + " asks") : "harness";
      const cls = verb === "sees" ? "sees" : verb === "you" ? "you" : verb === "harness" ? "sees" : "you";
      if (lost > 12 && A.shown.has(txt)) continue; // the harness repeated itself, no need to
      A.shown.add(txt);
      const bl = this.open(A, tick, verb, cls);
      if (verb === "you" && A.pending) { (tick.hides ||= []).push(A.pending); A.pending = null; }
      C.blocks = C.blocks || [];
      const spans = s.ids.map((id, k) => {
        const rec = { read: true, pos: s.a + ev.same + k, C, id };
        return this.token(bl, id, tick, rec, 0).rec;
      });
      while (spans.length && !spans.at(-1).el.textContent.trim() && spans.length > 1) spans.pop().el.textContent = "";
      C.blocks.push({ bl, spans, a: s.a + ev.same, b: s.a + ev.same + s.ids.length });
      this.fold(bl, verb === "you" ? 900 : 260);
    }
    T.block = null;
  }
  isYou(A, txt) {
    const all = [this.meta.task, ...(this.saidByYou || [])];
    return all.some(t => t && txt.startsWith(t.trim().slice(0, 200)));
  }

  // the model reads it: now we know what surprised it and what came to mind
  on_read(ev, tick, A) {
    const C = A.calls[ev.c];
    let sum = 0;
    ev.bits.forEach((b, k) => { C.bits[ev.at + k] = b; sum += b; });
    tick.bits = ev.bits.length ? sum / ev.bits.length : 0;
    if (ev.lens) ev.lens.forEach((row, k) => { C.lens[ev.lat + k] = [row, ev.conf[k]]; });
    for (const { spans, a, b } of C.blocks || []) {
      if (b <= ev.at || a >= ev.at + ev.bits.length) continue;
      for (const r of spans) {
        const v = C.bits[r.pos];
        if (v !== undefined && r.el) { r.bits = v; r.el.className = r.el.className.replace(/s\d/, "s" + level(v, READ)); }
      }
    }
    A.reads.push(tick); C.reads.push(tick);
  }

  // ---- the model says one token
  on_tok(ev, tick, A) {
    const w = this.word(ev.id), C = A.calls[ev.c], T = A.T = C.T;
    const bits = -Math.log2(Math.max(ev.p, 1e-6));
    tick.bits = bits;
    const rec = { said: true, id: ev.id, ev, pos: C.n + C.said.length, q: C.said.length, C, bits, n: A.said.length, mode: T.mode };
    tick.rec = rec; rec.tick = tick;
    T.said.push(ev.id); C.said.push(rec); A.said.push(rec);
    const key = norm(w);
    if (key) { if (!A.saidAt.has(key)) A.saidAt.set(key, []); A.saidAt.get(key).push(rec.n); }
    if (w === "<|im_end|>" || w === "<|endoftext|>") { T.block = null; return; }
    if (w === "<think>") { T.mode = "thinks"; return; }
    if (w === "</think>") { T.mode = "says"; T.block = null; return; }
    if (w === "<tool_call>") { this.open(A, tick, "runs"); T.mode = "runs"; return; }
    if (w === "</tool_call>") { T.mode = "says"; T.block = null; return; }
    // the bare harness acts through a fenced block
    if (A.harness === "bare" && T.mode === "says" && /^\s*```/.test(w)) { T.block = null; T.mode = "fence"; T.lang = ""; T.code = ""; return; }
    if (T.mode === "fence") {
      if (T.lang !== null) {
        if (!w.includes("\n")) { T.lang += w; return; }
        T.lang = T.lang.trim(); T.shown = T.lang && !/^(bash|sh|shell)$/.test(T.lang) ? ["says", "says code"] : ["runs"];
        T.lang = null;
        return;
      }
      if (w.includes("```") && !inFile(T.code)) { T.mode = "says"; T.block = null; return; }
      T.code += w;
    }
    if (!T.block || (T.block.verb !== T.mode && T.mode !== "fence")) {
      if (!w.trim()) return;
      this.open(A, tick, ...(T.mode === "fence" ? T.shown : [T.mode])); // only once there is something to show
    }
    let extra = "";
    if (T.mode === "runs") { // the tool call's own markup, kept but pale
      if (/^\s*<\/?(function|parameter)/.test(w) || w.trim() === "</" || w.trim() === "<") T.tag = true;
      if (T.tag) extra = " mk";
      if (w.includes(">")) T.tag = false;
    }
    this.token(T.block, ev.id, tick, rec, level(bits, SAID), extra);
  }
  on_stop(ev, tick, A) {
    A.T = A.calls[ev.c].T;
    A.wire.push({ tick, who: "from model", text: `${num(ev.n)} tokens in ${secs(ev.s)}` + (ev.why === "length" ? ", cut off at the limit" : "") });
    if (ev.why === "length") this.line(A, tick, "harness", "cut it off: the turn hit its token limit");
    A.T.block = null;
  }

  // ---- what it thinks the world will answer, before the world does
  on_dream0(ev, tick, A) { A.T = A.calls[ev.c].T; this.open(A, tick, "expects").t.append(h("span", "none", "nothing back")); }
  on_dream(ev, tick, A) {
    const w = this.word(ev.id);
    if (w === "</tool_response>" || w[0] === "<" && w[1] === "|") return;
    const T = A.T = A.calls[ev.c].T;
    if (T.block?.verb !== "expects" || (!T.block.n && !w.trim())) return;
    const s = this.token(T.block, ev.id, tick, { dream: true, id: ev.id, p: ev.p }, 0);
    s.className = ""; delete s.dataset.k;
  }

  // ---- a world model takes a step
  on_world(ev, tick, A) { if (ev.score !== undefined) tick.bits = ev.score; A.steps.push(tick); }
  page(A) { // the step under the cursor
    let t = A.now;
    while (t && t.k !== "world") t = A.ticks[t.n - 1];
    return t;
  }

  // ---- the world
  on_run(ev, tick, A) {
    if (ev.start) { A.wire.push({ tick, who: "runs", text: ev.cmd }); return; }
    const ok = ev.code === 0;
    const m = h("div", "b line " + (ok ? "" : "bad"), h("div", "v", ""), h("div", "t", ...(ok ? [`took ${secs(ev.ms / 1000)}`] : [h("b", "", `failed, exit ${ev.code}`), `, ${secs(ev.ms / 1000)}`])));
    A.scroll.append(m); tick.els.push(m);
    tick.fail = !ok;
    A.wire.push({ tick, who: "result", text: `exit ${ev.code}, ${secs(ev.ms / 1000)}\n${ev.out}` });
    if (A.T) A.T.block = null;
  }
  on_h(ev, tick, A) {
    const e = ev.ev;
    A.wire.push({ tick, who: "harness", text: e ? JSON.stringify(e) : ev.raw });
  }
  on_file(ev, tick, A) {
    A.files.push({ tick, ...ev });
    const go = h("button", "", ev.path);
    go.onclick = () => this.onfile?.(A, ev.path, tick);
    const what = ev.op === "gone" ? " removed" : ev.op === "new" ? ` new, ${ev.add ?? "?"} line${ev.add === 1 ? "" : "s"}` : ` +${ev.add ?? "?"} -${ev.del ?? "?"}`;
    this.line(A, tick, "changes", go, what);
  }

  // ---- people and other agents
  on_say(ev, tick) {
    (this.saidByYou = this.saidByYou || []).push(ev.text);
    this.turns.push({ i: tick.i, status: "running", said: true, to: ev.to });
    this.sent(this.order.filter(A => !ev.to || ev.to.includes(A.id)), tick, ev.text);
  }
  on_end(ev, tick) { this.turns.push({ i: tick.i, status: ev.status }); }
  on_ask(ev, tick, A) {
    const B = this.actors[ev.to];
    if (B) B.asker = A.name;
    A.wire.push({ tick, who: "asks " + B?.name, text: ev.text });
    this.line(A, tick, "asks", h("b", "", B?.name || ev.to), " and waits");
  }
  on_answer(ev, tick, A) {
    const L = this.actors[ev.to];
    if (L) this.line(L, tick, "hears", "back from ", h("b", "", A.name));
  }
  on_note(ev, tick, A) { if (A) { const b = this.line(A, tick, "note", ev.text); if (ev.bad) b.b.classList.add("bad"); tick.fail = !!ev.bad; } }
  on_check(ev, tick, A) {
    const b = this.line(A, tick, "check", h("b", "", ev.ok ? "passed" : "failed"), ev.out ? `: ${ev.out.split("\n").at(-1).slice(0, 220)}` : "");
    b.b.classList.toggle("bad", !ev.ok);
    tick.fail = !ev.ok;
  }
  on_done(ev, tick, A) { A.wire.push({ tick, who: "done", text: `${ev.state} after ${secs(ev.s)}, ${num(ev.tokens)} tokens in ${ev.calls} turns` }); if (A.T) A.T.block = null; }
  on_deep(ev, tick, A) { (A.deep = A.deep || []).push(ev); }
  on_crown(ev) { this.crown = ev.a; }

  // ---- moving through time
  seek(i) {
    i = Math.max(-1, Math.min(i, this.ticks.length - 1));
    if (i === this.cur) return;
    if (i > this.cur) for (let k = this.cur + 1; k <= i; k++) { const t = this.ticks[k]; for (const e of t.els) e.classList.remove("x"); if (t.hides) for (const e of t.hides) e.hidden = true; }
    else for (let k = this.cur; k > i; k--) { const t = this.ticks[k]; for (const e of t.els) e.classList.add("x"); if (t.hides) for (const e of t.hides) e.hidden = false; }
    this.cur = i;
    for (const A of this.order) {
      const t = A.now = this.last(A, i);
      const old = A.mark;
      const at = t && (t.rec?.el || null);
      if (old !== at) { old?.classList.remove("cur"); at?.classList.add("cur"); A.mark = at; }
      let q = t;
      while (q && (!q.els.length || q.side)) q = A.ticks[q.n - 1]; // the story follows the work, not the side talk
      const s = A.sents.findLast(s => s.i <= i);
      A.tail = s && (!q || s.i > q.i) ? s.b : q?.els.at(-1) || null;
    }
  }
  last(A, i) { // last tick of this actor at or before i
    let lo = 0, hi = A.ticks.length - 1, r = -1;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (A.ticks[m].i <= i) { r = m; lo = m + 1; } else hi = m - 1; }
    return r < 0 ? null : A.ticks[r];
  }
  atTime(rt) {
    let lo = 0, hi = this.ticks.length - 1, r = -1;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (this.ticks[m].rt <= rt) { r = m; lo = m + 1; } else hi = m - 1; }
    return r;
  }
  scroll(exact) { // exact: land there no matter how far away we are
    for (const A of this.order) {
      if (!A.follow || !A.tail) continue;
      const box = A.scroll.getBoundingClientRect(), r = A.tail.getBoundingClientRect();
      const want = box.top + box.height * 0.72;
      if (exact || r.bottom > want || r.bottom < box.top + 40) A.scroll.scrollTop += r.bottom - want;
    }
  }
  status(A) {
    const t = A.now;
    if (!t) return "about to start";
    if (A.steps) { const p = this.page(A); return p ? `step ${p.ev.n}${p.ev.score === undefined ? "" : `, surprise ${p.ev.score.toFixed(1)} bits`}` : "about to look"; }
    const turn = this.turns.findLast(x => x.i <= this.cur), since = this.turns.findLast(x => x.i <= this.cur && x.said)?.i ?? -1;
    let vt = t;
    while (vt && vt.i > since && vt.k !== "check") vt = A.ticks[vt.n - 1];
    const v = vt && vt.i > since && vt.k === "check" ? vt.ev : null;
    if (v) return [h("b", "", v.ok ? "passed" : "failed")];
    let q = t;
    while (q && (q.side || ["file", "deep", "voc", "h", "note", "answer"].includes(q.k))) q = A.ticks[q.n - 1];
    if (!q) return "starting";
    if (q.i < since && turn.to?.includes(A.id) !== false) return turn.said ? "about to start" : turn.status;
    if (q?.k !== "done" && turn?.status === "stopped") return "stopped";
    switch (q?.k) {
      case "ctx": case "read": return "reading";
      case "tok": return { thinks: "thinking", says: "talking", runs: "acting", fence: "acting" }[q.rec.mode];
      case "stop": case "dream0": case "dream": return "imagining the result";
      case "run": return q.ev.start ? "running a command" : "looking at the result";
      case "ask": return "waiting for " + (this.actors[q.ev.to]?.name || "");
      case "done": return { done: "finished", stopped: "stopped", failed: "gave up" }[q.ev.state] || q.ev.state;
      case "check": return "checked";
      default: return "";
    }
  }
}

// ---- words on its mind

const STOP = new Set(("the a an and or of to in is it that this for on with as at by be are was were from not but if so then " +
  "i you he she we they them his her its my your our me us will would can could should do does did done have has had there here " +
  "what which who how when where why all any some no yes one ones just also very more most such than into out up down over about " +
  "like get got let lets now new use used using ok okay well may might must these those been being because only other own same " +
  "after before again both each few through while").split(" "));

export function norm(w) {
  const s = w.trim().toLowerCase();
  if (/^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]+$/u.test(s)) return s;
  if (!/^[\p{L}][\p{L}'-]*$/u.test(s) || s.length < 3 || STOP.has(s)) return "";
  return s;
}

/** The words the middle layers have been holding over the last few tokens,
 *  leaving out whatever was actually being said. rows: [{ids, conf, age}] */
export function onMind(film, rows, k, layers, saidNow) {
  const score = new Map();
  const upto = Math.max(1, layers.length - 2); // the last layers mostly hold the next word itself
  for (const { ids, conf, age } of rows) {
    const fade = Math.pow(0.93, age), per = ids.length / layers.length;
    for (let l = 0; l < upto; l++) {
      const strong = 0.25 + Math.sqrt((conf[l] || 0) / 100);
      for (let r = 0; r < per; r++) {
        const id = ids[l * per + r], w = film.word(id), g = film.gloss(id);
        const key = norm(g || w);
        if (!key) continue;
        const e = score.get(key) || { key, w: g || w.trim(), han: g ? w.trim() : "", s: 0, best: 0 };
        const v = fade * strong / (r + 1.5);
        e.s += v;
        if (v > e.best) { e.best = v; e.w = g || w.trim(); e.han = g ? w.trim() : ""; }
        score.set(key, e);
      }
    }
  }
  // singular and plural are one thought
  const out = [];
  for (const e of [...score.values()].sort((a, b) => b.s - a.s)) {
    if (saidNow.has(e.key)) continue;
    if (out.some(o => same(o.key, e.key))) continue;
    out.push(e);
    if (out.length >= 14) break;
  }
  return out;
}
const same = (a, b) => a === b || (a.length > 3 && b.length > 3 && (a.startsWith(b) || b.startsWith(a)) && Math.abs(a.length - b.length) < 4);
