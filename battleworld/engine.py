"""The engine process: every loaded model behind one small HTTP door.

    GET  /models      what is loaded, which lens, which reader
    POST /generate    one turn. Streams NDJSON: read, tok, stop, dream, end
    POST /read        a deep read of a moment that already happened

One thread owns the GPU and goes round: a chunk of somebody's prompt, then one
token for everyone who is speaking, then (if nobody is waiting) one token of a
deep read. Conversations on the same model share the forward pass.

The model is also its own world model. While it reads a tool's output it has,
at every position, a prediction of the next token; -log2 of that is how much
the world surprised it. And right after it acts, before the result exists, the
engine lets it go on writing the result itself. That is what it expected.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import re
import threading
import time
import traceback
from pathlib import Path

import torch

from .glass import Cache, Glass, find_lens, load_gloss
from .reader import load_reader
from .wire import fenced

CHUNK = 768          # prompt tokens per GPU turn
LENS_READ = 700      # how many of the newest prompt tokens get a lens reading
SPARE = 1.6e9        # bytes a forward pass and the lens may need for themselves
PACK = 24_000        # tokens, padding included, that may share one batch
KEEP_CALLS = 400     # how many turns keep their vectors for later deep reads


class Seq:
    """One conversation's memory in the model: tokens fed so far, their cache,
    and a few saved moments to come back to when a harness edits history."""

    def __init__(self):
        self.ids: list[int] = []
        self.cache = Cache(1, 1024)
        self.snaps: list[dict] = []
        self.used = time.time()

    def save(self):
        n = self.cache.n[0]
        if not any(s["n"] == n for s in self.snaps):
            self.snaps.append(self.cache.snap())
            if len(self.snaps) > 5:
                del self.snaps[1]  # keep the first: it sits after the system prompt

    def rewind(self, ids: list[int]) -> tuple[int, int]:
        """Reuse as much as possible. Returns (common prefix, tokens kept)."""
        m = 0
        for a, b in zip(self.ids, ids):
            if a != b:
                break
            m += 1
        usable = min(m, len(ids) - 1)
        if self.cache.n[0] and self.cache.n[0] <= usable:
            keep = self.cache.n[0]
        else:
            good = [s for s in self.snaps if s["n"] <= usable]
            if good:
                best = max(good, key=lambda s: s["n"])
                self.cache.restore(best)
                keep = best["n"]
            else:
                self.cache = Cache(1, 1024)
                keep = 0
        self.snaps = [s for s in self.snaps if s["n"] <= keep]
        self.ids = ids[:keep]
        return m, keep


class Shelf:
    """A harness opens every run with the same thousands of words. They are read
    once, and what the model remembers of them waits here, in the computer's own
    memory, for the next run that begins the same way."""

    LEAST, MOST = 1024, 6  # shorter openings are not worth it; entries kept

    def __init__(self):
        self.books: list[dict] = []

    def cuts(self, ids, im_start, text="", run="", encode=None) -> list[int]:
        """An opening ends where a message ends, or on the line before this run's own name."""
        at = [i for i, t in enumerate(ids) if t == im_start and i >= self.LEAST][:2]
        if run and (i := text.find(run)) > 0:
            head = encode(text[: text.rfind("\n", 0, i) + 1])
            n = next((k for k, (a, b) in enumerate(zip(head, ids)) if a != b), min(len(head), len(ids))) - 1
            if n >= self.LEAST and not any(c <= n for c in at):
                at.append(n)
        return sorted(at)

    def put(self, cache: Cache, ids, n: int, seen: list[dict], carry):
        key = ids[: n + 1]  # one more, because its surprise is already known
        if any(b["ids"] == key for b in self.books):
            return
        s = cache.snap()
        cpu = lambda d: {i: t.to("cpu") for i, t in d.items()}
        self.books.append({"ids": key, "n": n, "conv": cpu(s["conv"]), "rec": cpu(s["rec"]), "seen": list(seen), "carry": carry,
                           "k": {i: t[:, :, :n].to("cpu") for i, t in cache.k.items()},
                           "v": {i: t[:, :, :n].to("cpu") for i, t in cache.v.items()}, "used": time.time()})
        if len(self.books) > self.MOST:
            self.books.remove(min(self.books, key=lambda b: b["used"]))

    def take(self, ids, device) -> tuple[Cache, dict] | None:
        fit = [b for b in self.books if len(ids) > b["n"] + 1 and ids[: b["n"] + 1] == b["ids"]]
        if not fit:
            return None
        b = max(fit, key=lambda b: b["n"])
        b["used"], n, c = time.time(), b["n"], Cache(1, len(ids) + 512)
        for name in ("k", "v"):
            for i, t in b[name].items():
                big = torch.zeros((1, t.shape[1], c.cap, t.shape[3]), dtype=t.dtype, device=device)
                big[:, :, :n] = t.to(device)
                getattr(c, name)[i] = big
        c.conv, c.rec = ({i: t.to(device) for i, t in b[d].items()} for d in ("conv", "rec"))
        c.n = [n]
        return c, b


class Job:
    def __init__(self, body, send):
        self.b, self.send = body, send
        self.seq_id = body["seq"]
        self.id = body.get("call") or f"{self.seq_id}:{time.time():.3f}"
        self.temp = float(body.get("temperature") if body.get("temperature") is not None else 0.7)
        self.top_p = float(body.get("top_p") or 0.95)
        self.top_k = int(body.get("top_k") or 20)
        self.presence = float(body.get("presence_penalty") or 0.0)
        self.max_new = int(body.get("max_tokens") or 4096)
        self.dream = body.get("dream")
        self.halt = body.get("halt") == "fence"  # the bare harness wants one bash block, then silence
        self.cancel = threading.Event()
        self.ids: list[int] | None = None
        self.thread = 0
        self.out: list[int] = []
        self.next = None
        self.phase = "wait"
        self.dreamt: list[int] = []
        self.t0 = time.time()
        self.seen: set[int] = set()
        self.cuts: list[int] = []
        self.reads: list[dict] = []


class Model:
    """A Glass plus everybody currently talking to it."""

    def __init__(self, g: Glass, reader):
        self.g, self.reader = g, reader
        self.seqs: dict[str, Seq] = {}
        self.waiting: collections.deque[Job] = collections.deque()
        self.live: list[Job] = []
        self.packs: list[tuple[list[Job], Cache | None]] = []
        self.members: list[Job] = []
        c = g.cfg
        self.weight = 4 * c.num_key_value_heads * c.head_dim * sum(g.full)  # bytes one token of memory costs
        self.vectors: collections.OrderedDict[str, dict] = collections.OrderedDict()
        self.reads: collections.deque = collections.deque()
        self.reading = None
        self.rate = self.speed = 0.0
        self.shelf = Shelf()

    def thread(self, seq: str, ids: list[int]) -> tuple[str, int]:
        """Harnesses hold side conversations (a title, a summary) under the same
        key. A request that shares little with what was said before is a new one,
        and must not push the main conversation out of memory."""
        n = 0
        while (sid := f"{seq}#{n}") in self.seqs:
            old = self.seqs[sid].ids
            same = next((i for i, (a, b) in enumerate(zip(old, ids)) if a != b), min(len(old), len(ids)))
            if same >= 0.5 * min(len(old), len(ids)):
                return sid, n
            n += 1
        return sid, n

    # -- who shares the next forward pass
    def assemble(self) -> list[tuple[list[Job], Cache | None]]:
        """A batch is as long as its longest member, so a conversation with a whole
        file in it travels alone instead of making the short ones pay for it."""
        if self.members != self.live:
            self.scatter()
            self.members = list(self.live)
            cache = {j: self.seqs[j.seq_id].cache for j in self.live}
            packs = []
            for j in sorted(self.live, key=lambda j: cache[j].n[0]):
                if packs and (len(packs[-1]) + 1) * (cache[j].n[0] + 384) <= PACK:
                    packs[-1].append(j)
                else:
                    packs.append([j])
            self.packs = [(p, Cache.join([cache[j] for j in p]) if len(p) > 1 else None) for p in packs]
        return self.packs

    def scatter(self):
        for jobs, batch in self.packs:
            if batch is not None:
                batch.split([self.seqs[j.seq_id].cache for j in jobs])
        self.members, self.packs = [], []


class Engine:
    def __init__(self):
        self.models: dict[str, Model] = {}
        self.cv = threading.Condition()
        self.thread = None
        self.beat = time.time()
        self.gloss = load_gloss(Path(__file__).resolve().parent.parent / "web/assets/qwen_gloss.json.gz")

    @torch.inference_mode()
    def _warm(self, m: Model):
        """The first long read compiles GPU kernels. Do it now, not in front of an audience."""
        g, c = m.g, Cache(1, 1100)
        for n in (1, 40, CHUNK):
            g.run(torch.full((1, n), 11, device=g.device), c)
        for n in range(14):  # and how fast does it talk here, alone?
            if n == 6:
                torch.cuda.synchronize()
                t = time.time()
            x, taps = g.lean.step(torch.tensor([11], device=g.device), c)
            g.logits(x[:, -1])
            g.read(taps[:, :, -1])[0].tolist()
        m.speed = 8 / (time.time() - t)

    def load(self, name, quant=None, deep=True):
        path, kind = find_lens(name)
        taps = {24: list(range(8, 23, 2))}.get(_layers(name))
        g = Glass(name, quant=quant, lens_path=path, lens_kind=kind, tap_layers=taps)
        reader = None
        if deep:
            try:
                reader = load_reader(g)
            except Exception as e:
                print(f"  no deep reader for {name}: {e}", flush=True)
        m = self.models[name] = Model(g, reader)
        self._warm(m)
        return g

    def info(self):
        return [{"id": n, "lens": m.g.lens.kind if m.g.lens else "logit lens", "layers": m.g.taps,
                 "depth": m.g.L, "k": m.g.lens_k, "quant": m.g.quant or {torch.bfloat16: "bf16", torch.float16: "fp16"}[m.g.dt],
                 "reader": m.reader.label if m.reader else None, "read_layers": m.reader.layers if m.reader else [],
                 "busy": len(m.live) + len(m.waiting), "rate": round(m.rate, 1), "speed": round(m.speed, 1)} for n, m in self.models.items()]

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True, name="gpu")
        self.thread.start()

    def submit(self, model: str, job: Job):
        with self.cv:
            self.models[model].waiting.append(job)
            self.cv.notify()

    def ask_read(self, model: str, items: list[dict], send, now: bool):
        with self.cv:
            q = self.models[model].reads
            (q.appendleft if now else q.append)((items, send, now))
            self.cv.notify()

    # ---------------------------------------------------------- the GPU thread
    def _loop(self):
        with torch.inference_mode():  # one mode for the whole thread, so every cache can be written by every step
            self._rounds()

    def _rounds(self):
        while True:
            self.beat = time.time()
            busy = talking = False
            for m in self.models.values():
                try:
                    spent = 0.0
                    if m.waiting:
                        busy = talking = True
                        t = time.time()
                        self._prefill(m)
                        spent = time.time() - t
                    if m.live:
                        busy = talking = True
                        self._step(m)
                        # someone reading a long prompt gets half the time, not all of it
                        t = time.time()
                        while spent and m.live and time.time() - t < spent:
                            self._step(m)
                except Exception as e:
                    traceback.print_exc()
                    self._fail(m, e)
            for m in self.models.values():
                try:
                    if (m.reads or m.reading) and (not talking or (m.reading or m.reads[0])[2]):
                        busy = True
                        self._read_step(m)
                except Exception as e:
                    traceback.print_exc()
                    if m.reading:
                        m.reading[1]({"k": "err", "msg": str(e)[:300]})
                        m.reading[1](None)
                    m.reading = None
            if not busy:
                with self.cv:
                    if not any(m.waiting or m.live or m.reads or m.reading for m in self.models.values()):
                        self.cv.wait(timeout=1.0)

    def _room(self, want):
        """Forget the conversations nobody has touched for longest, before the GPU
        is full. If one comes back it is simply read again."""
        def free():
            return torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if free() > want:
            return
        busy = {(id(m), j.seq_id) for m in self.models.values() for j in [*m.live, *m.waiting]}
        idle = sorted((s.used, id(m), sid, m) for m in self.models.values() for sid, s in m.seqs.items() if (id(m), sid) not in busy)
        for _, _, sid, m in idle:
            m.seqs.pop(sid)
            if free() > want:
                return

    def _fail(self, m: Model, e: Exception):
        jobs = m.live + list(m.waiting)[:1]
        for j in jobs:
            j.send({"k": "err", "msg": f"{type(e).__name__}: {str(e)[:300]}"})
            j.send(None)
            m.seqs.pop(j.seq_id, None)
        if m.waiting:
            m.waiting.popleft()
        m.live, m.members, m.packs = [], [], []
        if "out of memory" in str(e).lower():
            for sid in sorted(m.seqs, key=lambda s: m.seqs[s].used)[: max(1, len(m.seqs) // 2)]:
                m.seqs.pop(sid)
            torch.cuda.empty_cache()

    # -- the model reads
    def _prefill(self, m: Model):
        j = m.waiting[0]
        g = m.g
        if j.phase == "wait" and j.ids is None and not j.cancel.is_set():
            j.text = j.b.get("text") or g.render(j.b["messages"], j.b.get("tools"), j.b.get("thinking", True))
            j.ids = g.encode(j.text)
        if j.phase == "wait" and j.ids:
            j.seq_id, j.thread = m.thread(j.b["seq"], j.ids)
        if any(k.seq_id == j.seq_id for k in m.live):
            if len(m.waiting) > 1:
                m.waiting.rotate(-1)
            return  # same conversation is still finishing (or dreaming)
        if j.cancel.is_set():
            m.waiting.popleft()
            j.send({"k": "stop", "why": "cancel", "n": 0})
            j.send(None)
            return
        if j.phase == "wait":
            ids = j.ids
            limit = int(j.b.get("window") or 32768)
            if len(ids) >= limit - 16:
                m.waiting.popleft()
                j.send({"k": "err", "msg": f"context is full: {len(ids)} tokens, window {limit}"})
                j.send(None)
                return
            j.max_new = min(j.max_new, limit - len(ids) - 8)
            self._room(SPARE + 2 * len(ids) * m.weight)  # twice, because growing means holding both copies
            s = m.seqs.setdefault(j.seq_id, Seq())
            same, keep = s.rewind(ids)
            j.prev_logits, j.cuts, j.reads = None, [], []
            if keep < Shelf.LEAST:
                j.cuts = m.shelf.cuts(ids, g.im_start, j.text, j.b["seq"].split("/")[0], g.encode)
                if got := m.shelf.take(ids, g.device):
                    s.cache, book = got
                    keep, s.ids, s.snaps = book["n"], ids[: book["n"]], []
                    s.save()
                    j.prev_logits, j.reads = book["carry"], list(book["seen"])
            s.cache.room(len(ids) - keep + 512)
            j.at, j.phase = keep, "read"
            # the turn that is about to be written starts at the last <|im_start|>
            j.turn = len(ids) - 1 - ids[::-1].index(g.im_start) if g.im_start in ids else len(ids)
            j.vec = {}
            j.send({"k": "ctx", "n": len(ids), "same": same, "kept": keep, "side": j.thread, "ids": ids[same:]})
            for r in j.reads:  # what it noticed the first time it read this
                j.send(dict(r))
        s = m.seqs[j.seq_id]
        s.used = time.time()
        a = j.at
        b = min(a + CHUNK, len(j.ids))
        b = min([c for c in (j.turn, *j.cuts) if a < c < b], default=b)
        x, taps = g.run(torch.tensor([j.ids[a:b]], device=g.device), s.cache)
        s.ids = j.ids[:b]
        # how surprising was each token to the model that was about to predict it?
        bits = [] if j.prev_logits is None else j.prev_logits
        target = torch.tensor(j.ids[a + 1 : b + 1], device=g.device)
        for i in range(0, b - a, 128):
            t = target[i : i + 128]
            if not len(t):
                break
            lp = g.logits(x[0, i : i + 128][: len(t)]).log_softmax(-1)
            bits = bits + (-lp.gather(-1, t[:, None])[:, 0] / 0.6931).tolist()
        start = a if j.prev_logits is not None else a + 1
        out = {"k": "read", "at": start, "bits": [round(v, 1) for v in bits[: b - start]]}
        j.prev_logits = bits[b - start :] if b < len(j.ids) else None
        # and what came to mind while reading the newest part
        lo = max(a, len(j.ids) - LENS_READ)
        if lo < b and taps is not None:
            rows, conf = [], []
            for i in range(lo - a, b - a, 48):
                w, p = g.read(taps[:, 0, i : min(i + 48, b - a)])
                rows += w[:, :, :4].flatten(1).tolist()
                conf += p[:, :, 0].tolist()
            out.update(lat=lo, lens=rows, conf=conf)
            if m.reader:
                self._keep(m, j, lo, taps[:, 0, lo - a :])
        if j.cuts:
            j.reads.append(dict(out))
        j.send(out)
        j.at = b
        if b in j.cuts:
            m.shelf.put(s.cache, j.ids, b, j.reads, j.prev_logits)
        if b == j.turn or (b == len(j.ids) and j.turn == len(j.ids)):
            s.save()
        if b == len(j.ids):
            m.waiting.popleft()
            j.phase, j.t0 = "speak", time.time()
            self._choose(m, [j], x[:, -1], taps[:, :, -1])
            if j.phase == "speak":
                m.live.append(j)

    def _keep(self, m: Model, j: Job, at: int, taps):
        d = m.vectors.setdefault(j.id, {})
        idx = [m.g.taps.index(i) for i in m.reader.layers]
        d[at] = taps[idx].to("cpu", torch.float16, non_blocking=True)
        while len(m.vectors) > KEEP_CALLS:
            m.vectors.popitem(last=False)

    # -- everyone says one token
    def _step(self, m: Model):
        g = m.g
        for j in m.live:
            if j.cancel.is_set():
                self._finish(m, j, "cancel")
                return
        t, said = time.time(), 0
        if m.members != m.live and len(m.live) > 1:  # a batch is a second copy of everyone in it
            self._room(SPARE + sum(m.seqs[j.seq_id].cache.n[0] + 384 for j in m.live) * m.weight)
        for jobs, batch in list(m.assemble()):
            x, taps = g.lean.step(torch.tensor([j.next for j in jobs], device=g.device), batch or m.seqs[jobs[0].seq_id].cache)
            for j in jobs:
                if j.phase != "dream":
                    m.seqs[j.seq_id].ids.append(j.next)
            self._choose(m, jobs, x[:, -1], taps[:, :, -1])
            said += len(jobs)
            if not m.members:
                break  # someone finished and the packs were undone; the others go first next time
        m.rate = 0.95 * m.rate + 0.05 * said / max(1e-4, time.time() - t)

    def _choose(self, m: Model, jobs: list[Job], h, taps):
        g = m.g
        lg = g.logits(h)
        lp = lg.log_softmax(-1)
        ent = -(lp.exp() * lp).nan_to_num().sum(-1) / 0.6931
        av, ai = lp.topk(5, dim=-1)
        pick = []
        for b, j in enumerate(jobs):
            if j.phase == "dream" or j.temp <= 0.01:
                pick.append(ai[b, 0])
                continue
            z = lg[b]
            if j.presence and j.seen:
                z = z.clone()
                z[torch.tensor(list(j.seen), device=z.device)] -= j.presence
            z, i = (z / j.temp).topk(j.top_k)
            p = z.softmax(-1)
            p = p * ((p.cumsum(-1) - p) < j.top_p)
            pick.append(i[torch.multinomial(p, 1)[0]])
        pick = torch.stack(pick)
        w, c = g.read(taps)
        mine = lp.gather(-1, pick[:, None])[:, 0].exp()
        pick, mine, ent, av, ai, w, c = (t.tolist() for t in (
            pick, mine, ent, av.exp(), ai, w[:, :, :5].flatten(1), c[:, :, 0]))
        for b, j in enumerate(jobs):
            tid = pick[b]
            if j.phase == "dream":
                if tid in g.stops or tid == g.im_start or len(j.dreamt) >= j.dream_max or j.cancel.is_set():
                    self._wake(m, j)
                else:
                    j.dreamt.append(tid)
                    j.next = tid
                    j.send({"k": "dream", "id": tid, "p": round(mine[b], 3)})
                    if j.dream_stop in g.tok.decode(j.dreamt[-6:]):
                        self._wake(m, j)
                continue
            if m.reader:
                self._keep(m, j, len(j.ids) + len(j.out), taps[:, b : b + 1])
            j.out.append(tid)
            j.seen.add(tid)
            j.next = tid
            j.send({"k": "tok", "id": tid, "p": round(mine[b], 4), "h": round(ent[b], 2),
                    "alt": [[i, round(p, 3)] for i, p in zip(ai[b], av[b]) if p > 0.002],
                    "lens": w[b], "conf": c[b]})
            if tid in g.stops or (j.halt and self._fenced(m, j, tid)):
                self._finish(m, j, "stop")
            elif len(j.out) >= j.max_new:
                self._finish(m, j, "length")

    def _fenced(self, m: Model, j: Job, tid: int) -> bool:
        """True right after the closing fence of the first bash block outside the thinking."""
        if "```" not in m.g.tok.decode([tid]) or m.g.think_end not in j.out and j.b.get("thinking", True):
            return False
        text = m.g.tok.decode(j.out)
        return fenced(text.rpartition("</think>")[2])[1]

    def _finish(self, m: Model, j: Job, why: str):
        """The turn is over. Save the moment; maybe let the model imagine what comes next."""
        m.scatter()
        s = m.seqs[j.seq_id]
        if j.phase == "dream":
            self._wake(m, j)
            return
        s.save()
        dt = time.time() - j.t0
        said_eos = j.out[-1] in m.g.stops
        j.send({"k": "stop", "why": why, "n": len(j.out), "s": round(dt, 2)})
        d = j.dream
        if why == "stop" and d and d["after"] in m.g.tok.decode(j.out):
            j.phase, j.dream_max, j.dream_stop = "dream", int(d.get("max", 48)), d["close"].strip()
            pre = ([] if said_eos else [j.out[-1]]) + m.g.encode(d["open"])
            x, taps = m.g.run(torch.tensor([pre], device=m.g.device), s.cache)
            j.send({"k": "dream0"})
            if j not in m.live:
                m.live.append(j)
            self._choose(m, [j], x[:, -1], taps[:, :, -1])
            return
        if j in m.live:
            m.live.remove(j)
        j.phase = "done"
        j.send(None)

    def _wake(self, m: Model, j: Job):
        """Forget the dream: back to the moment the turn ended."""
        m.scatter()
        s = m.seqs[j.seq_id]
        s.cache.restore(max(s.snaps, key=lambda q: q["n"]))
        if j in m.live:
            m.live.remove(j)
        j.phase = "done"
        j.send(None)

    # -- deep reads, when nobody is waiting (or when someone asked)
    def _read_step(self, m: Model):
        if m.reading is None:
            items, send, now = m.reads.popleft()
            vecs, good = [], []
            for it in items[:8]:
                h = self._vector(m, it)
                if h is not None:
                    vecs.append(h)
                    good.append(it)
            if not vecs:
                send({"k": "gone"})
                send(None)
                return
            state = m.reader.begin(vecs)
            m.reading = ((good, state), send, now)
            return
        (good, state), send, now = m.reading
        for _ in range(1 if m.live else 4):
            if m.reader.step(state):
                for it, text, (layer, _) in zip(good, m.reader.texts(state), [self._vector(m, i) for i in good]):
                    send({"k": "deep", **it, "layer": layer, "text": text})
                send(None)
                m.reading = None
                return

    def _vector(self, m: Model, it):
        d = m.vectors.get(it["call"])
        if not d:
            return None
        starts = [a for a in d if a <= it["pos"]]
        if not starts:
            return None
        a = max(starts)
        t = d[a]
        i = it["pos"] - a
        if i >= t.shape[1]:
            return None
        layers = m.reader.layers
        want = it.get("layer") or layers[len(layers) * 2 // 3]
        k = min(range(len(layers)), key=lambda q: abs(layers[q] - want))
        return layers[k], t[k, i]


def _layers(name):
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(name)
    return getattr(c, "text_config", c).num_hidden_layers


# ------------------------------------------------------------------ the door


def make_app(engine: Engine, key: str):
    from aiohttp import web

    @web.middleware
    async def guard(req, handler):
        if key and req.headers.get("x-key") != key:
            return web.Response(status=401)
        return await handler(req)

    async def models(_):
        return web.json_response({"models": engine.info(), "beat": time.time() - engine.beat,
                                  "gpu": torch.cuda.get_device_name(0),
                                  "mem": [round(v / 1e9, 1) for v in (torch.cuda.memory_reserved(),
                                                                      torch.cuda.get_device_properties(0).total_memory)]})

    tables: dict[str, dict] = {}

    def names_of(model):
        """id -> text, with an English gloss beside Chinese words."""
        tok, table = engine.models[model].g.tok, tables.setdefault(model, {})

        def name(i):
            if i not in table:
                t = piece(tok, i)
                e = engine.gloss.get(i)
                table[i] = [t, e] if e and e.strip().lower() != t.strip().lower() else t
            return table[i]
        return name

    async def stream(req, start, names=None):
        known = set()
        resp = web.StreamResponse(headers={"content-type": "application/x-ndjson"})
        await resp.prepare(req)
        loop, q = asyncio.get_running_loop(), asyncio.Queue()
        job = start(lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev))
        try:
            while (ev := await q.get()) is not None:
                buf = [ev]
                while not q.empty():
                    e = q.get_nowait()
                    buf.append(e)
                    if e is None:
                        break
                for e in buf:
                    if e:
                        attach(e, names, known)
                await resp.write(b"".join(json.dumps(e, separators=(",", ":")).encode() + b"\n" for e in buf if e))
                if buf[-1] is None:
                    break
        except ConnectionResetError:
            pass  # they hung up, which is their right
        finally:
            if job:
                job.cancel.set()
        return resp

    async def generate(req):
        body = await req.json()
        if body.get("model") not in engine.models:
            return web.json_response({"error": f"{body.get('model')} is not loaded"}, status=404)

        def start(send):
            job = Job(body, send)
            engine.submit(body["model"], job)
            return job
        return await stream(req, start, names_of(body["model"]))

    async def read(req):
        body = await req.json()
        m = engine.models.get(body["model"])
        if not m or not m.reader:
            return web.json_response({"error": "no reader for this model"}, status=404)
        return await stream(req, lambda send: engine.ask_read(body["model"], body["items"], send, bool(body.get("now"))))

    app = web.Application(middlewares=[guard], client_max_size=64 << 20)
    app.add_routes([web.get("/models", models), web.post("/generate", generate), web.post("/read", read)])
    return app


def attach(e: dict, names, known: set):
    """Add the text of every token id this stream has not used before."""
    if not names:
        return
    ids = set(e.get("ids") or ())
    if "id" in e:
        ids.add(e["id"])
    ids.update(i for i, _ in e.get("alt") or ())
    lens = e.get("lens")
    if lens:
        ids.update(lens) if isinstance(lens[0], int) else [ids.update(r) for r in lens]
    new = ids - known
    if new:
        known |= new
        e["v"] = {str(i): names(i) for i in new}


def piece(tok, i: int) -> str:
    """The text of one token. Bytes that are not whole characters travel as hex."""
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    global _B
    try:
        _B
    except NameError:
        _B = {c: b for b, c in bytes_to_unicode().items()}
    raw = tok.convert_ids_to_tokens(i)
    if raw is None:
        return ""
    if raw.startswith("<") and raw.endswith(">") and i in tok.added_tokens_decoder:
        return raw
    try:
        b = bytes(_B[c] for c in raw)
    except KeyError:
        return raw
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return "\x00" + b.hex()


def main():
    from aiohttp import web
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name or name:nf4")
    ap.add_argument("--port", type=int, default=8801)
    ap.add_argument("--no-deep", action="store_true")
    a = ap.parse_args()
    e = Engine()
    for spec in a.models:
        name, _, quant = spec.partition(":")
        t = time.time()
        print(f"loading {name} {quant}", flush=True)
        g = e.load(name, quant or None, deep=not a.no_deep)
        r = e.models[name].reader
        print(f"  ready in {time.time() - t:.0f}s: {g.lens.kind if g.lens else 'logit lens'} on layers "
              f"{g.taps[0]}-{g.taps[-1]}, reader {r.label if r else 'none'}, "
              f"{torch.cuda.memory_allocated() / 1e9:.1f} GB used", flush=True)
    e.start()
    print(f"engine ready on {a.port}", flush=True)
    web.run_app(make_app(e, os.environ.get("BW_ENGINE_KEY", "")), host="127.0.0.1", port=a.port, print=None, shutdown_timeout=1)


if __name__ == "__main__":
    main()
