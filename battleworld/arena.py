"""Runs: who is in them, what they were asked, and what happened.

    alone    one agent
    battle   the same task for several agents, each in its own locked folder
    team     a lead that can hand work to helpers with a shell command: ask

`ask` is only a program on the PATH, so any harness that has a shell can lead a
team. No harness needs to know that other agents exist."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
import traceback
from pathlib import Path

import aiohttp

from . import harness as H
from .box import Box
from .log import Log
from .tasks import TASKS

DOWN = "The models are not answering. Run the second cell of the notebook again."
NAMES = "Ash Birch Cedar Elm Fir Hazel Juniper Larch Maple Oak Pine Rowan Sage Teak Willow Yew".split()


class Actor:
    def __init__(self, run: "Run", aid: str, name: str, model: str, harness: str, box: Box, role: str = "solo"):
        self.run, self.id, self.name, self.model, self.harness_name = run, aid, name, model, harness
        self.box, self.role = box, role
        self.key = secrets.token_urlsafe(18)
        self.calls = 0
        self.tokens = 0
        self.steps = 0
        self.state = "ready"
        self.harness = H.make(harness, self)
        self.lock = asyncio.Lock()
        self.t0 = None
        self.final = ""
        self.last_trouble = None

    def log(self, k, **d):
        return self.run.log.add(k, a=self.id, **d)

    def trouble(self, text):
        """Something went wrong. Say it once, in words, however often a harness tries again."""
        if text != self.last_trouble:
            self.last_trouble = text
            self.log("note", text=text, bad=True)

    def card(self):
        return {"id": self.id, "name": self.name, "model": self.model, "harness": self.harness_name, "role": self.role}

    def files(self):
        for ch in self.box.changes():
            self.log("file", **ch)

    # ---- one turn of the model, whoever is asking
    async def turn(self, messages, tools=None, params=None, dream=None, halt=None) -> dict:
        self.calls += 1
        self.steps += 1
        c = f"{self.id}{self.calls}"
        p = {k: v for k, v in (params or {}).items() if v is not None}
        body = {"model": self.model, "seq": f"{self.run.id}/{self.id}", "call": f"{self.run.id}/{c}",
                "messages": messages, "tools": tools or None, "dream": dream if self.run.meta.get("dream", True) else None,
                "thinking": self.run.meta.get("thinking", True), "halt": halt, "window": self.run.arena.window, **p}
        reply = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(self._listen(c, body, reply, len(messages), [t["function"]["name"] for t in tools or []], p))
        self.run.tasks.add(task)
        task.add_done_callback(self.run.tasks.discard)
        return await reply

    async def _listen(self, c, body, reply, n_msgs, tool_names, params):
        """Copy every event the engine sends into the log. Answer the harness as
        soon as the turn ends; the dream may still be running."""
        text, n_in, kept, why = "", 0, 0, "stop"
        voc = self.run.voc
        moments, said = [], 0
        try:
            async with self.run.arena.http.post(self.run.arena.home(self.model) + "/generate", json=body,
                                                timeout=aiohttp.ClientTimeout(total=None, sock_read=600)) as r:
                if r.status != 200:
                    raise RuntimeError((await r.text())[:300])
                async for line in r.content:
                    ev = json.loads(line)
                    new = {i: s for i, s in (ev.pop("v", None) or {}).items() if i not in voc}
                    if new:
                        voc.update(new)
                        self.run.log.add("voc", v=new)
                    k = ev.pop("k")
                    if k == "ctx":
                        n_in, kept = ev["n"], ev["kept"]
                        self.log("ctx", c=c, msgs=n_msgs, tools=tool_names, params=params, **ev)
                    elif k == "tok":
                        text += piece(voc, ev["id"])
                        self.tokens += 1
                        if piece(voc, ev["id"]) == "</think>":
                            moments.append(n_in + said)
                        said += 1
                        self.log("tok", c=c, **ev)
                    elif k == "stop":
                        why = ev["why"]
                        self.log("stop", c=c, **ev)
                        if why == "cancel":
                            raise asyncio.CancelledError
                        if not reply.done():
                            reply.set_result({"raw": join(text), "why": why, "c": c,
                                              "usage": {"in": n_in, "out": ev["n"], "cached": kept}})
                        # what was on its mind when it had read everything, and when it stopped thinking
                        self.run.want_read(self, c, [n_in - 1, *moments])
                    elif k == "err":
                        raise RuntimeError(ev["msg"])
                    else:
                        self.log(k, c=c, **ev)
        except asyncio.CancelledError:
            if not reply.done():
                reply.cancel()
        except Exception as e:
            why = DOWN if isinstance(e, aiohttp.ClientConnectionError) else f"The model could not finish this turn: {e or type(e).__name__}"
            if not reply.done():
                reply.set_exception(RuntimeError(why))
                reply.exception()
            self.trouble(why)

    # ---- a whole piece of work: the first task, a follow-up, or a request from the lead
    async def work(self, text: str, who: str = "you") -> str:
        async with self.lock:
            self.state, self.steps, self.last_trouble = "working", 0, None
            self.t0 = self.t0 or time.time()
            t = time.time()
            try:
                self.final = await self.harness.work(text)
                self.state = "done"
            except asyncio.CancelledError:
                self.state = "stopped"
                raise
            except Exception as e:
                traceback.print_exc()
                self.state, self.final = "failed", ""
                self.trouble(str(e) if isinstance(e, RuntimeError) and str(e) else f"{type(e).__name__}: {e}")
            self.files()
            self.log("done", state=self.state, final=self.final[:6000], s=round(time.time() - t, 1),
                     tokens=self.tokens, calls=self.calls)
            return self.final


def piece(voc, i):
    v = voc.get(str(i), "")
    return v[0] if isinstance(v, list) else v


def join(text: str) -> str:
    """Put characters back together that were split across tokens."""
    if "\x00" not in text:
        return text
    out = b""
    for part in re.split(r"(\x00(?:[0-9a-f]{2})+)", text):
        out += bytes.fromhex(part[1:]) if part.startswith("\x00") else part.encode("utf-8")
    return out.decode("utf-8", "replace")


class Run:
    def __init__(self, arena: "Arena", rid: str, meta: dict, log: Log):
        self.arena, self.id, self.meta, self.log = arena, rid, meta, log
        self.actors: dict[str, Actor] = {}
        self.voc: dict[str, str] = {}
        self.tasks: set = set()
        self.main: asyncio.Task | None = None
        self.later: set = set()
        self.reads: list = []

    def build(self):
        m = self.meta
        shared = None
        for n, a in enumerate(m["actors"]):
            slot = "abcdefgh"[n]
            if m["mode"] == "team":
                shared = shared or Box("a", self.id, "team")
                box = shared
            else:
                box = Box(slot, self.id, slot)
            role = "solo" if m["mode"] == "alone" else ("rival" if m["mode"] == "battle" else ("lead" if n == 0 else "helper"))
            self.actors[slot] = Actor(self, slot, a["name"], a["model"], a["harness"], box, role)
            self.arena.keys[self.actors[slot].key] = self.actors[slot]
        for box in {id(x.box): x.box for x in self.actors.values()}.values():
            box.put(m.get("files") or {})
            box.changes()

    def start(self):
        self.log.add("begin", **{k: self.meta.get(k) for k in
                                 ("task", "mode", "check", "files", "thinking", "dream", "title")},
                     actors=[a.card() for a in self.actors.values()], models=self.arena.models, window=self.arena.window)
        self.main = asyncio.create_task(self._go(self.meta["task"]))

    def say(self, text: str, to: str | None = None):
        self.log.reopen()
        first = next(iter(self.actors.values()))
        who = [self.actors[to]] if to in self.actors else ([first] if self.meta["mode"] == "team" else list(self.actors.values()))
        self.log.add("say", text=text, to=[a.id for a in who])
        self.main = asyncio.create_task(self._go(text, who))

    async def _go(self, text, who=None):
        self.meta["status"] = "running"
        self.log.save_meta()
        a = list(self.actors.values())
        who = who or (a[:1] if self.meta["mode"] == "team" else a)
        copy = asyncio.create_task(self.arena.store.follow(self.log))
        try:
            await asyncio.gather(*(self._one(x, text) for x in who))
            self.meta["status"] = "failed" if all(x.state == "failed" for x in who) else "done"
        except asyncio.CancelledError:
            self.meta["status"] = "stopped"
        except Exception as e:  # ours, not the model's. The run must still end, or the page waits forever
            traceback.print_exc()
            self.meta["status"] = "stopped"
            self.log.add("note", a=who[0].id, text=f"BattleWorld itself failed here: {type(e).__name__}: {e}", bad=True)
        # a harness may leave without waiting for a side request, such as a title nobody will read
        if self.tasks and self.meta["status"] != "stopped":
            await asyncio.wait(self.tasks, timeout=5)
        left = list(self.tasks)
        for t in left:
            t.cancel()
        await asyncio.gather(*left, return_exceptions=True)
        self.meta["seconds"] = round(json.loads(self.log.lines[-1])["t"] / 1000)
        self.meta["tokens"] = sum(x.tokens for x in a)
        for x in {id(x.box): x for x in a}.values():
            if n := x.box.sweep():
                x.log("note", text=f"The harness stopped {n} program{'s' * (n != 1)} it had left running.")
        self.log.add("end", status=self.meta["status"], score=self.meta.get("score"))
        self.log.close()
        copy.cancel()
        t = asyncio.create_task(self._after())  # you can already say something more
        self.later.add(t)
        t.add_done_callback(self.later.discard)

    async def _after(self):
        await self.arena.store.save(self.log)
        if self.reads:
            await self._late_reads()
            await self.arena.store.save(self.log)

    async def _one(self, x: Actor, text):
        await x.work(text)
        if self.meta.get("check"):
            r = await x.box.sh(self.meta["check"], timeout=60)
            ok = r["code"] == 0
            x.log("check", ok=ok, **r)
            self.meta.setdefault("score", {})[x.id] = {"ok": ok, "tokens": x.tokens, "calls": x.calls,
                                                      "s": round(time.time() - x.t0, 1)}

    def stop(self):
        if self.main and not self.main.done():
            self.main.cancel()

    # -- deep reads wait until the work is done; the GPU belongs to the agents
    def want_read(self, actor: Actor, c: str, positions: list[int]):
        info = self.arena.model(actor.model)
        if info and info.get("reader"):
            self.reads += [(actor, c, p) for p in positions if p >= 0]

    async def _late_reads(self):
        reads, self.reads = self.reads[-24:], []
        for i in range(0, len(reads), 8):
            await self.deep(reads[i : i + 8])

    async def deep(self, items, now=False) -> int:
        """Read some moments in words and add the answers to the log."""
        n = 0
        for model in {a.model for a, *_ in items}:
            mine = [it for it in items if it[0].model == model]
            body = {"model": model, "now": now, "items": [
                {"call": f"{self.id}/{it[1]}", "pos": it[2], "a": it[0].id, "c": it[1],
                 **({"layer": it[3]} if len(it) > 3 and it[3] else {})} for it in mine]}
            try:
                async with self.arena.http.post(self.arena.home(model) + "/read", json=body,
                                                timeout=aiohttp.ClientTimeout(total=600)) as r:
                    async for line in r.content:
                        ev = json.loads(line)
                        if ev.get("k") == "deep":
                            was = self.log.f is None
                            if was:
                                self.log.f = open(self.log.path, "a", encoding="utf-8")
                            self.log.add("deep", a=ev["a"], c=ev["c"], pos=ev["pos"], layer=ev["layer"], text=ev["text"])
                            if was:
                                self.log.f.close()
                                self.log.f = None
                            n += 1
            except Exception as e:
                print("deep read failed:", e, flush=True)
        return n

    # -- one agent asks another
    async def ask(self, lead: Actor, to: str, text: str) -> str:
        helpers = {a.name.lower(): a for a in self.actors.values() if a is not lead}
        if lead.role != "lead":
            return "Only the lead can hand out work. Finish your own part and reply."
        if to.lower() not in helpers:
            return f"There is no {to}. You can ask: {', '.join(a.name for a in helpers.values())}"
        h = helpers[to.lower()]
        lead.log("ask", to=h.id, text=text)
        got = await h.work(text, who=lead.name)
        h.log("answer", to=lead.id, text=got[:6000])
        return got or "(no answer)"


class Watch:
    """A run whose mind lives somewhere else: a world model that posts what it
    expected and what it saw. See examples/ball.py for the whole contract."""

    KEEP = ("expect", "see", "bits", "mind", "score", "dream")

    def __init__(self, arena: "Arena", rid: str, meta: dict, log: Log):
        self.arena, self.id, self.meta, self.log, self.token, self.steps = arena, rid, meta, log, secrets.token_urlsafe(18), 0
        log.save_meta()
        log.add("begin", task=meta["task"], mode="world", title=meta["title"], models=[],
                actors=[{**a, "id": "a", "role": "solo"} for a in meta["actors"]])
        self.copy = asyncio.create_task(arena.store.follow(log))

    async def step(self, b: dict):
        if not self.log.open:
            raise ValueError("This run is over.")
        if b.get("expect") or b.get("see"):
            self.steps += 1
            d = {k: b[k] for k in self.KEEP if b.get(k) is not None}
            if len(json.dumps(d)) > 200_000:
                raise ValueError("A step can be at most 200 kB.")
            self.log.add("world", a="a", n=self.steps, **d)
        if b.get("note"):
            self.log.add("note", a="a", text=str(b["note"])[:2000])
        if b.get("end"):
            await self.end("done")

    async def end(self, status):
        self.meta |= {"status": status, "seconds": round(json.loads(self.log.lines[-1])["t"] / 1000)}
        self.log.add("end", status=status)
        self.log.close()
        self.copy.cancel()
        self.arena.watched.pop(self.id, None)
        self.arena.store.soon(self.arena.store.save(self.log))


class Arena:
    def __init__(self, data: Path, engine: str, engine_key: str, store, window=32768, url="http://127.0.0.1:8800"):
        self.data, self.engines, self.store, self.window, self.url = data, engine.split(","), store, window, url
        self.homes: dict[str, str] = {}
        self.down: set[str] = set()
        self.engine_key = engine_key
        self.runs: dict[str, Run] = {}
        self.logs: dict[str, Log] = {}
        self.watched: dict[str, Watch] = {}
        self.keys: dict[str, Actor] = {}
        self.models: list[dict] = []
        self.http: aiohttp.ClientSession | None = None

    async def open(self):
        self.http = aiohttp.ClientSession(headers={"x-key": self.engine_key}, read_bufsize=1 << 22)

    def model(self, name):
        return next((m for m in self.models if m["id"] == name), None)

    def home(self, model: str) -> str:
        """Which engine this model lives in. There is one engine per GPU."""
        return self.homes.get(model, self.engines[0])

    async def refresh(self):
        async def one(url):
            async with self.http.get(url + "/models", timeout=aiohttp.ClientTimeout(total=5)) as r:
                return await r.json()
        got = await asyncio.gather(*(one(u) for u in self.engines), return_exceptions=True)
        up = [(u, g) for u, g in zip(self.engines, got) if isinstance(g, dict)]
        bad = [str(g) or type(g).__name__ for g in got if not isinstance(g, dict)]
        if up:
            # the quickest first, because the first one is what the page suggests
            self.models = sorted((m for _, g in up for m in g["models"]), key=lambda m: -m.get("speed", 0))
            self.homes = {m["id"]: u for u, g in up for m in g["models"]}
        self.down = {u for u, g in zip(self.engines, got) if isinstance(g, aiohttp.ClientConnectionError)}
        names = [g["gpu"] for _, g in up]
        return {"gpu": (f"{len(names)}x " if len(names) > 1 else "") + names[0] if names else None,
                "mem": [round(sum(g["mem"][i] for _, g in up), 1) for i in (0, 1)], "error": "; ".join(bad) or None}

    def create(self, body: dict) -> Run:
        mode = body.get("mode") if body.get("mode") in ("alone", "battle", "team") else "alone"
        ready = TASKS.get(body.get("ready") or "")
        task = (ready["task"] if ready else (body.get("task") or "")).strip()
        if not task:
            raise ValueError("Give it a task first.")
        who = body.get("actors") or []
        if not who and self.models:
            who = [{"model": self.models[0]["id"], "harness": "bare"}]
        if mode == "alone":
            who = who[:1]
        if mode != "alone" and len(who) < 2:
            raise ValueError("Add at least one more agent.")
        actors = []
        for n, w in enumerate(who[:6]):
            if not self.model(w.get("model")):
                raise ValueError(f"{w.get('model')} is not loaded.")
            if self.home(w["model"]) in self.down:
                raise ValueError(DOWN)
            if w.get("harness") not in H.KINDS:
                raise ValueError(f"Unknown harness {w.get('harness')}.")
            actors.append({"model": w["model"], "harness": w["harness"], "name": NAMES[n]})
        rid = time.strftime("%y%m%d-%H%M%S-", time.gmtime()) + secrets.token_hex(2)
        title = (ready["title"] if ready else re.sub(r"\s+", " ", task))[:90]
        meta = {"id": rid, "title": title, "task": task, "mode": mode, "created": int(time.time()), "actors": actors,
                "check": ready["check"] if ready else (body.get("check") or "").strip() or None,
                "files": ready.get("files") if ready else None, "ready": body.get("ready") if ready else None,
                "thinking": body.get("thinking", True), "dream": body.get("dream", True), "status": "running"}
        log = Log(self.data / "runs" / rid, meta)
        run = Run(self, rid, meta, log)
        run.build()
        self.runs[rid], self.logs[rid] = run, log
        log.save_meta()
        run.start()
        return run

    def watch(self, body: dict) -> Watch:
        rid = time.strftime("%y%m%d-%H%M%S-", time.gmtime()) + secrets.token_hex(2)
        title = str(body.get("title") or "A world model")[:90]
        meta = {"id": rid, "title": title, "task": str(body.get("task") or title)[:4000], "mode": "world", "created": int(time.time()),
                "actors": [{"model": str(body.get("model") or "world model")[:80], "harness": "world", "name": title}], "status": "running"}
        w = Watch(self, rid, meta, Log(self.data / "runs" / rid, meta))
        self.watched[rid], self.logs[rid] = w, w.log
        return w

    async def log(self, rid: str) -> Log | None:
        if rid in self.logs:
            return self.logs[rid]
        folder = self.data / "runs" / rid
        if not re.fullmatch(r"[\w-]+", rid):
            return None
        if not (folder / "log.jsonl").exists():
            if not await self.store.fetch(rid):
                return None
        g = Log.load(folder)
        self.logs[rid] = g
        return g

    def list(self) -> list[dict]:
        out = []
        for p in (self.data / "runs").glob("*/meta.json"):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if m["id"] in self.runs:
                m = self.runs[m["id"]].meta
            elif m["id"] in self.watched:
                m = self.watched[m["id"]].meta
            elif m.get("status") == "running":
                m["status"] = "stopped"
            out.append({k: m.get(k) for k in ("id", "title", "mode", "created", "actors", "status", "score",
                                              "seconds", "tokens", "crown")} | {"alive": m["id"] in self.runs})
        return sorted(out, key=lambda m: m["id"], reverse=True)
