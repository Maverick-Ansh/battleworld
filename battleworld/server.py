"""The arena process: the page, its API, and the address harnesses think is a model."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
from pathlib import Path

from aiohttp import web

from . import harness as H
from . import wire
from .arena import DOWN, Arena
from .store import Store
from .tasks import TASKS

WEB = Path(__file__).resolve().parent.parent / "web"
TYPES = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".woff2": "font/woff2", ".svg": "image/svg+xml"}


def make_app(arena: Arena, key: str) -> web.Application:
    app = web.Application(client_max_size=64 << 20)
    r = web.RouteTableDef()

    def mine(req) -> bool:
        got = req.headers.get("x-key") or req.cookies.get("bw") or req.query.get("k") or ""
        return not key or secrets.compare_digest(got, key)

    def ui(fn):
        async def go(req):
            if not mine(req):
                return web.json_response({"error": "This link needs its key. Open the full link from Colab."}, status=401)
            try:
                return await fn(req)
            except ValueError as e:
                return web.json_response({"error": str(e)}, status=400)
        return go

    # ------------------------------------------------------------- the page
    @r.get("/")
    async def index(req):
        resp = web.Response(text=(WEB / "index.html").read_text(encoding="utf-8"), content_type="text/html")
        if req.query.get("k") and mine(req):
            resp.set_cookie("bw", req.query["k"], httponly=True, samesite="Lax", max_age=30 * 86400)
        resp.headers["cache-control"] = "no-cache"
        return resp

    @r.get("/{name:[\\w./-]+\\.(?:js|css|woff2|svg)}")
    async def asset(req):
        p = (WEB / req.match_info["name"]).resolve()
        if WEB not in p.parents or not p.is_file():
            return web.Response(status=404)
        resp = web.Response(body=p.read_bytes(), content_type=TYPES[p.suffix])
        resp.headers["cache-control"] = "max-age=604800" if p.suffix == ".woff2" else "no-cache"
        resp.enable_compression()
        return resp

    # ------------------------------------------------------------- its API
    @r.get("/api/state")
    @ui
    async def state(req):
        got = await arena.refresh()
        return web.json_response({
            "models": arena.models, "gpu": got.get("gpu"), "mem": got.get("mem"), "engine_error": got.get("error"),
            "harnesses": [{"id": k, "name": v, "ready": H.installed(k)} for k, v in H.KINDS.items()],
            "tasks": [{"id": k, "title": t["title"], "task": t["task"]} for k, t in TASKS.items()],
            "store": arena.store.repo, "store_error": arena.store.error, "runs": arena.list()})

    @r.post("/api/runs")
    @ui
    async def create(req):
        await arena.refresh()
        body = await req.json()
        if body.get("mode") == "world":
            w = arena.watch(body)
            return web.json_response({"id": w.id, "token": w.token})
        return web.json_response({"id": arena.create(body).id})

    @r.post("/api/runs/{id}/world")
    @ui
    async def world(req):
        w, b = arena.watched.get(req.match_info["id"]), await req.json()
        if not w or not secrets.compare_digest(str(b.get("token")), w.token):
            raise ValueError("This run is over, or that is not its token.")
        await w.step(b)
        return web.json_response({"n": w.steps})

    @r.post("/api/ball")
    @ui
    async def ball(req):
        """Start the example world model as its own process, like anyone else's."""
        had = set(arena.watched)
        p = await asyncio.create_subprocess_exec(
            sys.executable, str(WEB.parent / "examples/ball.py"), "--url", arena.url,
            env={"PATH": os.environ.get("PATH", ""), "HOME": "/tmp", "BW_KEY": key, "CUDA_VISIBLE_DEVICES": ""},
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        for _ in range(150):
            new = set(arena.watched) - had
            if new:
                return web.json_response({"id": new.pop()})
            if p.returncode is not None:
                raise ValueError("It did not start: " + (await p.stderr.read()).decode()[-300:])
            await asyncio.sleep(0.2)
        raise ValueError("It did not start in time.")

    @r.get("/api/runs/{id}/log")
    @ui
    async def log(req):
        """Lines from n on. With wait, holds the door until something happens."""
        g = await arena.log(req.match_info["id"])
        if not g:
            return web.json_response({"error": "This replay is gone."}, status=404)
        n, wait = int(req.query.get("n", 0)), float(req.query.get("wait", 0))
        if n >= len(g.lines) and g.open and wait:
            try:
                await asyncio.wait_for(asyncio.shield(_event(g)), min(wait, 25))
            except asyncio.TimeoutError:
                pass
            await asyncio.sleep(0.05)  # let a few tokens gather
        out, size, e = [], 0, n
        while e < len(g.lines) and size < 3_000_000:
            out.append(g.lines[e])
            size += len(g.lines[e])
            e += 1
        resp = web.Response(text="\n".join(out), content_type="application/x-ndjson",
                            headers={"x-next": str(e), "x-open": "1" if g.open else "0", "x-total": str(len(g.lines)),
                                     "cache-control": "no-store"})
        resp.enable_compression()
        return resp

    def _event(g):
        return asyncio.ensure_future(g.wake.wait())

    @r.post("/api/runs/{id}/{act:say|stop|crown|read|delete}")
    @ui
    async def act(req):
        rid, what = req.match_info["id"], req.match_info["act"]
        body = await req.json() if req.can_read_body else {}
        run = arena.runs.get(rid)
        if what == "delete":
            arena.store.delete(rid)  # first, so that nothing the run does while it stops is saved
        if rid in arena.watched and what in ("stop", "delete"):
            await arena.watched[rid].end("stopped")
            if what == "stop":
                return web.json_response({"ok": True})
        if what == "delete":
            if run:
                run.stop()
                arena.runs.pop(rid, None)
            arena.logs.pop(rid, None)
            return web.json_response({"ok": True})
        if what == "crown":
            g = await arena.log(rid)
            if not g:
                raise ValueError("This replay is gone.")
            g.meta["crown"] = body.get("a")
            was = g.f is None
            if was:
                g.f = open(g.path, "a", encoding="utf-8")
            g.add("crown", a=body.get("a"))
            if was:
                g.f.close()
                g.f = None
            g.save_meta()
            asyncio.create_task(arena.store.save(g))
            return web.json_response({"ok": True})
        if not run:
            raise ValueError("This run belongs to an earlier session. You can replay it, but its agents are gone.")
        if what == "stop":
            run.stop()
        elif what == "say":
            text = (body.get("text") or "").strip()
            if not text:
                raise ValueError("Say something first.")
            if run.main and not run.main.done():
                raise ValueError("It is still working. Stop it first, or wait.")
            await arena.refresh()
            if any(arena.home(x.model) in arena.down for x in run.actors.values()):
                raise ValueError(DOWN)
            run.say(text, body.get("to"))
        elif what == "read":
            a = run.actors.get(body.get("a"))
            if not a:
                raise ValueError("No such agent.")
            n = await run.deep([(a, body["c"], int(body["pos"]), body.get("layer"))], now=True)
            if not n:
                raise ValueError("That moment is no longer in memory. Only this session's moments can be read.")
        return web.json_response({"ok": True})

    # ------------------------------------------- the model, as harnesses see it
    def actor(req):
        k = (req.headers.get("authorization") or "").removeprefix("Bearer ").strip()
        return arena.keys.get(k)

    @r.get("/v1/models")
    async def models(req):
        a = actor(req)
        if not a:
            return web.json_response({"error": {"message": "unknown key"}}, status=401)
        return web.json_response({"object": "list", "data": [{"id": a.model, "object": "model", "owned_by": "battleworld",
                                                             "context_length": arena.window}]})

    async def answer(req, a, body, messages, tools, frames, whole):
        params = {"temperature": body.get("temperature"), "top_p": body.get("top_p"),
                  "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens") or body.get("max_output_tokens"),
                  "presence_penalty": body.get("presence_penalty")}
        turn = asyncio.ensure_future(a.turn(messages, tools, params,
                                            dream={"after": "</tool_call>", "open": H.OPEN, "close": H.CLOSE, "max": 48}))

        def finish(got):
            return wire.parse("<think>" + got["raw"] if a.run.meta.get("thinking", True) else got["raw"], tools)
        if not body.get("stream"):
            try:
                got = await turn
            except RuntimeError as e:
                return web.json_response({"error": {"message": str(e), "type": "server_error"}}, status=400)
            return web.json_response(whole(finish(got), got))
        resp = web.StreamResponse(headers={"content-type": "text/event-stream", "cache-control": "no-cache"})
        await resp.prepare(req)
        try:
            while not turn.done():
                await asyncio.wait({turn}, timeout=5)
                if not turn.done():
                    await resp.write(b": thinking\n\n")
            try:
                got = turn.result()
            except (RuntimeError, asyncio.CancelledError) as e:
                await resp.write(b"data: " + json.dumps({"error": {"message": str(e)}}).encode() + b"\n\n")
                return resp
            for f in frames(finish(got), got):
                await resp.write(f)
        except ConnectionResetError:
            pass  # the harness hung up. The run ends such a turn itself
        return resp

    @r.post("/v1/chat/completions")
    async def chat(req):
        a = actor(req)
        if not a:
            return web.json_response({"error": {"message": "unknown key"}}, status=401)
        body = await req.json()
        messages, tools = wire.from_chat(body)
        whole = lambda p, got: wire.chat_reply(a.model, p, got["usage"], got["why"])

        def frames(p, got):
            for c in wire.chat_chunks(whole(p, got)):
                yield b"data: " + json.dumps(c).encode() + b"\n\n"
            yield b"data: [DONE]\n\n"
        return await answer(req, a, body, messages, tools, frames, whole)

    @r.post("/v1/responses")
    async def responses(req):
        a = actor(req)
        if not a:
            return web.json_response({"error": {"message": "unknown key"}}, status=401)
        body = await req.json()
        messages, tools, free = wire.from_responses(body)
        evs = lambda p, got: list(wire.responses_events(a.model, p, got["usage"], got["why"], free))

        def frames(p, got):
            for e in evs(p, got):
                yield f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode()
        return await answer(req, a, body, messages, tools, frames, lambda p, got: evs(p, got)[-1]["response"])

    @r.post("/agent/ask")
    async def ask(req):
        a = actor(req)
        if not a:
            return web.Response(text="unknown key", status=401)
        b = await req.json()
        if not b.get("to"):
            return web.Response(text="\n".join(f"{x.name}: {x.model}" for x in a.run.actors.values() if x is not a))
        resp = web.StreamResponse(headers={"content-type": "text/plain; charset=utf-8"})
        await resp.prepare(req)
        try:
            text = await a.run.ask(a, b["to"], b.get("text") or "")
        except Exception as e:
            text = f"{b['to']} could not finish: {e}"
        await resp.write(text.encode())
        return resp

    app.add_routes(r)

    async def up(_):
        await arena.open()
        await arena.refresh()
        asyncio.create_task(arena.store.open())

    async def down(_):
        await arena.http.close()
    app.on_startup.append(up)
    app.on_cleanup.append(down)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--engine", default="http://127.0.0.1:8801")
    ap.add_argument("--data", default="data")
    ap.add_argument("--window", type=int, default=32768)
    a = ap.parse_args()
    data = Path(a.data).resolve()
    data.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(data, 0o700)  # hidden checks live here
    store = Store(data, os.environ.pop("HF_TOKEN", None))
    arena = Arena(data, a.engine, os.environ.get("BW_ENGINE_KEY", ""), store, a.window, f"http://127.0.0.1:{a.port}")
    web.run_app(make_app(arena, os.environ.get("BW_KEY", "")), host=a.host, port=a.port, print=None, shutdown_timeout=1)


if __name__ == "__main__":
    main()
