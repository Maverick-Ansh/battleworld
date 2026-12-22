"""The door. A rented GPU has no address of its own, so it calls here and keeps
the line open; every request for the page is handed down that line.

Hugging Face only lets the owner of a private Space reach it, in either
direction. If the Space is ever made public, this shuts itself."""

import asyncio
import itertools
import json
import os
import struct

import aiohttp
from aiohttp import web

SPACE = os.environ.get("SPACE_ID", "")
box: web.WebSocketResponse | None = None
waiting: dict[int, asyncio.Future] = {}
count = itertools.count(1)
private = not SPACE  # unknown until asked; on a laptop there is nobody to ask

ASLEEP = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>BattleWorld</title>
<style>body{background:#000;color:#f2f2f0;font:15px/1.6 ui-monospace,Menlo,Consolas,monospace;display:grid;place-content:center;height:100vh;margin:0;padding:0 24px}
p{max-width:46ch;margin:0 0 12px}.d{color:#8c8c8a}</style><p>%s</p><p class=d>%s</p>
<script>setInterval(async()=>{try{if((await fetch("/api/state")).ok)location.reload()}catch{}},4000)</script>"""


async def watch_private(_):
    """Asked without any credentials: a private Space is one a stranger cannot see."""
    async def go():
        global private
        async with aiohttp.ClientSession() as s:
            while True:
                try:
                    async with s.get(f"https://huggingface.co/api/spaces/{SPACE}", timeout=aiohttp.ClientTimeout(total=10)) as r:
                        private = r.status in (401, 403, 404)
                except Exception:
                    pass  # keep the last answer
                await asyncio.sleep(60)
    if SPACE:
        asyncio.create_task(go())


async def line(req):
    global box
    if not private:
        return web.Response(status=403, text="This Space is public.")
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=64 << 20)
    await ws.prepare(req)
    old, box = box, ws
    if old is not None:
        await old.close()
    try:
        async for m in ws:
            if m.type == aiohttp.WSMsgType.BINARY:
                n, h = struct.unpack(">II", m.data[:8])
                f = waiting.pop(n, None)
                if f and not f.done():
                    f.set_result((json.loads(m.data[8:8 + h]), m.data[8 + h:]))
    finally:
        if box is ws:
            box = None
            for f in waiting.values():
                f.cancel()
            waiting.clear()
    return ws


def shut(req, status, say, more=""):
    if req.path.startswith("/api/"):
        return web.json_response({"error": say}, status=status)
    return web.Response(text=ASLEEP % (say, more), content_type="text/html", status=200, headers={"cache-control": "no-store"})


async def through(req):
    if not private:
        return shut(req, 403, "This Space is public, so the door is shut.", "Make it private again in its settings.")
    if box is None:
        return shut(req, 503, "Nobody is home.", "Run the two cells of the notebook. This page opens by itself when the models are up.")
    n, f = next(count), asyncio.get_running_loop().create_future()
    waiting[n] = f
    try:
        await box.send_str(json.dumps({"n": n, "m": req.method, "p": req.path_qs, "t": req.headers.get("content-type"),
                                       "b": (await req.read()).decode("utf-8", "replace")}))
        head, body = await asyncio.wait_for(f, 90)
    except (asyncio.TimeoutError, asyncio.CancelledError, ConnectionError):
        return shut(req, 504, "The machine did not answer.")
    finally:
        waiting.pop(n, None)
    return web.Response(status=head["s"], headers=head["h"], body=body)


app = web.Application(client_max_size=8 << 20)
app.on_startup.append(watch_private)
app.router.add_get("/box", line)
app.router.add_route("*", "/{path:.*}", through)

if __name__ == "__main__":
    web.run_app(app, port=int(os.environ.get("PORT", 7860)), print=None)
