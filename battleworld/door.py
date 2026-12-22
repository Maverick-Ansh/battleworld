"""This machine's end of the door (see door/app.py). Puts a small private Space
in your own Hugging Face account and keeps a line open to it, so the page has
one address that never changes, whichever machine is behind it."""

from __future__ import annotations

import asyncio
import json
import os
import struct
import sys
import time
from pathlib import Path

import aiohttp

DOOR = Path(__file__).resolve().parent.parent / "door"
KEEP = ("content-type", "content-encoding", "cache-control", "x-next", "x-open", "x-total")


def put_up(token: str) -> tuple[str, str]:
    """Create or refresh the Space. Returns (its page, its address)."""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    repo = f"{api.whoami()['name']}/battleworld"
    api.create_repo(repo, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=DOOR, commit_message="The door",
                      ignore_patterns=["__pycache__/*", "*.pyc"])
    info = api.space_info(repo)
    if not info.private:
        raise RuntimeError(f"{repo} is public. Make it private, and the door will open.")
    if info.runtime and info.runtime.stage in ("PAUSED", "SLEEPING", "STOPPED"):
        api.restart_space(repo)
    return f"https://huggingface.co/spaces/{repo}", info.host or f"https://{info.subdomain}.hf.space"


async def answer(ws, http, here, key, m):
    """One request from the page. Only the page's own paths go through."""
    path = m["p"]
    if not path.startswith("/") or path.startswith(("//", "/agent", "/v1")):
        head, body = {"s": 404, "h": {}}, b""
    else:
        h = {"x-key": key, "accept-encoding": "gzip"}
        if m.get("t"):
            h["content-type"] = m["t"]
        try:
            async with http.request(m["m"], here + path, data=m["b"].encode() or None, headers=h) as r:
                body = await r.read()
                head = {"s": r.status, "h": {k: r.headers[k] for k in KEEP if k in r.headers}}
        except aiohttp.ClientError:
            head, body = {"s": 503, "h": {"content-type": "application/json"}}, b'{"error": "BattleWorld is starting."}'
    j = json.dumps(head).encode()
    await ws.send_bytes(struct.pack(">II", m["n"], len(j)) + j + body)


async def hold(url: str, here: str, key: str, token: str | None):
    """Keep the line open for as long as this process lives."""
    said, tasks = "", set()
    async with aiohttp.ClientSession(auto_decompress=False, timeout=aiohttp.ClientTimeout(total=80)) as http:
        while True:
            try:
                async with http.ws_connect(url.replace("http", "ws", 1) + "/box", heartbeat=20, max_msg_size=64 << 20,
                                           headers={"authorization": f"Bearer {token}"} if token else {}) as ws:
                    print(f"door open {time.strftime('%T')}", flush=True)
                    said = ""
                    async for m in ws:
                        if m.type == aiohttp.WSMsgType.TEXT:
                            t = asyncio.create_task(answer(ws, http, here, key, json.loads(m.data)))
                            tasks.add(t)
                            t.add_done_callback(tasks.discard)
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as e:
                now = getattr(e, "status", None) or type(e).__name__
                if now != said:
                    said = now
                    print("waiting for the door:", now, flush=True)
            await asyncio.sleep(2)


def main():
    token, key = os.environ.get("HF_TOKEN"), os.environ.get("BW_KEY", "")
    here = os.environ.get("BW_HERE", "http://127.0.0.1:8800")
    if len(sys.argv) > 1:  # a door somewhere else, for testing
        return asyncio.run(hold(sys.argv[1], here, key, None))
    page, url = put_up(token)
    print("door page", page, flush=True)
    asyncio.run(hold(url, here, key, token))


if __name__ == "__main__":
    main()
