"""Start everything on a notebook machine and print the link.

    from battleworld.boot import launch
    launch(["Qwen/Qwen3.5-9B:nf4", "Qwen/Qwen3.5-4B"])
"""

from __future__ import annotations

import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
P: dict[str, subprocess.Popen] = {}


def secret(name: str) -> str:
    """An environment variable, a Kaggle secret, a Colab secret, or nothing."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name) or ""
    except Exception:
        pass
    try:
        from google.colab import userdata
        return userdata.get(name) or ""
    except Exception:
        return ""


def pick() -> list[str]:
    """What fits on this GPU."""
    import torch
    n = torch.cuda.device_count()
    if not n:
        raise SystemExit("There is no GPU here. Choose one in the notebook's settings and run this cell again.")
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if n > 1 and gb < 21:
        return ["Qwen/Qwen3.5-9B:nf4", "Qwen/Qwen3.5-4B"]
    if gb > 38:
        return ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-2B"]
    if gb > 21:
        return ["Qwen/Qwen3.5-9B:nf4", "Qwen/Qwen3.5-4B"]
    return ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-2B"]


def _get(url, key=None, t=3):
    req = urllib.request.Request(url, headers={"x-key": key} if key else {})
    return json.load(urllib.request.urlopen(req, timeout=t))


def _run(name, args, env):
    P.pop(name, None)
    _stop(name)
    log = open(HERE / f"{name}.log", "w")
    P[name] = subprocess.Popen(args, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (HERE / "data" / f".{name}.pid").write_text(str(P[name].pid))


def _stop(name):
    """End the one we started before, even if the notebook has forgotten it."""
    f = HERE / "data" / f".{name}.pid"
    try:
        pid = int(f.read_text())
        cmd = Path(f"/proc/{pid}/cmdline").read_text()
    except (OSError, ValueError):
        return
    if {"arena": "battleworld.server", "tunnel": "cloudflared", "door": "battleworld.door"}.get(name, "battleworld.engine") in cmd:
        os.kill(pid, signal.SIGTERM)
        for _ in range(100):
            try:
                os.waitpid(pid, os.WNOHANG)  # ours: let it go
            except ChildProcessError:
                pass
            if not Path(f"/proc/{pid}").exists():
                return
            time.sleep(0.2)
        os.kill(pid, signal.SIGKILL)


def tail(name, n=12):
    p = HERE / f"{name}.log"
    return "\n".join(p.read_text(errors="replace").splitlines()[-n:]) if p.exists() else ""


def launch(models: list[str] | None = None, window: int = 32768, hf_token: str | None = None, public: bool = False):
    models = models or pick()
    keep = HERE / "data" / ".keys"
    keep.parent.mkdir(exist_ok=True)
    keys = json.loads(keep.read_text()) if keep.exists() else {"ui": secrets.token_urlsafe(16), "engine": secrets.token_urlsafe(16)}
    keep.write_text(json.dumps(keys))
    os.chmod(keep, 0o600)
    token = hf_token or secret("HF_TOKEN")
    env = {**os.environ, "BW_ENGINE_KEY": keys["engine"], "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    if token:
        env["HF_TOKEN"] = token
    import torch
    # one engine per GPU, so models on different chips really do think at the same time
    share = [models[i::max(1, torch.cuda.device_count())] for i in range(max(1, torch.cuda.device_count()))]
    engines = {f"engine{i}": 8801 + i for i, m in enumerate(share) if m}
    for i, (name, port) in enumerate(engines.items()):
        _run(name, [sys.executable, "-m", "battleworld.engine", *share[i], "--port", str(port)],
             {**env, "CUDA_VISIBLE_DEVICES": str(i)} if len(engines) > 1 else env)
    _run("arena", [sys.executable, "-m", "battleworld.server", "--data", str(HERE / "data"), "--window", str(window),
                   "--engine", ",".join(f"http://127.0.0.1:{p}" for p in engines.values())],
         {**env, "BW_KEY": keys["ui"]})
    if token:  # put the door up while the models load
        _run("door", [sys.executable, "-u", "-m", "battleworld.door"], {**env, "BW_KEY": keys["ui"]})
    print("Replays will be kept in your Hugging Face account." if token else
          "No HF_TOKEN found, so replays stay on this machine only.")
    seen, up = set(), set()
    while up != set(engines):
        for name in engines:
            if P[name].poll() is not None:
                print(tail(name, 25)[-2500:])
                raise SystemExit("An engine stopped while loading. The lines above say why.")
            for x in tail(name, 400).splitlines():
                if x.startswith(("loading", "  ready", "  no deep")) and (name, x) not in seen:
                    seen.add((name, x))
                    print(x.strip())
                if x.startswith("engine ready"):
                    up.add(name)
        time.sleep(1)
    return doors(keys["ui"], public or not token)


def door(wait: float = 240) -> str | None:
    """Your own private page on Hugging Face, once it is up and holding the line."""
    end = time.time() + wait
    while "door" in P and time.time() < end:
        out = tail("door", 400)
        page = re.search(r"door page (\S+)", out)
        if page and out.splitlines()[-1].startswith("door open"):
            return page.group(1)
        if P["door"].poll() is not None:
            print("The Hugging Face door did not open:", tail("door", 1)[:300])
            return None
        time.sleep(1)
    return None


def doors(key: str, public: bool = False) -> str:
    """Print every way in. Colab can also show a port of its machine to the
    person who owns the notebook, and to nobody else."""
    page = door()
    if page:
        print(f"\nOpen BattleWorld\n  Yours alone, and the same link every time:\n  {page}\n")
        return page
    links = []
    try:
        from google.colab.output import eval_js
        links.append(("Only in this browser, while this notebook is open", eval_js("google.colab.kernel.proxyPort(8800, {cache: false})", timeout_sec=15)))
    except Exception:
        pass
    if public:
        url = tunnel(tries=1 if links else 4)
        if url:
            links.insert(0, ("Anywhere, for anyone who has this link", url))
        elif links:
            print("Cloudflare is not handing out public links right now, so here is the private one. Run doors() later to try again.")
    if not links:
        links.append(("On this machine", "http://127.0.0.1:8800"))
    print("\nOpen BattleWorld")
    for what, url in links:
        print(f"  {what}:\n  {url.rstrip('/')}/?k={key}\n")
    return f"{links[0][1].rstrip('/')}/?k={key}"


def _named(host: str) -> bool:
    """Does the world know this name yet? Asked over HTTPS, so a too-early "no"
    is not remembered by this machine's own resolver."""
    try:
        req = urllib.request.Request(f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
                                     headers={"accept": "application/dns-json"})
        return bool(json.load(urllib.request.urlopen(req, timeout=5)).get("Answer"))
    except Exception:
        return False


def tunnel(tries: int = 4) -> str | None:
    """A public link through Cloudflare. Free tunnels sometimes get a name that
    is never published, so the link is only handed over once it resolves."""
    exe = "/opt/bw/bin/cloudflared"
    for _ in range(tries):
        _run("tunnel", [exe, "tunnel", "--url", "http://127.0.0.1:8800", "--no-autoupdate"], dict(os.environ))
        end = time.time() + 30
        while time.time() < end:
            m = re.search(r"https://(?!api\.)([a-z0-9-]+\.trycloudflare\.com)", tail("tunnel", 200))
            if m and _named(m.group(1)):
                return m.group(0)
            time.sleep(2)
        P.pop("tunnel", None)
        _stop("tunnel")
    return None
