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
    if {"arena": "battleworld.server", "tunnel": "cloudflared"}.get(name, "battleworld.engine") in cmd:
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


def launch(models: list[str] | None = None, window: int = 32768, hf_token: str | None = None, public: bool = True):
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
    return doors(keys["ui"], public)


def doors(key: str, public: bool = True) -> str:
    """Print every way in. The page needs its key whichever way you come."""
    links = []
    if public:
        url = share() or tunnel()
        if url:
            links.append(("Anywhere, for anyone who has this whole link", url))
    try:  # Colab can also show a port of its machine to the notebook's owner, and to nobody else
        from google.colab.output import eval_js
        url = eval_js("google.colab.kernel.proxyPort(8800, {cache: false})", timeout_sec=15) if not links else None
        if url:
            links.append(("Only in this browser, while this notebook is open", url))
    except Exception:
        pass
    if not links:
        print("No link could be made. Run doors() again in a minute.")
        links.append(("On this machine", "http://127.0.0.1:8800"))
    print("\nOpen BattleWorld")
    for what, url in links:
        print(f"  {what}:\n  {url.rstrip('/')}/?k={key}\n")
    return f"{links[0][1].rstrip('/')}/?k={key}"


def share() -> str | None:
    """A link through Gradio's share service, which Hugging Face runs."""
    try:
        from gradio import networking, tunneling
        for t in list(getattr(tunneling, "CURRENT_TUNNELS", [])):  # the one from last time
            try:
                if t.proc.poll() is None and urllib.request.urlopen(t.url, timeout=15).status == 200:
                    return t.url  # still good, so your link stays the same
            except Exception:
                pass
            t.kill()
        url = networking.setup_tunnel("127.0.0.1", 8800, secrets.token_urlsafe(32), None, None)
        return url if urllib.request.urlopen(url, timeout=15).status == 200 else None
    except Exception as e:
        print("Gradio could not make a link:", str(e)[:160])
        return None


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
