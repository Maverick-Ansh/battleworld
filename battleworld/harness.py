"""Harnesses: the program around the model that turns its words into actions.

    bare      ours. A page of code, nothing hidden: one bash block per turn
    deepseek  DeepSeek Harness (dsh)
    sakana    Sakana Code

The outside ones run as themselves, untouched. They are only told that the
model lives at our address, so every request they make passes through the glass:
you see their system prompt, their tools, and what they quietly cut from history.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path

from .box import kill
from .wire import bash_block, parse

KINDS = {
    "bare": "Bare",
    "deepseek": "DeepSeek Harness",
    "sakana": "Sakana Code",
}

# what opens the model's next input after it acts, so it can imagine it
OPEN = "<|im_end|>\n<|im_start|>user\n<tool_response>\n"
CLOSE = "</tool_response>"

BARE = """You are {name}. You can talk, and you have a Linux shell in the folder {cwd}.

If a message only needs an answer, such as a question or a greeting, answer it in plain words straight away. Nothing has to be run.

If it needs something done, write one bash block:

```bash
the command
```

It runs at once and you get back what it printed. One block per turn. Every block starts in the same folder; files stay, shell variables do not. To write a file, use cat with a quoted heredoc.

Look before you change things, and test what you made. When the task is finished, answer in plain words without a bash block."""

TEAM = """

You lead a small team that shares this folder. To hand someone a job, run ask in your shell, like any other command:

```bash
ask NAME "what you want, with everything they need to know"
```

It waits and prints their answer. They cannot see your conversation. To run two at once: ask A "..." & ask B "..." & wait
Your team: {team}"""


def installed(kind: str) -> bool:
    return kind == "bare" or shutil.which({"deepseek": "dsh", "sakana": "sakana"}[kind], path=_path()) is not None


def _path():
    return "/opt/bw/bin:/opt/node/bin:" + os.environ.get("PATH", "")


def make(kind: str, actor):
    return {"bare": Bare, "deepseek": DeepSeek, "sakana": Sakana}[kind](actor)


def team_note(actor) -> str:
    if actor.role != "lead":
        return ""
    team = ", ".join(f"{a['name']} ({a['model'].split('/')[-1]})" for a in actor.run.meta["actors"][1:])
    return TEAM.format(team=team)


class Base:
    def __init__(self, actor):
        self.a = actor

    def env(self) -> dict:
        return {"BW_KEY": self.a.key, "BW_URL": self.a.run.arena.url, "BW_MODEL": self.a.model}


class Bare(Base):
    """The whole harness. Ask the model, run its one command, show it the output, again."""

    MAX_TURNS = 40

    def __init__(self, actor):
        super().__init__(actor)
        self.messages = []

    async def work(self, text: str) -> str:
        a = self.a
        if not self.messages:
            self.messages.append({"role": "system", "content": BARE.format(name=a.name, cwd=a.box.dir) + team_note(a)})
        self.messages.append({"role": "user", "content": text})
        nudged = False
        for _ in range(self.MAX_TURNS):
            got = await a.turn(self.messages, halt="fence",
                               params={"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 3000},
                               dream={"after": "```bash", "open": OPEN, "close": CLOSE, "max": 48})
            p = parse("<think>" + got["raw"] if a.run.meta.get("thinking", True) else got["raw"])
            self.messages.append({"role": "assistant", "content": p["text"], "reasoning_content": p["think"]})
            cmd = bash_block(p["text"])
            if cmd is None:
                if got["why"] == "length":
                    a.log("note", text="It ran out of room in this turn, so the harness told it to be brief.")
                    self.messages.append({"role": "user", "content": "You ran out of room. Be brief and give one bash block, or your final answer."})
                    continue
                if not p["text"].strip() and not nudged:
                    nudged = True
                    a.log("note", text="It thought but said nothing, so the harness asked for its answer.")
                    self.messages.append({"role": "user", "content": "You thought about it but said nothing. Give your answer in plain words, or one bash block."})
                    continue
                return p["text"]
            slow = 1800 if a.role == "lead" and "ask " in cmd else 120
            a.log("run", c=got["c"], cmd=cmd, start=True)
            r = await a.box.sh(cmd, timeout=slow, env=self.env())
            a.log("run", c=got["c"], **r)
            a.files()
            out = r["out"] or "(no output)"
            if r["code"]:
                out += f"\n(exit code {r['code']})"
            self.messages.append({"role": "user", "content": f"<tool_response>\n{out}\n</tool_response>"})
        a.log("note", text=f"The harness stopped it after {self.MAX_TURNS} turns.", bad=True)
        return ""


class Outside(Base):
    """Shared by harnesses that are separate programs printing JSON lines."""

    async def launch(self, args, env, stdin: str | None = None):
        a = self.a
        p = await a.box.spawn(args, {**self.env(), **env}, stdin=stdin is not None)
        if stdin is not None:
            p.stdin.write(stdin.encode())
            await p.stdin.drain()
            p.stdin.close()
        try:
            async for raw in p.stdout:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    a.log("h", raw=line[:4000])
                    continue
                self.event(ev)
            code = await p.wait()
        except asyncio.CancelledError:
            kill(p)
            raise
        if code and not self.final:
            raise RuntimeError(f"{KINDS[a.harness_name]} exited with code {code}")

    def slim(self, ev):
        s = json.dumps(ev, ensure_ascii=False)
        return ev if len(s) < 12000 else {"type": ev.get("type"), "cut": s[:12000]}

    def event(self, ev):
        self.a.log("h", ev=self.slim(ev))


class DeepSeek(Outside):
    session = None
    final = ""

    def patch(self) -> str:
        a, q = self.a, json.dumps
        window = a.run.arena.window
        reply = min(8192, window // 4)
        return (
            "- id: llm-pi-ai\n  config:\n    providers:\n      battleworld:\n        displayName: BattleWorld\n"
            f"        apiKeyEnv: BW_KEY\n        api: openai-completions\n        baseURL: {q(a.run.arena.url + '/v1')}\n"
            f"        models:\n          - id: {q(a.model)}\n            contextWindow: {window}\n            maxTokens: {reply}\n"
            f"- id: agent-default-model\n  config:\n    provider: battleworld\n    model: {q(a.model)}\n"
            f"- id: compaction-basic\n  config:\n    thresholdRatio: 0.7\n    headroomTokens: {max(1024, window // 16)}\n"
            f"    retainRatio: 0.2\n    maxTokens: {min(2048, reply)}\n")

    async def work(self, text: str) -> str:
        a = self.a
        home = a.box.home / ".dsh" / f"{a.run.id}-{a.id}"
        home.mkdir(parents=True, exist_ok=True)
        (home / "bw.yml").write_text(self.patch(), encoding="utf-8")
        if os.name == "posix":
            shutil.chown(home.parent, a.box.user, a.box.user) if os.geteuid() == 0 else None
            for p in (home, home / "bw.yml"):
                shutil.chown(p, a.box.user, a.box.user) if os.geteuid() == 0 else None
        args = ["dsh", "--profile", "headless", "--patch", str(home / "bw.yml"), "--json"]
        if self.session:
            args += ["--session-id", self.session]
        else:
            text += team_note(a)
        self.final = ""
        await self.launch(args + ["-"], {"DSH_HOME": str(home), "DSH_PERMISSION_MODE": "danger-full-access"}, stdin=text)
        return self.final

    def event(self, ev):
        super().event(ev)
        t = ev.get("type")
        if t == "session":
            self.session = ev.get("sessionId") or self.session
        elif t == "final":
            self.final = ev.get("text") or ""
        elif t == "tool_result":
            self.a.files()
        elif t == "error":
            self.a.log("note", text=f"The harness reported: {str(ev.get('message'))[:600]}", bad=True)


class Sakana(Outside):
    final = ""

    def __init__(self, actor):
        super().__init__(actor)
        self.past = []

    async def work(self, text: str) -> str:
        a = self.a
        asked = text
        env = {"SAKANA_BASE_URL": a.run.arena.url + "/v1", "SAKANA_API_KEY": a.key, "SAKANA_MODEL": a.model}
        args = ["sakana", "exec", "--yolo", "--no-web-search", "--json", "-C", str(a.box.dir)]
        if self.past:
            a.log("note", text="Sakana Code only reopens a session in its own terminal, so this is a new one that is told what was said before.")
            text = "\n\n".join(f"Earlier, in this same folder, you were asked:\n{q}\n\nYou did it and answered:\n{r}" for q, r in self.past[-4:]) + f"\n\nNow:\n{text}"
        text += team_note(a)
        self.final = ""
        await self.launch(args + ["--", text], env)
        self.past.append((asked, self.final[:3000]))
        return self.final

    def event(self, ev):
        super().event(ev)
        t = ev.get("type") or ""
        item = ev.get("item") or {}
        if t == "item.completed" and item.get("type") in ("agent_message", "assistant_message"):
            self.final = item.get("text") or self.final
        elif t == "item.completed":
            self.a.files()
        elif t in ("error", "turn.failed"):
            m = ev.get("message") or (ev.get("error") or {}).get("message")
            self.a.log("note", text=f"The harness reported: {str(m)[:600]}", bad=True)
