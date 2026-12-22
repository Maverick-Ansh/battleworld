"""The log. One file per run, one line per thing that happened, never edited.

Everything on screen is a function of (log, cursor). Watching live is a replay
whose cursor sits at the end, so there is only one code path to trust.

Kinds of line (k):
    begin   the task, the mode, who is in it
    ctx     a harness handed the model a conversation: tokens after the common
            prefix with last time, how many were kept from cache
    read    surprise (bits) and lens words for tokens as the model reads them
    tok     one token the model said: probability, entropy, runners-up, lens
    stop    the turn ended
    dream   one token of what the model expected the world to answer
    run     a command really ran: output, exit code, time
    h       a raw event from an outside harness, untouched
    file    a file changed
    ask / answer   one agent talking to another
    world   one step of a world model: what it expected, what it saw
    deep    a deep read: what one vector says in sentences
    check   the hidden test after the work
    say     you said something more
    done    an agent finished
    end     the run is over
    crown   you picked a winner
    note    anything worth telling the viewer, errors included
"""

from __future__ import annotations

import asyncio
import gzip
import json
import time
from pathlib import Path


class Log:
    def __init__(self, folder: Path, meta: dict, fresh=True):
        self.folder, self.meta = folder, meta
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "log.jsonl"
        self.lines: list[str] = []
        self.t0 = time.time()
        self.wake = asyncio.Event()
        self.open = fresh
        self.f = open(self.path, "a", encoding="utf-8") if fresh else None
        self.flushed = 0.0

    def reopen(self):
        """More is about to happen in a finished run (you said something else)."""
        if self.f is None:
            last = json.loads(self.lines[-1])["t"] if self.lines else 0
            self.t0 = time.time() - last / 1000 - 0.5
            self.f = open(self.path, "a", encoding="utf-8")
        self.open = True

    def add(self, k: str, **d) -> dict:
        assert not {"i", "t"} & d.keys(), f"{k} would overwrite its own place in the log"
        ev = {"i": len(self.lines), "t": int((time.time() - self.t0) * 1000), "k": k, **d}
        line = json.dumps(ev, ensure_ascii=False, separators=(",", ":"))
        self.lines.append(line)
        if self.f:
            self.f.write(line + "\n")
            if time.time() - self.flushed > 1:
                self.f.flush()
                self.flushed = time.time()
        w, self.wake = self.wake, asyncio.Event()
        w.set()
        return ev

    def save_meta(self):
        if not self.folder.exists():
            return  # deleted while it was still going
        tmp = self.folder / "meta.tmp"
        tmp.write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.folder / "meta.json")

    def close(self):
        self.open = False
        if self.f:
            self.f.close()
            self.f = None
        self.save_meta()
        w, self.wake = self.wake, asyncio.Event()
        w.set()

    def pack(self) -> bytes:
        return gzip.compress(("\n".join(self.lines) + "\n").encode("utf-8"), 6)

    @staticmethod
    def load(folder: Path) -> "Log":
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        g = Log(folder, meta, fresh=False)
        gz = folder / "log.jsonl.gz"
        if g.path.exists():
            raw = g.path.read_text(encoding="utf-8")
        elif gz.exists():
            raw = gzip.decompress(gz.read_bytes()).decode("utf-8")
            g.path.write_text(raw, encoding="utf-8")
        else:
            raw = ""
        g.lines = [x for x in raw.split("\n") if x]
        if g.lines:  # time goes on from where it stopped, for whatever is added later
            g.t0 = time.time() - json.loads(g.lines[-1])["t"] / 1000
        return g
