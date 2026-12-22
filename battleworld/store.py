"""Replays outlive the machine. Every run goes to a private dataset in your own
Hugging Face account, again and again while it is going, because rented machines
vanish without saying goodbye. It comes back when the next machine starts."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
from pathlib import Path


class Store:
    def __init__(self, data: Path, token: str | None):
        self.data, self.token = data, token or None
        self.repo, self.error, self.api = None, None, None
        self.one = threading.Lock()  # one commit at a time
        self.graves = data / "deleted.txt"  # runs you deleted, until Hugging Face has forgotten them too
        self.gone = set(self.graves.read_text().split()) if self.graves.exists() else set()
        self.jobs: set[asyncio.Task] = set()
        self.forgetting = False

    async def open(self):
        if not self.token:
            return
        try:
            await asyncio.to_thread(self._open)
        except Exception as e:
            self.error = f"{type(e).__name__}: {str(e)[:200]}"
            print("Hugging Face storage is off:", self.error, flush=True)

    def _open(self):
        from huggingface_hub import HfApi, snapshot_download
        self.api = HfApi(token=self.token)
        repo = f"{self.api.whoami()['name']}/battleworld-replays"
        self.api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        src = Path(snapshot_download(repo, repo_type="dataset", token=self.token, allow_patterns=["runs/*/meta.json"]))
        for m in src.glob("runs/*/meta.json"):
            dst = self.data / "runs" / m.parent.name / "meta.json"
            if not dst.exists() and m.parent.name not in self.gone:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(m, dst)
        self.repo = repo
        # anything finished while there was no storage goes up now
        kept = {f.split("/")[1] for f in self.api.list_repo_files(repo, repo_type="dataset") if f.endswith("log.jsonl.gz")}
        for p in (self.data / "runs").glob("*/log.jsonl"):
            meta = p.parent / "meta.json"
            if p.parent.name not in kept and meta.exists() and json.loads(meta.read_text())["status"] != "running":
                from .log import Log
                self._save(Log.load(p.parent))
        try:
            self._forget()
        except Exception as e:
            print("could not delete from the Hub:", e, flush=True)

    async def follow(self, log, every=90):
        """Keep the copy fresh while the run is still going."""
        sent = 0
        while log.meta["id"] not in self.gone:
            await asyncio.sleep(every)
            if len(log.lines) > sent:
                sent = len(log.lines)
                await self.save(log)

    async def save(self, log):
        for wait in (0, 10, 60) if self.repo else ():
            await asyncio.sleep(wait)
            try:
                await asyncio.to_thread(self._save, log)
                self.error = None
                return
            except Exception as e:
                self.error = f"{type(e).__name__}: {str(e)[:200]}"
                print("could not save replay:", self.error, flush=True)

    def _save(self, log):
        from huggingface_hub import CommitOperationAdd as Add
        rid = log.meta["id"]
        with self.one:
            if rid in self.gone:  # deleted while it was still going: a last save must not bring it back
                return
            self.api.create_commit(self.repo, repo_type="dataset", commit_message=log.meta["title"][:70], operations=[
                Add(f"runs/{rid}/log.jsonl.gz", log.pack()),
                Add(f"runs/{rid}/meta.json", json.dumps(log.meta, ensure_ascii=False).encode())])

    async def fetch(self, rid: str) -> bool:
        if not self.repo or rid in self.gone:
            return False

        def go():
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(self.repo, f"runs/{rid}/log.jsonl.gz", repo_type="dataset", token=self.token)
            shutil.copyfile(p, self.data / "runs" / rid / "log.jsonl.gz")
        try:
            await asyncio.to_thread(go)
            return True
        except Exception as e:
            print("could not fetch replay:", e, flush=True)
            return False

    def soon(self, coro):
        t = asyncio.create_task(coro)
        self.jobs.add(t)
        t.add_done_callback(self.jobs.discard)

    def delete(self, rid: str):
        """Gone from here at once. Hugging Face can take half a minute, so nobody waits for it."""
        self.gone.add(rid)
        with self.graves.open("a") as f:
            f.write(rid + "\n")
        shutil.rmtree(self.data / "runs" / rid, ignore_errors=True)
        if self.repo and not self.forgetting:
            self.forgetting = True
            self.soon(self._forget_soon())

    async def _forget_soon(self):
        """All that was deleted goes in one commit: Hugging Face makes you wait after a handful of them."""
        for wait in (2, 5, 30, 120):
            await asyncio.sleep(wait)
            self.forgetting = False  # whatever is deleted from here on asks for its own round
            try:
                return await asyncio.to_thread(self._forget)
            except Exception as e:
                why = f"{type(e).__name__}: {str(e)[:200]}"
        self.error = "a deleted run is still on Hugging Face, " + why
        print(self.error, flush=True)

    def _forget(self):
        from huggingface_hub import CommitOperationDelete as Del
        with self.one:
            kept = {f.split("/")[1] for f in self.api.list_repo_files(self.repo, repo_type="dataset") if f.startswith("runs/")}
            if left := sorted(self.gone & kept):
                self.api.create_commit(self.repo, repo_type="dataset", commit_message=f"Forget {len(left)} deleted",
                                       operations=[Del(f"runs/{rid}/", is_folder=True) for rid in left])
