"""No GPU needed: python tests/test_core.py"""

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from battleworld import wire  # noqa: E402
from battleworld.box import Box  # noqa: E402
from battleworld.log import Log  # noqa: E402
from battleworld.store import Store  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "edit", "parameters": {"properties": {
    "path": {"type": "string"}, "line": {"type": "integer"}, "all": {"type": "boolean"}, "tags": {"type": "array"}}}}}]
RAW = """Look first.
</think>

I will edit it.

<tool_call>
<function=edit>
<parameter=path>
a b.py
</parameter>
<parameter=line>
12
</parameter>
<parameter=all>
true
</parameter>
<parameter=tags>
["x", "y"]
</parameter>
</function>
</tool_call><|im_end|>"""


def test_parse():
    p = wire.parse("<think>" + RAW, TOOLS)
    assert p["think"] == "Look first." and p["text"] == "I will edit it."
    assert p["calls"][0]["name"] == "edit"
    assert p["calls"][0]["args"] == {"path": "a b.py", "line": 12, "all": True, "tags": ["x", "y"]}
    assert wire.parse("<think>no end", TOOLS) == {"think": "no end", "text": "", "calls": []}
    assert wire.parse("plain words")["text"] == "plain words"


def test_chat_round_trip():
    p = wire.parse("<think>" + RAW, TOOLS)
    r = wire.chat_reply("m", p, {"in": 5, "out": 7}, "stop")
    msg = r["choices"][0]["message"]
    assert r["choices"][0]["finish_reason"] == "tool_calls"
    back, _ = wire.from_chat({"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                                           msg, {"role": "tool", "content": "done"}]})
    assert [m["role"] for m in back] == ["system", "user", "assistant", "tool"]
    assert back[2]["reasoning_content"] == "Look first." and back[2]["tool_calls"][0]["function"]["arguments"]["line"] == 12
    chunks = list(wire.chat_chunks(r))
    assert chunks[-1]["usage"]["prompt_tokens"] == 5 and chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_responses_round_trip():
    p = wire.parse("<think>" + RAW, TOOLS)
    ev = list(wire.responses_events("m", p, {"in": 5, "out": 7}, "stop", {"edit"}))
    assert ev[0]["type"] == "response.created" and ev[-1]["type"] == "response.completed"
    assert [e["sequence_number"] for e in ev] == list(range(1, len(ev) + 1))
    items = ev[-1]["response"]["output"]
    assert [i["type"] for i in items] == ["reasoning", "message", "custom_tool_call"]
    msgs, tools, free = wire.from_responses({"instructions": "S", "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "hi"}]}, *items,
        {"type": "custom_tool_call_output", "call_id": "x", "output": "ok"}],
        "tools": [{"type": "custom", "name": "patch", "description": "d"}, {"type": "web_search"}]})
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
    assert msgs[2]["reasoning_content"] == "Look first." and free == {"patch"} and len(tools) == 1


def test_bash_block():
    assert wire.bash_block("a\n```bash\nls -a\n```\nb") == "ls -a"
    assert wire.bash_block("```python\nx\n```") is None and wire.bash_block("done") is None


def test_fences():
    doc = "```bash\ncat > README.md << 'EOF'\n# zed\n```bash\nzed run\n```\nMIT License\nEOF\ncat README.md\n"
    for n in range(len(doc)):  # never closed early, whatever has been written so far
        assert not wire.fenced(doc[:n])[1], doc[:n]
    cmd, shut = wire.fenced(doc + "```")
    assert shut and cmd.endswith("cat README.md") and "MIT License" in cmd
    assert wire.bash_block(doc + "```\nDone") == cmd
    assert wire.fenced("no") == (None, False)
    assert wire.bash_block("```bash\ncat > a << EOF\nhi\n```") == "cat > a << EOF\nhi"  # forgot EOF
    assert wire.bash_block("```bash\nls") == "ls" and wire.bash_block("```bash\nls```") == "ls"
    assert wire.bash_block("```python\nx\n```") is None


def test_log():
    async def go(d):
        g = Log(d, {"id": "x", "title": "t"})
        g.add("begin", task="é")
        g.add("tok", a="a", id=3)
        try:
            g.add("tok", t=5)
            raise SystemExit("a line overwrote its own time")
        except AssertionError:
            pass
        g.close()
        again = Log.load(d)
        assert again.lines == g.lines and not again.open
        again.reopen()
        again.add("say", text="more")
        ts = [json.loads(x)["t"] for x in again.lines]
        assert ts == sorted(ts) and json.loads(again.lines[-1])["i"] == 2
        again.close()
        late = json.loads(again.lines[-1])["t"]
        old = Log.load(d)
        old.add("crown", a="a")
        assert json.loads(old.lines[-1])["t"] >= late  # added after a restart, still later
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(go(Path(d) / "r"))


def test_delete():
    """A run deleted while it is going stays deleted, and nobody waits for Hugging Face."""
    class Hub:
        def __init__(self):
            self.runs, self.fail, self.commits, self.lost = set(), 1, 0, 0

        def create_commit(self, repo, operations, **_):
            names = {o.path_in_repo.split("/")[1] for o in operations}
            if not hasattr(operations[0], "is_folder"):
                if self.lost:
                    self.lost -= 1
                    raise OSError("busy")
                return self.runs.update(names)
            time.sleep(0.2)
            if self.fail:
                self.fail -= 1
                raise OSError("busy")
            assert names <= self.runs  # the real one refuses to delete what is not there
            self.commits += 1
            self.runs -= names

        def list_repo_files(self, repo, **_):
            return ["README.md", *(f"runs/{r}/log.jsonl.gz" for r in self.runs)]

    async def go(d):
        s = Store(d, "x")
        s.repo, s.api = "me/replays", Hub()
        logs = {n: Log(d / "runs" / n, {"id": n, "title": n}) for n in ("keep", "drop", "two", "three")}
        for g in logs.values():
            g.add("begin")
            await s.save(g)
        assert s.api.runs == set(logs)
        nap, asyncio.sleep = asyncio.sleep, lambda t: nap(min(t, 0.05))
        try:
            t0 = time.time()
            for n in ("drop", "two", "three", "never-saved"):
                s.delete(n)
            assert time.time() - t0 < 0.1 and s.jobs
            logs["drop"].add("end")
            logs["drop"].close()  # what a run does when it is stopped
            await s.save(logs["drop"])
            while s.jobs:
                await nap(0.02)
            await s.save(logs["drop"])
            await asyncio.wait_for(s.follow(logs["drop"], 0), 2)
            s.api.runs.clear()
            s.api.lost = 1
            await s.save(logs["keep"])  # refused once, then saved
        finally:
            asyncio.sleep = nap
        assert s.api.commits == 1  # three runs, one commit
        assert s.api.runs == {"keep"} and s.error is None and not await s.fetch("drop")
        assert "drop" in Store(d, "x").gone
        for g in logs.values():
            g.close()
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(go(Path(d)))


def test_models_down():
    """No run is started on models that are not there, and the reason is in words."""
    from battleworld.arena import DOWN, Arena

    async def go(d):
        a = Arena(d, "http://127.0.0.1:9", "", Store(d, None))
        a.models, a.homes = [{"id": "m"}], {"m": "http://127.0.0.1:9"}
        await a.open()
        try:
            assert (await a.refresh())["error"] and a.models
            a.create({"task": "hi", "actors": [{"model": "m", "harness": "bare"}]})
            raise SystemExit("it started anyway")
        except ValueError as e:
            assert str(e) == DOWN
        finally:
            await a.http.close()
        assert not a.runs and not (d / "runs").exists()
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(go(Path(d)))


def test_box():
    async def go():
        b = Box("t", "test-run", "t")
        try:
            b.put({"a.txt": "one\ntwo\n"})
            b.changes()
            r = await b.sh("cat a.txt; echo three >> a.txt; echo hi > b.txt; exit 3")
            assert r["out"] == "one\ntwo" and r["code"] == 3, r
            ch = {c["path"]: c for c in b.changes()}
            assert ch["a.txt"]["op"] == "edit" and ch["a.txt"]["marks"] == [[2, 3]] and ch["b.txt"]["op"] == "new"
            r = await b.sh("sleep 30", timeout=1)
            assert r["code"] == 124 and r["ms"] < 8000, r
            r = await b.sh("echo up; sleep 60 & sleep 61 & echo pid $!")
            assert r["code"] == 0 and r["ms"] < 4000 and "up" in r["out"], r
            if b.user and sys.platform != "win32":
                assert b.sweep() == 2 and b.sweep() == 0
            r = await b.sh("env")
            assert "TOKEN" not in r["out"], r
            if sys.platform != "win32":
                r = await b.sh("id -un; cat /root/.ssh/* /content/battleworld/data/.keys 2>&1 | head -c 200")
                assert r["out"].startswith("bwt") and "PRIVATE" not in r["out"], r
        finally:
            b.remove()
    asyncio.run(go())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if name == "test_box" and sys.platform == "win32":
                print("skip", name, "(needs Linux)")
                continue
            fn()
            print("ok  ", name)
