"""The wire between a harness and the model.

A harness speaks one of two dialects of the OpenAI API:

    /v1/chat/completions   DeepSeek Harness, most others
    /v1/responses          Sakana Code, Codex

Both are turned into one plain list of messages for the chat template, and the
model's raw text is turned back into whatever the harness expects. Pure
functions, no network, so every step can be tested and shown.
"""

from __future__ import annotations

import json
import re
import uuid

CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def uid(prefix: str) -> str:
    return prefix + uuid.uuid4().hex[:20]


# ------------------------------------------------------- model text -> parts


def parse(raw: str, tools: list | None = None) -> dict:
    """Split what the model wrote into thinking, words and tool calls."""
    raw = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    think, sep, rest = raw.partition("</think>")
    if not sep:
        think, rest = (raw, "") if tools is not None or "<think>" in raw else ("", raw)
        # a turn cut off inside its thinking still may hold a call
        m = CALL.search(think)
        if m:
            think, rest = think[: m.start()], think[m.start():]
    think = think.replace("<think>", "").strip()
    kinds = {t["function"]["name"]: t["function"].get("parameters") or {} for t in tools or []}
    calls = []
    for m in CALL.finditer(rest):
        name = m.group(1).strip()
        props = (kinds.get(name) or {}).get("properties") or {}
        args = {}
        for p in PARAM.finditer(m.group(2)):
            k, v = p.group(1).strip(), p.group(2)
            args[k] = cast(v, props.get(k) or {})
        calls.append({"id": uid("call_"), "name": name, "args": args})
    text = CALL.sub("", rest).strip()
    return {"think": think, "text": text, "calls": calls}


def cast(v: str, schema: dict):
    """Tool arguments arrive as text. The schema says what they should be."""
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), None)
    if t is None and schema.get("anyOf"):
        t = next((x.get("type") for x in schema["anyOf"] if x.get("type") != "null"), None)
    s = v.strip()
    if t in ("integer", "number"):
        try:
            f = float(s)
            return int(f) if t == "integer" or f.is_integer() else f
        except ValueError:
            return v
    if t == "boolean":
        return s.lower() in ("true", "1", "yes")
    if t in ("array", "object"):
        try:
            return json.loads(s)
        except ValueError:
            return [s] if t == "array" else v
    return v


# -------------------------------------------------- chat completions dialect


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("text"))


def from_chat(body: dict) -> tuple[list, list]:
    """Request -> (messages, tools) for the chat template."""
    system, out = [], []
    for m in body.get("messages", []):
        role = m.get("role")
        if role in ("system", "developer"):
            system.append(text_of(m.get("content")))
        elif role == "assistant":
            a = {"role": "assistant", "content": text_of(m.get("content"))}
            think = m.get("reasoning_content") or m.get("reasoning")
            if isinstance(think, str) and think:
                a["reasoning_content"] = think
            calls = []
            for c in m.get("tool_calls") or []:
                f = c.get("function") or {}
                calls.append({"function": {"name": f.get("name"), "arguments": as_dict(f.get("arguments"))}})
            if calls:
                a["tool_calls"] = calls
            out.append(a)
        elif role == "tool":
            out.append({"role": "tool", "content": text_of(m.get("content"))})
        else:
            out.append({"role": "user", "content": text_of(m.get("content"))})
    if system:
        out.insert(0, {"role": "system", "content": "\n\n".join(s for s in system if s)})
    tools = [{"type": "function", "function": t["function"]} for t in body.get("tools") or []
             if t.get("type") == "function" and t.get("function")]
    return out, tools


def as_dict(a) -> dict:
    if isinstance(a, dict):
        return a
    try:
        d = json.loads(a or "{}")
        return d if isinstance(d, dict) else {"input": d}
    except ValueError:
        return {"input": a}


def chat_reply(model: str, got: dict, usage: dict, why: str) -> dict:
    msg = {"role": "assistant", "content": got["text"] or None}
    if got["think"]:
        msg["reasoning_content"] = got["think"]
    if got["calls"]:
        msg["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["name"], "arguments": json.dumps(c["args"], ensure_ascii=False)}}
                             for c in got["calls"]]
    fin = "tool_calls" if got["calls"] else ("length" if why == "length" else "stop")
    return {"id": uid("chatcmpl-"), "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
            "usage": {"prompt_tokens": usage["in"], "completion_tokens": usage["out"],
                      "total_tokens": usage["in"] + usage["out"],
                      "prompt_tokens_details": {"cached_tokens": usage.get("cached", 0)}}}


def chat_chunks(full: dict, with_usage: bool = True):
    """The same reply, cut into stream chunks."""
    base = {k: full[k] for k in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
    msg, fin = full["choices"][0]["message"], full["choices"][0]["finish_reason"]

    def ch(delta, finish=None):
        return base | {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    yield ch({"role": "assistant", "content": ""})
    if msg.get("reasoning_content"):
        yield ch({"reasoning_content": msg["reasoning_content"]})
    if msg.get("content"):
        yield ch({"content": msg["content"]})
    for i, c in enumerate(msg.get("tool_calls") or []):
        yield ch({"tool_calls": [{"index": i, **c}]})
    yield ch({}, fin)
    if with_usage:
        yield base | {"choices": [], "usage": full["usage"]}


# --------------------------------------------------------- responses dialect


def from_responses(body: dict) -> tuple[list, list, set]:
    """Request -> (messages, tools, names of free-form tools)."""
    system, out = [body.get("instructions") or ""], []
    items = body.get("input")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    think = None

    def last_assistant():
        if out and out[-1]["role"] == "assistant":
            return out[-1]
        a = {"role": "assistant", "content": ""}
        out.append(a)
        return a
    for it in items or []:
        t = it.get("type") or "message"
        if t == "message":
            role, text = it.get("role"), text_of(it.get("content"))
            if role in ("system", "developer"):
                (system if not out else out).append(text if not out else {"role": "user", "content": text})
            elif role == "assistant":
                a = {"role": "assistant", "content": text}
                if think:
                    a["reasoning_content"], think = think, None
                out.append(a)
            else:
                out.append({"role": "user", "content": text})
        elif t == "reasoning":
            think = text_of(it.get("content")) or text_of(it.get("summary")) or None
        elif t in ("function_call", "custom_tool_call"):
            a = last_assistant() if think is None else None
            if a is None:
                a = {"role": "assistant", "content": "", "reasoning_content": think}
                think = None
                out.append(a)
            args = as_dict(it.get("arguments")) if t == "function_call" else {"input": it.get("input", "")}
            a.setdefault("tool_calls", []).append({"function": {"name": it.get("name"), "arguments": args}})
        elif t in ("function_call_output", "custom_tool_call_output"):
            o = it.get("output")
            if isinstance(o, dict):
                o = o.get("content") or json.dumps(o)
            out.append({"role": "tool", "content": text_of(o)})
    tools, free = [], set()
    for t in body.get("tools") or []:
        if t.get("type") == "function":
            tools.append({"type": "function", "function": {k: t.get(k) for k in ("name", "description", "parameters")}})
        elif t.get("type") == "custom":
            free.add(t["name"])
            tools.append({"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""),
                "parameters": {"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"]}}})
    s = "\n\n".join(x for x in system if x)
    if s:
        out.insert(0, {"role": "system", "content": s})
    return out, tools, free


def responses_events(model: str, got: dict, usage: dict, why: str, free: set):
    """The reply as the event sequence a Responses client waits for."""
    rid = uid("resp_")
    items = []
    if got["think"]:
        items.append({"type": "reasoning", "id": uid("rs_"), "summary": [],
                      "content": [{"type": "reasoning_text", "text": got["think"]}]})
    if got["text"] or not got["calls"]:
        items.append({"type": "message", "id": uid("msg_"), "role": "assistant", "status": "completed",
                      "content": [{"type": "output_text", "text": got["text"], "annotations": []}]})
    for c in got["calls"]:
        if c["name"] in free:
            items.append({"type": "custom_tool_call", "id": uid("ctc_"), "call_id": c["id"], "name": c["name"],
                          "status": "completed", "input": str(c["args"].get("input", ""))})
        else:
            items.append({"type": "function_call", "id": uid("fc_"), "call_id": c["id"], "name": c["name"],
                          "status": "completed", "arguments": json.dumps(c["args"], ensure_ascii=False)})
    resp = {"id": rid, "object": "response", "created_at": 0, "model": model, "status": "in_progress", "output": []}
    n = 0

    def ev(kind, **k):
        nonlocal n
        n += 1
        return {"type": kind, "sequence_number": n, **k}
    yield ev("response.created", response=resp)
    for i, it in enumerate(items):
        yield ev("response.output_item.added", output_index=i, item={**it, **({"content": []} if it["type"] == "message" else {})})
        if it["type"] == "message":
            txt = it["content"][0]["text"]
            at = dict(item_id=it["id"], output_index=i, content_index=0)
            yield ev("response.content_part.added", **at, part={"type": "output_text", "text": "", "annotations": []})
            if txt:
                yield ev("response.output_text.delta", **at, delta=txt)
            yield ev("response.output_text.done", **at, text=txt)
            yield ev("response.content_part.done", **at, part=it["content"][0])
        elif it["type"] == "function_call":
            at = dict(item_id=it["id"], output_index=i)
            yield ev("response.function_call_arguments.delta", **at, delta=it["arguments"])
            yield ev("response.function_call_arguments.done", **at, arguments=it["arguments"])
        yield ev("response.output_item.done", output_index=i, item=it)
    done = {**resp, "status": "completed", "output": items,
            "usage": {"input_tokens": usage["in"], "output_tokens": usage["out"],
                      "total_tokens": usage["in"] + usage["out"],
                      "input_tokens_details": {"cached_tokens": usage.get("cached", 0)},
                      "output_tokens_details": {"reasoning_tokens": 0}}}
    yield ev("response.completed", response=done)


# ----------------------------------------------------------- the bare harness

FENCE = re.compile(r"```(?:bash|sh|shell)[ \t]*\n")
HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)\1")


def fenced(text: str) -> tuple[str | None, bool]:
    """The first bash block and whether it is closed. A ``` inside a file that is
    being written with a heredoc belongs to the file and closes nothing."""
    m = FENCE.search(text)
    if not m:
        return None, False
    lines, until, last = text[m.end():].split("\n"), None, None
    for n, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            last = n
            if until is None:
                return "\n".join(lines[:n]), True
        if until is not None:
            if line.strip() == until:
                until = None
        elif h := HEREDOC.search(line):
            until = h.group(2)
    if last is not None and until is not None:  # the file was never finished, so the last fence is the best guess
        lines = lines[:last]
    body = "\n".join(lines)
    return body[:-3] if body.endswith("```") else body, False


def bash_block(text: str) -> str | None:
    """The one command the bare harness will run, or None when the model is done."""
    cmd = (fenced(text)[0] or "").strip()
    return cmd or None
