"""Exercise native OpenAI and Messages endpoints. Require observable effects."""

import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

from .kl_gate import require

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ["Paris", "Rome"]}},
    "required": ["city"],
    "additionalProperties": False,
}
TOOL = {"name": "lookup", "description": "Get the secret code for one city"}


def parse(parts, anth, stream):
    """Reassemble tool arguments by index, never by chunk order alone."""
    text, thinking, calls, usage = [], [], {}, {}
    finished = False
    for part in parts:
        require("error" not in part, "API error")
        usage.update(part.get("usage") or {})
        if anth:
            kind = part.get("type")
            if kind == "message_stop":
                finished = True
            if kind == "message_start":
                usage.update(part["message"]["usage"])
            blocks = (
                [part["content_block"]]
                if kind == "content_block_start"
                else [part["delta"]]
                if kind == "content_block_delta"
                else part.get("content", [])
            )
            for i, block in enumerate(blocks):
                index = part.get("index", i)
                if block["type"] == "tool_use":
                    calls[index] = [
                        block["id"],
                        block["name"],
                        "" if stream and not block["input"] else json.dumps(block["input"]),
                    ]
                elif block["type"] == "input_json_delta":
                    calls[index][2] += block["partial_json"]
                text.append(block.get("text", ""))
                thinking.append(block.get("thinking", ""))
        else:
            for choice in part["choices"]:
                msg = choice["delta" if stream else "message"]
                text.append(msg.get("content") or "")
                thinking.append(msg.get("reasoning_content") or msg.get("reasoning") or "")
                for i, call in enumerate(msg.get("tool_calls") or []):
                    item = calls.setdefault(call.get("index", i), ["", "", ""])
                    item[0] += call.get("id") or ""
                    for j, key in enumerate(("name", "arguments"), 1):
                        item[j] += call.get("function", {}).get(key) or ""
                finished |= bool(choice.get("finish_reason"))
    require(not stream or finished, "incomplete stream")
    require(text or thinking or calls, "empty response")
    result = [(uid, name, json.loads(args)) for _, (uid, name, args) in sorted(calls.items())]
    require(len({i for i, _, _ in result if i}) == len(result), "invalid tool IDs")
    content = "".join(text).strip()
    reasoning = "".join(thinking).strip()
    require(
        not any(s.startswith(("</think>", "<think>")) for s in (content, reasoning)), "leaked thinking tag"
    )
    require(content or reasoning or result, "empty answer")
    return content, reasoning, result, usage


class Client:
    def __init__(self, url, model):
        self.url, self.model = url.rstrip("/"), model

    def request(self, path, body=None):
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "anthropic-version": "2023-06-01",
        }
        key = os.environ.get("GATE_API_KEY")
        if key:
            headers.update({"Authorization": "Bearer " + key, "x-api-key": key})
        data = json.dumps(body).encode() if body is not None else None
        with urlopen(Request(self.url + path, data, headers), timeout=180) as response:
            if body and body.get("stream"):
                events = []
                done = False
                for line in response:
                    if line.startswith(b"data:"):
                        payload = line[5:].strip()
                        if payload == b"[DONE]":
                            done = True
                            break
                        events.append(json.loads(payload))
                require(done or path == "/v1/messages", "missing DONE")
                return events
            return json.load(response)

    def chat(self, prompt, anth=False, stream=False, tools=False, think=False, **options):
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        args = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "max_tokens": 1536,
            "temperature": 0,
        }
        if anth:
            if think is not None:
                args["thinking"] = (
                    {"type": "enabled", "budget_tokens": 1024} if think else {"type": "disabled"}
                )
            if tools:
                args["tools"] = [dict(TOOL, input_schema=SCHEMA)]
        else:
            if think is not None:
                args["chat_template_kwargs"] = {"enable_thinking": think}
            if tools:
                args.update(
                    tools=[{"type": "function", "function": dict(TOOL, parameters=SCHEMA)}],
                    parallel_tool_calls=True,
                )
        data = self.request("/v1/messages" if anth else "/v1/chat/completions", dict(args, **options))
        return parse(data if stream else [data], anth, stream)


def tools_case(client, anth):
    prompt = "Call lookup twice in parallel, first Paris then Rome. After both results reply with just both codes in that order."
    direct = client.chat(prompt, anth, tools=True, think=True)
    streamed = client.chat(prompt, anth, stream=True, tools=True, think=True)
    for text, reason, calls, _ in (direct, streamed):
        require(
            reason
            and [(name, args) for _, name, args in calls]
            == [("lookup", {"city": c}) for c in ("Paris", "Rome")],
            "reasoning to parallel schema calls",
        )
    require(direct[:2] == streamed[:2], "stream changed tool turn")
    history = [{"role": "user", "content": prompt}]
    calls = direct[2]
    codes = ["ORCHID17", "MAPLE23"]
    if anth:
        history += [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a in calls],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": c[0], "content": v} for c, v in zip(calls, codes)
                ],
            },
        ]
    else:
        history.append(
            {
                "role": "assistant",
                "content": direct[0],
                "reasoning_content": direct[1],
                "tool_calls": [
                    {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                    for i, n, a in calls
                ],
            }
        )
        history.extend({"role": "tool", "tool_call_id": c[0], "content": v} for c, v in zip(calls, codes))
    reply = client.chat(history, anth, tools=True)
    require(not reply[2] and 0 <= reply[0].find(codes[0]) < reply[0].find(codes[1]), "tool result lost")
    require(reply[:3] == client.chat(history, anth, stream=True, tools=True)[:3], "stream changed result")


def thinking_case(client, anth):
    prompt = "Compute 17 times 23. Answer with just the number."
    default = client.chat(prompt, anth, think=None)
    require(default[1] and "391" in default[0], "thinking disabled by default")
    for on in (False, True):
        extra = {"reasoning_budget_tokens": 128} if on and not anth else {}
        result = client.chat(prompt, anth, think=on, **extra)
        require(bool(result[1]) == on and "391" in result[0], "reasoning mode")
        require(
            result[:3] == client.chat(prompt, anth, stream=True, think=on, **extra)[:3], "stream mismatch"
        )
        if on and not anth:
            require(0 < result[3]["completion_tokens_details"]["reasoning_tokens"] <= 128, "budget")
    for token in ('"</think>"', "`</think>`"):
        result = client.chat("Repeat exactly this literal followed by OK: " + token + " OK", anth)
        require(token + " OK" in result[0] and not result[1], "literal closer lost")


def cached(response):
    return response[3]["prompt_tokens_details"]["cached_tokens"]


def sessions(client):
    prefix = uuid4().hex + " Remember this passage. " + "A blue oak stands by a river. " * 96
    a = prefix + "What color is the oak? One word."
    b = prefix + "Where is the oak? One word."
    first = client.chat(a)
    client.chat(uuid4().hex + " A green pear hangs from a branch." * 96 + " What fruit?")
    again = client.chat(a)
    other = client.chat(b)
    require(
        "blue" in first[0].lower()
        and "river" in other[0].lower()
        and first[:3] == again[:3]
        and min(cached(other), cached(again)) > 0,
        "prefix A/B/A",
    )
    require(client.chat(a)[:3] == first[:3], "changed answer after suffix edit")
    filename = "gate-" + uuid4().hex + ".bin"
    saved = client.request("/slots/0?action=save", {"filename": filename})
    client.chat("Count from one to ten.")
    restored = client.request("/slots/0?action=restore", {"filename": filename})
    check = client.chat(a)
    require(
        saved["n_saved"] == restored["n_restored"] > 0 and check[:3] == first[:3] and cached(check) > 0,
        "session restore",
    )
    return {"cached": [cached(other), cached(again), cached(check)], "session": filename}


def mixed(client, prompt):
    def query(on):
        return client.chat(prompt, experimental_speed_projection=on)

    require(bool(prompt.strip()), "missing cvec-sensitive prompt")
    default = client.chat(prompt)
    off = query(False)
    require(cached(off) == 0 and default[:3] != off[:3], "cvec cache shared or insensitive probe")
    on = query(True)
    require(on[:3] == default[:3], "cvec default not on")
    require(cached(query(True)) > 0, "cache disabled in cvec fixture")
    overlap = False
    with ThreadPoolExecutor(2) as pool:
        pair = [pool.submit(query, state) for state in (True, False)]
        while not all(f.done() for f in pair):
            live = client.request("/metrics")["live"]
            if sum(s["state"] != "idle" for s in live.get("slots", [])) >= 2:
                overlap = True
            time.sleep(0.025)
        require(overlap, "no simultaneous occupied slots observed")
        require([f.result()[:3] for f in pair] == [on[:3], off[:3]], "mixed cvec leakage")


def vision(client, images, backend, timeout):
    def state():
        return client.request("/metrics")["engine"]

    client.chat("Reply OK")
    require(state()["vision_loaded"] is False, "ViT loaded for text")
    for names in (["red"], ["blue"], ["red", "blue"]):
        parts = [{"type": "text", "text": "Name the solid colors in order. Only the color names."}]
        for name in names:
            data = base64.b64encode(Path(images[name]).read_bytes()).decode()
            parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
        text = client.chat([{"role": "user", "content": parts}])[0].lower()
        require(
            [word for word in text.replace(",", " ").strip(".").split() if word in images] == names,
            "wrong image or cache collision",
        )
        info = state()
        require(info["vision_loaded"] and info["vision_backend"] == backend, "unexpected vision backend")
    if backend == "gpu":
        require(info["vision_elastic"], "elastic reader disabled")
        deadline = time.monotonic() + timeout
        while state()["vision_loaded"]:
            require(time.monotonic() < deadline, "ViT still resident")
            time.sleep(0.5)
    else:
        require(info.get("vision_note"), "CPU fallback was not exercised")
