import sys
import time
from pathlib import Path

import pytest

from . import feature_gate as f
from . import gate

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal"))
from serve.frontend import OutputParser


def test_real_parser_fragmentation():
    text = 'quote "</think>" then `</think>` more\n</think>ANSWER'
    for split in range(len(text) + 1):
        p = OutputParser(thinking=True)
        events = p.feed(text[:split]) + p.feed(text[split:]) + p.finish()
        assert "".join(e.text for e in events if e.kind == "content") == "ANSWER"
        assert "".join(e.text for e in events if e.kind == "reasoning").count("</think>") == 2


def test_interleaved_arguments():
    def delta(index, piece, uid="", name=""):
        return {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": index, "id": uid, "function": {"name": name, "arguments": piece}}
                        ]
                    }
                }
            ]
        }

    chunks = [
        delta(0, '{"city":', "a", "lookup"),
        delta(1, '{"city":', "b", "lookup"),
        delta(1, '"Rome"}'),
        delta(0, '"Paris"}'),
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]
    assert f.parse(chunks, False, True)[2] == [
        ("a", "lookup", {"city": "Paris"}),
        ("b", "lookup", {"city": "Rome"}),
    ]
    with pytest.raises(ValueError):
        f.parse(chunks[:-1], False, True)


def test_messages_stream():
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "why"}},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "a", "name": "lookup", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"city":"Rome"}'},
        },
        {"type": "message_stop"},
    ]
    assert f.parse(events, True, True)[:3] == ("", "why", [("a", "lookup", {"city": "Rome"})])


@pytest.mark.parametrize("anth", [True, False])
def test_leaked_closer(anth):
    msg = (
        {"content": [{"type": "text", "text": " </think>oops"}]}
        if anth
        else {"choices": [{"message": {"content": " </think>oops"}}]}
    )
    with pytest.raises(ValueError):
        f.parse([msg], anth, False)


class Fixture:
    def __init__(self, backend):
        self.backend, self.loaded, self.count = backend, False, 0

    def chat(self, prompt, anth=False, stream=False, tools=False, think=False, **kw):
        calls, text, reused = [], "", 128
        if tools:
            if isinstance(prompt, str):
                calls = [(str(i), "lookup", {"city": v}) for i, v in enumerate(("Paris", "Rome"))]
            else:
                assert "MAPLE23" in str(prompt)
                text = "ORCHID17 MAPLE23"
        elif not isinstance(prompt, str):
            self.loaded = True
            text = " ".join("red" if "cmVk" in str(b) else "blue" for b in prompt[0]["content"][1:])
        elif "literal" in prompt:
            text = prompt.split(": ")[-1]
        elif "oak" in prompt:
            text = "river" if "Where" in prompt else "blue"
        elif prompt == "projection":
            time.sleep(0.03)
            text = str(kw.get("experimental_speed_projection", True))
            reused = 128 if text == "True" else 0
        else:
            text = "391"
        return (
            text,
            "reason" if think is not False else "",
            calls,
            {
                "prompt_tokens_details": {"cached_tokens": reused},
                "completion_tokens_details": {"reasoning_tokens": 12},
            },
        )

    def request(self, path, body=None):
        if "slots" in path:
            return {"n_saved": 3, "n_restored": 3}
        self.count += 1
        return {
            "live": {"slots": [{"state": "reading"}] * 2},
            "engine": {
                "vision_backend": self.backend,
                "vision_elastic": True,
                "vision_note": "fallback",
                "vision_loaded": self.loaded and self.count < 5,
            },
        }


def test_all_scenarios(tmp_path, monkeypatch):
    images = {}
    for color in ("red", "blue"):
        images[color] = tmp_path / color
        images[color].write_text(color)
    cfg = {
        "model": "probe",
        "solo_url": "solo",
        "batch_url": "batch",
        "cpu_vision_url": "cpu",
        "gpu_vision_url": "gpu",
        "images": images,
        "unload_timeout_s": 1,
        "projection_probe": "projection",
    }
    monkeypatch.setattr(f, "Client", lambda endpoint, model: Fixture(endpoint))
    monkeypatch.setattr(gate, "spill_check", lambda *_: {"passed": True})
    monkeypatch.setattr(gate, "kl", lambda *_: {"passed": True})
    monkeypatch.setattr(gate.parity, "suite", lambda *_: {"passed": True})
    results = gate.evaluate(gate.contract(cfg, tmp_path))
    assert results["passed"], results
    assert len(results["checks"]) == 11


@pytest.mark.parametrize("case", ["cache", "batch", "cvec", "schema", "budget", "default-thinking"])
def test_required_evidence(case):
    class Broken(Fixture):
        def chat(self, *args, **kw):
            text, why, calls, usage = super().chat(*args, **kw)
            if case == "cache":
                usage["prompt_tokens_details"]["cached_tokens"] = 0
            if case == "cvec":
                text = "same"
            if case == "schema" and calls:
                calls[0][2]["extra"] = True
            if case == "default-thinking" and "think" in kw and kw["think"] is None:
                why = ""
            if case == "budget":
                usage["completion_tokens_details"]["reasoning_tokens"] = 129
            return text, why, calls, usage

        def request(self, *args, **kw):
            data = super().request(*args, **kw)
            if case == "batch":
                data["live"]["slots"] = []
            return data

    client = Broken("cpu")
    with pytest.raises(ValueError):
        if case == "cache":
            f.sessions(client)
        elif case in ("batch", "cvec"):
            f.mixed(client, "projection")
        elif case == "schema":
            f.tools_case(client, False)
        else:
            f.thinking_case(client, False)


@pytest.mark.parametrize("anth", [False, True])
def test_http_shapes(monkeypatch, anth):
    client = f.Client("http://localhost", "fixture")

    def respond(path, body):
        if anth:
            assert path == "/v1/messages" and body["tools"][0]["input_schema"] == f.SCHEMA
            return {"content": [{"type": "text", "text": "x"}]}
        assert path == "/v1/chat/completions" and body["tools"][0]["function"]["parameters"] == f.SCHEMA
        return {"choices": [{"message": {"content": "x"}}]}

    monkeypatch.setattr(client, "request", respond)
    assert client.chat("test", anth, tools=True)[0] == "x"
