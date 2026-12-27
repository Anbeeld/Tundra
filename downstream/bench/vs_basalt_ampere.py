#!/usr/bin/env python3
"""Cold, serial, one server per lease. See README.md for the comparison limits."""
import argparse
import base64
import contextlib
import copy
import hashlib
import http.client
import json
import math
import os
import re
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib

LOCK = os.environ.get("HY41_GPU_LOCK", "hy41_gpu_lock.py")
OWNER = "AMPERE-1104-BENCH"
LANES = {"gpu1": "1", "gpu2": "2", "gpu3": "3", "gpu23": "2,3", "all4": "0,1,2,3"}
HERE = Path(__file__).resolve()
ENGINES = ("stock", "ampere", "basalt")
DEFAULT = "List eight prime numbers in increasing order and explain each choice."


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path, magic=None):
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        if magic and f.read(len(magic)) != magic:
            raise ValueError(f"wrong weight format: {path}")
        f.seek(0)
        for block in iter(lambda: f.read(4 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def shards(path):
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name)
    if not match:
        return [path]
    stem, first, count = match.groups()
    if first != "00001" or not int(count):
        raise ValueError("use the first GGUF shard")
    return [path.with_name(f"{stem}-{i:05d}-of-{count}.gguf") for i in range(1, int(count) + 1)]


def locked(lane, spec):
    return [sys.executable, LOCK, "run", "--lane", lane, "--owner", OWNER,
            "--timeout", "180", "--check-idle", "--", sys.executable, str(HERE), "--inside", str(spec)]


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("missing or invalid metric")
    return value


def parse(reply):
    if reply.get("error"):
        raise ValueError(str(reply["error"]))
    usage = reply["usage"]
    t = reply["timings"]
    message = reply["choices"][0]["message"]
    return dict(prompt_tps=positive(t["prompt_per_second"]), gen_tps=positive(t["predicted_per_second"]),
                prompt_n=positive(usage["prompt_tokens"]), gen_n=positive(usage["completion_tokens"]),
                cached=usage["prompt_tokens_details"]["cached_tokens"], output=message["content"],
                reasoning=message.get("reasoning_content") or "")


def projected_kl(left, right):
    """KL over shared top-k token bytes plus one residual bucket, in nats."""
    def dist(items):
        d = {bytes(t["bytes"]): math.exp(t["logprob"]) for t in items}
        if len(d) != len(items) or not d or not all(0 < x <= 1 for x in d.values()) or sum(d.values()) > 1.000001:
            raise ValueError("invalid top-k")
        return d
    p, q = dist(left), dist(right)
    same = p.keys() & q.keys()
    if not same:
        raise ValueError("no shared support")
    pairs = [(p[k], q[k]) for k in same]
    pairs.append((max(0, 1 - sum(a for a, b in pairs)), max(0, 1 - sum(b for a, b in pairs))))
    if any(a and not b for a, b in pairs):
        raise ValueError("zero target mass")
    return max(0, sum(a * math.log(a / b) for a, b in pairs if a))


def pixel(rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress((b"\0" + bytes(rgb) * 224) * 224)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def request(port, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=75 if body else 2)
    try:
        conn.request("POST" if body else "GET", path, json.dumps(body) if body else None,
                     {"Content-Type": "application/json"})
        result = conn.getresponse()
        data = result.read()
        if result.status != 200:
            raise ValueError(f"{path} HTTP {result.status}: {data[:300]!r}")
        return json.loads(data)
    finally:
        conn.close()


def exercise(job, port, row):
    def query(path, body):
        return request(port, path, body)

    def chat(content, **kw):
        return dict(model=job["alias"], messages=[{"role": "user", "content": content}],
                    temperature=job["temperature"], seed=job["seed"], max_tokens=job["tokens"], **kw)

    def run(tag, body):
        result = query("/v1/chat/completions", body)
        save(Path(job["dir"]) / (tag + ".json"), result)
        return result

    def message(result):
        return result["choices"][0]["message"]

    def check(name, test):
        try:
            row[name] = bool(test())
        except (KeyError, TypeError, IndexError, ValueError, OSError, http.client.HTTPException) as exc:
            row[name] = False
            row[name + "_error"] = str(exc)

    prompt = chat(job["prompt"], reasoning_effort="none")
    if job["engine"] == "basalt":
        rendered = query("/apply-template", prompt)["prompt"]
        ids = query("/tokenize", {"content": rendered})["tokens"]
    else:
        ids = query("/tokenize", prompt)["tokens"]
    row["prompt_ids"] = ids
    first = run("cold", prompt)
    row.update(parse(first))
    if not row["output"] or row["cached"] != 0 or len(ids) != row["prompt_n"]:
        raise ValueError("empty output, non-cold request or prompt count mismatch")

    def prefix():
        repeated = run("repeat", prompt)
        reused = repeated["usage"]["prompt_tokens_details"]["cached_tokens"]
        row["reused"] = reused
        return 0 < reused <= len(ids) and message(first) == message(repeated)

    def tools():
        tool = {"type": "function", "function": {"name": "city", "parameters": {"type": "object",
                "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
        reply = run("tool", chat("Call city with name Paris.", tools=[tool],
                                 tool_choice="required", reasoning_effort="none"))
        calls = message(reply)["tool_calls"]
        fn = calls[0]["function"]
        return (len(calls) == 1 and fn["name"] == "city" and
                json.loads(fn["arguments"]) == {"name": "Paris"})

    def thinking():
        body = chat("Compute 17 times 23. Return just the number.", reasoning_effort="high")
        body["max_tokens"] = 512
        msg = message(run("thinking", body))
        return msg["reasoning_content"].strip() and msg["content"].strip() == "391"

    def vision():
        colors = []
        for word, rgb in [("red", (255, 0, 0)), ("blue", (0, 0, 255))]:
            user = [{"type": "image_url", "image_url": {"url": pixel(rgb)}},
                    {"type": "text", "text": "Name the solid color. One word."}]
            result = run(word, chat(user, reasoning_effort="none"))
            colors.append(message(result)["content"].strip().lower().rstrip("."))
        return colors == ["red", "blue"]

    def distribution():
        reply = run("distribution", dict(prompt, logprobs=True, top_logprobs=20))
        if message(reply) != message(first):
            raise ValueError("logprobs changed output")
        entries = reply["choices"][0]["logprobs"]["content"]
        if not entries or b"".join(bytes(e["bytes"]) for e in entries) != row["output"].encode():
            raise ValueError("incomplete token bytes")
        row["entries"] = entries
        return True

    check("prefix", prefix)
    check("distribution", distribution)
    check("tools", tools)
    check("thinking", thinking)
    check("vision", vision)


def sample(stop, row):
    while not stop.is_set():
        try:
            output = subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                                              "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                             timeout=3, text=True)
            sizes = [int(v) for v in output.splitlines()]
            if len(sizes) != len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")):
                raise ValueError("card count")
            row["vram_mib"] = max(row.get("vram_mib", 0), sum(sizes))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            row["sampler_error"] = str(exc)
            return
        stop.wait(0.3)


def server(job, port):
    cfg = job["config"]
    if job["engine"] == "basalt":
        cfg["server"] = {"port": port, "host": "127.0.0.1"}
        cmd = [job["exe"], "serve", "--config", str(Path(job["dir"]) / "server.json")]
    else:
        cmd = [sys.executable, "-m", "serve.server", "--engine", "strata", "--config",
               str(Path(job["dir"]) / "server.json"), "--host", "127.0.0.1", "--port", str(port)]
    return cmd


def inside(spec):
    job = json.loads(spec.read_text())
    if (os.getenv("HY41_GPU_OWNER"), os.getenv("HY41_GPU_LANE"), os.getenv("CUDA_VISIBLE_DEVICES")) != (
            OWNER, job["lane"], LANES[job["lane"]]):
        raise RuntimeError("missing lease")
    folder = spec.parent
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = server(job, port)
    save(folder / "server.json", job["config"])
    stop = threading.Event()
    row = {"engine": job["engine"], "server": cmd}
    with (folder / "server.log").open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=job["cwd"], stdout=log, stderr=subprocess.STDOUT)
        monitor = threading.Thread(target=sample, args=(stop, row), daemon=True)
        monitor.start()
        try:
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode}")
                try:
                    if request(port, "/health").get("loaded", True):
                        break
                except (OSError, ValueError, http.client.HTTPException):
                    pass
                time.sleep(.25)
            exercise(job, port, row)
        finally:
            stop.set()
            proc.terminate()
            try:
                proc.wait(4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            monitor.join(4)
            save(folder / "row.json", row)


def execute(cmd):
    if not Path(LOCK).is_absolute():
        raise ValueError("Set HY41_GPU_LOCK to the absolute path of the GPU scheduler")
    # Scheduler timeout covers queueing only. Bound queue + server + teardown as a group.
    start = time.monotonic()
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        return proc.wait(timeout=max(0, 172 - (time.monotonic() - start)))
    except subprocess.TimeoutExpired:
        return 124
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(4)
            except subprocess.TimeoutExpired:
                pass
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def make_job(engine, template, args, folder):
    job = dict(engine=engine, lane=args.lane, prompt=args.prompt, seed=args.seed, tokens=args.tokens, temperature=0,
               ctx=args.ctx, dir=str(folder), alias="battle")
    cfg = json.loads(json.dumps(template))
    cards = list(range(len(LANES[args.lane].split(","))))
    weight = str(args.gguf.resolve())
    if engine == "basalt":
        exe = str(args.basalt.resolve())
        model = dict(cfg, alias="battle", model=str(args.pack.resolve()) if args.pack else weight,
                     gpu=cards, **{"max-context": args.ctx})
        config = {"version": 2, "models": [model]}
        cwd = str(args.basalt.parent.resolve())
    else:
        root = Path(cfg.pop("terminal")).resolve()
        exe = str(Path(cfg["exe"]).resolve())
        if ("CUDA_VISIBLE_DEVICES" in cfg.get("env", {}) or "gpu" in cfg or cfg.get("retry_args")
                or cfg.get("retry_vram_args") or cfg.get("mtp_retry_args")):
            raise ValueError("device overrides and fallback runs are forbidden")
        words = cfg["args"]
        if words.count("{gguf}") != 1 or words[0] == "{gguf}" or words[words.index("{gguf}") - 1] not in (
                "--native", "--model", "--gguf"):
            raise ValueError("provide --native, --model or --gguf followed by {gguf}")
        for index, word in enumerate(words):
            if word.split("=")[0] in ("--max-context", "--ctx", "--context", "--max-ctx", "--temp",
                                     "--temperature", "--seed", "--native-dense-gguf", "--pack") or (
                    word.endswith(".gguf") and (not index or words[index-1] not in
                    {"--mmproj", "--vision", "--draft-gguf", "--dspark", "--mtp"})):
                raise ValueError("conflicting option or extra GGUF: " + word)
        context_flag = "--ctx" if Path(exe).stem in ("tundra-nemochonk-sm86", "strata-nemochonk-sm86") else "--max-context"
        config = dict(cfg, exe=exe, model_name="battle",
                      args=[weight if x == "{gguf}" else x for x in words] + [context_flag, str(args.ctx)])
        cwd = str(root)
    return dict(job, config=config, exe=exe, cwd=cwd)


def compare(rows):
    ref = rows[0]
    for row in rows:
        for key in ("prompt_parity", "text_parity", "byte_parity", "kl_rows", "kl_projected", "kl_error"):
            row.pop(key, None)
        if row.get("exit") != 0 or ref.get("exit") != 0:
            continue
        row["prompt_parity"] = row["prompt_ids"] == ref["prompt_ids"]
        row["text_parity"] = row["prompt_parity"] and all(row[k] == ref[k] for k in ("output", "reasoning", "gen_n"))
        if not row["prompt_parity"] or not (ref.get("entries") and row.get("entries")):
            continue
        a, b = ref["entries"], row["entries"]
        row["byte_parity"] = [t["bytes"] for t in a] == [t["bytes"] for t in b]
        values = []
        try:
            for x, y in zip(a, b):
                values.append(projected_kl(x["top_logprobs"], y["top_logprobs"]))
                if x["bytes"] != y["bytes"]:
                    break
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            row["kl_error"] = str(exc)
        else:
            if values:
                row.update(kl_rows=len(values), kl_projected=sum(values) / len(values))


def markdown(rows):
    keys = "engine exit prompt_tps gen_tps vram_mib prompt_parity text_parity byte_parity kl_projected kl_rows full_kl top1_match teacher_n tools thinking prefix vision".split()
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(k, "NA")) for k in keys) + " |")
    return "\n".join(lines) + "\n"


def parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--inside", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--lane", choices=LANES, default="gpu1")
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--temp", type=float, choices=[0], default=0)
    p.add_argument("--prompt", default=DEFAULT)
    p.add_argument("--gguf", type=Path, default=Path("model.gguf"))
    p.add_argument("--pack", type=Path, help="derived .basalt pack, exploratory only")
    p.add_argument("--provenance", type=Path, help="conversion manifest JSON")
    p.add_argument("--basalt", type=Path, default=Path("bin/basalt"))
    p.add_argument("--templates", type=Path)
    p.add_argument("--teacher", type=Path, help="fixed-trace sidecars for full KL")
    p.add_argument("--out", type=Path, default=Path("battle"))
    a = p.parse_args(argv)
    if a.inside:
        return a
    if a.ctx < max(a.tokens, 512) or a.tokens < 1 or not a.prompt.strip():
        p.error("check context, token limit and prompt")
    if not a.dry_run and not a.templates:
        p.error("--templates required")
    return a


def main(argv):
    args = parse_args(argv)
    if args.inside:
        return inside(args.inside)
    if os.getenv("HY41_GPU_LANE"):
        raise RuntimeError("submit outside any existing lease")
    out = args.out.resolve()
    templates = (json.loads(args.templates.read_text()) if args.templates else
                 {e: {"terminal": e + "/terminal", "exe": e + "/strata", "args": ["--native", "{gguf}"]}
                  for e in ENGINES[:2]})
    plan = []
    for name in ENGINES:
        folder = out / name
        job = make_job(name, templates.get(name, {}), args, folder)
        job["server_preview"] = server(copy.deepcopy(job), "{port}")
        job["command"] = locked(args.lane, folder / "job.json")
        plan.append(job)
    label = ("Exploratory converted pack. No same-file ranking." if args.pack else
             "Strict GGUF. Basalt requires BASALTMF and is blocked.")
    if args.dry_run:
        print(json.dumps(dict(mode=label, jobs=plan), indent=2))
        return 0
    weights = {str(p.resolve()): digest(p, b"GGUF") for p in shards(args.gguf)}
    if args.pack:
        if not args.provenance:
            raise ValueError("missing conversion manifest")
        manifest = json.loads(args.provenance.read_text())
        pack_hash = digest(args.pack, b"BASALTMF")
        if (manifest["source_sha256"] != list(weights.values()) or
                manifest["pack_sha256"] != pack_hash or not manifest["command"]):
            raise ValueError("pack provenance mismatch")
        weights[str(args.pack.resolve())] = pack_hash
    for job in plan:
        if job["engine"] != "basalt" or args.pack:
            job["binary_sha256"] = digest(job["exe"])
    teacher = {}
    if args.teacher:
        from teacher import compare_teacher
        common = list(weights.values())[:-1] if args.pack else list(weights.values())
        fingerprints = {"stock": common, "ampere": common, "basalt": [weights.get(str(args.pack.resolve()))] if args.pack else []}
        teacher = compare_teacher(args.teacher, plan if args.pack else plan[:2], fingerprints, digest)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "inputs.json", dict(weights=weights, mode=label, conversion=manifest if args.pack else None))
    rows = []
    # Linux abstract socket excludes simultaneous submissions even from other worktrees.
    with socket.socket(socket.AF_UNIX) as ticket:
        ticket.bind("\0" + OWNER)
        for job in plan:
            folder = Path(job["dir"])
            folder.mkdir()
            save(folder / "job.json", job)
            if job["engine"] == "basalt" and not args.pack:
                rc = "format-blocked"
            else:
                rc = execute(job["command"])
            path = folder / "row.json"
            row = json.loads(path.read_text()) if path.exists() else {}
            row.update(teacher.get(job["engine"], {}))
            rows.append(dict(row, engine=job["engine"], exit=rc))
            compare(rows)
            save(out / "results.json", rows)
            (out / "results.md").write_text(label + "\n\n" + markdown(rows))
    return int(any(r["exit"] != 0 or r.get("full_kl", 0) >= 0.01 or not all(r.get(k) for k in (
        "vram_mib", "tools", "thinking", "prefix", "vision", "byte_parity", "text_parity", "kl_rows"))
                   or r.get("sampler_error") for r in rows))


if __name__ == "__main__":
    def terminate(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, terminate)
    sys.exit(main(sys.argv[1:]))
