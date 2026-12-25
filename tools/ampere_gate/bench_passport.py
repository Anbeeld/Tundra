"""Require explicit measurements. Never substitute estimates for absent counters."""

import math
import re


def passport(data):
    for key, size in (("sha", 40), ("model_sha256", 64), ("quant_sha256", 64)):
        if not re.fullmatch(f"[0-9a-f]{{{size}}}", data[key]):
            raise ValueError(key)
    for key in ("gpu", "pcie", "p2p", "model", "quant", "drafter", "kv_dtype"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(key)
    for key in (
        "power_limit_w",
        "ctx",
        "ttft_ms",
        "prefill_tps",
        "decode_tps",
        "peak_vram_mib",
        "peak_ram_mib",
        "acceptance",
    ):
        x = data[key]
        if (
            type(x) not in (int, float)
            or not math.isfinite(x)
            or not (0 <= x <= 1 if key == "acceptance" else x > 0)
        ):
            raise ValueError(key)
    if data["state"] not in ("cold", "warm") or type(data["ctx"]) != int:
        raise ValueError("invalid state/context")
    return dict(data)
