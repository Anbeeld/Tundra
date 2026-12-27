"""Set MUSE to the model directory. Run from repo root with Block A CPU python, fixture dir and output dir."""
import os
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

sys.path.insert(0, "tests/reference")
from oracle import Source, a8, linear, t, F, rope

src = Source(str(Path(os.environ["MUSE"]) / "packed-int4"))
t.set_num_threads(4)
for i in (0, 3):
    d = load_file(Path(sys.argv[1]) / f"layer{i}_bf16_qad.safetensors")
    p = f"model.language_model.layers.{i}."
    a = {n: src[p + n + "_layernorm.weight"]
         for n in ("input", "post_attention", "pre_feedforward", "post_feedforward")}
    for n in ("q", "k", "v"):
        a[n] = linear(src, p + "self_attn." + n + "_proj", d["attn_input"])
        x = a[n].view(16, -1, 128)
        if n != "v":
            x = F.rms_norm(x.float(), (128,), eps=1e-5).bfloat16()
            if n == "q":
                x = (x.float() * 3.87).bfloat16()
            if i == 0:
                x = rope(x, d["pos"])
        ref = d[n + "_raw" if i == 3 and n != "q" else n]
        assert t.equal(x.view(t.int16), ref.view(t.int16)), (i, n)
    for n in ("gate", "up"):
        a[n] = linear(src, p + "mlp." + n + "_proj", d["ffn_input"])
    y = F.silu(a["gate"]) * a["up"]
    assert t.equal(y.view(t.int16), d["swiglu"].view(t.int16))
    for n, x in [("o", d["gated"]), ("down", d["swiglu"])]:
        z, s = a8(x)
        a[n + "8"] = z
        a[n + "s"] = s
        a[n + "g"] = z.view(16, -1, 256).sum(-1, dtype=t.int32)
    save_file(a, Path(sys.argv[2]) / f"inputs{i}.safetensors")
    print(f"CPU inputs layer {i}: Q K V SwiGLU match Block A bitwise")
