<p align="center"><img src="../media/models/hunyuan.svg" width="72" alt="Tencent Hunyuan"></p>
<h1 align="center">Hy4.1-Flash on Tundra</h1>
<p align="center"><b>Tencent's big Hy4.1-Flash on the cards you already own: it starts on one RTX 3090<br>and reaches 188 tok/s on code when four cards share the work.</b></p>
<p align="center">
  <img src="https://img.shields.io/badge/Min_VRAM-24_GB-0369A1?style=flat-square&labelColor=0F172A" alt="Min VRAM 24 GB">
  <img src="https://img.shields.io/badge/Context-256K-0284C7?style=flat-square&labelColor=0F172A" alt="Context 256K">
  <img src="https://img.shields.io/badge/Vision-Yes-047857?style=flat-square&labelColor=0F172A" alt="Vision yes">
  <img src="https://img.shields.io/badge/Tools-Yes-047857?style=flat-square&labelColor=0F172A" alt="Tools yes">
  <img src="https://img.shields.io/badge/Thinking-Yes-047857?style=flat-square&labelColor=0F172A" alt="Thinking yes">
  <img src="https://img.shields.io/badge/Drafter-DFly2.1-0369A1?style=flat-square&labelColor=0F172A" alt="Drafter DFly2.1">
  <img src="https://img.shields.io/badge/Batching-Single--slot_(planned)-475569?style=flat-square&labelColor=0F172A" alt="Batching single-slot, planned">
</p>
<p align="center"><a href="../../README.md">← Back to Tundra</a> · <a href="../RESEARCH.md">Research Highlights</a> · <a href="../../README.md#models">All Models</a></p>

## Why run it on Tundra

- **Loads the GGUF directly.** Tundra has a native engine for Hy4.1-Flash on `sm_86`. There is no conversion step: download, write the profile, serve.
- **Scales with your rig.** One, two or four RTX 3090 cards. With `--tp 2` or `--tp 4` the cards compute every layer together (tensor parallelism). Four cards reached 188 tok/s on a short code prompt.
- **Bigger than your VRAM is fine.** The hottest experts sit on the GPU. The large Engram table streams from NVMe or system RAM (`--offload nvme` or `--offload ram`).
- **A 256K window you can actually fill.** On one card it still generated at 29.6 tok/s after a 256,000-token prompt.
- **Everything is on by default.** Vision, tool calling, thinking, prompt caching and the DFly2.1 drafter, plus a control vector for steering.

## Quick start

Install Tundra first with the [install steps](../../README.md#install). On Windows use `bin\tundra.cmd`.

```sh
hf download alesha-pro/Hy4.1-Flash-Uncensored --include "Maya-S/*" --include "Engram/*" --include "Hy4.1-flash-DFly2.1-Q8_0.gguf" --include "mmproj-Hy4.1-flash-bf16.gguf" --include "tokenizer/*" --local-dir models/hy41
```

**One 24 GB card:**

```sh
python configs/launch.py 1 --weights models/hy41 --print-config > hy41.json
bin/tundra serve --config hy41.json
```

**Two or four cards.** Change the first number and add the matching `--tp`:

```sh
python configs/launch.py 4 --weights models/hy41 --print-config > hy41.json
bin/tundra serve --config hy41.json --tp 4
```

The profile asks for a 262,400-token window and reads the Engram table from NVMe, so keep the model folder on a fast SSD. Open **http://127.0.0.1:8080/** when the server is ready.

## Verified performance

RTX 3090 cards at 300 W each, Linux, CUDA 12.8, DFly2.1 drafter, Engram table on NVMe. Prefill is prompt reading, decode is generation.

| GPUs | Weights | Prompt | Prefill tok/s | Decode tok/s |
| ---: | --- | ---: | ---: | ---: |
| 2 | XS 8GB pack | 32K prefill / 129-token code prompt | 1,035 | 132.6 |
| 4 | S pack (IQ2_S) | 32K prefill / 129-token code prompt | 2,151 | 188.4 |
| 4 | S pack (IQ2_S) | Russian prose | not recorded | 63.2 |
| 1 | Maya-S, 4-bit KV | 256,000 | not recorded | 29.6 |
| 2 | Maya-S, 4-bit KV | 256,000 | not recorded | 48.8 |
| 4 | Maya-S, 4-bit KV | 256,000 | not recorded | 55.8 |

How to read it:

- Rows 1 to 3 come from build `e0a4b2e64` with native tensor parallelism. The fastest pack for short code depends on the number of cards. The [benchmarks page](../../downstream/docs/BENCHMARKS.md#hy41-flash) also lists decode in a 256K window for that build.
- Rows 4 to 6 are Tundra v0.2.0 with a filled 256,000-token prompt and 128 output tokens. The two-card value is the mean of 52.3 and 45.3. One and two cards also used pinned system RAM.
- Peak VRAM was not recorded in a form we can publish.
- Drafted speed depends on the text. Code is accepted more often than prose.

## Recommended weights and key flags

| Your rig | Setup | Notes |
| --- | --- | --- |
| 1 × 24 GB | Maya-S, `launch.py 1` | 12.5 GiB of experts on the card, the rest streams in |
| 2 × 24 GB | Maya-S, `launch.py 2`, `--tp 2` | In our benchmark the XS 8GB pack was the fastest for short code |
| 4 × 24 GB | Maya-S, `launch.py 4`, `--tp 4` | In our benchmark the S pack (IQ2_S) was the fastest for short code |

| Flag | What it does |
| --- | --- |
| `--tp 2` or `--tp 4` | Tensor parallelism across two or four cards |
| `--offload ram` or `nvme` | Where the Engram table lives |
| `--kv-type q4`, `fp8` or `fp16` | How the chat memory is stored |
| `--context N` | Smaller window, less memory |
| `--specdec dfly` or `off` | Drafter on or off |
| `--cvec FILE:SCALE` | Steer answers with a control vector |
| `python configs/launch.py 1 --vision-mode cpu` | Run the image encoder on the CPU to free VRAM |
| `python configs/launch.py 1 --kv-type q4` | Write the KV format into the profile |

The control vector for this model is in the same download: add `--include "refusal-directions/Hy4.1-Flash-refusal-direction.gguf"` and start with `--cvec models/hy41/refusal-directions/Hy4.1-Flash-refusal-direction.gguf:1.0`.

## Capabilities

| Feature | Status |
| --- | --- |
| Context | 262,400 tokens by default |
| Vision | Yes, with the `mmproj` file, on the GPU or the CPU |
| Tool calling | Yes |
| Thinking | Yes |
| Prefix cache | Yes |
| Speculative decoding | DFly2.1 |
| Control vectors | Yes. Gated reasoning vectors are not available for this model yet |
| Continuous batching | Single-slot today |

## Continuous batching

Hy4.1-Flash serves one chat at a time. More requests wait in the server's queue, and the profile is written with one slot. The direct GGUF engine has no batch slots yet, so `--parallel N` with a number does not speed up several chats here.

Note the two meanings of the flag: `--parallel tp` chooses how several cards share the model, while `--parallel 2` asks for two chats at once. Multi-chat serving for this model is planned.

## Good to know

- The filled-prompt rows above used the 4-bit KV format (`--kv-type q4`). Other formats were not compared under the same conditions.
- Results on one card do not predict multi-card scaling. Measure on your own rig.
