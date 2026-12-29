<p align="center"><img src="../media/models/hunyuan.svg" width="72" alt="Tencent Hunyuan"></p>
<h1 align="center">Hy4.1-Flash on Tundra</h1>
<p align="center"><b>Tencent's big Hy4.1-Flash on the cards you already own: it fits inside a 12 GB VRAM budget with GSQ-RCO,<br>runs on one RTX 3090, and scales across four cards with EP or TP.</b></p>
<p align="center">
  <img src="https://img.shields.io/badge/Min_VRAM-12_GB-0369A1?style=flat-square&labelColor=0F172A" alt="Min VRAM 12 GB">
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

### ISTA-DASLab GSQ-RCO mixed-precision builds (12 GB to 4 × 24 GB)

Tundra supports the four non-uniform mixed-precision releases from [`ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) (`IQ2_XXS`, `IQ2_S`, `Q2_K_XL`, `Q3_K_S`), including native `Q1_0` experts, per-layer asymmetric `gate/up != down` expert quants, BF16 MLA projections, the standalone `Hy4.1-flash-Engram-BF16.gguf` table, `dfly-Hy4.1-flash-Q8_0.gguf` (or `BF16`), and `mmproj-Hy4.1-flash-Q8_0.gguf` (or `BF16`). End-to-end RTX 3090 generation and benchmarks below were measured on real `IQ2_XXS` + `Engram-BF16` + `dfly-Q8_0` + `mmproj-Q8_0` weights; `IQ2_S`, `Q2_K_XL`, and `Q3_K_S` (all 32 manifest quant pairs and projection types) are covered by synthetic GGUF loader/planner tests and CPU/CUDA kernel parity tests.

```sh
hf download ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF \
  Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf \
  Hy4.1-flash-Engram-BF16.gguf \
  dfly-Hy4.1-flash-Q8_0.gguf \
  mmproj-Hy4.1-flash-Q8_0.gguf \
  --local-dir models/hy41-gsq-rco
```

When `Hy4.1-flash-Engram-BF16.gguf`, `dfly-Hy4.1-flash-*.gguf`, and `mmproj-Hy4.1-flash-*.gguf` sit next to the model file, `configs/launch.py` auto-discovers them and passes `--engram-shard` automatically (and extracts the embedded GGUF tokenizer on first start). The 126.7 GB Engram table stays disk-mapped on SSD or NVMe (`--offload nvme`) rather than loading into RAM or VRAM.

**12 GB VRAM budget (32K context, CPU Vision, DFly2.1):**

```sh
python configs/launch.py 1 --weights models/hy41-gsq-rco --model IQ2_XXS \
  --expert-vram 2.0 --context 32768 --vision-mode cpu --print-config > hy41-12g.json
bin/tundra serve --config hy41-12g.json
```

**One 24 GB card (64K context, GPU Vision, DFly2.1):**

```sh
python configs/launch.py 1 --weights models/hy41-gsq-rco --model IQ2_XXS \
  --expert-vram 12.5 --context 65536 --vision-mode gpu --print-config > hy41-24g.json
bin/tundra serve --config hy41-24g.json
```

**Four 24 GB cards (all routed experts resident in VRAM; Engram disk-mapped, 128K context, GPU Vision, DFly2.1):**

```sh
python configs/launch.py 4 --weights models/hy41-gsq-rco --model IQ2_XXS \
  --context 131072 --vision-mode gpu --print-config > hy41-4x.json
bin/tundra serve --config hy41-4x.json --ep 4
```

In our four-card `IQ2_XXS` measurements, `--ep 4` gave higher decode throughput on greedy math, prefix hits, and 48K needle recall, while `--tp 4` gave higher 48K prefill throughput. Our live GSQ-RCO sampling checks used `temperature=0.9`, `top_p=1.0` alongside greedy `temperature=0`.

## Verified performance

RTX 3090 cards at 300 W each, Linux, CUDA 12.8, DFly2.1 drafter. The Engram table is disk-mapped via `--offload nvme` (stored on SATA SSD for rows 1 to 4, and on NVMe for rows 5 to 10). Prefill is prompt reading, decode is generation.

| GPUs | Weights | Prompt | Prefill tok/s | Decode tok/s |
| ---: | --- | ---: | ---: | ---: |
| 1 (12 GiB cap) | GSQ-RCO IQ2_XXS (`--expert-vram 2.0`, 8-bit KV) | 18K-21.6K needle / greedy math / T=0.9 code | 118.5-119.6 | 22.1 / 14.7 |
| 1 (24 GB) | GSQ-RCO IQ2_XXS (`--expert-vram 12.5`, 8-bit KV) | 19K needle / greedy math / T=0.9 code | 501.7 | 21.4 / 14.6 |
| 4 (`--ep 4`) | GSQ-RCO IQ2_XXS (routed experts in VRAM, 8-bit KV) | 48K needle / greedy math / T=0.9 code | 545.9 | 72.9 / 41.2 |
| 4 (`--tp 4`) | GSQ-RCO IQ2_XXS (routed experts in VRAM, 8-bit KV) | 48K needle / greedy math / T=0.9 code | 603.3 | 45.3 / 47.8 |
| 2 | XS 8GB pack | 32K prefill / 129-token code prompt | 1,035 | 132.6 |
| 4 | S pack (IQ2_S) | 32K prefill / 129-token code prompt | 2,151 | 188.4 |
| 4 | S pack (IQ2_S) | Russian prose | not recorded | 63.2 |
| 1 | Maya-S, 4-bit KV | 256,000 | not recorded | 29.6 |
| 2 | Maya-S, 4-bit KV | 256,000 | not recorded | 48.8 |
| 4 | Maya-S, 4-bit KV | 256,000 | not recorded | 55.8 |

How to read it:

- Rows 1 to 4 use real `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf` (44.4 GB) with `Hy4.1-flash-Engram-BF16.gguf` (126.7 GB disk-mapped on SATA SSD), `dfly-Hy4.1-flash-Q8_0.gguf`, `mmproj-Hy4.1-flash-Q8_0.gguf`, and 8-bit KV (`q8_0` / `q8`).
- Row 1 was measured on a 24 GB RTX 3090 with a separate CUDA reservation process capping free VRAM at 12,286 MiB (`<= 12 GiB`) before server startup (an emulated 12 GiB cap, not a physical 12 GB card). Across one full session (greedy math, `T=0.9` code, tool call, CPU Vision, 2.1K prefix cache hit at 20.8 tok/s, and 18.4K + 21.6K `T=0.9` needle recall at 20.7-20.8 tok/s decode), peak process VRAM was 11,962 MiB (11.68 GiB) with 45.1 GiB system RAM.
- Rows 2 to 4 peaked at 21.47 GiB (1 × 24 GB), 55.0 GiB across four cards on `--ep 4` (17.5 GiB on GPU 0, 12.6 GiB on GPUs 1 to 3; Engram stays on disk), and 55.4 GiB across four cards on `--tp 4`. Prefix cache hits reached 87.3 tok/s (`--ep 4`), and 48K needle recall decoded at 102.3 tok/s (`--ep 4`).
- Rows 5 to 7 come from build `e0a4b2e64` with native tensor parallelism. The fastest pack for short code depends on the number of cards. The [benchmarks page](../../downstream/docs/BENCHMARKS.md#hy41-flash) also lists decode in a 256K window for that build.
- Rows 8 to 10 are Tundra v0.2.0 on Maya-S with a filled 256,000-token prompt, 4-bit KV (`--kv-type q4`), and 128 output tokens. The two-card value is the mean of 52.3 and 45.3. One and two cards also used pinned system RAM.
- Drafted speed depends on the text. Code and structured output are accepted more often than open-ended prose.

## Recommended weights and key flags

| Your rig | Setup | Notes |
| --- | --- | --- |
| 1 × 12 to 16 GB | GSQ-RCO `IQ2_XXS`, `--expert-vram 2.0 --context 32768 --vision-mode cpu` | Verified under a 12,286 MiB free-VRAM cap: 11.68 GiB peak process VRAM, ~45.1 GiB system RAM |
| 1 × 24 GB | Maya-S or GSQ-RCO `IQ2_XXS`, `launch.py 1` | 12.5 GiB of experts on the card, the rest streams in |
| 2 × 24 GB | Maya-S or GSQ-RCO `IQ2_XXS`, `launch.py 2`, `--tp 2` | In our benchmark the XS 8GB pack was the fastest for short code |
| 4 × 24 GB | GSQ-RCO (`IQ2_XXS` to `Q3_K_S`) or Maya-S, `launch.py 4` | All routed experts in VRAM (Engram stays disk-mapped); `--ep 4` or `--tp 4` |

| Flag | What it does |
| --- | --- |
| `--ep 4` | Expert parallelism across four cards |
| `--tp 2` or `--tp 4` | Tensor parallelism across two or four cards |
| `--engram-shard FILE` | Path to a standalone Engram GGUF file (auto-detected if placed beside the model) |
| `--expert-vram GIB` | Cap resident expert VRAM (use `2.0` with `--context 32768 --vision-mode cpu` to stay under 12 GiB total VRAM) |
| `--offload ram` or `nvme` | Where the Engram table lives (`nvme` disk-maps it from SSD or NVMe) |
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
| Context | 262,400 tokens by default (256K filled-prompt decode measured on Maya-S; GSQ-RCO tested at 32K / 64K / 128K) |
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

- Rows 8 to 10 (Maya-S, 256K filled prompt) used the 4-bit KV format (`--kv-type q4`), while rows 1 to 4 (GSQ-RCO `IQ2_XXS`) used 8-bit KV (`q8_0` / `q8`). Other KV formats were not compared under the same conditions.
- Results on one card do not predict multi-card scaling. Measure on your own rig.
