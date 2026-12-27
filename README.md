<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="downstream/brand/assets/shuntmod-wordmark-dark.svg">
    <img src="downstream/brand/assets/shuntmod-wordmark-light.svg" width="420" alt="shuntmod">
  </picture>
</p>
<h3 align="center">Ampere-first LLM inference engine.</h3>
<p align="center">A software shunt mod, no soldering.</p>
<p align="center"><a href="#quick-start"><b>Quick start</b></a> · <a href="#one-set-of-flags">Flags</a> · <a href="#models">Models</a> · <a href="#install">Install</a> · <a href="downstream/docs/BENCHMARKS.md">Benchmarks</a> · <a href="downstream/docs/BUILDING.md">Build</a></p>
<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/static/v1?label=NVIDIA%20Ampere&amp;message=sm_86%20%2F%20sm_80&amp;color=FF4A1C&amp;labelColor=2B3038" alt="NVIDIA Ampere | sm_86 / sm_80"></a>
  <a href="#install"><img src="https://img.shields.io/badge/CUDA-12.8-FF4A1C?labelColor=2B3038" alt="CUDA | 12.8"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2B3038?labelColor=2B3038" alt="License | MIT"></a>
  <a href="https://github.com/Niko1221/Strata/tree/v0.2.43"><img src="https://img.shields.io/badge/Base-Strata%20v0.2.43-2B3038?labelColor=2B3038" alt="Base | Strata v0.2.43"></a>
</p>

**Run big local models on the NVIDIA Ampere cards you already own.** One engine and one set of flags for one, two or four RTX 3090s, a 12 GB RTX 3060, and models larger than your VRAM.

## Quick start

**1. Pick your hardware.** The right column is all you add to the run command.

| You have | Add |
| --- | --- |
| 1x RTX 3090 | nothing |
| 2x or 4x RTX 3090 with Hy4.1-Flash or DeepSeek-V4.1-Flash | `--tp 2` or `--tp 4` |
| Several cards with another model | nothing: [its profile names the cards](downstream/docs/HARDWARE.md#choosing-a-profile) |
| RTX 3060 12 GB, or an expert model larger than your VRAM | `--offload ram` |
| An expert model larger than VRAM and RAM together | `--offload nvme` |

**2. Download a model with its Vision file and drafter, then run it.**
```sh
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF --include "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" --local-dir models/glimmer
bin/shuntmod serve --config glimmer.json --port 8080
```
Open `http://127.0.0.1:8080/` or point any OpenAI-compatible app at `http://127.0.0.1:8080/v1`. Vision, Prompt Cache, Tools and Thinking are on by default. `glimmer.json` names the program (`shuntmod-glimmer` in the archive) and the files you downloaded: [write it once](downstream/docs/BUILDING.md#export-a-tokenizer-and-write-the-config). No `bin/shuntmod` yet? [Install](#install) first.

`--offload` moves expert weights out of VRAM, so a dense model such as Glimmer refuses it. For a 12 GB card start with [an Inkling build made for it](downstream/docs/HARDWARE.md#inkling-2-mini-builds). Other Ampere cards and A100: [Hardware & Profiles](downstream/docs/HARDWARE.md).

## One set of flags

The flags are spelled the same for every model. Each model takes the ones its engine can do, and `serve` refuses the rest with a clear message before the engine starts. `--parallel hybrid`, `--expert-predictor` and `--router-plugin` are in the [modular library](https://github.com/alesha-pro/shuntmod/blob/main/docs/MODULAR_ARCHITECTURE.md), but no packaged model serves them yet. `--max-context N` sets the context in tokens for any model, in place of the one its profile names; `--context N` is the same.

| Flag | What it does |
| --- | --- |
| `--tp 1\|2\|4`, `--ep 1\|2\|4` | `--tp` splits every layer across 1, 2 or 4 cards. `--ep` gives each card its own share of the experts instead: Hy4.1-Flash only, run on two cards so far. `--parallel tp` and `--parallel ep` name the same modes. |
| `--offload vram\|ram\|nvme` | Keep experts in VRAM, spill the cold ones to RAM, or stream them from NVMe. |
| `--specdec auto\|dflash2\|dfly\|dspark\|mtp\|off` | Speculative decoding. `auto` keeps the drafter the profile names. |
| `--cvec file.gguf[:scale]` | Steer the model with a control vector. A negative scale steers away from it. `--cvec-scale` and `--cvec-layers FIRST:LAST` change the vector written before them. |
| `--no-vision`, `--no-prompt-cache`, `--no-tools`, `--no-thinking` | Switch off one of the defaults. Nano and Inkling have no Prompt Cache switch. |

| Model | Several cards | `--offload` | `--specdec` | `--cvec` |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | set in the profile | `ram`, `nvme` | `dflash2`, `mtp` | several, one layer range |
| Muse-Glimmer 1.5 30B | set in the profile | no | `dflash2` | no |
| NemoChonk Nano | set in the profile | `ram` | `mtp` | no |
| Inkling 2 Mini | set in the profile | `ram`, `nvme` | `dspark` | one, without scale or layers |
| DeepSeek-V4.1-Flash | `--tp 2`, `--tp 4` | `ram`, `nvme` | `dspark`, `dfly` | no |
| Hy4.1-Flash | `--tp 2`, `--tp 4`, `--ep 2`, `--ep 4` | `ram`, `nvme` | `dfly`, `mtp` | several |

```sh
bin/shuntmod serve --config hy41.json --tp 4 --offload ram --specdec dfly --cvec calm.gguf:0.8
bin/shuntmod serve --config qwen4.json --offload ram --cvec calm.gguf:0.8 --cvec formal.gguf:-0.4 --max-context 32768
```

## Why shuntmod

- **Fast on one RTX 3090.** With DFlash-2, Glimmer 1.5 30B reached **420-455 tok/s** on a code prompt and Qwen4-35B-A3B reached **359 tok/s**. [See the runs](downstream/docs/BENCHMARKS.md).
- **Ampere kernels under a spill gate.** Native CUDA for `sm_86` and `sm_80`. The build's `ModularSpillGate` holds all modular CUDA kernels to zero register spills and zero stack frames, and `SpillGate` blocks any new spill across the engine.
- **Modular.** One flag grammar and shared building blocks for multi-GPU, offload and plugins. A flag a model cannot take stops the start with a clear message, before any VRAM is taken. [How it is built](https://github.com/alesha-pro/shuntmod/blob/main/docs/MODULAR_ARCHITECTURE.md).
- **Drop-in GGUF, MIT license.** No repacking. Ubuntu 22.04+ and Windows x64, CUDA 12.8.

## Models

Open a model for its files and a starting command. Each `.json` profile names the program and the files, like `glimmer.json` above. Speeds are from one RTX 3090.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

DFlash-2 reached **359 tok/s on code** and **240 tok/s on prose** at 300 W. GPU Vision, saved prompt caches, sessions split across cards. The second command fetches the model's n-gram table. The third and fourth fetch the DFlash-2 drafter and pack it: name the pack in the profile as `"draft_model"`. [Results](downstream/docs/BENCHMARKS.md#qwen4-35b-a3b)
```sh
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "mmproj-Qwen4-35B-A3B-BF16.gguf" --local-dir models/qwen4
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" --local-dir models/qwen4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --include "model.safetensors" "config.json" --local-dir models/qwen4/dflash2
python3 terminal/tools/dflash2_pack.py models/qwen4/dflash2/model.safetensors models/qwen4/dflash2/config.json models/qwen4/dflash2.pack --q4_0
bin/shuntmod serve --config qwen4.json --specdec dflash2
```
</details>
<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

**420-455 tok/s** with DFlash-2 on the same code prompt at 300 and 350 W, about 6.8-7.2x serial decode. GPU Vision, tools and thinking. The files are the ones from the Quick start. For DFlash-2 add `"--draft", "models/glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"` to the `args` of the profile, then run `bin/shuntmod serve --config glimmer.json --specdec dflash2`. [Model files and dependencies](engine/src/glimmer/sm86/README.md)

</details>
<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

A 49.7 GiB GGUF on one 24 GB card: hot experts stay in VRAM and the rest run from RAM. Pixtral Vision reads the `mmproj` file. `--expert-profile` files are opened read-only.
```sh
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "UD-Q4_K_XL/*.gguf" "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" "mmproj-BF16.gguf" --local-dir models/nano
bin/shuntmod serve --config nano.json --offload ram --specdec mtp
```
</details>
<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" width="22" alt="" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

Native `sm_86` GGUF kernels, a DSpark drafter and control vector steering. [Choose an Inkling build](downstream/docs/HARDWARE.md#inkling-2-mini-builds).
```sh
hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF --include "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" "mmproj-Inkling-2-Mini-BF16.gguf" "dspark-Inkling-2-Mini-Q8_0.gguf" --local-dir models/inkling
bin/shuntmod serve --config inkling.json --specdec dspark
```
</details>
<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash</b></summary>

Hot experts in VRAM, the rest in system RAM or streamed from NVMe. Add `--tp 2` or `--tp 4` for two or four cards. [Plan memory and placement](downstream/docs/HARDWARE.md#memory-and-placement)
```sh
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf" "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" --local-dir models/dsv41
bin/shuntmod serve --config dsv41.json --offload nvme
```
</details>
<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Hy4.1-Flash</b></summary>

Runs from GGUF on one, two or four cards, with the DFly drafter and Vision. No speeds are published yet. The third command fetches the tokenizer. `configs/launch.py` writes the profile for 1, 2 or 4 cards: pass the same number as `--tp`. [Memory and placement](downstream/docs/HARDWARE.md#memory-and-placement)
```sh
hf download peasantsmith/Hy4.1-Flash-Maya-GGUF --include "Maya-S/*" "Engram/*" --local-dir models/hy41
hf download strata-engine/Hy4.1-Flash-Strata --include "Hy4.1-flash-DFly2.1-Q8_0.gguf" "mmproj-Hy4.1-flash-bf16.gguf" --local-dir models/hy41
hf download tencent/Hy4.1-flash --include "tokenizer.json" "chat_template.jinja" --local-dir models/hy41/tokenizer
python3 configs/launch.py 2 --weights models/hy41 --print-config > hy41.json
bin/shuntmod serve --config hy41.json --tp 2
```
</details>

## Install

Linux x86_64: Ubuntu 22.04+, Python 3.10+, CUDA 12.8 and an `sm_86` card. Verify the archive checksum before extracting.

```sh
mkdir shuntmod && tar -xzf shuntmod-0.2.43-linux-x86_64-cuda12.8.tar.gz -C shuntmod && cd shuntmod
python3 -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt huggingface_hub
bin/shuntmod --version
```
Windows x64: install the NVIDIA driver, Python and the packages in requirements.txt, then run `bin\shuntmod.cmd --version`. Use `shuntmod-glimmer.exe` for Glimmer. To compile yourself on Linux or Windows, see [Building from source](downstream/docs/BUILDING.md).

## Docs & License

[Benchmarks & Methodology](downstream/docs/BENCHMARKS.md) · [Building from source](downstream/docs/BUILDING.md) · [Hardware & Profiles](downstream/docs/HARDWARE.md) · [Modular architecture](https://github.com/alesha-pro/shuntmod/blob/main/docs/MODULAR_ARCHITECTURE.md) · [Upstream review](downstream/sync/sync.sh) · [Third-Party Licenses](THIRD_PARTY_LICENSES.md)

[MIT License](LICENSE). Built on [Strata](https://github.com/Niko1221/Strata) with thanks to Niko1221 and the Strata contributors. See [NOTICE](NOTICE) for credits.<br>NVIDIA is a trademark of NVIDIA Corporation. Ampere refers to the NVIDIA GPU architecture. No affiliation or endorsement is implied.
