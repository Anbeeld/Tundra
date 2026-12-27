<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="downstream/brand/assets/tundra-wordmark-dark.svg">
    <img src="downstream/brand/assets/tundra-wordmark-light.svg" width="420" alt="Tundra">
  </picture>
</p>
<h3 align="center">Modular local LLM engine for NVIDIA Ampere GPUs.</h3>
<p align="center"><i>Fast, modular local LLM &amp; VLM inference engine built natively for NVIDIA Ampere GPUs (<code>sm_86</code>: RTX 3090, RTX 3080, A6000).</i></p>
<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/MIT-License-0369A1?labelColor=0F172A" alt="MIT License"></a>
  <a href="#quickstart-2-commands-to-run"><img src="https://img.shields.io/badge/CUDA-12.8-0284C7?labelColor=0F172A" alt="CUDA 12.8"></a>
  <a href="downstream/docs/HARDWARE.md"><img src="https://img.shields.io/badge/SM86-Native-38BDF8?labelColor=0F172A" alt="SM86 Native"></a>
  <a href="#quickstart-2-commands-to-run"><img src="https://img.shields.io/badge/version-v0.1.0-0369A1?labelColor=0F172A" alt="v0.1.0"></a>
</p>
<p align="center"><a href="#quickstart-2-commands-to-run"><b>Quickstart</b></a> · <a href="#supported-models--capabilities">Models</a> · <a href="#flags">Flags</a> · <a href="downstream/docs/BENCHMARKS.md">Benchmarks</a> · <a href="downstream/docs/HARDWARE.md">Hardware</a> · <a href="downstream/docs/BUILDING.md">Build</a></p>

**Run big local models on the NVIDIA Ampere cards you already own.** One engine, one set of flags, a web chat and an OpenAI-compatible API, on one, two or four RTX 3090s. Models larger than your VRAM run from RAM or NVMe. Native CUDA kernels for `sm_86` and `sm_80`, drop-in GGUF with no repacking, and [shared building blocks](https://github.com/alesha-pro/Tundra/blob/main/docs/MODULAR_ARCHITECTURE.md) for multi-GPU, offload and plugins.

## Quickstart: 2 commands to run

**Step 1. Download and extract Tundra.** You need Linux x86_64 (Ubuntu 22.04+), Python 3.10+, the CUDA 12.8 runtime and an `sm_86` card. The last line installs the server's Python packages.
```sh
curl -fLO https://github.com/alesha-pro/Tundra/releases/download/v0.1.0/tundra-0.1.0-linux-x86_64-cuda12.8.tar.gz
mkdir tundra && tar -xzf tundra-0.1.0-linux-x86_64-cuda12.8.tar.gz -C tundra && cd tundra
python3 -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt huggingface_hub
```

**Step 2. Start a model on your cards.** This is Hy4.1-Flash with Vision and its drafter. Get the files once, then paste the two lines for your rig.
```sh
hf download peasantsmith/Hy4.1-Flash-Maya-GGUF --include "Maya-S/*" "Engram/*" --local-dir models/hy41
hf download strata-engine/Hy4.1-Flash-Strata --include "Hy4.1-flash-DFly2.1-Q8_0.gguf" "mmproj-Hy4.1-flash-bf16.gguf" --local-dir models/hy41
hf download tencent/Hy4.1-flash --include "tokenizer.json" "chat_template.jinja" --local-dir models/hy41/tokenizer
```
`1× RTX 3090 24 GB`
```sh
python3 configs/launch.py 1 --weights models/hy41 --print-config > hy41.json
bin/tundra serve --config hy41.json --port 8080
```
`2× RTX 3090 48 GB`
```sh
python3 configs/launch.py 2 --weights models/hy41 --print-config > hy41.json
bin/tundra serve --config hy41.json --tp 2 --port 8080
```
`4× RTX 3090 96 GB`
```sh
python3 configs/launch.py 4 --weights models/hy41 --print-config > hy41.json
bin/tundra serve --config hy41.json --tp 4 --port 8080
```
Open the Arctic WebUI at `http://127.0.0.1:8080/`, or call the OpenAI API at `/v1/chat/completions`:
```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```
Vision, Prompt Cache, Tools and Thinking are on by default. Check the install with `bin/tundra --version`. Windows x64: install the NVIDIA driver, Python and the packages in requirements.txt, then run `bin\tundra.cmd --version`. A 12 GB card, other Ampere cards and A100: [Hardware & Profiles](downstream/docs/HARDWARE.md). To compile yourself: [Building from source](downstream/docs/BUILDING.md).

## Supported models & capabilities

| Model | Cards | Vision | Speculative decoding | Beyond VRAM | Steering |
| --- | --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | set in the profile | yes | `dflash2`, `mtp` | RAM, NVMe | `--cvec`, several |
| Hy4.1-Flash | 1, 2 or 4: `--tp`, `--ep` | yes | `dfly` (Dragonfly), `mtp` | RAM, NVMe | `--cvec`, several |
| Muse Glimmer 1.5 | set in the profile | yes | `dflash2` | no, it is dense | no |
| Mistral 5 Nano | set in the profile | yes | `mtp` | RAM | no |
| Inkling 2 Mini | set in the profile | yes | `dspark` | RAM, NVMe | `--cvec`, one |
| DeepSeek V4.1 | 1, 2 or 4: `--tp` | yes | `dspark`, `dfly` | RAM, NVMe | no |
| Qwen3.8-Flash-Next | experimental | not checked | not checked | n-gram table read from NVMe | not checked |

Speeds measured on one RTX 3090 at 300 W, with DFlash-2, on a code prompt: Glimmer 1.5 30B **420-455 tok/s**, Qwen4-35B-A3B **359 tok/s**. [See the runs](downstream/docs/BENCHMARKS.md). Hy4.1-Flash has no published speeds yet. Qwen3.8-Flash-Next has no checked profile in this release: [its notes](https://github.com/alesha-pro/Tundra/blob/main/downstream/looped/README.md).

## Flags

The flags are spelled the same for every model. A flag a model cannot take stops the start with a clear message, before any VRAM is taken.

| Flag | What it does |
| --- | --- |
| `--tp 1\|2\|4`, `--ep 1\|2\|4` | `--tp` splits every layer across 1, 2 or 4 cards. `--ep` gives each card its own share of the experts instead: Hy4.1-Flash only, run on two cards so far. |
| `--offload vram\|ram\|nvme` | Tiered expert offload: keep experts in VRAM, spill the cold ones to RAM, or stream them from NVMe. |
| `--specdec auto\|dflash2\|dfly\|dspark\|mtp\|off` | Speculative decoding. `auto` keeps the drafter the profile names. |
| `--cvec file.gguf[:scale]` | Steer the model with a control vector. A negative scale steers away from it. `--cvec-scale` and `--cvec-layers FIRST:LAST` change the vector written before them. |
| `--no-vision`, `--no-prompt-cache`, `--no-tools`, `--no-thinking` | Switch off one of the defaults. Nano and Inkling have no Prompt Cache switch. |

```sh
bin/tundra serve --config hy41.json --tp 4 --offload ram --specdec dfly --cvec calm.gguf:0.8
bin/tundra serve --config qwen4.json --offload ram --cvec calm.gguf:0.8 --cvec formal.gguf:-0.4 --max-context 32768
```

## Model guides

Open a model for its files and a starting command. Each `.json` profile names the program and the files: [write it once](downstream/docs/BUILDING.md#export-a-tokenizer-and-write-the-config). Speeds are from one RTX 3090.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

DFlash-2 reached **359 tok/s on code** and **240 tok/s on prose** at 300 W. GPU Vision, saved prompt caches, sessions split across cards. The second command fetches the model's n-gram table. The third and fourth fetch the DFlash-2 drafter and pack it: name the pack in the profile as `"draft_model"`. [Results](downstream/docs/BENCHMARKS.md#qwen4-35b-a3b)
```sh
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "mmproj-Qwen4-35B-A3B-BF16.gguf" --local-dir models/qwen4
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" --local-dir models/qwen4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --include "model.safetensors" "config.json" --local-dir models/qwen4/dflash2
python3 terminal/tools/dflash2_pack.py models/qwen4/dflash2/model.safetensors models/qwen4/dflash2/config.json models/qwen4/dflash2.pack --q4_0
bin/tundra serve --config qwen4.json --specdec dflash2
```
</details>
<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

**420-455 tok/s** with DFlash-2 on a code prompt at 300 and 350 W, about 6.8-7.2x serial decode. GPU Vision, tools and thinking. For DFlash-2 add `"--draft", "models/glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"` to the `args` of the profile. [Model files and dependencies](engine/src/glimmer/sm86/README.md)
```sh
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF --include "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" --local-dir models/glimmer
bin/tundra serve --config glimmer.json --specdec dflash2
```
</details>
<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

A 49.7 GiB GGUF on one 24 GB card: hot experts stay in VRAM and the rest run from RAM. Pixtral Vision reads the `mmproj` file. `--expert-profile` files are opened read-only.
```sh
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "UD-Q4_K_XL/*.gguf" "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" "mmproj-BF16.gguf" --local-dir models/nano
bin/tundra serve --config nano.json --offload ram --specdec mtp
```
</details>
<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" width="22" alt="" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

Native `sm_86` GGUF kernels, a DSpark drafter and control vector steering. [Choose an Inkling build](downstream/docs/HARDWARE.md#inkling-2-mini-builds).
```sh
hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF --include "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" "mmproj-Inkling-2-Mini-BF16.gguf" "dspark-Inkling-2-Mini-Q8_0.gguf" --local-dir models/inkling
bin/tundra serve --config inkling.json --specdec dspark
```
</details>
<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash</b></summary>

Hot experts in VRAM, the rest in system RAM or streamed from NVMe. Add `--tp 2` or `--tp 4` for two or four cards. [Plan memory and placement](downstream/docs/HARDWARE.md#memory-and-placement)
```sh
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf" "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" --local-dir models/dsv41
bin/tundra serve --config dsv41.json --offload nvme
```
</details>
<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Hy4.1-Flash</b></summary>

Runs from GGUF on one, two or four cards, with the DFly drafter and Vision. No speeds are published yet. The files and the commands are in the [Quickstart](#quickstart-2-commands-to-run): `configs/launch.py` writes the profile for 1, 2 or 4 cards, and `--tp` takes the same number. [Memory and placement](downstream/docs/HARDWARE.md#memory-and-placement)

</details>

## Docs & License

[Benchmarks & Methodology](downstream/docs/BENCHMARKS.md) · [Building from source](downstream/docs/BUILDING.md) · [Hardware & Profiles](downstream/docs/HARDWARE.md) · [Modular architecture](https://github.com/alesha-pro/Tundra/blob/main/docs/MODULAR_ARCHITECTURE.md) · [Upstream review](downstream/sync/sync.sh) · [Third-Party Licenses](THIRD_PARTY_LICENSES.md)

[MIT License](LICENSE). Built on [Strata](https://github.com/Niko1221/Strata) with thanks to Niko1221 and the Strata contributors. See [NOTICE](NOTICE) for credits.<br>NVIDIA is a trademark of NVIDIA Corporation. Ampere refers to the NVIDIA GPU architecture. No affiliation or endorsement is implied.
