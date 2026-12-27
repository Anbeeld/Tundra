<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="downstream/brand/assets/tundra-wordmark-dark.svg">
    <img src="downstream/brand/assets/tundra-wordmark-light.svg" width="420" alt="Tundra">
  </picture>
</p>
<h3 align="center">Ampere-first LLM inference engine.</h3>
<p align="center"><a href="#why-tundra">Why Tundra</a> · <a href="#install">Install</a> · <a href="#models">Models</a> · <a href="#hardware">Hardware</a> · <a href="downstream/docs/BENCHMARKS.md">Benchmarks</a> · <a href="downstream/docs/BUILDING.md">Build</a></p>
<p align="center">
  <img src="https://img.shields.io/badge/NVIDIA_Ampere-sm__86_%2F_sm__80-0369A1?labelColor=0F172A" alt="NVIDIA Ampere sm_86 / sm_80">
  <img src="https://img.shields.io/badge/CUDA-12.8-0284C7?labelColor=0F172A" alt="CUDA 12.8">
  <img src="https://img.shields.io/badge/Linux_%26_Windows-x86__64-0369A1?labelColor=0F172A" alt="Linux and Windows x86_64">
  <a href="https://github.com/alesha-pro/Tundra/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/version-v0.1.0-0284C7?labelColor=0F172A" alt="v0.1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0369A1?labelColor=0F172A" alt="MIT License"></a>
</p>

**Run fast local models on the NVIDIA Ampere GPUs you already own, on Linux and Windows.** Load standard GGUF weights on GeForce RTX 30 series, RTX A6000 or A100, open the built-in web chat or connect any OpenAI-compatible app, and scale across one, two or four cards.

## Why Tundra

- **Tuned natively for Ampere.** CUDA 12.8 kernels target `sm_86` and `sm_80`, with zero spills across 353 profiled RTX 3090 kernels. One RTX 3090 reached **420–455 tok/s** on Muse-Glimmer 1.5 30B and **359 tok/s** on Qwen4-35B-A3B for code, and **151–158 tok/s** on Inkling 2 Mini for prose. With native tensor parallelism, Hy4.1-Flash reached **188 tok/s** on 4× RTX 3090. [See the runs](downstream/docs/BENCHMARKS.md).
- **Run models larger than your VRAM.** Keep frequently used experts on the GPU and stream the rest from system RAM (`--offload ram`) or NVMe (`--offload nvme`). Split layers across cards with `--tp 2` or `--tp 4`.
- **Chat or build an app.** Switch between Arctic Light and Polar Night in the WebUI, or connect through the OpenAI- and Anthropic-compatible `/v1` API. Vision, prompt caching, tool calling and thinking are on by default for supported models. Steer responses with `--cvec`.
- **Prebuilt for Linux and Windows.** Use GGUF weights without repacking. The Windows ZIP includes the CUDA 12.8 runtime. Both packages are MIT licensed.

## Install

Start with a current NVIDIA driver and Python 3.10+ on an `sm_86` card. For A100, [build for sm_80](downstream/docs/BUILDING.md).

### Linux x86_64

Ubuntu 22.04+ or equivalent, glibc 2.34+ and CUDA 12.8 runtime libraries.
```sh
curl -fLO https://github.com/alesha-pro/Tundra/releases/download/v0.1.0/tundra-0.1.0-linux-x86_64-cuda12.8.tar.gz
mkdir tundra && tar -xzf tundra-0.1.0-linux-x86_64-cuda12.8.tar.gz -C tundra && cd tundra
python3 -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt huggingface_hub && bin/tundra --version
```

### Windows 10/11 x64

Run in Command Prompt (`cmd.exe`) with Python on your PATH.

```bat
curl.exe -fLO https://github.com/alesha-pro/Tundra/releases/download/v0.1.0/tundra-0.1.0-windows-x86_64-cuda12.8.zip
mkdir tundra && tar.exe -xf tundra-0.1.0-windows-x86_64-cuda12.8.zip -C tundra && cd tundra
python -m venv .venv && call .venv\Scripts\activate.bat && python -m pip install -r requirements.txt huggingface_hub && bin\tundra.cmd --version
```

Choose a model below. Once it starts, open **http://127.0.0.1:8080/** or point your client at `http://127.0.0.1:8080/v1`.

## Models

Hy4.1 generates its own profile. For the other models, [create the named JSON profile](downstream/docs/BUILDING.md#export-a-tokenizer-and-write-the-config) with your local file paths before serving. On Windows, replace `python3` with `python` and `bin/tundra` with `bin\tundra.cmd`.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

**359 tok/s on code** and **240 tok/s on prose** on one RTX 3090. Set `draft_model` to `models/qwen4/dflash2.pack` for DFlash-2.
```sh
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF --include "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" "mmproj-Qwen4-35B-A3B-BF16.gguf" --local-dir models/qwen4
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf" --local-dir models/qwen4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --include "model.safetensors" "config.json" --local-dir models/qwen4/dflash2
python3 terminal/tools/dflash2_pack.py models/qwen4/dflash2/model.safetensors models/qwen4/dflash2/config.json models/qwen4/dflash2.pack --q4_0
bin/tundra serve --config qwen4.json --specdec dflash2

# Or with your own control vector
bin/tundra serve --config qwen4.json --specdec dflash2 --cvec calm.gguf:0.8
```
</details>
<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

**420–455 tok/s on code** on one RTX 3090. Add `"--draft", "models/glimmer/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"` to the profile’s `args`. [Model guide](engine/src/glimmer/sm86/README.md)
```sh
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF --include "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf" --local-dir models/glimmer
bin/tundra serve --config glimmer.json --specdec dflash2
```
</details>
<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Hy4.1-Flash</b></summary>

**188 tok/s** on a short coding prompt on 4× RTX 3090 with native tensor parallelism. Download once, then run the pair of commands for your GPU count.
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
</details>
<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" width="22" alt="" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

**151–158 tok/s** on prose with DSpark and IQ3_XXS or IQ2_S on one RTX 3090. [Choose an Inkling build](downstream/docs/HARDWARE.md#inkling-2-mini-builds).
```sh
hf download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF --include "Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf" "mmproj-Inkling-2-Mini-BF16.gguf" "dspark-Inkling-2-Mini-Q8_0.gguf" --local-dir models/inkling
bin/tundra serve --config inkling.json --specdec dspark
```
</details>
<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

Run a **49.7 GiB** GGUF on a **24 GB** GPU with RAM offload and Pixtral Vision.
```sh
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF --include "UD-Q4_K_XL/*.gguf" "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" "mmproj-BF16.gguf" --local-dir models/nano
bin/tundra serve --config nano.json --offload ram --specdec mtp
```
</details>
<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash</b></summary>

Stream experts from NVMe on one card or [split the model across GPUs](downstream/docs/HARDWARE.md#memory-and-placement).
```sh
hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf" "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" "mmproj-DeepSeek-V4.1-Flash-1214-Q8_0.gguf" --local-dir models/dsv41
bin/tundra serve --config dsv41.json --offload nvme

# Or on four GPUs
bin/tundra serve --config dsv41.json --tp 4 --offload nvme
```
</details>

## Hardware

- **RTX 3060 12 GB, RTX 3080 / 3080 Ti** (`sm_86`) · Start with a compact quantization and RAM offload.
- **RTX 3090 / 3090 Ti, RTX A6000** (`sm_86`) · Use the prebuilt archives for one or more cards.
- **A100** (`sm_80`) · Build with the `ampere-80` preset. [Hardware & Profiles](downstream/docs/HARDWARE.md)

## Docs & License

[Benchmarks & Methodology](downstream/docs/BENCHMARKS.md) · [Hardware & Profiles](downstream/docs/HARDWARE.md) · [Building from source](downstream/docs/BUILDING.md) · [Third-Party Licenses](THIRD_PARTY_LICENSES.md)

[MIT License](LICENSE). Built on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors. [Upstream sync](downstream/sync/sync.sh) · [Credits](NOTICE)
