<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="downstream/brand/assets/shuntmod-wordmark-dark.svg">
    <img src="downstream/brand/assets/shuntmod-wordmark-light.svg" width="420" alt="shuntmod">
  </picture>
</p>

<h3 align="center">Ampere-first LLM inference engine.</h3>
<p align="center">A software shunt mod, no soldering.</p>

<p align="center">
  <a href="#why-shuntmod">Why shuntmod</a> · <a href="#models">Models</a> ·
  <a href="#install"><b>Install</b></a> · <a href="#hardware">Hardware</a> ·
  <a href="downstream/docs/BENCHMARKS.md">Benchmarks</a> · <a href="downstream/docs/BUILDING.md">Build</a>
</p>

<p align="center">
  <a href="#hardware"><img src="https://img.shields.io/static/v1?label=NVIDIA%20Ampere&amp;message=sm_86%20%2F%20sm_80&amp;color=FF4A1C&amp;labelColor=2B3038" alt="NVIDIA Ampere | sm_86 / sm_80"></a>
  <a href="#install"><img src="https://img.shields.io/badge/CUDA-12.8-FF4A1C?labelColor=2B3038" alt="CUDA | 12.8"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2B3038?labelColor=2B3038" alt="License | MIT"></a>
  <a href="https://github.com/Niko1221/Strata/tree/v0.2.43"><img src="https://img.shields.io/badge/Base-Strata%20v0.2.43-2B3038?labelColor=2B3038" alt="Base | Strata v0.2.43"></a>
</p>

**Run local models on the NVIDIA Ampere cards you already own**, from GeForce RTX 30 series to A100.
Built on [Niko1221/Strata v0.2.43](https://github.com/Niko1221/Strata/tree/v0.2.43), shuntmod runs native CUDA kernels for `sm_86` and `sm_80` and reads supported GGUF weights directly.

## Why shuntmod

- **Zero-spill Ampere kernels.** All 353 project kernels active in our RTX 3090 trace ran with zero register spills across 35,207 launches.
- **Fast code generation on one RTX 3090.** With DFlash-2, Glimmer 1.5 30B reached **420-455 tok/s** (6.8x-7.2x serial decode at 300-350 W). Qwen4-35B-A3B reached **359 tok/s** (+3.8% over stock Strata v0.2.43) and supports native split sessions. Its Vision logits matched stock byte for byte with CUDA 12.8 on both builds. Mistral 5 NemoChonk Nano runs out of the box with automatic Pixtral Vision on CPU. [See the runs](downstream/docs/BENCHMARKS.md).
- **Full stack on by default.** Supported models keep Prompt Cache, Tool Calling, Thinking and Vision. Compatible readers use the GPU or fall back to the CPU automatically.
- **Drop-in GGUF on Ubuntu 22.04+.** No repacking. The MIT-licensed engine tracks upstream Strata and uses CUDA 12.8, with glibc symbols up to 2.34.

## Models

Open a model for results on one RTX 3090 and a starting command. Run commands from the extracted Linux folder with your own model paths and configs.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

DFlash-2 reached **359 tok/s on code** and **240 tok/s on prose** at 300 W. Use GPU Vision, save and restore prompt caches, and resume sessions split across GPUs. [Results](downstream/docs/BENCHMARKS.md#qwen4-35b-a3b)

`bin/shuntmod serve --config qwen4.json`

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

**420-455 tok/s** with DFlash-2 on the same code prompt at 300 and 350 W, about 6.8-7.2x serial decode. GPU Vision, tools and thinking. [Model files and dependencies](engine/src/glimmer/sm86/README.md)

`python glimmer_serve.py serve --model-dir models/glimmer --gguf target.gguf --draft-gguf draft.gguf`

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

The SM86 server selected Pixtral BF16 on CPU automatically. Prompt caching, tools and thinking worked with defaults. It opens `--expert-profile` files read-only.

`./strata-nemochonk-sm86 --model models/nano --port 8080`

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" width="22" alt="" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

Native `sm_86` GGUF kernels use DP4A. All 633 entries in `ink_cuda_backend.cu` compiled with zero register spills. The engine supports a DSpark drafter and per-visit ControlBank steering. Set `STRATA_INK_VERIFY_IQ=1` to opt into grouped IQ verification.

Single-GPU benchmarks with public GSQ-RCO weights and DSpark are pending. To start the stdin server, run

`./strata-inkling --model inkling.gguf --serve`

</details>

<details>
<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash</b></summary>

Run the native `strata-dsv41` engine with a hot-expert cache in VRAM and room for the remaining weights in system RAM. [Plan memory and placement](downstream/docs/HARDWARE.md#memory-and-placement)

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Hy4.1-Flash</b> <sub>(coming soon)</sub></summary>

Work on `sm_86` is in progress. Integration follows qualification on one, two and four cards. [Hardware targets](downstream/docs/HARDWARE.md)

</details>

## Install

For the Linux x86_64 candidate, use Ubuntu 22.04+, Python 3.10+, CUDA 12.8 and an `sm_86` GPU. Verify the archive checksum before extracting.

```sh
mkdir shuntmod && tar -xzf shuntmod-0.2.43-linux-x86_64-cuda12.8.tar.gz -C shuntmod
cd shuntmod
python3 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
bin/shuntmod --version
```

The Windows x64 CUDA 12.8 archive targets SM 8.6. Install the NVIDIA driver, Python and the packages in requirements.txt. Run `bin\shuntmod.cmd --version`. Use `strata-glimmer.exe` for Glimmer. The separate Glimmer SM86 runner requires Linux.

Want to compile yourself (Linux or Windows)? See [Building from source](downstream/docs/BUILDING.md).

## Hardware

RTX 3060 (12 GB), RTX 3080 / 3080 Ti and RTX 3090 / 3090 Ti target `sm_86`.
For A100 (40 or 80 GB), build for `sm_80`.
Check [Hardware & Profiles](downstream/docs/HARDWARE.md) for single-card and multi-GPU setups.

## Docs & License

[Benchmarks & Methodology](downstream/docs/BENCHMARKS.md) · [Building from source](downstream/docs/BUILDING.md) · [Hardware & Profiles](downstream/docs/HARDWARE.md) · [Upstream Sync](downstream/sync/sync.sh) · [Third-Party Licenses](THIRD_PARTY_LICENSES.md)

[MIT License](LICENSE). Built on [Strata](https://github.com/Niko1221/Strata) with thanks to Niko1221 and the Strata contributors. See [NOTICE](NOTICE) for credits.<br>
NVIDIA is a trademark of NVIDIA Corporation. Ampere refers to the NVIDIA GPU architecture. No affiliation or endorsement is implied.
