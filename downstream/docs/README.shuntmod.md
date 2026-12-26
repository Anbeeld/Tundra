# shuntmod

LLM inference for 1x, 2x and 4x RTX 3090. A software shunt mod, no soldering.

Started from [Strata by Niko1221](https://github.com/Niko1221/Strata). MIT, history preserved.

shuntmod builds CUDA engines for Ampere. Use `ampere-first` for RTX 30 series
and RTX A6000 (sm_86). Use `ampere-pair` to include A100 (sm_80) in the same
binaries. The command line and server speak the Strata run-config format.
Keep the engine names in your JSON. The name is a joke about hardware mods.
Nothing here changes a card's firmware or power limit.

**Status** - candidate build. Treat the profiles as test requirements until a
matching model, quant and card count have a published run. A successful build
alone cannot tell you whether a model fits or whether a given path works.

## Linux archive

The Linux x86_64 candidate targets sm_86 and needs the CUDA 12.8 runtime
and cuBLAS, a compatible NVIDIA driver, Python 3.10 or newer, libcrypto.so.3
and libgomp.so.1. It includes the extra Nano and Glimmer SM86 runners.
Ling is a separate source option and is absent from this archive.

Verify the archive checksum first. The archive has no enclosing directory.
Run these commands from the folder containing the archive.

```sh
mkdir shuntmod && tar -xzf shuntmod-0.2.43-linux-x86_64-cuda12.8.tar.gz -C shuntmod
cd shuntmod
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bin/shuntmod --version
python glimmer_serve.py --help
```

## Build from source

Start in the repository root with Python 3.10 or newer, Git, a CUDA 12.8
toolkit and a compatible NVIDIA driver. Keep the toolkit on the runtime
library path. Use a fresh build directory when changing architectures.
The examples keep Vision enabled.

### Linux x86_64

On Ubuntu 22.04 install `build-essential python3-venv ninja-build` and the
CUDA toolkit first.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install cmake==3.31.10 -r terminal/requirements.txt
export CUDAToolkit_ROOT=/usr/local/cuda-12.8
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$CUDAToolkit_ROOT/lib64:${LD_LIBRARY_PATH:-}"
(cd engine && cmake --preset ampere-first && cmake --build --preset ampere-first -j 10)
engine/build/ampere-first/bin/shuntmod --version
cmake --build engine/build/ampere-first --target SpillGate -j 10
```

### Additional Linux sm_86 engines

Add `-DSTRATA_NANO_SM86=ON -DSTRATA_GLIMMER_SM86=ON` to the
`ampere-first` configure command. Install OpenSSL development headers
and OpenMP support. Build `ampere-products` and `SpillGate` in that directory.
Keep each probe beside its executable when copying the binaries.

* `nemochonk/strata-nemochonk-sm86` reads Nano safetensors. It uses
  `nc_tp_probe` and selects Pixtral vision automatically.
* `glimmer/sm86/strata-glimmer-sm86` uses `tp_probe` and the ATEM protocol.
  Run `glimmer_serve.py serve --model-dir MODEL_ROOT --runner PATH` with the
  path to that executable. The frontend, protocol and image helpers are
  in `engine/src/glimmer/sm86` and beside the packaged executable.
  See the [Glimmer requirements](../../engine/src/glimmer/sm86/README.md)
  for the Python dependencies. The stock Glimmer program keeps its own protocol.

Qwen4 split sessions work with the default window. To build the additional
wide Qwen4 kernels, configure a separate `q4_lite` build with
`-DSTRATA_WINDOW_MAX_T=64`. Wide head and routing dispatch require explicit
`STRATA_HEAD_IL16=1` or `STRATA_ROUTE_PLAN16=1` settings. Inkling IQ
verification and compact CUDA requantization are also opt-in, through
`STRATA_INK_VERIFY_IQ=1` and `STRATA_INK_GGUF_COMPACT=1` respectively.

### Windows x64

Open Developer PowerShell for Visual Studio 2022 with the x64 C++ toolchain.
Select CUDA 12.8 as `CUDA_PATH`. The Windows workflow is a build recipe.
Hardware qualification is pending.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install cmake==3.31.10 ninja -r terminal/requirements.txt
$env:CUDAToolkit_ROOT = $env:CUDA_PATH.Replace("\","/")
Set-Location engine
cmake --preset ampere-first
cmake --build --preset ampere-first -j 10
Set-Location ..
.\engine\build\ampere-first\bin\shuntmod.cmd --version
```

## Serve a model

With a trusted local run config, point `exe` at the matching program in
your build. For example, the Qwen4 binary is `strata` and the NemoChonk
GGUF binary is `nemochonk/strata-nemochonk`. The separate `ncx` program
for NemoChonk .strata packs is outside these presets. On Windows add `.exe`. In the
candidate archives all seven native programs are at the archive root.
Install `requirements.txt` there and use the launcher under `bin`.

For a new setup, here is a Muse Glimmer example. Review the model terms
and disk space before downloading. Install the Hugging Face CLI, fetch
the quant and its Vision projector, then export the tokenizer from the
GGUF. Windows users can run the same commands with the .exe suffix.

```sh
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF --revision 50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1 --include "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" --local-dir models/glimmer
mkdir models/glimmer/tokenizer
engine/build/ampere-first/strata-glimmer --export-tokenizer models/glimmer/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf models/glimmer/tokenizer
```

Save this as `run.json` at the repository root. Keep the working directory
there for the following commands. This example uses CPU Vision to leave
more memory on the card. Use `gpu` if the reader fits.

```json
{
  "exe": "engine/build/ampere-first/strata-glimmer",
  "cwd": ".",
  "backend": "cuda",
  "arch": "muse-glimmer",
  "model_name": "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS",
  "tokenizer": "models/glimmer/tokenizer",
  "args": [
    "--model", "models/glimmer/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
    "--ctx", "32768",
    "--mmproj", "models/glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
    "--vision-mode", "cpu"
  ],
  "glimmer_mmproj": "models/glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
  "glimmer_vision_device": "cpu"
}
```

```sh
engine/build/ampere-first/bin/shuntmod serve --config run.json --host 127.0.0.1 --port 8080 --plan
engine/build/ampere-first/bin/shuntmod serve --config run.json --host 127.0.0.1 --port 8080
```

On Windows use `.\engine\build\ampere-first\bin\shuntmod.cmd` with the
same arguments. Wait for the server to be ready, then open
`http://127.0.0.1:8080/` or use `http://127.0.0.1:8080/v1` as the API base.
Stop the foreground server with Ctrl+C. Check old configs first with
`python downstream/compat/check_hf_configs.py run.json`.

## Model profiles

The four columns are release requirements enabled by default in each
profile. "Required" means a missing feature blocks qualification. It says
nothing about whether the underlying model passed. Profiles cover one,
two, three and four cards in strict and fast-adaptive modes.

| Family | Vision | Prompt Cache | Tools | Thinking |
|---|---|---|---|---|
| Qwen4-35B-A3B | Required | Required | Required | Required |
| Mistral 5 Nano / NemoChonk 95B | Required | Required | Required | Required |
| Muse Glimmer 1.5 30B | Required | Required | Required | Required |
| Inkling 2 Mini | Required | Required | Required | Required |
| Hy4.1 Flash (planned, outside this build) | Required | Required | Required | Required |
| DeepSeek V4.1 Flash | Required | Required | Required | Required |

## Single RTX 3090 results at 300 W

Rates show prompt processing (PP) / generation (TG) in tokens per second.
Qwen4 uses PP2048 / TG prose / TG code. Loading time is excluded.
The shuntmod rows were measured on the `ae21c04cf` build.

| Model and workload | Stock Strata v0.2.43 | shuntmod | Token IDs and mean KL |
|---|---|---|---|
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS, Base | 3589.94 / 181.05 / 189.55 | 3713.17 / 187.54 / 189.04 | 2056/2056 across builds, KL unmeasured |
| Qwen4 same target, DFlash2 Q4_0 | 3369.67 / 234.60 / 345.60 | 3098.40 / 239.67 / 358.82 | 2056/2056 across builds, KL 0.00001292 on three first-token distributions |
| Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS, P1_code, 2183 in / 128 out | Unmeasured | Base 1761.62 / 61.75, DFlash2 Q4_K 1726.43 / 420.85 | 128/128 across modes, KL 0.005524 vs ggoracle over 1800 positions |
| Mistral 5 Nano MXFP4 q6all, 196 slots per layer, 2048 in / 128 out | Unmeasured | Base 227.67 / 64.60, MTP-3 218.09 / 53.70 | 128/128 across modes, KL unmeasured |

* Qwen4 rates are medians of four repeats. Base used separate runs.
  With DFlash2, shuntmod improved prose and code generation over stock
  but lost 8.05% on PP2048.
  The KL reference is stock with DFlash2. In a separate vision comparison,
  aligning the CUDA libraries to 12.8 reduced image KL from 0.45094 to zero.
* Glimmer compares serial and graph modes on one code prompt. The largest
  per-position KL was 1.294. Nano used one request per mode, with the first
  output token excluded from TG. MTP-3 was slower than the default Base
  mode on this single card. Neither row measures a speedup over stock.
* Two discrepancies also reproduce on v0.2.43. Qwen4 Base and DFlash2
  agree at 54/256 prose and 84/256 code positions within each build.
  The `mmvq_il_parity` test reports the same 133 IQ4_XS failures in both.

## Why not Basalt-Ampere / upstream?

Use upstream Strata for the desktop app, macOS, AMD, Intel and a wider
choice of models. [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere)
also targets these NVIDIA cards. Here the focus is CUDA 12, repeatable
single-card and multi-card comparisons, and preserving existing run
configs. We have no matched comparison with Basalt-Ampere yet.

## How we measure

- Publish the exact command, source revision, model hashes, quant, draft
  settings, power limits, GPU topology, KV type, batch and context.
- Alternate baseline and candidate runs on the same machine. Use the
  same prompt IDs and output limits. Report prefill and decode separately,
  TTFT, cold and warm cache, draft acceptance, and peak RAM and VRAM.
- Compare emitted IDs before claiming a speedup. Report differences.
  For strict runs compare logit bits too. Check full-vocabulary KL on
  identical teacher-forced tokens. Report the reference, mean and tails.
- Require real tool calls, thinking parsing, cache reuse and invalidation,
  and images. Recheck the active kernels on the actual binaries. Run
  `tools/ampere-gate release.json --output results.json` with your own
  inputs following `tools/ampere_gate/README.md`. Keep the raw results.

## Credits & upstream

Niko1221 and the Strata contributors built the server, loader, expert
streaming and much of the CUDA engine. We keep the upstream history and
merge fixes from Strata. Thanks to the original fork's contributors,
to ISTA-DASLab and Unsloth for quantized weights, to RadixArk for the
Qwen4 drafter and to the model authors. See `LICENSE`, the notices beside
the source files and the terms for each model pack. MIT applies to the
engine. Model weights have their own licenses.
