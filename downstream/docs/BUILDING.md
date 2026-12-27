# Building Tundra v0.1.0

[Overview](../../README.md) · [Hardware](HARDWARE.md) · [Benchmarks](BENCHMARKS.md)

Start in a source checkout with a compatible NVIDIA driver, the CUDA 12.8
toolkit, CMake 3.31.10, Ninja and Python 3.10+. Keep Vision enabled. Use
a separate build directory for each architecture and geometry.

| Preset | Native CUDA targets | Choose for |
| --- | --- | --- |
| `ampere-first` | `sm_86` | GeForce RTX 30 series or RTX A6000 |
| `ampere-pair` | `sm_86` and `sm_80` | One build for both chip families |
| `ampere-80` | `sm_80` | A100 |

The presets build Release binaries with native SASS and the `q4_lite`
geometry. The pair preset selects two architectures, independent of
the number of GPUs installed. Run preset commands from `engine/`.

## Linux x86_64

On Ubuntu 22.04 or newer, install CUDA first. Then run from the repository root.

```sh
sudo apt-get install build-essential git ninja-build python3-venv libssl-dev libgomp1
python3 -m venv .venv
. .venv/bin/activate
python -m pip install cmake==3.31.10 -r terminal/requirements.txt
export CUDAToolkit_ROOT=/usr/local/cuda-12.8
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$CUDAToolkit_ROOT/lib64:${LD_LIBRARY_PATH:-}"
(cd engine && cmake --preset ampere-first && cmake --build --preset ampere-first -j 10)
engine/build/ampere-first/bin/tundra --version
cmake --build engine/build/ampere-first --target SpillGate -j 10
```

Use the same preset name for configure and build. For example, to add
A100 support alongside the RTX targets, run

```sh
(cd engine && cmake --preset ampere-pair && cmake --build --preset ampere-pair -j 10)
```

For A100 alone substitute `ampere-80` in both places. Use the corresponding
directory under `engine/build/` in the examples below.

### Additional SM86 engines

The Linux SM86 archive includes two optional programs beyond the
standard presets. Use a C++20 host compiler with OpenMP support and
OpenSSL development headers. For a source build, run the following
after setting up the Linux environment.

```sh
cd engine
cmake --preset ampere-first -DSTRATA_NANO_SM86=ON -DSTRATA_GLIMMER_SM86=ON
cmake --build --preset ampere-first -j 10
cmake --build build/ampere-first --target SpillGate -j 10
cd ..
```

Keep `nemochonk/tundra-nano-tp-probe` next to `nemochonk/tundra-nemochonk-sm86`.
This engine reads a Nano safetensors directory. Pixtral BF16 can run on
GPU or CPU. The SM86 runner treats `--expert-profile` as a read-only
input. Avoid passing that text profile to the standard Nano executable.

```sh
engine/build/ampere-first/nemochonk/tundra-nemochonk-sm86 --model models/nano --port 8080
```

Keep `glimmer/sm86/tundra-glimmer-tp-probe` next to `glimmer/sm86/tundra-glimmer-sm86`.
The [SM86 frontend](../../engine/src/glimmer/sm86/README.md) uses its own
protocol. Even with GGUF weights, `--model-dir` needs a `packed-int4/`
subdirectory with the tokenizer, chat template, model and processor
configs, and the vision weights. Install `tokenizers` and `safetensors`
plus a matching PyTorch and torchvision (0.27 or newer for torchvision).
The Python requirements include Jinja2 and Pillow. The SM86 image
reader loads `packed-int4/model-00004-of-00004.safetensors` for Vision.

```sh
python engine/src/glimmer/sm86/glimmer_serve.py serve --model-dir models/glimmer \
  --runner engine/build/ampere-first/glimmer/sm86/tundra-glimmer-sm86 \
  --gguf target.gguf --draft-gguf draft.gguf --capacity 8192 --vision-device auto
```

In the archive, use `python glimmer_serve.py` and omit `--runner` to
select the adjacent executable. Replace both GGUF names with matching
weights. Use `--no-draft` instead of `--draft-gguf draft.gguf` for Base.

## Windows x64


Open Developer PowerShell for Visual Studio 2022 with the x64 C++ toolchain.
Select CUDA 12.8 as `CUDA_PATH`. Keep the x64 developer shell open for
the MSVC compiler, the OpenMP redistributable and the symbol tools.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install cmake==3.31.10 ninja -r terminal/requirements.txt
$env:CUDAToolkit_ROOT = $env:CUDA_PATH.Replace("\","/")
Set-Location engine
cmake --preset ampere-first
cmake --build --preset ampere-first -j 10
Set-Location ..
.\engine\build\ampere-first\bin\tundra.cmd --version
```

To check and package the seven default programs, run from the repository root.
Use an unused output directory.

```powershell
python -m pip install -r terminal/requirements-dev.txt
python -m pytest -q tools/ampere_gate downstream
cmake --build engine/build/ampere-first --target SpillGate
python downstream/ci/package.py engine/build/ampere-first --version 0.1.0 --arch 86 --out dist
```

The Windows ZIP includes the CUDA 12 runtime, cuBLAS, cuBLASLt and Microsoft
OpenMP. The machine running it needs an NVIDIA driver, Python and the packages
in requirements.txt. The CUDA toolkit and Visual Studio are build dependencies.
For a paired build, use the ampere-pair preset and `--arch pair`.

Use `tundra-glimmer.exe` with GGUF, DFlash-2 and CPU vision on Windows.
The separate `STRATA_GLIMMER_SM86` runner still requires Linux. Its weight
loader verifies mapped files with OpenSSL. Its tensor parallel probe needs
POSIX process creation, timeout handling and /proc/self/exe.

For the optional Nano safetensors program, add `-DSTRATA_NANO_SM86=ON`
when configuring ampere-first. Build target `strata-nemochonk-sm86` and keep
`tundra-nano-tp-probe.exe` beside `tundra-nemochonk-sm86.exe`. Start with one GPU. The four-GPU peer probe
and CPU affinity code are Linux-only. A kernel benchmark does not establish
full-model throughput or memory requirements.

The packaged executables use `tundra` and `tundra-*`. CMake target
names, component IDs and engine protocol identifiers retain the upstream
spelling. Existing run configs can use either filename. When both exist
in the same folder, the launcher prefers the tundra program.

## Serve a model with a run config

Use a trusted configuration file with an `exe` matching your binary.
Qwen4 uses the native `tundra` program. The Python launcher lives in `bin/`. Keep its pack, native GGUF, tokenizer, PLE and
draft paths consistent with the weights you downloaded. The standard
Nano GGUF path uses `nemochonk/tundra-nemochonk`. The separate `ncx`
program for NemoChonk .strata packs is outside the presets.

For the Linux archive, install `requirements.txt` at the archive root.
The executables sit at that root, so replace `engine/build/ampere-first/`
with `./` in the paths below. Use `.exe` for Windows executables. The
archive does not include the source-only Ling option.

### Export a tokenizer and write the config

This example uses the standard `tundra-glimmer` with an image projector.
It is independent of the SM86 frontend described above. Check the model
terms and disk space. Install the Hugging Face CLI with
`python -m pip install huggingface_hub` and fetch both files.

```sh
hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF --revision 50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1 --include "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf" "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf" --local-dir models/glimmer
mkdir models/glimmer/tokenizer
engine/build/ampere-first/tundra-glimmer --export-tokenizer models/glimmer/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf models/glimmer/tokenizer
```

Save this as `run.json` at the repository root. Keep the working directory
there for the following commands. This example uses CPU Vision to leave
more memory on the card. Use `gpu` if the reader fits.

```json
{
  "exe": "engine/build/ampere-first/tundra-glimmer",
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
engine/build/ampere-first/bin/tundra serve --config run.json --host 127.0.0.1 --port 8080 --plan
engine/build/ampere-first/bin/tundra serve --config run.json --host 127.0.0.1 --port 8080
```

On Windows use `.\engine\build\ampere-first\bin\tundra.cmd` with the
same arguments. Wait for the server to be ready, then open
`http://127.0.0.1:8080/` or use `http://127.0.0.1:8080/v1` as the API base.
Stop the foreground server with Ctrl+C. Check old configs first with
`python downstream/compat/check_hf_configs.py run.json`.

## Optional settings

The branded `TUNDRA_*` variables map to the engine's `STRATA_*`
settings. If both names are set, the branded value takes precedence.
Keep the existing engine names in run configs.

| Option | Scope | Effect |
| --- | --- | --- |
| `-DSTRATA_WINDOW_MAX_T=64` | CMake | Compile wide Qwen4 kernels in a separate `q4_lite` build. Split sessions also work at the default width. |
| `STRATA_HEAD_IL16=1` | Runtime | Opt into the wide Qwen4 head dispatch. |
| `STRATA_ROUTE_PLAN16=1` | Runtime | Opt into the 16-wide routing plan. |
| `STRATA_INK_VERIFY_IQ=1` | Runtime | Opt into IQ verification for Inkling. |
| `STRATA_INK_GGUF_COMPACT=1` | Runtime | Enable compact CUDA requantization for Inkling GGUF. |

These switches change the work done by the engine. Check output IDs,
memory and speed on your own prompts before adopting them.

## Check a build and import upstream changes

Run `cmake --build engine/build/ampere-first --target SpillGate` to check
the build against the pinned upstream baseline. To check active kernels,
configure with `-DACTIVE_KERNEL_TRACES=/absolute/path/trace.json` and
use traces matched to the binaries. `SpillGateStrict` includes every
upstream object. Without a trace, the compiler report alone cannot
show which kernels ran. See [measurements](BENCHMARKS.md#spillgate-and-cupti).

Strata releases are no longer imported automatically. To read one, add
an `upstream` remote pointing to `https://github.com/Niko1221/Strata.git`
and run `downstream/sync/sync.sh review "$TAG"` with `TAG` set to that
release. It lists what changed and merges nothing. Use `--offline` with
a local tag or a file-only remote. Port a change by hand, then run
`downstream/sync/sync.sh check`. See [Upstream Sync](UPSTREAM-SYNC.md).

## HTTP clients

Check `/health` for service `tundra` and version `0.1.0`. Read
`product_version` in `/props` for the release and `engine_build` for engine
compatibility. New keys start with `sk-tundra-`. Existing configured keys
still work. Send `"tundra_mcp": true` to opt in to server tools on chat
requests. Tool events use `tundra_mcp` and tool images use
`tundra-tool-media:`. Tool diagnostics use `tundra_rejected_tool_calls`
and `tundra_unread_tool_markup`. Update custom Prometheus queries to use
the `tundra:` prefix. Standard vLLM metrics keep their names.
