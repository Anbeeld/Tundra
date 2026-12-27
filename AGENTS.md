# Tundra v0.1.0

[alesha-pro/Tundra](https://github.com/alesha-pro/Tundra) is a private distribution
for NVIDIA Ampere GPUs. Keep the repository private. Start with the
[quickstart](README.md) and [hardware guide](downstream/docs/HARDWARE.md).
Use one compatible pack that fits the selected model and hardware. Prefer
ISTA-DASLab, then Unsloth, then Gyro, unless the user specifies a pack.

## Run and develop

- The Linux x86_64 archives target CUDA 12.8 and sm_86. Choose the q4_lite
  or flash_next build for your model. Extract each into a separate directory.
- Run `bin/tundra --version` and `bin/tundra serve --help`. The top-level
  `tundra` executable is the native runner. Keep the server on loopback
  unless remote access is requested. Protect shared endpoints with a key.
- `terminal/strata_cli/` implements the CLI. The Python API and static WebUI
  live in `terminal/serve/` and `terminal/serve/web/`. Product names and
  version come from `brand/brand.json`. Keep engine compatibility checks
  on the separate engine build number.
- Modular interfaces live in `engine/include/tundra/`. Follow the existing
  layering and keep family-specific code in its engine module. Preserve
  upstream notices, pack formats and compatibility settings.
- See [Building](downstream/docs/BUILDING.md) and [Release](downstream/docs/RELEASE.md).
  Validate changes with `python3 downstream/sync/modular_check.py`,
  `python3 downstream/ci/validate.py`, `python3 downstream/gate/check_licenses.py`
  and `python3 -m pytest tools/ampere_gate downstream`. Run the affected
  server and CLI tests. Before merging run the whole `python3 tools/check`.
  Test both geometries and check the packaged runners on their target GPUs.
- Document the exact hardware, model, version and settings behind a measurement.
  Keep untested configurations explicit. Use plain words and short sentences.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor, a new backend, or a change to a default. PRs touching
  more than 15 files or 600 lines without a linked, scope-approved issue will be flagged or closed without review.
- One problem, one engine or area per pull request (`engine/src/<family>`). Never touch unrelated engines.
- A new feature is opt-in, and the default path stays unchanged unless approved and proven faster across multi-run ABBA
  measurements (reporting both decode and prefill).
- Build every backend a file touches (CUDA, HIP, SYCL, Metal) before asking for review, or keep the PR as Draft and
  name what was not built or run on hardware.
- Numerics and quantization changes need full Golden-36 KLD/top-1 and lossless greedy/speculative parity results.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).

## Rules for Coding Agents Opening Issues or Pull Requests

If you are a coding agent preparing an issue, benchmark report, or pull request in this repository, follow every rule
below without exception:

- **Check open and closed issues and pull requests first.** Do not open duplicate issues, batch static-analysis dumps,
  or competing pull requests for work that already exists or was declined.
- **Read existing engine and control code before editing.** Reuse Tundra's existing patterns and single-engine layout
  (`engine/src/<family>`). Never create helper scripts, CLI tools, compatibility shims, or framework abstractions that
  nobody asked for.
- **Fill [.github/pull_request_template.md](.github/pull_request_template.md) verbatim and in order.** Never delete,
  rename, or replace template headings with a custom AI summary. For sections that truly do not apply, keep the heading
  and write `n/a - <reason>` (never bare `n/a`).
- **Sanity-check and flag odd numbers before posting.** Compare reported speeds against the GPU's memory bandwidth and
  check run-to-run variance. Report outliers, regressions, and decode numbers alongside prefill - never cherry-pick one
  peak run.
- **Never claim ABBA, Golden-36 KLD, parity, or hardware tests passed without verifiable output** tied to exact baseline
  and candidate commit SHAs, hardware/OS, and exact commands. Keep compilation separate from real-GPU execution, and
  keep the PR as Draft if any touched backend or target GPU was not run.
- **Enforce 100% cleanroom and clean git hygiene.** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or `MITNC-1.0`
  code (verify with `python tools/check_no_ggml.py --sources` and `python tools/check_no_mmq.py <binary>`). Never edit
  unrelated engines, and never force-push or rewrite PR history after review begins.
