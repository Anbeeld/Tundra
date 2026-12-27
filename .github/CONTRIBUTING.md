# Contributing to Tundra

Tundra is an **Ampere-first (`sm_86` / `sm_80`) MIT-licensed LLM inference engine** for Linux and Windows x86_64.

AI assistance is welcome as long as a human contributor understands every changed line, ran the checks themselves, and supplies real evidence.

## Quick Checklist

- [ ] **Title prefix:** Starts with `[Engine]`, `[Serve]`, `[Benchmark]`, `[Docs]`, or `[Other]`.
- [ ] **Focused scope:** One problem, one engine component or model adapter per PR.
- [ ] **Cleanroom & MIT-only:** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or non-commercial (`MITNC-1.0`) code.
- [ ] **Real evidence:** Exact commands, commit SHAs, GPU/VRAM/OS, and observed results (both decode and prefill for performance changes, plus parity/KL checks for kernel or numerics changes).
- [ ] **Ampere spill discipline:** CUDA kernel changes must pass `SpillGate` with zero new register spills on `sm_86`.

## Before Starting

1. Search [open and closed issues](https://github.com/alesha-pro/Tundra/issues) and [pull requests](https://github.com/alesha-pro/Tundra/pulls) first.
2. For large architectural changes, new model families, or default behavior changes, open an issue first to align on scope.
3. Focused bug fixes, Windows/Linux packaging fixes, docs improvements, and hardware/benchmark reports can go straight to a PR.

## Verification

Before opening a PR, run the relevant checks for the area you changed:

- **Source license & cleanroom check:** `python3 tools/check_licenses.py` (and `python3 tools/check_no_ggml.py --sources` if present)
- **Python / serve tests:** `pytest terminal/serve/`
- **CUDA spill gate (when touching CUDA kernels):** `cmake --build engine/build/ampere-first --target SpillGate`
- **Benchmarks / performance PRs:** Include exact hardware (GPU model, power limit, driver/CUDA version, CPU, RAM), exact `bin/tundra` command, and same-day A/B decode + prefill measurements.

See [downstream/docs/BUILDING.md](../downstream/docs/BUILDING.md) for Linux and Windows build instructions.
