# Build a release candidate

The two files in `downstream/ci` are templates. Copy them to
`.github/workflows/` in the independent project when ready. Keep the copies
identical. Review inherited workflows first (see `UPSTREAM-SYNC.md`).
Require the Linux check on the main branch and on the merge queue.
These jobs run on hosted machines with no visible GPUs. Neither workflow
can publish a release.

The Linux CI job builds sm_86 with CUDA 12.8 and checks all seven programs.
The source audit uses the upstream provenance list. The binary audit permits
two legacy names in specific programs. `inkling-tokens.txt` lists GCC 11's
local symbol for the four GGUF control names at
`engine/src/inkling2/ink_gguf_loader.h` and its demangled suffix.
`vision-tokens.txt` lists the exact former tower selector in
`terminal/tools/vision/strata_vision.cpp`. Runtime symbols and the MMQ
check have no new exceptions.
The MMQ check uses sass_names.py to stream cuobjdump output, keeping only
function headers for the scanner. It requires an exact multiset match with
the resource dump so a truncated disassembly cannot pass.

Dispatch the release job from a reviewed commit with a numeric version.
Each target produces an independent artifact containing both sm_86 and
sm_80 in one archive, a SHA256SUMS file and signing templates. Use a
separate folder per platform. The candidate needs CUDA 12.8 libraries
on the system library path, a compatible driver, Python and the included
requirements. Windows also needs the MSVC x64 runtime. It includes the
Terminal for serving existing configs, without the desktop app, Python
interpreter, model weights or a setup installer. The archive version
identifies the release candidate. The CLI reports the embedded Terminal
version and engine build.

## Local Linux rehearsal

```sh
(cd engine && cmake --preset ampere-pair && cmake --build build/ampere-pair --target SpillGate -j 10)
python3 downstream/ci/package.py engine/build/ampere-pair --version 0.2.43
python3 tools/packaging/release/scan_tar_abi.py dist/*.tar.gz --ceiling 2.34
(cd dist && sha256sum -c SHA256SUMS)
```

Use a new output directory for each run (`--out`). The packaging step
checks the SASS targets with cuobjdump, removes build paths from staged
Linux programs, hashes each file, verifies the unpacked component and
parses the generated candidate feed. The release workflow runs SpillGate
on Linux. Windows checks image targets, hashes and the unpacked launcher.
Do not infer Windows spill counts from Linux measurements.

## Offline signing

The manifest has a null signature. The detached signature file contains
placeholders. Nothing in CI reads a private key. Before release, verify
the trusted build and hashes, unpack into a separate directory per target,
run the real device and model checks, then follow `tools/packaging/UPDATES.md`.
Use `tools/packaging/feed_tool.py sign-package` with the offline project key
on each reviewed folder. Repack the signed folders with `pack-engine`,
using a shuntmod prefix and the correct archive format for each OS.
Regenerate the feed from these new entry files with `build-feed`, a higher
sequence and an expiry. Check `verify-feed` with the trusted public key.
Regenerate checksums after signing and repacking. Never distribute the
unsigned template or reuse its hashes as a signed update.
