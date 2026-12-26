# Source and distribution checks

Run from a Git checkout containing the upstream 0.2.43 commit.

    python3 -m unittest discover -s downstream/gate
    python3 downstream/gate/check_licenses.py --strict-all
    python3 downstream/gate/check_licenses.py --binary build/flash/strata
    python3 downstream/legal/render.py build/legal-stage

The strict tree check includes inherited product names in documentation
and non-MIT SYCL vendor headers. It fails on the original distribution.
The integration check prints these findings and accepts only the exact
unchanged baseline files for those two categories. Missing notices,
changed hooks, restricted source headers or new public markers still fail.
The baseline at downstream/gates/upstream-0243-license-baseline.json
pins the path, finding and SHA-256 of 45 dpct headers and 20 readmes.
The root README is checked on every run. The commit scan covers every
branch merged since the upstream release. It has no exceptions.
The root texts must match the renderer, including the original MIT grant
and both credits.
Pass --binary to scan an actual linked executable with nm and cuobjdump.
A source pass alone gives no binary assurance.

## Modular spill check

    cmake --build engine/build/ampere-first --target ModularSpillGate

SpillGate audits every CUDA object in the build closure of the products.
The modular targets of `engine/cmake/ModularShuntmod.cmake` are part of
that closure, whether a product links them or not. `modular_spills.py`
runs before SpillGate and holds the modular tree to a stricter rule.
Each device entry compiled from `engine/src/modular/`, `engine/src/tp/`
or `engine/tests/modular/` must report 0 bytes stack frame, 0 bytes spill
stores and 0 bytes spill loads. No upstream allowance applies. A modular
CUDA object outside the SpillGate closure fails the check. The report is
`modular-spills.json` in the build directory.

A kernel that keeps a local array on purpose has a stack frame with no
spill. Configure with `-DSHUNTMOD_MODULAR_STACK_FRAMES=report` to list such
entries without failing. Spills always fail.

## Release texts

The renderer requires a new directory. Its defaults are shuntmod and
alesha-pro/shuntmod. Override with --name NAME and --owner OWNER. Copy the
applicable third-party texts referenced by the rendered index into the
release package. A header scan cannot establish the origin of unmarked
code. Inspect provenance and the actual package separately.
