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
pins the path, finding and SHA-256 of 45 dpct headers and 21 readmes.
Both parents are checked for commit markers from the base through HEAD.
The unchanged prior fork commit d5ab53cf4 is reported separately. The
strict check also rejects that historical attribution. No other commit
can inherit it. The root texts must match the renderer, including the
original MIT grant and both credits.
Pass --binary to scan an actual linked executable with nm and cuobjdump.
A source pass alone gives no binary assurance.

The renderer requires a new directory. Its defaults are shuntmod and
alesha-pro/shuntmod. Override with --name NAME and --owner OWNER. Copy the
applicable third-party texts referenced by the rendered index into the
release package. A header scan cannot establish the origin of unmarked
code. Inspect provenance and the actual package separately.
