# Import a Strata release

Use a full, disposable build checkout on Linux with a local `main` branch,
the CUDA 12.8 build tools, pytest, jsonschema and the Terminal requirements.
A sync runs code from the merged tree. Inspect the tag and incoming changes
first. Use an isolated machine with no signing keys or production services.

## Before the first public push

Keep Actions off while creating the independent repository. Check the
workflow inventory with `python3 downstream/sync/disable_upstream_workflows.py --dry-run`.
It makes no network request. After the workflows exist, a maintainer with
the appropriate access can use `--apply` against `alesha-pro/shuntmod`, then
`--check` with read access. Review the five names before enabling Actions.
A missing, renamed or unrecognized workflow stops the import. Never grant
untrusted pull requests access to your own build hosts.

## Routine import

```sh
git remote add upstream https://github.com/Niko1221/Strata.git
git remote get-url upstream
git switch main
downstream/sync/sync.sh v0.2.44 --min-age-hours 72
```

Add the remote once. Substitute a reviewed release tag. The import keeps
the tag under `refs/tags/up/`. Annotated tags use the tagger timestamp,
which is a claim by the author. Lightweight tags use first observation in
this clone. For an urgent fix, pass `--allow-fresh`. The default age is
72 hours. Tags that move or go backwards need manual review.

The script creates `upstream-sync/<tag>` off main. It keeps our README and
AGENTS file. If the merge stops, inspect `git status`, resolve and stage
each file and run the same command with `--continue`. Use `git merge --abort`
to discard the pending merge. Changes to Actions require separate review.
The script checks remote workflow state, settings, the overlay size, all
profiles, the Ampere tests and a Release SpillGate build before committing
locally. Set `SHUNTMOD_SYNC_BUILD` to an absolute directory to put the build
on another disk. It never pushes. Merge by PR with both parents intact.
Keep the import tag local. Record any conflict decisions and the external
model test results with the PR.

## Line budget

`python3 downstream/sync/diff_budget.py` reports every tracked addition
and deletion outside `downstream/` relative to `upstream.rev`, including
README and workflow files. Stage new files before measuring. A binary
change fails. The absolute 20-line goal is **already exceeded** by the
initial infrastructure overlay (3,266 lines). The transitional CI and
sync mode `--against-w5` charges positive increases separately for additions
and deletions per path over that frozen inventory. Exact installed copies
of the two CI templates are reported separately. Drift fails. It prints the
absolute total. This is a size check. Equal-sized edits require review.
Move hooks into the overlay as upstream integration points become available.

Run `python3 -m pytest -q downstream/sync` for the offline rehearsal.
It uses a disposable Git history, a simulated workflow registry and a
small CMake target. The real import always invokes the project's SpillGate.
