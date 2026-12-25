# Import a Strata release

Use a full, disposable build checkout on Linux with a local product branch,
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
git switch shuntmod/main
downstream/sync/sync.sh v0.2.44 --min-age-hours 72
```

Add the remote once. Substitute a reviewed release tag. The import keeps
the tag under `refs/tags/up/`. Annotated tags use the tagger timestamp,
which is a claim by the author. Lightweight tags use first observation in
this clone. For an urgent fix, pass `--allow-fresh`. The default age is
72 hours. Tags that move or go backwards need manual review.

The script branches `upstream-sync/<tag>` from the current local branch.
Use `--branch shuntmod/main` to select that branch explicitly. For local
rehearsals, `--offline` uses `up/<tag>`, a local tag or a file-only upstream.
It checks the workflow inventory without verifying remote Actions state.
Run the online check before publication. It keeps our README and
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
change or a file type change requires review. Three classes appear in the report.

- Files in `engine/src/glimmer/sm86/`, `engine/src/nemochonk/sm86/` and
  `third_party/project-maya/` are inventoried as isolated code and notices.
- Other additions are listed separately as standalone files.
- Changes and deletions in existing upstream files count against two
  limits based on the combined 0.2.43 tree. Frequently changed files
  (the HOT list and CMakeLists.txt) have 700 lines. The rest have 2450.
  The original Nano nc_main.cpp must always match upstream exactly.

Renames count as deletion plus addition. The first two classes cost zero.
Use `--limit N` for a tighter combined cap. Installed CI workflows must
match their templates exactly. Equal-sized edits still need review.

Run `python3 -m pytest -q downstream/sync` for the offline rehearsal.
It uses a disposable Git history, a simulated workflow registry and a
small CMake target. The real import always invokes the project's SpillGate.
