# Strata releases and the standalone tree

shuntmod v2 is a standalone tree. It started from Strata 0.2.43 and no
longer follows Strata release by release. Nothing merges or rebases this
tree onto Strata. There is no limit on how far `engine/` or `terminal/`
may differ from it, and no build fails because they differ.

A good idea from a later Strata release is ported by hand. It arrives as
a normal change with its own tests and measurements.

## What was retired

- The line budget of 700 lines for frequently changed files and 2500
  lines for the rest, with the tool that measured it.
- The recorded upstream revision and the CI steps that compared this tree
  with it, the settings register included.
- The script mode that merged a release tag into a branch.

The structural check below fails if any of them returns.

## Read a Strata release

```sh
git remote add upstream https://github.com/Niko1221/Strata.git
downstream/sync/sync.sh review v0.2.44
downstream/sync/sync.sh review v0.2.44 -- engine/src/kernels
```

Add the remote once. `review` stores the tag under `refs/tags/up/` and
lists the commits and files that changed since the last release you
reviewed, or since 0.2.43 the first time. Paths after `--` narrow the
list. It changes no branch and no file. A second run for the same tag
needs no network. For a tag that is already local, or for a file-only
remote, pass `--offline`.

## Port an idea

1. Read the change with the `git diff` command that `review` prints.
2. Write it for this tree on a topic branch. Follow the layout of the
   subsystem it belongs to. Take MIT code only, and keep the credit in
   `THIRD_PARTY_LICENSES.md` when code is copied rather than rewritten.
3. Run `downstream/sync/sync.sh check`. It runs the structural check, the
   workflow inventory, the license check, the profile validation and the
   Ampere tests. Add `--build` for a Release SpillGate build. Set
   `SHUNTMOD_SYNC_BUILD` to an absolute directory to put that build on
   another disk.
4. Open a pull request. Name the Strata release and commit the idea came
   from, and give the test results.

The script never pushes and never commits.

## Structural check

```sh
python3 downstream/sync/modular_check.py
```

| Check | Fails when |
| --- | --- |
| `decommissioned` | a retired file is back, a CI step compares the tree with Strata again, the sync script merges, rebases or pulls, or an installed shuntmod workflow differs from its template in `downstream/ci/` |
| `cleanroom` | a file of the modular tree names ggml, llama.cpp or MMQ code. Three names are allowed: the GGUF keys `tokenizer.ggml.*`, the old file magic `"GGML"` in quotes, and the `GGML_COMMON_DECL_*` and `GGML_COMMON_IMPL_*` switches of `strata/quant/strata-quant-common.h` |
| `layering` | a modular file breaks the subsystem graph |
| `paths` | a tracked file holds an absolute path of one build machine or one home directory |

Name one or more checks to run only those, for example `--layering --paths`.
Three files outside the modular tree carried a machine path before the
check existed. They are listed in the script, and the list can only shrink.

## Subsystem graph

The modular code lives in `engine/src/modular/<subsystem>/` with public
headers in `engine/include/shuntmod/<subsystem>/`. The build graph is
`engine/cmake/ModularShuntmod.cmake`.

| Subsystem | May include the headers of |
| --- | --- |
| `core` | nothing else |
| `plugins` | `core` |
| `parallel` | `core` |
| `experts` | `core` |
| `gpu_plugins` | `core`, `plugins`, `experts`, `parallel` |
| `adapters/<family>` | all of the above |

A public header includes only public headers. A source file reaches
another subsystem through its public headers, never through its private
files. Every public header has an include guard. A new subsystem or
adapter family is added to the build graph and to the check first.

## Inherited workflows

Keep Actions off while creating the independent repository. Check the
workflow inventory with `python3 downstream/sync/disable_upstream_workflows.py --dry-run`.
It makes no network request. After the workflows exist, a maintainer with
the appropriate access can use `--apply` against `alesha-pro/shuntmod`, then
`--check` with read access. Review the five names before enabling Actions.
A missing, renamed or unrecognized workflow fails the check. Never grant
untrusted pull requests access to your own build hosts.

## Rehearsal

Run `python3 -m pytest -q downstream/sync` for the offline rehearsal.
It uses a disposable Git history, a simulated workflow registry and a
small CMake target.
