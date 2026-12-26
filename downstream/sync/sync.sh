#!/usr/bin/env bash
# shuntmod v2 is a standalone tree. Nothing here integrates Strata for you.
#   sync.sh review vX.Y.Z [--offline] [-- path...]   import one upstream tag for reading, list what changed
#   sync.sh check [--build]                          local gates for a change that was ported by hand
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
die() { echo "STOP: $*" >&2; exit 1; }
usage="usage: sync.sh review vX.Y.Z [--offline] [-- path...] | sync.sh check [--build]"
# The last Strata tree that was imported whole, release 0.2.43.
fork=5a390ff9c9b4091b4dfa290328e0588fcdf18537
mode=${1:-}
if (($#)); then shift; fi
cd "$(git rev-parse --show-toplevel)"
dir=downstream/sync
case $mode in
review)
    tag=${1:-}
    if (($#)); then shift; fi
    offline=0
    paths=()
    while (($#)); do
        case $1 in
            --offline) offline=1 ;;
            --) shift; paths=("$@"); break ;;
            *) die "$usage" ;;
        esac
        shift
    done
    [[ $tag =~ ^v[0-9]+(\.[0-9]+){2,3}$ ]] || die "invalid version"
    ref=refs/tags/up/$tag
    if ! git show-ref --verify --quiet "$ref"; then
        if ((offline)); then
            # Use a local tag or a file-only upstream.
            if git show-ref --verify --quiet "refs/tags/$tag"; then
                git update-ref "$ref" "$(git rev-parse "refs/tags/$tag")" ""
            else
                GIT_ALLOW_PROTOCOL=file git fetch --no-tags upstream "refs/tags/$tag:$ref"
            fi
        else
            git fetch --no-tags upstream "refs/tags/$tag:$ref"
        fi
    fi
    # Start from the newest tag reviewed earlier, or from the fork point.
    from=$fork
    while read -r old; do
        if [[ $old != "$ref" ]] && git merge-base --is-ancestor "$old" "$ref"; then from=$old; fi
    done < <(git for-each-ref --sort=version:refname --format='%(refname)' refs/tags/up/)
    git cat-file -e "$from^{commit}" 2>/dev/null || die "missing history for $from, fetch the full repository"
    echo "Strata $tag against ${from#refs/tags/up/}"
    git log --oneline --no-merges "$from..$ref" -- ${paths[@]+"${paths[@]}"}
    git diff --stat "$from" "$ref" -- ${paths[@]+"${paths[@]}"}
    echo "Nothing was merged. Read a change with: git diff $from $ref -- <path>"
    echo "Port an idea by hand on a topic branch, then run: $dir/sync.sh check"
    ;;
check)
    build=0
    while (($#)); do
        case $1 in
            --build) build=1 ;;
            *) die "$usage" ;;
        esac
        shift
    done
    python3 "$dir/modular_check.py"
    python3 "$dir/disable_upstream_workflows.py" --dry-run
    python3 downstream/gate/check_licenses.py
    python3 configs/ampere-profiles/validate_profiles.py
    python3 -m pytest -q tools/ampere_gate
    if ((build)); then
        out=${SHUNTMOD_SYNC_BUILD:-"$PWD/engine/build/ampere-first"}
        (cd engine && cmake --preset ampere-first -B "$out" -DAMPERE_FAST_DRIVER=OFF \
            -DSTRATA_NANO_SM86=ON -DSTRATA_GLIMMER_SM86=ON &&
            cmake --build "$out" --target SpillGate -j "${CMAKE_BUILD_PARALLEL_LEVEL:-10}")
    fi
    echo "Local gates passed."
    ;;
v*)
    die "automatic import is retired. To read a release run: sync.sh review $mode"
    ;;
*)
    die "$usage"
    ;;
esac
