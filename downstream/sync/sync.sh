#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
die() { echo "STOP: $*" >&2; exit 1; }
hours=72
fresh=0
resume=0
tag=
while (($#)); do
    case $1 in
        --allow-fresh) fresh=1 ;;
        --min-age-hours) shift; hours=${1:?missing hours} ;;
        --continue) resume=1 ;;
        v*) [[ -z $tag ]] || die "one tag only"; tag=$1 ;;
        *) die "usage: sync.sh vX.Y.Z [--min-age-hours 72] [--allow-fresh] [--continue]" ;;
    esac
    shift
done
[[ $tag =~ ^v[0-9]+(\.[0-9]+){2,3}$ && $hours =~ ^[0-9]{1,6}$ ]] || die "invalid version or age"
cd "$(git rev-parse --show-toplevel)"
[[ $(git rev-parse --is-shallow-repository) == false ]] || die "fetch full history"
branch=upstream-sync/$tag
ref=refs/tags/up/$tag
dir=downstream/sync
if ((resume)); then
    [[ $(git branch --show-current) == "$branch" ]] || die "wrong branch"
    [[ $(git rev-parse --verify "MERGE_HEAD^{commit}") == "$(git rev-parse --verify "$ref^{commit}")" ]] || die "wrong merge"
    git diff --quiet || die "stage all resolutions"
    [[ -z $(git ls-files -u) ]] || die "unresolved conflicts"
else
    [[ -z $(git status --porcelain) ]] || die "working tree is not clean"
    git rev-parse -q --verify MERGE_HEAD >/dev/null && die "merge in progress"
    git fetch --no-tags upstream "refs/tags/$tag:$ref"
    if git merge-base --is-ancestor "$ref" main; then
        echo "$tag already in main"
        exit 0
    fi
    # For a lightweight tag an old commit date cannot prove tag age.
    stamp=$(git for-each-ref --format='%(taggerdate:unix)' "$ref")
    if [[ -z $stamp ]]; then
        seen=$(git rev-parse --git-path "shuntmod-seen-$tag")
        if [[ ! -f $seen ]]; then date +%s > "$seen"; fi
        stamp=$(cat "$seen")
    fi
    [[ $stamp =~ ^[0-9]+$ ]] || die "invalid tag timestamp"
    ((fresh || $(date +%s) - stamp >= 10#$hours * 3600)) || die "tag younger than $hours hours"
    git merge-base --is-ancestor "$(git show main:$dir/upstream.rev)" "$ref" || die "unrelated or older release"
    if git show-ref --verify --quiet "refs/heads/$branch"; then
        git merge-base --is-ancestor "$ref" "$branch" || die "existing branch diverged"
        git switch "$branch"
    else
        git switch -c "$branch" main
        git -c rerere.enabled=true -c merge.renameLimit=30000 -c merge.conflictStyle=diff3 \
            merge --no-ff --no-commit "$ref" || git rev-parse --verify MERGE_HEAD >/dev/null
        for f in README.md AGENTS.md; do
            if git cat-file -e "HEAD:$f" 2>/dev/null; then git restore --source=HEAD --staged --worktree -- "$f"; fi
        done
        [[ -z $(git ls-files -u) ]] || die "resolve conflicts and stage, then run with --continue"
    fi
fi
git merge-base --is-ancestor main HEAD || die "main advanced, review branch"
git diff --exit-code "$ref" -- terminal/data/settings-register.json
git diff --exit-code HEAD -- .github/workflows || die "workflow changes require review before sync"
python3 "$dir/disable_upstream_workflows.py" --check
git rev-parse "$ref^{commit}" > "$dir/upstream.rev"
git add "$dir/upstream.rev"
python3 "$dir/diff_budget.py" "$ref" --against-w5
python3 configs/ampere-profiles/validate_profiles.py
python3 -m pytest -q tools/ampere_gate
build=${SHUNTMOD_SYNC_BUILD:-"$PWD/engine/build/ampere-first"}
(cd engine && cmake --preset ampere-first -B "$build" -DAMPERE_FAST_DRIVER=OFF &&
    cmake --build "$build" --target SpillGate -j "${CMAKE_BUILD_PARALLEL_LEVEL:-10}")
git diff --exit-code "$ref" -- terminal/data/settings-register.json
git diff --quiet || die "checks modified tracked files"
if git rev-parse -q --verify MERGE_HEAD >/dev/null; then
    git -c rerere.enabled=true commit -m "Merge Strata $tag into shuntmod"
fi
echo "$branch ready for review. Preserve both parents when merging."
