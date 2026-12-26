"""Real Git, CMake and pytest in a small offline repository. Only gh is simulated."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SYNC = Path(__file__).resolve().parent
DISABLED = [
    "docker-images.yml",
    "intake.yml",
    "intel-runner.yml",
    "reopen.yml",
    "title-area.yml",
]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    states = tmp_path / "states"
    states.write_text(json.dumps(dict.fromkeys(DISABLED, "active")))
    gh = tmp_path / "gh"
    gh.write_text(f"""#!{sys.executable}
import sys, json, pathlib
p = pathlib.Path({str(states)!r})
d = json.loads(p.read_text())
args = sys.argv[1:]
if args == ["api","repos/alesha-pro/shuntmod/actions/workflows?per_page=100"]:
    print(json.dumps(dict(total_count=len(d), workflows=[
        dict(path=".github/workflows/"+name, state=state) for name,state in d.items()])))
else:
    assert args[:2] == ["workflow","disable"] and args[3:] == ["--repo","alesha-pro/shuntmod"]
    assert d[args[2]] == "active"
    d[args[2]] = "disabled_manually"
    p.write_text(json.dumps(d))
""")
    gh.chmod(0o755)


    def run(*cmd, ok=True):
        proc = subprocess.run(
            cmd,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert (proc.returncode == 0) == ok, proc.stdout
        return proc.stdout.strip()

    def git(*args):
        return run("git", *args)

    git("init", "-b", "main")
    git("config", "user.name", "Rehearsal")
    git("config", "user.email", "test@example.invalid")
    for name in DISABLED:
        p = Path(".github/workflows") / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("name: " + name)
    settings = Path("terminal/data/settings-register.json")
    settings.parent.mkdir(parents=True)
    settings.write_text("[]")
    Path("README.md").write_text("old")
    git("add", ".")
    git("commit", "-m", "base")
    git("tag", "v0.2.42")
    git("switch", "-c", "upstream-release")
    settings.write_text('[{"release":43}]')
    git("commit", "-am", "release")
    git("tag", "-a", "v0.2.43", "-m", "release")
    git("remote", "add", "upstream", str(root))
    git("switch", "main")
    shutil.copytree(
        SYNC, "downstream/sync", ignore=shutil.ignore_patterns("__pycache__")
    )
    if sys.platform == "win32":
        # CreateProcess does not resolve shebangs. Always use the fixture here.
        script = Path("downstream/sync/disable_upstream_workflows.py")
        script.write_text(script.read_text().replace('["gh",', f'[{sys.executable!r}, {str(gh)!r},'))
    Path("downstream/sync/upstream.rev").write_text(git("rev-parse", "v0.2.42"))
    Path("README.md").write_text("shuntmod")
    Path("engine").mkdir()
    Path("engine/CMakePresets.json").write_text(
        json.dumps(
            {
                "version": 5,
                "configurePresets": [{"name": "ampere-first", "generator": "Ninja"}],
            }
        )
    )
    Path("engine/CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.24)
project(smoke NONE)
add_custom_target(SpillGate COMMAND ${CMAKE_COMMAND} -E touch ran-gate)
""")
    Path("tools/ampere_gate").mkdir(parents=True)
    Path("tools/ampere_gate/test_smoke.py").write_text(
        'from pathlib import Path\ndef test_name(): assert Path("README.md").read_text()=="shuntmod"'
    )
    profiles = Path("configs/ampere-profiles")
    profiles.mkdir(parents=True)
    (profiles / "validate_profiles.py").write_text("print('fixture profiles')")
    Path(".gitignore").write_text("engine/build/\n.pytest_cache/\n")
    git("add", ".")
    git("commit", "-m", "shuntmod")
    return run, git, states


DISABLE = (sys.executable, "downstream/sync/disable_upstream_workflows.py")
bash_only = pytest.mark.skipif(sys.platform == "win32", reason="sync.sh requires Bash and POSIX tools")
SYNC_CMD = ("downstream/sync/sync.sh", "v0.2.43")


def test_workflow_target(repo):
    run, _, states = repo
    original = states.read_bytes()
    run(*DISABLE, "--repo", "other/project", "--apply", ok=False)
    assert states.read_bytes() == original
    run(*DISABLE, "--repo", "alesha-pro/shuntmod", "--apply")
    run(*DISABLE, "--repo", "alesha-pro/shuntmod", "--check")
    assert json.loads(states.read_text()) == dict.fromkeys(DISABLED, "disabled_manually")


@bash_only
def test_sync(repo):
    run, git, states = repo
    assert "Dry run" in run(*DISABLE, "--dry-run")
    assert "Still enabled" in run(*DISABLE, "--check", ok=False)
    assert "younger" in run(*SYNC_CMD, "--min-age-hours", "72", ok=False)
    assert git("branch", "--show-current") == "main"
    run(*DISABLE, "--apply")
    run(*DISABLE, "--apply")
    assert json.loads(states.read_text()) == dict.fromkeys(
        DISABLED, "disabled_manually"
    )
    output = run(*SYNC_CMD, "--allow-fresh")
    assert "CONFLICT" not in output
    assert not git("ls-files", "-u")
    assert git("rev-parse", "HEAD^1") == git("rev-parse", "main")
    assert git("rev-parse", "HEAD^2") == git("rev-parse", "v0.2.43^{commit}")
    assert Path("README.md").read_text() == "shuntmod"
    assert Path("engine/build/ampere-first/ran-gate").exists()
    git("diff", "--exit-code", "v0.2.43", "--", "terminal/data/settings-register.json")
    assert not git("status", "--porcelain")
    sha = git("rev-parse", "HEAD")
    run(*SYNC_CMD, "--min-age-hours", "0")
    assert git("rev-parse", "HEAD") == sha
    git("switch", "main")
    git("merge", "--ff-only", sha)
    assert "already" in run(*SYNC_CMD)


@bash_only
def test_dirty_and_resume(repo):
    run, git, _ = repo
    Path("extra").write_text("untracked")
    assert "not clean" in run(*SYNC_CMD, ok=False)
    Path("extra").unlink()
    assert "Still enabled" in run(*SYNC_CMD, "--allow-fresh", ok=False)
    run(*DISABLE, "--apply")
    run(*SYNC_CMD, "--continue")
    assert not git("status", "--porcelain")


def test_fail_closed(repo):
    run, git, _ = repo
    Path(".github/workflows/release.yml").write_text("name: New")
    assert "Review workflows" in run(*DISABLE, ok=False)
    Path("README.md").write_text("more\n" * 2501)
    git("add", "README.md")
    assert "budget exceeded" in run(
        sys.executable, "downstream/sync/diff_budget.py", "main", ok=False
    )


@bash_only
def test_upstream_workflow_change_blocks_commit(repo):
    run, git, _ = repo
    run(*DISABLE, "--apply")
    git("switch", "upstream-release")
    Path(".github/workflows/intake.yml").write_text("name: changed")
    git("commit", "-am", "modify inherited automation")
    git("tag", "v0.2.44")
    git("switch", "main")
    assert "workflow changes" in run(SYNC_CMD[0], "v0.2.44", "--allow-fresh", ok=False)
    assert git("rev-parse", "HEAD") == git("rev-parse", "main")
    git("merge", "--abort")


@bash_only
def test_register_drift(repo):
    run, git, _ = repo
    run(*DISABLE, "--apply")
    assert "younger" in run(*SYNC_CMD, ok=False)
    Path("terminal/data/settings-register.json").write_text("changed")
    git("commit", "-am", "change settings")
    assert "resolve conflicts" in run(*SYNC_CMD, "--allow-fresh", ok=False)
    git(
        "restore",
        "--source=HEAD",
        "--staged",
        "--worktree",
        "terminal/data/settings-register.json",
    )
    assert "settings-register" in run(*SYNC_CMD, "--continue", ok=False)
    assert git("rev-parse", "HEAD") == git("rev-parse", "main")
    git("merge", "--abort")


@pytest.mark.parametrize("explicit", [False, True])
@bash_only
def test_offline_sync_with_product_branch(repo, explicit):
    run, git, states = repo
    git("branch", "-m", "shuntmod/main")
    original = git("rev-parse", "HEAD")
    # With active workflows, an online check would reject this import.
    if explicit:
        git("switch", "--detach")
    options = ("--branch", "shuntmod/main") if explicit else ()
    output = run(*SYNC_CMD, "--offline", "--allow-fresh", *options)
    assert "Dry run" in output
    assert git("rev-parse", "HEAD^1") == original
    assert git("rev-parse", "HEAD^2") == git("rev-parse", "v0.2.43^{commit}")
    assert json.loads(states.read_text()) == dict.fromkeys(DISABLED, "active")
    cache = Path("engine/build/ampere-first/CMakeCache.txt").read_text()
    for family in ("GLIMMER", "NANO"):
        assert f"STRATA_{family}_SM86:UNINITIALIZED=ON" in cache


@bash_only
def test_offline_still_checks_local_inventory(repo):
    run, git, _ = repo
    Path(".github/workflows/unreviewed.yml").write_text("name: new")
    git("add", ".")
    git("commit", "-m", "unreviewed workflow")
    assert "Review workflows" in run(*SYNC_CMD, "--allow-fresh", "--offline", ok=False)


def test_budget_tracks_new_files_and_charges_upstream_edits(repo):
    run, git, _ = repo
    cmd = (sys.executable, "downstream/sync/diff_budget.py", "main")
    nano = Path("engine/src/nemochonk")
    (nano / "sm86").mkdir(parents=True)
    (nano / "nc_main.cpp").write_text("upstream\n")
    Path("terminal/setup.py").write_text("old\n")
    git("add", ".")
    git("commit", "-m", "upstream files")
    (nano / "sm86/serve.inc").write_text("line\n" * 4000)
    Path("extra").write_text("line\n" * 3000)
    git("add", ".")
    output = run(*cmd, "--limit", "0")
    assert "island: 1 files, 4000 lines" in output
    assert "standalone: 1 files, 3000 lines" in output
    Path("terminal/setup.py").write_text("new\n" * 700)
    assert "hot 701 > 700" in run(*cmd, ok=False)
    git("restore", "terminal/setup.py")
    git("rm", "engine/src/nemochonk/nc_main.cpp")
    assert "must match upstream" in run(*cmd, ok=False)
