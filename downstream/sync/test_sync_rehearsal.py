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
FORK = "5a390ff9c9b4091b4dfa290328e0588fcdf18537"
# Spelled in two parts so that this file passes the path check itself.
RIG = "/mnt/" + "nvme2/scratch"
HOME = "/home/" + "alexey/models"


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
    # The fixture history has its own fork point.
    script = Path("downstream/sync/sync.sh")
    assert FORK in script.read_text()
    script.write_text(script.read_text().replace(FORK, git("rev-parse", "v0.2.42")))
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
    Path("downstream/gate").mkdir()
    Path("downstream/gate/check_licenses.py").write_text("print('fixture licenses')")
    Path(".gitignore").write_text("engine/build/\n.pytest_cache/\n__pycache__/\n")
    git("add", ".")
    git("commit", "-m", "shuntmod")
    return run, git, states


DISABLE = (sys.executable, "downstream/sync/disable_upstream_workflows.py")
CHECK = (sys.executable, "downstream/sync/modular_check.py")
bash_only = pytest.mark.skipif(sys.platform == "win32", reason="sync.sh requires Bash and POSIX tools")
SYNC_CMD = ("downstream/sync/sync.sh",)


def write(name, content):
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def test_workflow_target(repo):
    run, _, states = repo
    original = states.read_bytes()
    run(*DISABLE, "--repo", "other/project", "--apply", ok=False)
    assert states.read_bytes() == original
    assert "Dry run" in run(*DISABLE, "--dry-run")
    assert "Still enabled" in run(*DISABLE, "--check", ok=False)
    run(*DISABLE, "--repo", "alesha-pro/shuntmod", "--apply")
    run(*DISABLE, "--repo", "alesha-pro/shuntmod", "--apply")
    run(*DISABLE, "--repo", "alesha-pro/shuntmod", "--check")
    assert json.loads(states.read_text()) == dict.fromkeys(DISABLED, "disabled_manually")


@bash_only
def test_review_reads_a_release_without_integrating_it(repo):
    run, git, _ = repo
    head = git("rev-parse", "HEAD")
    Path("notes").write_text("work in progress")
    output = run(*SYNC_CMD, "review", "v0.2.43", "--offline")
    assert f"Strata v0.2.43 against {git('rev-parse', 'v0.2.42')}" in output
    assert "terminal/data/settings-register.json" in output
    assert "Nothing was merged" in output
    assert git("rev-parse", "refs/tags/up/v0.2.43^{commit}") == git("rev-parse", "v0.2.43^{commit}")
    assert git("rev-parse", "HEAD") == head and git("branch", "--show-current") == "main"
    assert git("status", "--porcelain") == "?? notes"
    run("git", "rev-parse", "-q", "--verify", "MERGE_HEAD", ok=False)
    assert not git("branch", "--list", "upstream-sync/*")
    assert Path("terminal/data/settings-register.json").read_text() == "[]"
    # Reading the same release again needs no network and changes nothing.
    assert run(*SYNC_CMD, "review", "v0.2.43") == output
    assert "settings-register" not in run(*SYNC_CMD, "review", "v0.2.43", "--", "engine")


@bash_only
def test_review_starts_at_the_previous_reviewed_release(repo):
    run, git, _ = repo
    run(*SYNC_CMD, "review", "v0.2.43", "--offline")
    git("switch", "upstream-release")
    write("engine/src/new_kernel.cu", "// idea\n")
    git("add", ".")
    git("commit", "-m", "next release")
    git("tag", "v0.2.44")
    git("switch", "main")
    output = run(*SYNC_CMD, "review", "v0.2.44", "--offline")
    assert "Strata v0.2.44 against v0.2.43" in output
    assert "new_kernel.cu" in output and "settings-register" not in output
    assert not Path("engine/src/new_kernel.cu").exists()


@bash_only
def test_automatic_import_is_retired(repo):
    run, git, _ = repo
    head = git("rev-parse", "HEAD")
    for options in ((), ("--allow-fresh",), ("--continue",)):
        assert "retired" in run(*SYNC_CMD, "v0.2.43", *options, ok=False)
    assert "usage" in run(*SYNC_CMD, ok=False)
    assert "usage" in run(*SYNC_CMD, "review", "v0.2.43", "--allow-fresh", ok=False)
    assert "invalid version" in run(*SYNC_CMD, "review", "main", ok=False)
    assert git("rev-parse", "HEAD") == head and git("branch", "--show-current") == "main"
    assert not git("for-each-ref", "refs/tags/up/") and not git("status", "--porcelain")


@bash_only
def test_check_runs_the_local_gates(repo):
    run, git, _ = repo
    output = run(*SYNC_CMD, "check")
    for line in ("modular check: decommissioned=ok cleanroom=ok layering=ok paths=ok", "Dry run",
                 "fixture licenses", "fixture profiles", "1 passed", "Local gates passed."):
        assert line in output
    assert not Path("engine/build").exists()
    run(*SYNC_CMD, "check", "--build")
    assert Path("engine/build/ampere-first/ran-gate").exists()
    cache = Path("engine/build/ampere-first/CMakeCache.txt").read_text()
    for family in ("GLIMMER", "NANO"):
        assert f"STRATA_{family}_SM86:UNINITIALIZED=ON" in cache
    assert not git("status", "--porcelain")
    assert "usage" in run(*SYNC_CMD, "check", "--limit", "0", ok=False)


@bash_only
def test_check_fails_closed(repo):
    run, git, _ = repo
    unreviewed = write(".github/workflows/release.yml", "name: New")
    assert "Review workflows" in run(*DISABLE, ok=False)
    assert "Review workflows" in run(*SYNC_CMD, "check", ok=False)
    unreviewed.unlink()
    write("engine/src/modular/core/config.cpp", f'const char* cache = "{HOME}";\n')
    output = run(*SYNC_CMD, "check", ok=False)
    assert "machine-specific path" in output and "Local gates passed" not in output


def test_divergence_from_upstream_is_not_measured(repo):
    run, git, _ = repo
    # Each of these edits exceeded the retired 700 and 2500 line caps.
    write("terminal/data/settings-register.json", '{"option": 1}\n' * 3000)
    write("README.md", "more\n" * 3000)
    write("engine/src/program/generate.cpp", "int rewritten();\n" * 5000)
    git("add", ".")
    git("commit", "-m", "diverge")
    output = run(*CHECK)
    assert "decommissioned=ok cleanroom=ok layering=ok paths=ok" in output
    assert "FAIL" not in output


def test_retired_gates_cannot_return(repo):
    run, git, _ = repo
    for name in ("upstream.rev", "w5-lines.json", "diff_budget.py"):
        back = write("downstream/sync/" + name, "x\n")
        assert f"{name}: retired file is back" in run(*CHECK, ok=False)
        back.unlink()
    template = Path("downstream/ci/shuntmod-ci.yml")
    for step in ('python3 downstream/sync/diff_budget.py "$base"', "base=$(cat downstream/sync/upstream.rev)",
                 'git merge-base --is-ancestor "$base" HEAD',
                 'git diff --exit-code "$base" -- terminal/data/settings-register.json'):
        write(template, f"jobs:\n  linux:\n    steps:\n      - run: {step}\n")
        assert "shuntmod-ci.yml:4: retired upstream gate" in run(*CHECK, "--decommissioned", ok=False)
    write(template, "jobs: {}\n")
    run(*CHECK)
    installed = write(".github/workflows/shuntmod-ci.yml", "jobs: {stale: {}}\n")
    assert "differs from downstream/ci/shuntmod-ci.yml" in run(*CHECK, ok=False)
    installed.write_text("jobs: {}\n")
    run(*CHECK)
    script = Path("downstream/sync/sync.sh")
    original = script.read_text()
    for command in ('git merge --no-ff "$ref"', 'git -c rerere.enabled=true rebase "$ref"', "git pull upstream main"):
        script.write_text(original + command + "\n")
        assert "sync.sh: automatic upstream integration" in run(*CHECK, ok=False).replace(
            f":{len(original.splitlines()) + 1}:", ":")
    script.write_text(original + "# a reviewer may run git merge by hand\n")
    run(*CHECK)


def test_selected_checks_run_alone(repo):
    run, git, _ = repo
    write("docs/guide.md", f"Models live in {RIG}.\n")
    assert "paths=1" in run(*CHECK, ok=False)
    assert "paths=1" in run(*CHECK, "--paths", "--layering", ok=False)
    output = run(*CHECK, "--decommissioned", "--cleanroom")
    assert output.startswith("modular check: decommissioned=ok cleanroom=ok (")


def test_cleanroom_covers_the_modular_tree(repo):
    run, git, _ = repo
    write("engine/src/kernels/legacy.cu", "void ggml_vec_dot_f32();\n")
    key = write("engine/src/modular/adapters/qwen4/vocab.cpp", 'auto key = "tokenizer.ggml.tokens";\n')
    run(*CHECK)
    for name, body in (("engine/src/modular/experts/rows.cu", "void ggml_vec_dot_f32();\n"),
                       ("engine/include/shuntmod/experts/rows.hpp", "#pragma once\n#include <ggml.h>\n"),
                       ("engine/src/tp/comm.cu", "// same layout as mul_mat_q4_K\n"),
                       ("engine/tests/modular/gpu_plugins_test.cu", "int mmq_tiles;\n"),
                       ("engine/src/modular/core/CMakeLists.txt", "target_link_libraries(shuntmod_core PRIVATE GGML::ggml)\n"),
                       ("engine/src/modular/plugins/sampler.cpp", "struct llama_sampler;\n")):
        bad = write(name, body)
        assert f"FAIL cleanroom: {name}:" in run(*CHECK, ok=False)
        bad.unlink()
    key.write_text('auto key = "tokenizer.ggml.tokens"; int ggml_type;\n')
    assert "vocab.cpp:1: foreign name 'ggml'" in run(*CHECK, ok=False)


def test_cleanroom_allows_format_names_only(repo):
    run, git, _ = repo
    write("engine/tests/modular/plugin_registry_test.cpp", 'auto old_magic = bytes("GGML");\n')
    tables = write("engine/include/strata/tp/lowbit.hpp",
                   "#pragma once\n#define GGML_COMMON_DECL_CUDA\n#define GGML_COMMON_IMPL_CUDA\n"
                   '#include "strata/quant/strata-quant-common.h"\n')
    run(*CHECK)
    for body, found in (('#pragma once\n#define GGML_COMMON_DECL_CUDA\n#include "ggml-common.h"\n', "lowbit.hpp:3"),
                        ("#pragma once\n#define GGML_COMMON_DECL_CUDA\nint kind = GGML_TYPE_Q4_K;\n", "lowbit.hpp:3"),
                        ("#pragma once\n#define GGML_COMMON_TABLES\n", "lowbit.hpp:2"),
                        ("#pragma once\n// copied from GGML\n", "lowbit.hpp:2"),
                        ('#pragma once\nauto name = "ggml";\n', "lowbit.hpp:2")):
        tables.write_text(body)
        assert f"FAIL cleanroom: engine/include/strata/tp/{found}: foreign name" in run(*CHECK, ok=False)


def modular_tree():
    """A tree that follows the subsystem graph."""
    for layer, uses in (("core", ()), ("plugins", ("core",)), ("parallel", ("core",)), ("experts", ("core",)),
                        ("gpu_plugins", ("core", "plugins", "experts", "parallel"))):
        includes = "".join(f'#include "shuntmod/{other}/api.hpp"\n' for other in uses)
        write(f"engine/include/shuntmod/{layer}/api.hpp", "#pragma once\n#include <vector>\n" + includes)
        write(f"engine/src/modular/{layer}/detail.hpp", "#pragma once\n")
        write(f"engine/src/modular/{layer}/impl.cpp",
              f'#include "shuntmod/{layer}/api.hpp"\n#include "detail.hpp"\n#include "strata/platform/brand_env.hpp"\n')
    write("engine/include/strata/platform/brand_env.hpp", "#pragma once\n")
    write("engine/include/shuntmod/shuntmod.hpp", '#pragma once\n#include "shuntmod/gpu_plugins/api.hpp"\n')
    for family in ("hy41", "qwen4", "glimmer_nano", "inkling_dsv41"):
        write(f"engine/src/modular/adapters/{family}/adapter.cpp",
              '#include "shuntmod/gpu_plugins/api.hpp"\n#include "shuntmod/core/api.hpp"\n#include "detail.hpp"\n')
        write(f"engine/src/modular/adapters/{family}/detail.hpp", "#ifndef DETAIL_HPP\n#define DETAIL_HPP\n#endif\n")


def test_layering_follows_the_subsystem_graph(repo):
    run, git, _ = repo
    modular_tree()
    run(*CHECK)
    cases = (
        ("engine/include/shuntmod/core/api.hpp", '#pragma once\n#include "shuntmod/plugins/api.hpp"\n',
         "api.hpp:2: core must not include plugins"),
        ("engine/src/modular/parallel/impl.cpp", "#include <shuntmod/experts/api.hpp>\n",
         "impl.cpp:1: parallel must not include experts"),
        ("engine/src/modular/experts/impl.cpp", '#include "../../../include/shuntmod/gpu_plugins/api.hpp"\n',
         "impl.cpp:1: experts must not include gpu_plugins"),
        ("engine/src/modular/plugins/impl.cpp", '#include "shuntmod/router/api.hpp"\n',
         "impl.cpp:1: unknown subsystem 'router'"),
        ("engine/include/shuntmod/plugins/api.hpp", "#include <vector>\n",
         "api.hpp: public header has no include guard"),
        ("engine/include/shuntmod/experts/api.hpp", '#pragma once\n#include "../../../src/modular/experts/detail.hpp"\n',
         "api.hpp:2: public header reaches into engine/src/modular/experts"),
        ("engine/src/modular/gpu_plugins/impl.cpp", '#include "../parallel/detail.hpp"\n',
         "impl.cpp:1: private file of parallel, use its public header"),
        ("engine/src/modular/core/impl.cpp", '#include "modular/adapters/hy41/detail.hpp"\n',
         "impl.cpp:1: private file of adapters/hy41, use its public header"),
        ("engine/src/modular/adapters/hy41/adapter.cpp", '#include "../qwen4/detail.hpp"\n',
         "adapter.cpp:1: private file of adapters/qwen4, use its public header"),
    )
    for name, body, expected in cases:
        path = Path(name)
        original = path.read_text()
        path.write_text(body)
        output = run(*CHECK, "--layering", ok=False)
        assert expected in output and "layering=1" in output, output
        path.write_text(original)
    run(*CHECK)
    for name, expected in (("engine/src/modular/router/impl.cpp", "unknown subsystem 'router', add it to the graph first"),
                           ("engine/src/modular/adapters/llm9/adapter.cpp", "unknown adapter family"),
                           ("engine/src/modular/adapters/shared.hpp", "unknown adapter family"),
                           ("engine/src/modular/loose.cpp", "file outside a subsystem directory")):
        extra = write(name, "int x;\n")
        assert expected in run(*CHECK, ok=False)
        extra.unlink()
    run(*CHECK)


def test_machine_paths_are_rejected_everywhere(repo):
    run, git, _ = repo
    for name, body in (("configs/launch.sh", f"MODELS={HOME}\n"), ("engine/cmake/Local.cmake", f'set(ROOT "{RIG}")\n'),
                       ("docs/guide.md", "Clone into /Users/" + "superalesha/dev.\n"),
                       ("engine/tests/modular/core_cli_test.cpp", f'auto lock = "{RIG}/lock";\n')):
        leak = write(name, body)
        assert f"FAIL paths: {name}:1: machine-specific path" in run(*CHECK, ok=False)
        leak.unlink()
    write("docs/guide.md", "Mount the disk under /mnt/models and use /home/user.\n")
    write("weights.bin", "\0" + HOME)
    run(*CHECK)
    legacy = write("downstream/bench/vs_basalt_ampere.py", f'LOCK = "{RIG}/lock.py"\n')
    assert "NOTE" not in run(*CHECK)
    legacy.write_text('LOCK = "lock.py"\n')
    assert "NOTE downstream/bench/vs_basalt_ampere.py: clean now" in run(*CHECK)
