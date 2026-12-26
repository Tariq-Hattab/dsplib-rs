"""
###########################################################################
Run the same checks on staged files and on GitHub runners.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib

from changes import (
    NATIVE_TESTS,
    TEST_GROUPS,
    base_revision,
    changed_files,
    git,
    names,
    plan,
    test_group,
)
from check_cache import CheckCache, code_ids, index_files


ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable
PROSE = ".github/scripts/prose_lint.py"
CACHE = None


def run(*args, data=None):
    if CACHE is not None and args[:2] not in (("cargo", "deny"), ("cargo", "tree")):
        CACHE.check(args, data, lambda: execute(args, data))
    else:
        execute(args, data)


def execute(args, data):
    print("+", *args, flush=True)
    try:
        subprocess.run(args, check=True, input=data)
    except FileNotFoundError:
        sys.exit(f"Missing {args[0]}. See docs/testing.md#checks.")
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)


def packages(crates):
    return [arg for name in crates for arg in ("-p", name)]


def features(crates):
    for name in ("dsplib", "dsplib-graph-cluster"):
        if name in crates:
            return ["--features", name + "/infomap"]
    return []


def check_versions(metadata, config, versions, dependencies):
    """Check each crate against its own release record and local dependency."""
    packages = config["packages"]
    root = Path(metadata["workspace_root"])
    members = {
        Path(p["manifest_path"]).parent.relative_to(root).as_posix(): p
        for p in metadata["packages"]
    }
    for label, records in (("manifest", versions), ("config", packages)):
        if mismatch := members.keys() ^ records.keys():
            sys.exit(f"Release Please {label} differs from Cargo at {sorted(mismatch)}")
    if (
        config["release-type"] != "rust"
        or config["changelog-path"] != "CHANGELOG.md"
        or not config["include-component-in-tag"]
        or config["separate-pull-requests"]
    ):
        sys.exit("Use one release PR with a changelog and tag for each crate.")
    for path, package in members.items():
        name, version = package["name"], package["version"]
        if versions[path] != version:
            sys.exit(
                f"{name} {version} differs from the release manifest ({versions[path]})"
            )
        if packages[path]["component"] != name:
            sys.exit(f"Release Please component for {path} must be {name}")
        if (
            packages[path].get("changelog-path", config["changelog-path"])
            != "CHANGELOG.md"
        ):
            sys.exit(f"Use {path}/CHANGELOG.md for {name}")
        if name != "dsplib":
            dep = dependencies.get(name, {})
            if dep.get("path") != path or dep.get("version") != version:
                sys.exit(
                    f"Expected {name} {version} at {path} in workspace.dependencies"
                )


def quality(tasks, paths):
    if "fmt" in tasks:
        run("cargo", "fmt", "--all", "--check")
    if "python" in tasks:
        directories = ("scripts", "crates", ".github/scripts")
        run("ruff", "check", *directories)
        run("ruff", "format", "--check", *directories)
        run(PYTHON, "-m", "unittest", "discover", "-s", "scripts")
    if "shell" in tasks:
        hooks = sorted(Path(".github/hooks").glob("*"))
        run("shfmt", "-d", "-i", "2", *hooks)
        run("shellcheck", *hooks)
    if "powershell" in tasks:
        run(
            "pwsh",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$ErrorActionPreference='Stop'; Import-Module PSScriptAnalyzer -RequiredVersion 1.25.0; "
            "foreach ($file in Get-ChildItem -Path scripts,crates,.github -Filter *.ps1 -Recurse) { "
            "$text = Get-Content -LiteralPath $file.FullName -Raw; "
            'if ($text -cne (Invoke-Formatter -ScriptDefinition $text)) { throw "Format $file with Invoke-Formatter" } }',
        )
    if "clang" in tasks:
        files = sorted(
            p for p in Path("crates").rglob("*") if p.suffix in {".c", ".cpp", ".cu"}
        )
        if files:
            run("clang-format", "--dry-run", "--Werror", *files)
    if "workflows" in tasks:
        run(
            "actionlint",
            "-config-file",
            ".github/actionlint.yaml",
            *sorted(Path(".github/workflows").glob("*.y*ml")),
        )
    if "metadata" in tasks:
        run("cargo", "tree", "--locked", "--workspace", "--depth", "0")
        metadata = subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
        )
        check_versions(
            json.loads(metadata),
            json.loads(Path(".github/release-please-config.json").read_bytes()),
            json.loads(Path(".github/release-please-manifest.json").read_bytes()),
            tomllib.loads(Path("Cargo.toml").read_text(encoding="utf-8"))["workspace"][
                "dependencies"
            ],
        )
    if any(
        p.startswith(
            (".github/config/", ".github/vale/", ".github/scripts/prose_lint.py")
        )
        for p in paths
    ):
        run(PYTHON, PROSE, "full")
    else:
        run(PYTHON, PROSE, "files", data="\0".join(paths).encode())
    if "links" in tasks:
        run(PYTHON, PROSE, "links")


def licenses(tasks):
    if "dependencies" in tasks:
        run(
            "cargo", "deny", "--locked", "--config", ".github/config/deny.toml", "check"
        )
    if tasks.intersection({"licenses", "inventory", "dependencies"}):
        run("reuse", "lint")
        for manifest in sorted(Path("crates").glob("*/Cargo.toml")):
            run("reuse", "--root", manifest.parent, "lint")
        run(PYTHON, ".github/scripts/check_package_licenses.py")


def clippy(checks):
    crates = sorted(set(checks["tests"] + checks["benches"]))
    if crates:
        run(
            "cargo",
            "clippy",
            "--locked",
            *packages(crates),
            *features(crates),
            "--all-targets",
            "--",
            "-D",
            "warnings",
        )


def documentation(checks):
    docs = checks["docs"]
    if docs:
        args = ["--locked", *packages(docs), *features(docs)]
        run("cargo", "doc", *args, "--no-deps")
        run("cargo", "test", *args, "--doc")


def feature_checks(checks):
    if "features" in checks["tasks"]:
        base = ("--locked", "-p", "dsplib", "--no-default-features")
        run("cargo", "doc", *base, "--no-deps")
        run("cargo", "doc", *base, "--no-deps", "--features", "filter")
        for selected in ("graph-cluster", "infomap,libleidenalg,schemars"):
            run("cargo", "test", *base, "--doc", "--features", selected)


def bundled_tests(checks, tests):
    # Only one job needs to check the data lock when the facade is absent.
    if (
        "data" in checks["tasks"]
        and "dsplib" not in checks["tests"]
        and tests
        and checks["tests"][0] in tests
    ):
        run("cargo", "test", "--locked", "-p", "dsplib", "--test", "data_lock")
    if tests:
        run(PYTHON, "scripts/run_bundled_tests.py", "--no-doc", *packages(tests))


def native_tests(tests):
    if "dsplib-decomposition" in tests:
        run(
            "cargo",
            "test",
            "--locked",
            "-p",
            "dsplib-decomposition",
            "--test",
            "pca_arpack",
            "--test",
            "pca_solvers_vs_sklearn",
        )
    selected = sorted(NATIVE_TESTS.keys() & set(tests))
    if selected:
        flags = ",".join(f"{p}/{NATIVE_TESTS[p][0]}" for p in selected)
        args = ["--locked", *packages(selected), "--features", flags]
        targets = [
            s for p in selected for t in NATIVE_TESTS[p][1:] for s in ("--test", t)
        ]
        run("cargo", "clippy", *args, "--lib", "--tests", "--", "-D", "warnings")
        run("cargo", "test", *args, *targets)
    if {"dsplib-decomposition", "dsplib-graph-cluster"}.intersection(selected):
        run(
            "cargo",
            "test",
            "--locked",
            "-p",
            "dsplib-graph-cluster",
            "-p",
            "dsplib-decomposition",
            "--features",
            "dsplib-graph-cluster/libleidenalg,dsplib-decomposition/arpack",
            "--test",
            "native_linkage",
            "--",
            "--ignored",
        )
        run(
            "cargo",
            "test",
            "--locked",
            "-p",
            "dsplib-decomposition",
            "--features",
            "arpack",
            "--test",
            "pca_arpack",
        )


def gpu(build_only):
    args = [
        "--locked",
        "-p",
        "dsplib",
        "-p",
        "dsplib-stats",
        "--features",
        "dsplib/cuda,dsplib/opencl,dsplib/arrow",
        "--test",
        "recording_time_frequency_storage",
        "--test",
        "recording_time_frequency_vs_scipy_wavelib",
        "--test",
        "blocks_vs_numpy",
        "--test",
        "ranks_vs_scipy",
    ]
    run("cargo", "clippy", *args, "--", "-D", "warnings")
    if build_only:
        run("cargo", "test", *args, "--no-run")
    else:
        run("cargo", "test", *args, "--", "--nocapture", "--test-threads=1")


def benchmarks(crates):
    for name, bench in (
        ("dsplib", "kernels"),
        ("dsplib-filter", "iir_stages"),
        ("dsplib-spectrum", "large_fft"),
    ):
        if name not in crates:
            continue
        args = ["--locked", "-p", name, "--bench", bench]
        if os.getenv("GITHUB_EVENT_NAME") == "pull_request":
            run("cargo", "test", *args)
        else:
            run("cargo", "bench", *args, "--", "--quick", "--noplot")


def verify_tree(files):
    if index_files() != files or names("diff", "--name-only"):
        sys.exit("Files changed during checks. Review the staged changes and retry.")


def staged_tree(cache):
    """Use an isolated index export when local edits differ from the commit."""
    if not names("diff", "--name-only") and not names(
        "ls-files", "--others", "--exclude-standard"
    ):
        cache.verify = lambda: verify_tree(cache.files)
        return
    directory = Path(tempfile.mkdtemp(prefix="dsplib-index-"))
    print(
        f"Checking a partial commit. Retained index export in {directory}", flush=True
    )
    run("git", "checkout-index", "--all", "--prefix", directory.as_posix() + "/")
    if index_files() != cache.files:
        sys.exit(
            "The index changed during export. Review the staged changes and retry."
        )
    for name in git("rev-parse", "--local-env-vars").decode().splitlines():
        os.environ.pop(name, None)
    os.environ.setdefault("CARGO_TARGET_DIR", str(ROOT / "target"))
    os.environ["DSPLIB_PROSE_TOOLS"] = str(ROOT / ".deps")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["RUFF_NO_CACHE"] = "true"
    os.chdir(directory)


def use_workspace_toolchain():
    """Keep a system Cargo earlier on PATH from overriding the workspace pin."""
    config = Path("rust-toolchain.toml")
    if not config.is_file():
        return
    channel = tomllib.loads(config.read_text(encoding="utf-8"))["toolchain"]["channel"]
    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    rustup = shutil.which("rustup") or shutil.which(
        "rustup", path=str(cargo_home / "bin")
    )
    if rustup:
        # The rustup proxies also set the library path for tools such as
        # rust-objcopy. Calling the toolchain binaries directly skips that step.
        os.environ.pop("RUSTUP_TOOLCHAIN", None)
        os.environ["PATH"] = os.pathsep.join(
            [str(Path(rustup).parent), os.environ["PATH"]]
        )
    version = subprocess.check_output(["rustc", "--version"], text=True)
    if version.split()[1] != channel:
        sys.exit(
            f"Install the workspace toolchain with rustup toolchain install {channel} --component clippy,rustfmt"
        )


def main():
    global CACHE
    mode = sys.argv[1] if len(sys.argv) > 1 else "staged"
    if mode not in {
        "staged",
        "quality",
        "licenses",
        "clippy",
        "docs",
        "features",
        *TEST_GROUPS,
        "native",
        "bench",
        "gpu",
        "gpu-build",
    }:
        sys.exit(f"Unknown check: {mode}")
    if mode in ("gpu", "gpu-build"):
        use_workspace_toolchain()
        return gpu(mode == "gpu-build")
    if mode in ("staged", "quality"):
        paths = changed_files(mode == "staged", base_revision(mode == "staged"))
    if mode == "staged":
        tools = ROOT / ".deps/checks" / ("Scripts" if os.name == "nt" else "bin")
        os.environ["PATH"] = os.pathsep.join([str(tools), os.environ["PATH"]])
        cache = CheckCache.staged()
        checks = plan(True, cache.dependencies)
        if checks["tests"]:
            cache.code = code_ids(cache.files)
        staged_tree(cache)
        CACHE = cache
        os.environ.setdefault("CARGO_PROFILE_DEV_DEBUG", "0")
    else:
        checks = json.loads(os.environ["CHECKS"])
    print(json.dumps(checks, indent=2), flush=True)
    flags = os.environ.get("RUSTDOCFLAGS", "")
    if not flags.endswith("-D warnings"):
        os.environ["RUSTDOCFLAGS"] = (flags + " -D warnings").strip()
    tasks = set(checks["tasks"])
    if (
        mode in ("clippy", "docs", "features", *TEST_GROUPS, "native", "bench")
        or tasks.intersection(
            {"fmt", "metadata", "licenses", "dependencies", "inventory"}
        )
        or (mode == "staged" and any(checks[k] for k in ("tests", "docs", "benches")))
    ):
        use_workspace_toolchain()
    if mode in ("quality", "staged"):
        quality(tasks, paths)
    if mode in ("licenses", "staged"):
        licenses(tasks)
    if mode in ("clippy", "staged"):
        clippy(checks)
    if mode in ("docs", "staged"):
        documentation(checks)
    if mode in ("features", "staged"):
        feature_checks(checks)
    if mode == "staged":
        bundled_tests(checks, checks["tests"])
    elif mode in TEST_GROUPS:
        bundled_tests(checks, [c for c in checks["tests"] if test_group(c) == mode])
    if mode in ("native", "staged"):
        native_tests(checks["native"])
    if mode == "bench":
        benchmarks(checks["benches"])
    if (
        mode == "staged"
        and "gpu" in tasks
        and (os.getenv("DSPLIB_CUDA_UUID") or os.getenv("DSPLIB_OPENCL_UUID"))
    ):
        gpu(False)
    if CACHE is not None:
        CACHE.db.close()
        if CACHE.verify:
            CACHE.verify()
        CACHE = None


if __name__ == "__main__":
    main()
