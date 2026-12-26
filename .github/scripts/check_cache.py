"""
###########################################################################
Remember successful local checks by command and staged inputs.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

from functools import lru_cache
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

from changes import git, source_parts, workspace_dependencies


RUNNER = "scripts/run_bundled_tests.py"
GPU_ENV = (
    "DSPLIB_VKFFT_SDK",
    "DSPLIB_CUDA_UUID",
    "DSPLIB_OPENCL_UUID",
    "DSPLIB_ANALYSIS_SCRATCH",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_PATH",
)


def index_files():
    files = {}
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if entry:
            identity, path = entry.split(b"\t", 1)
            files[os.fsdecode(path)] = identity.decode("ascii")
    return files


def code_ids(files):
    """Read staged Rust blobs once and separate code from API documentation."""
    ids = {
        path: value.split()[1] for path, value in files.items() if path.endswith(".rs")
    }
    request = "".join(oid + "\n" for oid in ids.values()).encode()
    blobs = io.BytesIO(
        subprocess.check_output(["git", "cat-file", "--batch"], input=request)
    )
    result = {}
    for path, oid in ids.items():
        found, kind, length = blobs.readline().decode().split()
        if found != oid or kind != "blob":
            raise ValueError(f"Cannot read staged source {path}")
        source = blobs.read(int(length)).decode()
        if blobs.read(1) != b"\n":
            raise ValueError(f"Incomplete staged source {path}")
        code, docs = source_parts(source, False)
        result[path] = (
            sha256(json.dumps(code).encode()).hexdigest(),
            sha256(json.dumps(docs).encode()).hexdigest(),
        )
    return result


def checks_data_lock(args):
    return "data_lock" in args or (args[1] == RUNNER and "dsplib" in args)


def rust_inputs(args, files, dependencies):
    selected = {args[i + 1] for i, arg in enumerate(args) if arg == "-p"}
    crates = selected.copy()
    while (
        more := {d for c in crates for d in dependencies[c] if d in dependencies}
        - crates
    ):
        crates.update(more)
    docs = args[1] == "doc" or "--doc" in args
    tests = not docs and bool(
        {"--all-targets", "--tests", "--test", "--no-doc"}.intersection(args)
    )
    for path in files:
        if path in (
            "Cargo.toml",
            "Cargo.lock",
            ".clippy.toml",
            "clippy.toml",
        ) or path.startswith((".cargo/", "rust-toolchain")):
            yield path
            continue
        parts = path.split("/")
        if len(parts) < 3 or parts[0] != "crates":
            continue
        crate, folder = parts[1:3]
        if folder == "Cargo.toml":
            yield path
        elif folder == "docs" and not docs and args[1] != "clippy":
            continue
        elif crate in crates and folder not in (
            "scripts",
            "tests",
            "benches",
            "LICENSES",
            "NOTICES",
            "REUSE.toml",
            "README.md",
        ):
            yield path
        elif (
            tests
            and folder == "tests"
            and (crate in selected or ("data" in parts and checks_data_lock(args)))
        ):
            yield path
        elif folder == "benches" and crate in selected and "--all-targets" in args:
            yield path


def inputs(args, files, dependencies, data):
    tool, command = args[:2]
    if tool == "cargo" and command == "fmt":
        return [p for p in files if p.endswith((".rs", "Cargo.toml", "rustfmt.toml"))]
    if tool == "cargo" or command == RUNNER:
        paths = list(rust_inputs(args, files, dependencies))
        if tool != "cargo":
            paths.append(command)
        return paths
    if tool == "reuse" and command == "--root":
        prefix = Path(args[2]).as_posix() + "/"
        return [p for p in files if p.startswith(prefix)]
    if tool == "actionlint":
        return [
            p
            for p in files
            if p.startswith((".github/workflows/", ".github/actionlint."))
        ]
    if tool in ("shellcheck", "shfmt"):
        return [
            p
            for p in files
            if p.startswith(".github/hooks/") or p.endswith(".shellcheckrc")
        ]
    if tool in ("ruff", "pwsh", "clang-format"):
        suffixes = {
            "ruff": (".py", ".pyi", "ruff.toml", "pyproject.toml"),
            "pwsh": (".ps1",),
            "clang-format": (".c", ".cu", ".cpp", ".clang-format"),
        }
        return [
            p for p in files if p.endswith(suffixes[tool]) or p.endswith(".gitignore")
        ]
    if command.endswith("/prose_lint.py") and data is not None:
        config = [
            p
            for p in files
            if p.startswith((".github/vale/", ".github/config/"))
            or p.endswith(".gitignore")
        ]
        return [*os.fsdecode(data).split("\0"), command, *config]
    # Workspace REUSE, package contents, links and script tests inspect the tree.
    return files


def stamp(path):
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=32)
def tool_stamp(tool):
    executable = shutil.which(tool)
    return stamp(Path(executable)) if executable else None


@lru_cache(maxsize=1)
def compiler():
    return subprocess.check_output(["rustc", "-vV"]).decode()


def context(args):
    tool, command = args[:2]
    result = [sys.version, sys.platform, tool_stamp(tool)]
    if tool != "cargo" and command != RUNNER:
        return result
    result.extend([compiler(), tool_stamp("cargo"), tool_stamp("cmake")])
    keys = {
        "CC",
        "CXX",
        "CFLAGS",
        "CXXFLAGS",
        "CARGO_BUILD_TARGET",
        "RUST_TEST_THREADS",
    }
    prefixes = (
        "RUSTFLAGS",
        "RUSTDOCFLAGS",
        "RUSTC",
        "CARGO_ENCODED_",
        "CARGO_TARGET_",
        "CARGO_PROFILE_",
        "DSPLIB_",
    )
    keys.update(k for k in os.environ if k.startswith(prefixes))
    keys.difference_update(
        ("CARGO_TARGET_DIR", "DSPLIB_PROSE_TOOLS", "DSPLIB_TEST_DATA", *GPU_ENV)
    )
    gpu = any("dsplib/cuda" in arg for arg in args)
    if gpu:
        keys.update(GPU_ENV)
    if gpu or command == RUNNER:
        keys.add("DSPLIB_TEST_DATA")
    result.append({k: os.getenv(k) for k in keys})
    for name in sorted(keys.intersection(("DSPLIB_TEST_DATA", "DSPLIB_VKFFT_SDK"))):
        if folder := os.getenv(name):
            result.append(
                (
                    name,
                    [stamp(p) for p in sorted(Path(folder).rglob("*")) if p.is_file()],
                )
            )
    return result


class CheckCache:
    def __init__(self, database, files, dependencies):
        self.files = files
        self.code = {}
        self.dependencies = dependencies
        self.db = sqlite3.connect(database)
        self.db.execute("PRAGMA journal_mode=MEMORY")
        self.db.execute("CREATE TABLE IF NOT EXISTS passed (key TEXT UNIQUE)")
        self.version = sha256(Path(__file__).read_bytes()).hexdigest()
        self.verify = None

    @classmethod
    def staged(cls):
        files = index_files()
        dependencies = workspace_dependencies(
            files, lambda path: git("show", ":" + path).decode()
        )
        directory = Path(
            os.fsdecode(git("rev-parse", "--absolute-git-dir").rstrip(b"\n"))
        )
        return cls(directory / "dsplib-checks.sqlite3", files, dependencies)

    def key(self, args, data=None):
        args = tuple(map(str, args))
        paths = inputs(args, self.files, self.dependencies, data)
        entries = []
        for path in sorted(paths):
            identity = self.files.get(path)
            if path in self.code and args[1] in ("doc", "test", RUNNER, "clippy"):
                code, docs = self.code[path]
                identity = (
                    (code, docs)
                    if args[1] in ("doc", "clippy") or "--doc" in args
                    else code
                )
            entries.append((path, identity))
        if checks_data_lock(args):
            # The data lock checks for the presence of each generator.
            entries.extend(
                (p, True)
                for p in sorted(self.files)
                if p.startswith("crates/") and "/scripts/" in p
            )
        payload = [self.version, args, context(args), entries]
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def check(self, args, data, execute):
        key = self.key(args, data)
        if self.db.execute("SELECT 1 FROM passed WHERE key=?", (key,)).fetchone():
            print("Cached:", *args, flush=True)
            return
        execute()
        if self.verify:
            self.verify()
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO passed VALUES (?)", (key,))
            self.db.execute(
                "DELETE FROM passed WHERE rowid IN (SELECT rowid FROM passed ORDER BY rowid DESC LIMIT -1 OFFSET 256)"
            )
