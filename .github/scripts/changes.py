"""
###########################################################################
Select checks from the staged changes or the range under review.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import json
import os
from pathlib import Path
import re
import subprocess
import tomllib


def git(*args):
    return subprocess.check_output(["git", *args])


def names(*args):
    return [os.fsdecode(p) for p in git(*args, "-z").split(b"\0") if p]


# Skip literals before reading comment delimiters. Rust block comments can nest.
TOKEN = re.compile(
    r'(?P<doc>#!?\s*\[\s*doc\s*=\s*(?:r(?P<delim>#{0,255})".*?"(?P=delim)|"(?:\\.|[^"\\])*")\s*\])'
    r"""|[bc]?r(?P<hash>#{0,255})".*?"(?P=hash)|"(?:\\.|[^"\\])*"|'["/]'|//[^\n]*|/\*""",
    re.S,
)
NATIVE_TOKEN = re.compile(
    r'R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"|R"'
    r"""|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])+'|//[^\n]*|/\*.*?\*/|/\*""",
    re.S,
)


def source_parts(text, native):
    """Keep literals intact and compare source separately from documentation."""
    code, docs, literals = [], [], []
    pattern = NATIVE_TOKEN if native else TOKEN
    pos = 0
    while match := pattern.search(text, pos):
        start = match.start()
        code.append(text[pos:start])
        pos = match.end()
        token = match.group()
        if native and token in ('R"', "/*"):
            return (text, []), ()
        if token == "/*":
            depth = 1
            for delim in re.finditer(r"/\*|\*/", text[pos:]):
                depth += 1 if delim.group() == "/*" else -1
                if not depth:
                    pos += delim.end()
                    break
            if depth:
                return (text, []), ()
            token = text[start:pos]
        if not native and match.group("doc"):
            docs.append(token)
            code.append(" ")
        elif token.startswith(("//", "/*")):
            if not native and token.startswith(("///", "//!", "/**", "/*!")):
                docs.append(token)
            code.append(" ")
        else:
            code.append("\0")
            literals.append(token)
    code.append(text[pos:])
    body = re.sub(r"(?m)[ \t]+$", "", "".join(code))
    return (re.sub(r"(?m)^\n", "", body), literals), docs


def comment_change(old, new, native=False):
    # C and C++ splice lines before recognizing comments.
    if native and any("\\\n" in text for text in (old, new)):
        return None
    # Preserve line breaks inside multiline strings. Only discard lines
    # consisting entirely of a comment outside a string.
    a, ad = source_parts(old, native)
    b, bd = source_parts(new, native)
    if a != b:
        return None
    return "docs" if ad != bd else "comments"


def manifest(path, text, members):
    """Ignore local version bumps and registry metadata when selecting builds."""
    data = tomllib.loads(text)
    if path == "Cargo.toml":
        ws = data["workspace"]
        package = ws["package"]
        for name, dep in ws["dependencies"].items():
            if name in members and dep["path"] == f"crates/{name}":
                dep.pop("version")
    elif path == "Cargo.lock":
        for package in data["package"]:
            if package["name"] in members and "source" not in package:
                package.pop("version")
        return data
    else:
        package = data["package"]
    for key in ("version", "categories", "keywords", "publish", "repository"):
        package.pop(key, None)
    return data


def dependents(changed, dependencies):
    selected = set(changed)
    while more := {k for k, deps in dependencies.items() if deps & selected} - selected:
        selected.update(more)
    return selected


def select(paths, dependencies, before, after):
    members = set(dependencies)
    code, docs, tests, benches, tasks = set(), set(), set(), set(), set()
    native = set()
    for name in paths:
        p = Path(name)
        parts = p.parts
        crate = parts[1] if len(parts) >= 3 and parts[0] == "crates" else None
        if p.suffix == ".md":
            tasks.add("links")
            if crate in members and parts[2] == "docs":
                docs.add(crate)
            continue
        if name in (
            ".github/release-please-manifest.json",
            ".github/release-please-config.json",
            ".github/scripts/check_staged.py",
        ):
            tasks.add("metadata")
        if name in ("Cargo.lock", "Cargo.toml") or (
            crate in members and name == f"crates/{crate}/Cargo.toml"
        ):
            tasks.add("metadata")
            try:
                if manifest(name, before(name), members) == manifest(
                    name, after(name), members
                ):
                    continue
            except (KeyError, TypeError, ValueError):
                pass
            tasks.add("dependencies")
            if not crate:
                code.update(members)
                continue
        if p.name in ("Cargo.toml", "deny.toml"):
            tasks.add("dependencies")
        if p.name in ("REUSE.toml", "Cargo.toml", "check_package_licenses.py") or {
            "NOTICES",
            "LICENSES",
        } & set(parts):
            tasks.add("licenses")
        if p.suffix == ".py" or name.startswith(".github/scripts/"):
            tasks.add("python")
        if name.startswith(".github/hooks/"):
            tasks.add("shell")
        if p.suffix == ".ps1":
            tasks.add("powershell")
        if name.startswith((".github/workflows/", ".github/actionlint.")):
            tasks.add("workflows")
        if p.suffix in (".cu", ".cpp", ".c") or name == ".clang-format":
            tasks.add("clang")
        if (
            name.startswith((".github/vale/", ".github/config/"))
            or p.name == "prose_lint.py"
        ):
            tasks.add("links")
        if p.suffix in (".rs", ".c", ".cpp", ".cu"):
            if p.suffix == ".rs":
                tasks.add("fmt")
            if crate in members:
                try:
                    kind = comment_change(
                        before(name), after(name), native=p.suffix != ".rs"
                    )
                except KeyError:
                    kind = None
                if kind:
                    if kind == "docs" and p.suffix == ".rs":
                        docs.add(crate)
                        tasks.add("links")
                    continue
        if name.startswith((".cargo/", "rust-toolchain")):
            code.update(members)
            if name.startswith("rust-toolchain"):
                tasks.add("fmt")
        if (
            not crate
            or "LICENSES" in parts
            or "NOTICES" in parts
            or p.name == "REUSE.toml"
        ):
            continue
        if crate not in members:
            code.update(members)
        elif parts[2] == "scripts":
            continue
        elif parts[2] == "benches":
            benches.add(crate)
        elif parts[2] == "tests":
            tests.add(crate)
            # A standalone integration test only needs its own optional backends.
            # Shared helpers and reference data can affect every target.
            if crate in NATIVE_TESTS and (
                len(parts) != 4
                or p.suffix != ".rs"
                or p.stem in NATIVE_TESTS[crate][1:]
                or p.stem == "native_linkage"
            ):
                native.add(crate)
            if (
                name.endswith(("/blocks_vs_numpy.rs", "/ranks_vs_scipy.rs", "/gpu.rs"))
                or "/tests/recording_time_frequency" in name
            ):
                tasks.add("gpu")
            if "data" in parts:
                tasks.add("data")
        else:
            code.add(crate)

    affected = dependents(code, dependencies)
    native.update(affected & NATIVE_TESTS.keys())
    tests.update(affected)
    docs.update(affected)
    if (
        affected & {"dsplib-filter", "dsplib-multirate", "dsplib-spectrum"}
        or "dsplib" in code
    ):
        benches.add("dsplib")
    benches.update(affected & {"dsplib-filter", "dsplib-spectrum"})
    if affected & {"dsplib-stats", "dsplib-time-frequency"} or "dsplib" in code:
        tasks.add("gpu")
    if "dsplib" in code:
        tasks.add("features")
    return dict(
        tasks=sorted(tasks),
        tests=sorted(tests),
        native=sorted(native),
        docs=sorted(docs),
        benches=sorted(benches),
    )


def base_revision(staged):
    base = "HEAD" if staged else os.getenv("BASE_SHA", "")
    if (
        base
        and base.strip("0")
        and subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"],
            stdout=subprocess.DEVNULL,
        ).returncode
        == 0
    ):
        return base
    return ""


def changed_files(staged, base):
    if not base:
        return names("ls-files", "--cached")
    diff = ("--cached", base) if staged else (base, "HEAD")
    return names("diff", "--name-only", "--no-renames", *diff)


def workspace_dependencies(present, read):
    dependencies = {}
    for path in sorted(
        p for p in present if re.fullmatch("crates/[^/]+/Cargo[.]toml", p)
    ):
        config = tomllib.loads(read(path))
        edges = set()
        for table in [config, *config.get("target", {}).values()]:
            for key in ("dependencies", "build-dependencies", "dev-dependencies"):
                for name, spec in table.get(key, {}).items():
                    edges.add(
                        spec.get("package", name) if isinstance(spec, dict) else name
                    )
        dependencies[config["package"]["name"]] = edges
    return dependencies


def plan(staged, dependencies=None):
    base = base_revision(staged)
    paths = changed_files(staged, base)
    if base:
        previous = set(names("ls-tree", "-r", "--name-only", base))
    else:
        previous = set()
    present = set(names("ls-files", "--cached"))

    def before(name):
        if name not in previous:
            raise KeyError(name)
        return git("show", f"{base}:{name}").decode()

    def after(name):
        if name not in present:
            raise KeyError(name)
        if staged:
            return git("show", ":" + name).decode()
        return Path(name).read_text(encoding="utf-8")

    if dependencies is None:
        dependencies = workspace_dependencies(present, after)
    result = select(paths, dependencies, before, after)
    diff = ("--cached", base) if staged else (base, "HEAD")
    if (
        base
        and "licenses" not in result["tasks"]
        and names("diff", "--name-only", "-GSPDX-", *diff)
    ):
        result["tasks"].append("licenses")
    if set(paths) - previous or set(paths) - present:
        result["tasks"].append("inventory")
    if set(paths) - present and "links" not in result["tasks"]:
        result["tasks"].append("links")
    return result


GRAPH = "dsplib-graph-cluster"
NATIVE_TESTS = {
    GRAPH: ("libleidenalg", "leiden", "leiden_vs_networkx"),
    "dsplib-stats": (
        "minpack",
        "levenberg_marquardt",
        "least_squares_vs_scipy",
        "sparse_jacobian_vs_scipy",
    ),
    "dsplib-decomposition": ("arpack", "pca_arpack", "pca_solvers_vs_sklearn"),
}
PLATFORMS = (
    ("Linux", "ubuntu-latest", "python3"),
    ("Windows", "windows-latest", "python"),
    ("macOS", "macos-latest", "python3"),
)
TEST_GROUPS = {
    "tests": "Workspace API tests",
    "signals": "Signal processing tests",
    "statistics": "Statistics and decomposition tests",
    "graph": "Graph tests",
}


def test_group(crate):
    """Assign each crate to one test job, including new crates."""
    if crate == GRAPH:
        return "graph"
    if crate in {"dsplib-stats", "dsplib-decomposition", "dsplib-state-space"}:
        return "statistics"
    if crate in {"dsplib", "dsplib-core", "dsplib-utils"}:
        return "tests"
    return "signals"


def ci_jobs(checks):
    """Split the selected checks into independently retryable jobs."""
    tests = set(checks["tests"])
    groups = {test_group(crate) for crate in tests}
    tasks = set(checks["tasks"])
    early, late = [], []
    for platform, runner, python in PLATFORMS:
        linux = platform == "Linux"
        jobs = []
        if tests or (linux and checks["benches"]):
            jobs.append(("clippy", "Clippy"))
        if checks["docs"] and (tests or linux):
            jobs.append(("docs", "Documentation"))
        jobs.extend((mode, TEST_GROUPS[mode]) for mode in sorted(groups))
        if checks["native"]:
            jobs.append(("native", "Native library tests"))
        if "features" in tasks:
            jobs.append(("features", "Feature combinations"))
        if linux and checks["benches"]:
            jobs.append(("bench", "Benchmarks"))
        if linux and "gpu" in tasks:
            jobs.append(("gpu-build", "GPU build"))
        for mode, name in jobs:
            group = early if mode == "clippy" else late
            group.append(
                dict(
                    mode=mode, name=f"{name} ({platform})", runner=runner, python=python
                )
            )
    return early, late


if __name__ == "__main__":
    checks = plan(False)
    print(json.dumps(checks, indent=2))
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        print("plan=" + json.dumps(checks, separators=(",", ":")), file=output)
        clippy, jobs = ci_jobs(checks)
        print("clippy=" + json.dumps(clippy), file=output)
        print("jobs=" + json.dumps(jobs), file=output)
