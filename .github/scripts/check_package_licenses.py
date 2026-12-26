"""
###########################################################################
Check the license files that Cargo lists for each workspace package.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import json
from pathlib import Path
import re
import subprocess
import sys
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[2]
NOTICES = Path("NOTICES/THIRD-PARTY-NOTICES.txt")
AGPL = "LICENSES/AGPL-3.0-or-later.txt"
GPL = "LICENSES/GPL-3.0-or-later.txt"
APACHE = "LICENSES/Apache-2.0.txt"
# These crates distribute the terms of a dependency. Their own
# covered files do not use that license, so REUSE keeps it out of LICENSES.
SUPPLEMENTS = {
    "dsplib": GPL,
    "dsplib-decomposition": GPL,
    "dsplib-utils": "LICENSES/BSD-3-Clause.txt",
}
SOURCE_PATH = r"(?:src|tests|scripts|benches)/[\w./-]+"


class Entry(NamedTuple):
    notices: set[str]
    paths: set[str]
    source: str
    license: str
    ports: set[tuple[str, str]]


def field(body, key):
    """Read a field and its continuation lines, ignoring line wrapping."""
    value = body.split(f"\n{key}: ", 1)[1]
    value = re.split(r"\n[A-Z][\w -]*: ", value, maxsplit=1)[0]
    return " ".join(value.split())


def cargo(*args):
    return subprocess.check_output(
        ["cargo", *args, "--locked", "--offline"], cwd=ROOT, encoding="utf-8"
    )


def supplement(path):
    """Return the path of a license shipped only as an upstream notice."""
    return f"NOTICES/LICENSE-{Path(path).name}"


def package_path(crate, path):
    """Locate the package copy of a workspace license or notice."""
    if SUPPLEMENTS.get(crate) == path:
        return supplement(path)
    return path


def port_licenses(body, prefix, terms):
    """Only the ported files and explicitly named portions inherit upstream terms."""
    pattern = prefix + f"({SOURCE_PATH})"
    ports = set()
    if body.startswith("Files, ported: "):
        files = re.split(r"\n(?:Files, |Source: )", body, maxsplit=1)[0]
        ports.update((path, terms.split()[0]) for path in re.findall(pattern, files))
    for paragraph in body.split("\n\n")[1:]:
        if "\nPort license: " in paragraph:
            license_id = field(paragraph, "Port license")
            ports.update((p, license_id) for p in re.findall(pattern, paragraph))
    return ports


def index(text, crate=None):
    """Map each title to its notices for the crates listed in each paragraph."""
    parts = re.split(r"(?m)^\d+\. (.+)\n-{3,}\n\n", text)
    if len(parts) == 1:
        raise ValueError("no numbered entries")
    entries = {}
    for title, body in zip(parts[1::2], parts[2::2], strict=True):
        if crate and f"crates/{crate}/" not in body:
            continue
        if title in entries:
            raise ValueError(f"duplicate entry for {title}")
        if (
            not body.startswith("Files")
            or "\nSource: " not in body
            or "\nLicense: " not in body
        ):
            raise ValueError(f"{title} needs files, source and license")
        files = set()
        for paragraph in body.strip().split("\n\n"):
            if crate and f"crates/{crate}/" not in paragraph:
                continue
            for line in re.findall(r"(?m)^Notices: (.*)$", paragraph):
                for name in line.split(", "):
                    if not re.fullmatch(
                        r"(?:NOTICES/LICENSE-|LICENSES/)[A-Za-z0-9][A-Za-z0-9._-]*\.txt",
                        name,
                    ):
                        raise ValueError(f"{title} has an invalid notice name {name!r}")
                    files.add(package_path(crate, name))
        if not files:
            raise ValueError(f"{title} has no notice file")
        source = field(body, "Source")
        terms = field(body, "License")
        prefix = (
            re.escape(f"crates/{crate}/")
            if crate
            else r"(?<![\w/])(?:crates/[\w.-]+/)?"
        )
        paths = set(re.findall(prefix + f"({SOURCE_PATH})", body))
        if not source or not terms or not paths:
            raise ValueError(f"{title} needs affected paths, source and license")
        for license_id, filename in (
            ("Apache-2.0", APACHE),
            ("GPL-3.0-or-later", GPL),
            ("CC0", "LICENSES/CC0-1.0.txt"),
            ("ODC-By-1.0", "LICENSES/ODC-By-1.0.txt"),
        ):
            if license_id in terms and files.isdisjoint(
                {filename, supplement(filename)}
            ):
                raise ValueError(f"{title} needs {filename}")
        ports = port_licenses(body, prefix, terms)
        files.update(f"LICENSES/{license_id}.txt" for _, license_id in ports)
        entries[title] = Entry(files, paths, source, terms, ports)
    return entries


def check_workspace(notices):
    referenced = {file for entry in index(notices).values() for file in entry.notices}
    for path in set(re.findall(r"crates/[\w.-]+/" + SOURCE_PATH, notices)):
        if ".." in Path(path).parts:
            raise ValueError(f"invalid workspace path {path}")
        if not (ROOT / path).exists():
            raise ValueError(f"workspace notice refers to missing path {path}")
    files = {
        p.relative_to(ROOT).as_posix()
        for folder in ("LICENSES", "NOTICES")
        for p in (ROOT / folder).glob("*.txt")
        if p.name != NOTICES.name
    }
    referenced.update({AGPL, "LICENSES/MIT.txt"})
    if files != referenced:
        raise ValueError(
            f"workspace notice index and files disagree on {sorted(files ^ referenced)}"
        )
    for name in files:
        if not (ROOT / name).read_bytes().strip():
            raise ValueError(f"empty workspace notice {name}")


def check_ports(folder, entries, paths, license_ids):
    """Catch lost port terms even when the remaining header passes REUSE lint."""
    for entry in entries.values():
        for path, license_id in sorted(entry.ports):
            if license_id not in license_ids:
                yield f"{folder.name} omits {license_id} from Cargo metadata"
            files = (
                [p for p in paths if p.startswith(path) and p.endswith(".rs")]
                if path.endswith("/")
                else [path]
            )
            if not files:
                yield f"{folder.name} packages no Rust files under {path}"
            for filename in sorted(files):
                file = folder / filename
                if filename not in paths or not file.is_file():
                    yield f"{folder.name} omits port {filename}"
                    continue
                text = file.read_text(encoding="utf-8")
                expressions = re.findall(
                    r"(?m)^[ \t]*(?://|#)?[ \t]*SPDX-License-Identifier[:][ \t]+(.+)$",
                    text,
                )
                if not any(license_id in expr.split(" AND ") for expr in expressions):
                    yield f"{folder.name}/{filename} needs {license_id} in its SPDX tags"


def check_package(package, workspace_notices):
    name = package["name"]
    license_ids = (package.get("license") or "").split()
    if "AGPL-3.0-or-later" not in license_ids:
        yield f"{name} does not declare AGPL-3.0-or-later in Cargo metadata"
    folder = Path(package["manifest_path"]).parent
    listing = cargo("package", "--list", "--allow-dirty", "-p", name)
    paths = {Path(line).as_posix() for line in listing.splitlines()}
    required = {AGPL, "REUSE.toml"}
    local = folder / NOTICES
    expected = index(workspace_notices, name)
    if expected or local.is_file():
        required.add(NOTICES.as_posix())
    if local.is_file():
        try:
            actual = index(local.read_text(encoding="utf-8"))
        except ValueError as error:
            yield f"{name}: {error}"
        else:
            for title in sorted(expected.keys() | actual.keys()):
                if title not in expected or title not in actual:
                    yield f"{name}: {title} is missing from one index"
                    continue
                for key in Entry._fields:
                    if getattr(expected[title], key) != getattr(actual[title], key):
                        yield f"{name}: {key} for {title} differs between indexes"
    texts = {file for entry in expected.values() for file in entry.notices}
    yield from check_ports(folder, expected, paths, license_ids)
    if "GPL-3.0-or-later" in license_ids:
        texts.add(package_path(name, GPL))
    required.update(texts)
    sources = {
        package_path(name, path): path for path in (*SUPPLEMENTS.values(), APACHE)
    }
    for path in sorted(paths - required):
        if path.startswith(("LICENSES/", "NOTICES/")):
            yield f"{name} packages an unlisted notice {path}"
    for path in sorted(required):
        if path not in paths or not (folder / path).is_file():
            yield f"{name} omits {path} from its package"
        elif (
            path not in {NOTICES.as_posix(), "REUSE.toml"}
            and (folder / path).read_bytes()
            != (ROOT / sources.get(path, path)).read_bytes()
        ):
            yield f"{name} has a different copy of {path}"


def main():
    metadata = json.loads(cargo("metadata", "--no-deps", "--format-version", "1"))
    packages = metadata["packages"]
    notices = (ROOT / NOTICES).read_text(encoding="utf-8")
    try:
        check_workspace(notices)
    except ValueError as error:
        sys.exit(f"{NOTICES}: {error}")
    errors = [error for pkg in packages for error in check_package(pkg, notices)]
    if errors:
        sys.exit("\n".join(errors))
    print(f"Checked license files in {len(packages)} Cargo package lists.")


if __name__ == "__main__":
    main()
