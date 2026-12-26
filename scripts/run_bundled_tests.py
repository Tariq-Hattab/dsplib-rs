"""
###########################################################################
Runs the tests whose reference data is in the repository.

With the environment variable ``DSPLIB_TEST_DATA``, also runs the tests that
read the test dataset in that folder.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# These programs read the test dataset.
RECORDING = "recording_"


def test_programs(selected):
    """The integration tests of the selected workspace crates."""
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version=1"],
        cwd=ROOT,
    )
    packages = json.loads(metadata)["packages"]
    targets = [
        t
        for p in packages
        if not selected or p["name"] in selected
        for t in p["targets"]
    ]
    return {t["name"] for t in targets if "test" in t["kind"]}


def run(selected, docs):
    programs = test_programs(selected)
    skipped = set()
    if not os.environ.get("DSPLIB_TEST_DATA"):
        skipped = {name for name in programs if name.startswith(RECORDING)}
    if skipped:
        print(
            "Skipped. These programs need the test dataset "
            f"(see docs/testing.md): {', '.join(sorted(skipped))}",
            flush=True,
        )
    targets = ["--lib"]
    for name in sorted(programs - skipped):
        targets += ["--test", name]
    args = ["cargo", "test", "--locked"]
    if selected:
        for name in selected:
            args.extend(["-p", name])
    else:
        args.append("--workspace")
    if not selected or "dsplib" in selected:
        args.extend(["--features", "dsplib/infomap"])
    elif "dsplib-graph-cluster" in selected:
        args.extend(["--features", "dsplib-graph-cluster/infomap"])
    subprocess.run([*args, "--no-fail-fast", *targets], cwd=ROOT, check=True)
    if docs:
        subprocess.run([*args, "--doc"], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    parser.add_argument("-p", "--package", action="append", default=[])
    parser.add_argument("--no-doc", action="store_true", help="Run doctests separately")
    args = parser.parse_args()
    try:
        run(args.package, not args.no_doc)
    except subprocess.CalledProcessError as error:
        # Cargo already printed the failing targets and their diagnostics.
        raise SystemExit(error.returncode) from None


if __name__ == "__main__":
    main()
