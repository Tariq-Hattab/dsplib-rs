"""
###########################################################################
Downloads the dsplib test dataset from Hugging Face and checks every file.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
import hashlib
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHECKSUMS = "checksums.json"


def validate_manifest(records):
    """Reserve the checksum file and reject ambiguous names before downloading."""
    entries = {CHECKSUMS: (CHECKSUMS, False)}
    for record in records:
        name = record["path"]
        parts = name.split("/")
        for i, part in enumerate(parts):
            if (
                not re.fullmatch(r"[A-Za-z0-9_.-]+", part)
                or part.endswith(".")
                or re.fullmatch(
                    r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", part.split(".")[0], re.I
                )
            ):
                raise ValueError(f"unsafe path in the dataset: {name}")
            path = "/".join(parts[: i + 1])
            key = path.lower()
            folder = i + 1 < len(parts)
            if key in entries and (not folder or entries[key] != (path, True)):
                raise ValueError(f"conflicting path in the dataset: {name}")
            entries[key] = (path, folder)


def main():
    parser = argparse.ArgumentParser(description="Downloads the dsplib test dataset.")
    parser.add_argument("repository", help="the dataset, as OWNER/NAME")
    parser.add_argument("folder", type=Path, help="a new folder for the dataset")
    parser.add_argument("--revision", default="main", help="a tag, branch or commit")
    parser.add_argument("--server", default="https://huggingface.co")
    args = parser.parse_args()
    base = f"{args.server}/datasets/{args.repository}/resolve/{args.revision}/"

    def read(name):
        with urllib.request.urlopen(base + urllib.parse.quote(name)) as response:
            return response.read()

    def save(record):
        name = record["path"]
        data = read(name)
        if (
            len(data) != record["bytes"]
            or hashlib.sha256(data).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"{name} differs from its SHA-256 digest")
        target = args.folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(data)
        return len(data)

    checksums = read(CHECKSUMS)
    records = json.loads(checksums)
    validate_manifest(records)
    args.folder.mkdir(parents=True)
    with ThreadPoolExecutor(4) as pool:
        total = sum(pool.map(save, records))
    with (args.folder / CHECKSUMS).open("xb") as output:
        total += output.write(checksums)
    print(
        f"Downloaded {len(records) + 1} files, {total / 1e6:.0f} MB, to {args.folder}"
    )


if __name__ == "__main__":
    main()
