"""
###########################################################################
Package the crates selected by Release Please and publish their GitHub drafts.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
from dataclasses import dataclass
import hashlib
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.parse import urlencode


@dataclass(frozen=True)
class Release:
    name: str
    version: str
    release_id: int
    archive: Path

    @property
    def tag(self):
        return f"{self.name}-v{self.version}"

    @property
    def checksum(self):
        return self.archive.with_suffix(".sha256")

    def checksum_line(self):
        return f"{digest(self.archive)}  {self.archive.name}\n".encode("ascii")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def selected(drafts, target):
    """Match each release ID to the crate and version in this checkout."""
    versions = json.loads(Path(".github/release-please-manifest.json").read_bytes())
    if not drafts or len(set(drafts.values())) != len(drafts):
        raise ValueError("Expected distinct release IDs")
    releases = []
    for path, release_id in drafts.items():
        if path not in versions or not re.fullmatch(
            r"crates/dsplib(?:-[a-z0-9]+)*", path
        ):
            raise ValueError(f"Unknown crate: {path}")
        if type(release_id) is not int or release_id <= 0:
            raise ValueError(f"Invalid release ID for {path}")
        name, version = Path(path).name, versions[path]
        with (Path(path) / "Cargo.toml").open("rb") as file:
            package = tomllib.load(file)["package"]
        if (package["name"], package["version"]) != (name, version):
            raise ValueError(f"Release manifest differs from {path}/Cargo.toml")
        archive = target / "package" / f"{name}-{version}.crate"
        releases.append(Release(name, version, release_id, archive))
    return releases


def package(releases):
    """Package related crates together so Cargo can resolve new dependencies."""
    command = ["cargo", "package", "--locked"]
    for release in releases:
        command.extend(["-p", release.name])
    subprocess.run(command, check=True)
    for release in releases:
        release.checksum.write_bytes(release.checksum_line())


def api(release, *args):
    endpoint = f"repos/{os.environ['GITHUB_REPOSITORY']}/releases/{release.release_id}"
    return json.loads(subprocess.check_output(["gh", "api", endpoint, *args]))


def upload(release, path):
    """Send the file to the exact draft ID returned by Release Please."""
    repo = os.environ["GITHUB_REPOSITORY"]
    query = urlencode({"name": path.name})
    endpoint = f"/repos/{repo}/releases/{release.release_id}/assets?{query}"
    headers = {
        "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
        "Content-Type": "application/octet-stream",
        "User-Agent": "dsplib-release",
    }
    connection = HTTPSConnection("uploads.github.com", timeout=120)
    try:
        connection.request("POST", endpoint, path.read_bytes(), headers)
        response = connection.getresponse()
        if response.status != 201:
            raise RuntimeError(f"Upload failed for {path.name}: HTTP {response.status}")
    finally:
        connection.close()


def missing_assets(release, remote):
    """Accept a previous upload only if GitHub reports the expected digest."""
    if (
        remote["tag_name"] != release.tag
        or remote["target_commitish"] != os.environ["GITHUB_SHA"]
    ):
        raise ValueError(f"Unexpected tag or commit for {release.tag}")
    if release.checksum.read_bytes() != release.checksum_line():
        raise ValueError(f"Invalid checksum for {release.tag}")
    missing = {p.name: p for p in (release.archive, release.checksum)}
    for asset in remote["assets"]:
        path = missing.pop(asset["name"], None)
        if (
            path is None
            or asset["state"] != "uploaded"
            or asset["digest"] != f"sha256:{digest(path)}"
        ):
            raise ValueError(f"Unexpected asset for {release.tag}: {asset['name']}")
    if missing and not remote["draft"]:
        raise ValueError(f"Published release lacks assets: {release.tag}")
    return list(missing.values())


def publish(releases):
    """Verify the whole batch before making any draft immutable."""
    drafts = []
    for release in releases:
        remote = api(release)
        missing = missing_assets(release, remote)
        if missing:
            for path in missing:
                upload(release, path)
            remote = api(release)
            if missing_assets(release, remote):
                raise ValueError(f"Incomplete upload for {release.tag}")
        if remote["draft"]:
            drafts.append(release)
    for release in drafts:
        remote = api(release, "--method", "PATCH", "-F", "draft=false")
        if remote["draft"] or missing_assets(release, remote):
            raise ValueError(f"Could not publish {release.tag}")
        print(f"Published {release.tag}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["package", "publish"])
    args = parser.parse_args()
    crates = selected(
        json.loads(os.environ["RELEASE_DRAFTS"]), Path(os.environ["CARGO_TARGET_DIR"])
    )
    if args.action == "package":
        package(crates)
    else:
        publish(crates)
