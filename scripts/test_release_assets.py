"""
###########################################################################
Check which Cargo packages a GitHub release publishes and how retries work.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / ".github/scripts"), *sys.path]):
    import release_assets as assets


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict(os.environ, GITHUB_SHA="a" * 64, GITHUB_REPOSITORY="owner/repo")
        )
        self.core, self.utils = assets.selected(
            {"crates/dsplib-core": 1, "crates/dsplib-utils": 2}, Path("target")
        )
        self.data = {}
        for crate in (self.core, self.utils):
            payload = crate.name.encode()
            checksum = hashlib.sha256(payload).hexdigest()
            self.data[crate.archive] = payload
            self.data[crate.checksum] = f"{checksum}  {crate.archive.name}\n".encode()
        self.enterContext(
            patch.object(Path, "read_bytes", lambda path: self.data[path])
        )
        self.enterContext(
            patch.object(
                assets,
                "digest",
                lambda path: hashlib.sha256(self.data[path]).hexdigest(),
            )
        )
        self.api = self.enterContext(patch.object(assets, "api"))
        self.upload = self.enterContext(patch.object(assets, "upload"))

    def remote(self, crate, *files, draft=True):
        return {
            "tag_name": crate.tag,
            "target_commitish": os.environ["GITHUB_SHA"],
            "draft": draft,
            "assets": [
                {
                    "name": path.name,
                    "digest": "sha256:" + assets.digest(path),
                    "state": "uploaded",
                }
                for path in files
            ],
        }

    def test_package_only_the_selected_crates_together(self):
        with patch("subprocess.run") as run, patch.object(Path, "write_bytes") as write:
            assets.package([self.core, self.utils])
        run.assert_called_once_with(
            ["cargo", "package", "--locked", "-p", "dsplib-core", "-p", "dsplib-utils"],
            check=True,
        )
        self.assertEqual(
            [c.args[0] for c in write.call_args_list],
            [self.data[c.checksum] for c in (self.core, self.utils)],
        )

    def test_resume_after_partial_upload_and_partial_publication(self):
        a, b = self.core, self.utils
        self.api.side_effect = [
            self.remote(a, a.archive, a.checksum, draft=False),
            self.remote(b, b.archive),
            self.remote(b, b.archive, b.checksum),
            self.remote(b, b.archive, b.checksum, draft=False),
        ]
        with patch("builtins.print") as report:
            assets.publish([a, b])
        report.assert_called_once_with(f"Published {b.tag}")
        self.upload.assert_called_once_with(b, b.checksum)
        self.api.assert_called_with(b, "--method", "PATCH", "-F", "draft=false")

    def test_bad_digest_blocks_the_entire_batch(self):
        a, b = self.core, self.utils
        bad = self.remote(b, b.archive, b.checksum)
        bad["assets"][1]["digest"] = "sha256:" + "0" * 64
        self.api.side_effect = [
            self.remote(a, a.archive, a.checksum),
            self.remote(b),
            bad,
        ]
        with self.assertRaisesRegex(ValueError, "Unexpected asset"):
            assets.publish([a, b])
        self.assertTrue(all(len(c.args) == 1 for c in self.api.call_args_list))

    def test_wrong_tag_commit_or_published_release_blocks_upload(self):
        for change in [
            {"tag_name": "other"},
            {"target_commitish": "main"},
            {"draft": False},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.api.return_value = self.remote(self.core) | change
                assets.publish([self.core])
        self.upload.assert_not_called()

    def test_local_checksum_must_name_the_package(self):
        self.data[self.core.checksum] = self.data[self.utils.checksum]
        self.api.return_value = self.remote(self.core)
        with self.assertRaisesRegex(ValueError, "Invalid checksum"):
            assets.publish([self.core])
        self.upload.assert_not_called()

    def test_incomplete_upload_leaves_draft_unpublished(self):
        crate = self.core
        self.api.side_effect = [self.remote(crate), self.remote(crate, crate.archive)]
        with self.assertRaisesRegex(ValueError, "Incomplete upload"):
            assets.publish([crate])
        self.assertEqual(self.api.call_count, 2)


class UploadTests(unittest.TestCase):
    def test_upload_uses_draft_id_and_checks_response(self):
        crate = assets.selected({"crates/dsplib": 123}, Path("target"))[0]
        with (
            patch.dict(os.environ, GITHUB_REPOSITORY="owner/repo", GH_TOKEN="example"),
            patch.object(assets, "HTTPSConnection") as connect,
            patch.object(Path, "read_bytes", return_value=b"package"),
        ):
            client = connect.return_value
            client.getresponse.return_value.status = 201
            assets.upload(crate, crate.archive)
            connect.assert_called_once_with("uploads.github.com", timeout=120)
            self.assertEqual(
                client.request.call_args.args[:3],
                (
                    "POST",
                    f"/repos/owner/repo/releases/123/assets?name={crate.archive.name}",
                    b"package",
                ),
            )
            client.getresponse.return_value.status = 422
            with self.assertRaisesRegex(RuntimeError, "HTTP 422"):
                assets.upload(crate, crate.archive)
            self.assertEqual(client.close.call_count, 2)


class SelectionTests(unittest.TestCase):
    def test_releases_start_as_drafts(self):
        config = json.loads((ROOT / ".github/release-please-config.json").read_bytes())
        self.assertIs(config["draft"], True)
        self.assertFalse(
            any(p.get("draft") is False for p in config["packages"].values())
        )

    def test_reject_empty_unknown_and_ambiguous_selections(self):
        for drafts in [
            {},
            {"../crates/dsplib": 1},
            {"crates/dsplib": 0},
            {"crates/dsplib": 1, "crates/dsplib-core": 1},
        ]:
            with self.subTest(drafts=drafts), self.assertRaises(ValueError):
                assets.selected(drafts, Path("target"))
