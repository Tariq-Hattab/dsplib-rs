"""
###########################################################################
Checks dataset paths and the checksum file saved by the downloader.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import hashlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import call, mock_open, patch

from download_test_data import main, validate_manifest


class DatasetNames(unittest.TestCase):
    def test_shared_folder(self):
        validate_manifest(
            [{"path": "filter/fir/reference.f64"}, {"path": "filter/fir/LICENSE"}]
        )

    def test_unsafe_names(self):
        for path in ("", "/x", "../x", r"..\x", "a:x", "a//x", "a.", "a/NUL.txt"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_manifest([{"path": path}])

    def test_conflicting_names(self):
        for a, b in (
            ("x", "X"),
            ("x", "x"),
            ("a/x", "A/y"),
            ("a", "a/x"),
            ("a/x", "a"),
        ):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                validate_manifest([{"path": a}, {"path": b}])

    def test_reserved_checksum_path(self):
        for path in ("checksums.json", "CHECKSUMS.JSON", "Checksums.json/data"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_manifest([{"path": path}])


class DatasetDownload(unittest.TestCase):
    def test_preserves_original_checksums_after_verification(self):
        data = b"[]"
        record = {
            "path": "manifest.json",
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        checksums = (json.dumps([record], indent=2) + "\n").encode()
        output = mock_open()
        output.return_value.write.side_effect = len
        with (
            patch(
                "sys.argv", ["download_test_data.py", "owner/dsplib-test-data", "data"]
            ),
            patch(
                "urllib.request.urlopen",
                side_effect=[io.BytesIO(checksums), io.BytesIO(data)],
            ),
            patch.object(Path, "mkdir"),
            patch.object(Path, "open", autospec=True, side_effect=output),
            patch("builtins.print"),
        ):
            main()
        self.assertEqual(
            output.call_args_list,
            [
                call(Path("data/manifest.json"), "xb"),
                call(Path("data/checksums.json"), "xb"),
            ],
        )
        self.assertEqual(
            output.return_value.write.call_args_list, [call(data), call(checksums)]
        )
