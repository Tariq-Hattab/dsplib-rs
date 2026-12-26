"""
###########################################################################
Checks the names in the test dataset before any files are written.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import unittest

from download_test_data import validate_manifest


class DatasetNames(unittest.TestCase):
    def test_shared_folder(self):
        validate_manifest(
            [{"path": "eeg_filters/reference.f64"}, {"path": "eeg_filters/LICENSE"}]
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
