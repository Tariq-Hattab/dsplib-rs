"""
###########################################################################
Check spelling reports for a mix of text and binary files.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import json
from pathlib import Path
import runpy
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
parse = runpy.run_path(str(ROOT / ".github/scripts/prose_lint.py"))["_parse_typos"]
binary = {
    "type": "binary_file",
    "path": "crates/dsplib/tests/data/eeg_recording_samples.f64",
}


def report(status, *entries):
    lines = "\n".join(json.dumps(entry) for entry in entries)
    return subprocess.CompletedProcess(["typos"], status, lines, "")


class SpellingReport(unittest.TestCase):
    def test_binary_recording_is_informational(self):
        self.assertEqual(parse(report(0, binary)), [])

    def test_spelling_error_after_binary_recording(self):
        typo = {"type": "typo", "path": "README.md", "typo": "word", "line_num": 5}
        (alert,) = parse(report(2, binary, typo))
        self.assertEqual((alert.where, alert.line), ("README.md", 5))

    def test_binary_record_does_not_explain_a_failure(self):
        with self.assertRaises(RuntimeError):
            parse(report(2, binary))

    def test_binary_documentation_fails(self):
        with self.assertRaises(RuntimeError):
            parse(report(0, {"type": "binary_file", "path": "README.md"}))

    def test_unknown_reports_fail(self):
        with self.assertRaises(RuntimeError):
            parse(report(0, {"type": "unexpected"}))
