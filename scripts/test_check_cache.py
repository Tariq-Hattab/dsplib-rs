"""
###########################################################################
Check when a staged result can be reused.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

with patch.object(
    sys,
    "path",
    [str(Path(__file__).resolve().parents[1] / ".github/scripts"), *sys.path],
):
    import check_cache


CORE = "crates/core/src/lib.rs"
SOURCE = "crates/filter/src/lib.rs"
OTHER = "crates/stats/src/lib.rs"
GUIDE = "crates/filter/docs/example.md"
FIXTURE = "crates/filter/tests/data/signal.json"
TEST = ("cargo", "test", "-p", "filter", "--test", "reference")
DOC = ("cargo", "test", "-p", "filter", "--doc")


class CheckCacheTests(unittest.TestCase):
    def setUp(self):
        files = dict.fromkeys(
            (CORE, SOURCE, OTHER, GUIDE, FIXTURE, "Cargo.lock", "README.md"), "initial"
        )
        deps = {"filter": {"core"}, "core": set(), "stats": set()}
        self.cache = check_cache.CheckCache(":memory:", files, deps)
        self.addCleanup(self.cache.db.close)
        compiler = patch.object(check_cache, "compiler", return_value="rustc")
        compiler.start()
        self.addCleanup(compiler.stop)

    def test_only_completed_commands_are_reused(self):
        execute = Mock(side_effect=[SystemExit(1), KeyboardInterrupt, None])
        for error in (SystemExit, KeyboardInterrupt):
            with self.assertRaises(error):
                self.cache.check(TEST, None, execute)
        self.cache.check(TEST, None, execute)
        self.cache.check(TEST, None, execute)
        self.assertEqual(execute.call_count, 3)

    def test_edits_during_a_check_invalidate_the_result(self):
        self.cache.verify = Mock(side_effect=SystemExit(1))
        execute = Mock()
        with self.assertRaises(SystemExit):
            self.cache.check(TEST, None, execute)
        self.cache.verify = None
        self.cache.check(TEST, None, execute)
        self.assertEqual(execute.call_count, 2)

    def test_transitive_inputs_and_removed_files(self):
        key = self.cache.key(TEST)
        for path in (OTHER, GUIDE, "README.md", "crates/stats/tests/data/other.json"):
            self.cache.files[path] = "edited"
            self.assertEqual(key, self.cache.key(TEST))
        for path in (CORE, SOURCE, FIXTURE, "Cargo.lock"):
            with patch.dict(self.cache.files, {path: "edited"}):
                self.assertNotEqual(key, self.cache.key(TEST))
            with patch.dict(self.cache.files):
                del self.cache.files[path]
                self.assertNotEqual(key, self.cache.key(TEST))

    def test_comment_edits_keep_runtime_results(self):
        def set_source(source):
            block = b"abc blob %d\n" % len(source) + source + b"\n"
            with patch.object(
                check_cache.subprocess, "check_output", return_value=block
            ):
                self.cache.code = check_cache.code_ids({SOURCE: "100644 abc 0"})
            self.cache.files[SOURCE] = source.decode()

        set_source(b"/// Old\nfn f() {}")
        runtime, docs = self.cache.key(TEST), self.cache.key(DOC)
        set_source(b"/// Old\nfn f() {} // Note")
        self.assertEqual(docs, self.cache.key(DOC))
        set_source(b"/// New\nfn f() {}")
        self.assertEqual(runtime, self.cache.key(TEST))
        self.assertNotEqual(docs, self.cache.key(DOC))
        set_source(b"/// New\nfn g() {}")
        self.assertNotEqual(runtime, self.cache.key(TEST))

    def test_options_and_environment(self):
        key = self.cache.key(TEST)
        self.assertNotEqual(key, self.cache.key((*TEST, "--features", "simd")))
        with patch.dict(os.environ, RUSTFLAGS="-C target-cpu=native"):
            self.assertNotEqual(key, self.cache.key(TEST))
        with patch.object(check_cache, "compiler", return_value="other"):
            self.assertNotEqual(key, self.cache.key(TEST))

    def test_per_crate_reuse_and_workflows(self):
        lint = ("actionlint", ".github/workflows/validate.yml")
        reuse = ("reuse", "--root", "crates/filter", "lint")
        original = self.cache.key(reuse)
        workflow = self.cache.key(lint)
        self.cache.files[".github/workflows/validate.yml"] = "edited"
        self.assertNotEqual(workflow, self.cache.key(lint))
        self.assertEqual(original, self.cache.key(reuse))
        self.cache.files["crates/filter/REUSE.toml"] = "added"
        self.assertNotEqual(original, self.cache.key(reuse))
