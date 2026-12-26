"""
###########################################################################
Check which jobs run for source, documentation and release changes.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import mock_open, patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / ".github/scripts"), *sys.path]):
    import check_staged
    import pr_checks
    from changes import GRAPH, ci_jobs, select
    from check_staged import check_versions, use_workspace_toolchain


DEPS = {
    "dsplib-core": set(),
    "dsplib-stats": {"dsplib-core"},
    "dsplib-filter": {"dsplib-stats"},
    "dsplib-state-space": {"dsplib-core"},
    "dsplib": {"dsplib-filter", "dsplib-state-space"},
}
SOURCE = "crates/dsplib-core/src/lib.rs"


def changes(before, after):
    paths = sorted(before.keys() | after.keys())
    return select(paths, DEPS, before.__getitem__, after.__getitem__)


class PullRequestChecks(unittest.TestCase):
    def setUp(self):
        self.commit = "a" * 64
        self.tree = "b" * 64
        self.pr = {
            "number": 7,
            "merged_at": "2026-12-26T12:00:00Z",
            "merge_commit_sha": self.commit,
            "base": {"ref": "main"},
            "head": {"sha": "c" * 64},
        }
        self.run_info = {
            "id": 23,
            "event": "pull_request",
            "path": ".github/workflows/validate.yml",
            "head_sha": self.pr["head"]["sha"],
            "status": "completed",
            "conclusion": "success",
            "run_attempt": 2,
        }
        self.record = {"name": f"pr-7-tree-{self.tree}-1", "expired": False}
        self.records = {"artifacts": [self.record], "total_count": 1}

    def lookup(self, tree=None):
        responses = {
            f"commits/{self.commit}/pulls": [self.pr],
            "actions/workflows/validate.yml/runs?event=pull_request&head_sha="
            + self.pr["head"]["sha"]
            + "&per_page=1": {"workflow_runs": [self.run_info]},
            "actions/runs/23/artifacts": self.records,
        }
        with patch.object(pr_checks, "api", side_effect=responses.__getitem__):
            return pr_checks.matching_run(self.commit, tree or self.tree)

    def test_success_after_retry_uses_original_tree(self):
        self.assertEqual(self.lookup(), 23)
        self.assertIsNone(self.lookup(self.pr["head"]["sha"]))
        self.assertIsNone(self.lookup("b" * 40))

    def test_full_rerun_must_agree_with_the_original_tree(self):
        self.records["total_count"] = 2
        self.assertIsNone(self.lookup())
        second = {"name": f"pr-7-tree-{self.tree}-2", "expired": False}
        self.records["artifacts"].append(second)
        self.assertEqual(self.lookup(), 23)
        second["name"] = f"pr-7-tree-{self.commit}-2"
        self.assertIsNone(self.lookup())

    def test_wrong_merge_or_run(self):
        for obj, key, value in (
            (self.pr, "merged_at", None),
            (self.pr, "merge_commit_sha", "d" * 64),
            (self.pr["base"], "ref", "other"),
            (self.pr, "number", 8),
            (self.run_info, "event", "push"),
            (self.run_info, "path", ".github/workflows/gpu.yml"),
            (self.run_info, "head_sha", self.commit),
            (self.run_info, "conclusion", "failure"),
            (self.run_info, "conclusion", "cancelled"),
            (self.run_info, "status", "in_progress"),
            (self.record, "expired", True),
            (self.record, "name", None),
        ):
            with self.subTest(key=key, value=value), patch.dict(obj, {key: value}):
                self.assertIsNone(self.lookup())

    def test_missing_evidence_runs_checks(self):
        for responses in (
            [[]],
            [[self.pr], {"workflow_runs": []}],
            [
                [self.pr],
                {"workflow_runs": [self.run_info]},
                {"artifacts": [], "total_count": 0},
            ],
            [subprocess.TimeoutExpired("gh", 15)],
            [subprocess.CalledProcessError(403, "gh")],
            [{}],
            [[{}]],
        ):
            with (
                patch.object(pr_checks, "api", side_effect=responses),
                patch.dict(os.environ, GITHUB_SHA=self.commit),
                patch.object(subprocess, "check_output", return_value=self.tree),
                patch("builtins.open", mock_open()) as output,
                patch("builtins.print"),
            ):
                pr_checks.main()
                output.assert_not_called()


class CheckSelection(unittest.TestCase):
    def assert_no_suite(self, checks):
        for key in ("tests", "benches"):
            self.assertEqual(checks[key], [])
        self.assertNotIn("gpu", checks["tasks"])

    def test_readme_and_guide(self):
        for path in ("README.md", "docs/testing.md", "crates/dsplib-core/README.md"):
            plan = changes({}, {path: "Guide"})
            self.assert_no_suite(plan)
            self.assertEqual(plan["docs"], [])
            self.assertIn("links", plan["tasks"])

    def test_pull_request_reuse_files(self):
        plan = changes(
            {},
            {
                ".github/workflows/validate.yml": "",
                ".github/scripts/pr_checks.py": "",
                "scripts/test_changes.py": "",
                "docs/testing.md": "",
                "docs/releases.md": "",
            },
        )
        self.assertEqual(ci_jobs(plan), ([], []))
        self.assertEqual(set(plan["tasks"]), {"links", "python", "workflows"})

    def test_embedded_documentation(self):
        plan = changes({}, {"crates/dsplib-filter/docs/apply.md": "Guide"})
        self.assert_no_suite(plan)
        self.assertEqual(plan["docs"], ["dsplib-filter"])

    def test_comment_edits(self):
        code = "fn run() {}\n"
        for comment in (
            "// A note.",
            "/* A /* nested */ comment. */",
            "/// A summary.",
            "//! A module.",
        ):
            for before, after in (
                (code, comment + "\n" + code),
                (code.rstrip() + " " + comment + "\n", code),
            ):
                plan = changes({SOURCE: before}, {SOURCE: after})
                self.assert_no_suite(plan)
                self.assertIn("fmt", plan["tasks"])
                self.assertEqual(bool(plan["docs"]), comment.startswith(("///", "//!")))

    def test_literals_and_code_are_not_comments(self):
        for code in (
            'let a = r#"quoted " // old"#;',
            'let a = "\n// old\n";',
            'let a = "/* old */";',
            "fn old() {} // text",
            "/* text */ fn old() {}",
        ):
            plan = changes({SOURCE: code}, {SOURCE: code.replace("old", "new")})
            self.assertEqual(set(plan["tests"]), DEPS.keys())
            self.assertIn("gpu", plan["tasks"])

    def test_documentation_attributes(self):
        for attr in ('#[doc = "old"]', '#![doc = r#"old"#]'):
            plan = changes({SOURCE: attr}, {SOURCE: attr.replace("old", "new")})
            self.assert_no_suite(plan)
            self.assertEqual(plan["docs"], ["dsplib-core"])

    def test_native_comments_and_mixed_edits(self):
        path = "crates/dsplib-stats/src/kernels.cu"
        source = "int n = 1; // old"
        plan = changes({path: source}, {path: source.replace("old", "new")})
        self.assert_no_suite(plan)
        self.assertIn("clang", plan["tasks"])
        plan = changes({path: source}, {path: "int n = 2; // new"})
        self.assertIn("dsplib-stats", plan["tests"])
        self.assertIn("gpu", plan["tasks"])

    def test_embedded_kernel(self):
        path = "crates/dsplib-stats/src/bridge.cpp"
        source = '/* note */ const char* kernel = R"CLC(\n"// old"\n)CLC";'
        plan = changes({path: source}, {path: source.replace("note", "new")})
        self.assert_no_suite(plan)
        plan = changes({path: source}, {path: source.replace("old", "new")})
        self.assertIn("gpu", plan["tasks"])

    def test_reverse_dependencies_and_test_scope(self):
        plan = changes({}, {"crates/dsplib-stats/src/lib.rs": ""})
        self.assertEqual(
            set(plan["tests"]), {"dsplib-stats", "dsplib-filter", "dsplib"}
        )
        plan = changes({}, {"crates/dsplib-stats/tests/ranks_vs_scipy.rs": ""})
        self.assertEqual(plan["tests"], ["dsplib-stats"])
        self.assertEqual(plan["docs"], [])
        self.assertIn("gpu", plan["tasks"])
        self.assertEqual(plan["benches"], [])

    def test_bench_and_python(self):
        plan = changes({}, {"crates/dsplib/benches/kernels.rs": ""})
        self.assertEqual(plan["benches"], ["dsplib"])
        self.assertEqual(plan["tests"], [])
        plan = changes({}, {"scripts/run_bundled_tests.py": ""})
        self.assert_no_suite(plan)
        self.assertIn("python", plan["tasks"])

    def test_version_only_and_mixed_changes(self):
        before = {
            "Cargo.toml": '[workspace.package]\nedition="2024"\n[workspace.dependencies]\ndsplib-core={version="0.8.0",path="crates/dsplib-core"}',
            "Cargo.lock": '[[package]]\nname="dsplib-core"\nversion="0.8.0"',
            "crates/dsplib-core/Cargo.toml": '[package]\nname="dsplib-core"\nversion="0.8.0"',
            "crates/dsplib/Cargo.toml": '[package]\nname="dsplib"\nversion="0.6.0"',
            ".github/release-please-manifest.json": '{"crates/dsplib-core":"0.8.0","crates/dsplib":"0.6.0"}',
            "crates/dsplib-core/CHANGELOG.md": "0.8.0",
        }
        after = {p: old.replace("0.8.0", "0.8.1") for p, old in before.items()}
        plan = changes(before, after)
        self.assert_no_suite(plan)
        self.assertEqual(plan["docs"], [])
        self.assertEqual(set(plan["tasks"]), {"links", "metadata"})
        path = "crates/dsplib/Cargo.toml"
        plan = changes(
            before, {**after, path: after[path] + '\n[dependencies]\nrayon="1"'}
        )
        self.assertEqual(plan["tests"], ["dsplib"])
        self.assertIn("dependencies", plan["tasks"])
        plan = changes(before, {**after, "crates/dsplib-state-space/src/lib.rs": ""})
        self.assertEqual(set(plan["tests"]), {"dsplib", "dsplib-state-space"})
        for path, addition in (
            ("Cargo.toml", '\nrayon="1"'),
            ("Cargo.lock", '\nchecksum="changed"'),
        ):
            plan = changes(before, {**after, path: after[path] + addition})
            self.assertEqual(set(plan["tests"]), DEPS.keys())
            self.assertIn("dependencies", plan["tasks"])

    def test_registry_metadata(self):
        path = "crates/dsplib/Cargo.toml"
        before = {
            "Cargo.toml": "[workspace.dependencies]\n[workspace.package]\npublish=false",
            path: '[package]\nname="dsplib"\nversion="0.8.0"',
        }
        after = {
            "Cargo.toml": before["Cargo.toml"].replace("false", '["crates-io"]')
            + '\nrepository="https://github.com/Tariq-Hattab/dsplib-rs"',
            path: before[path] + '\nkeywords=["dsp"]\ncategories=["science"]',
        }
        plan = changes(before, after)
        self.assert_no_suite(plan)
        self.assertEqual(plan["tasks"], ["metadata"])
        after[path] += '\n[features]\ndefault=["filter"]'
        self.assertEqual(changes(before, after)["tests"], ["dsplib"])

    def test_deleted_source(self):
        plan = changes({SOURCE: "fn f() {}"}, {})
        self.assertEqual(set(plan["tests"]), DEPS.keys())

    def test_toolchain_change(self):
        plan = changes({}, {"rust-toolchain.toml": '[toolchain]\nchannel = "stable"'})
        self.assertEqual(set(plan["tests"]), DEPS.keys())
        self.assertEqual(set(plan["docs"]), DEPS.keys())
        self.assertTrue({"fmt", "gpu"}.issubset(plan["tasks"]))


class CIJobs(unittest.TestCase):
    def test_docs_and_comments(self):
        plan = changes({SOURCE: "/// old"}, {SOURCE: "/// new"})
        early, late = ci_jobs(plan)
        self.assertFalse(early)
        self.assertEqual([job["name"] for job in late], ["Documentation (Linux)"])
        for path in ("README.md", SOURCE):
            plan = changes({path: "// old"}, {path: "// new"})
            self.assertEqual(ci_jobs(plan), ([], []))

    def test_benchmark_only(self):
        plan = changes({}, {"crates/dsplib/benches/kernels.rs": ""})
        early, late = ci_jobs(plan)
        self.assertEqual([job["mode"] for job in early], ["clippy"])
        self.assertEqual([job["mode"] for job in late], ["bench"])

    def commands(self, mode, plan):
        with (
            patch.object(sys, "argv", ["check_staged.py", mode]),
            patch.dict(os.environ, CHECKS=json.dumps(plan)),
            patch.object(check_staged, "use_workspace_toolchain"),
            patch.object(check_staged, "run") as run,
            patch("builtins.print"),
        ):
            check_staged.main()
            return [call.args for call in run.call_args_list]

    def test_retry_graph_tests_in_isolation(self):
        path = f"crates/{GRAPH}/tests/infomap_trials.rs"
        plan = select([path], {GRAPH: set()}, {}.__getitem__, {path: ""}.__getitem__)
        early, late = ci_jobs(plan)
        self.assertEqual([job["mode"] for job in early], ["clippy"] * 3)
        self.assertEqual([job["mode"] for job in late], ["graph"] * 3)
        self.assertEqual(
            self.commands("graph", plan),
            [(sys.executable, "scripts/run_bundled_tests.py", "--no-doc", "-p", GRAPH)],
        )

    def test_native_inputs(self):
        for path in (
            "tests/leiden.rs",
            "tests/native_linkage.rs",
            "tests/common/mod.rs",
            "tests/data/karate_partitions_reference_networkx.json",
            "src/lib.rs",
        ):
            name = f"crates/{GRAPH}/{path}"
            plan = select(
                [name], {GRAPH: set()}, {}.__getitem__, {name: ""}.__getitem__
            )
            self.assertEqual(plan["native"], [GRAPH], path)
            self.assertIn("native", [job["mode"] for job in ci_jobs(plan)[1]])

    def test_unknown_mode_fails(self):
        with self.assertRaisesRegex(SystemExit, "Unknown check"):
            self.commands("unknown", {})

    def test_split_jobs_cover_the_local_checks(self):
        plan = dict(
            tests=sorted(p.parent.name for p in (ROOT / "crates").glob("*/Cargo.toml")),
            native=[GRAPH, "dsplib-stats", "dsplib-decomposition"],
            docs=["dsplib", GRAPH],
            benches=["dsplib"],
            tasks=["features", "data", "gpu"],
        )
        early, late = ci_jobs(plan)
        jobs = early + late
        self.assertEqual(len(jobs), len({job["name"] for job in jobs}))
        for platform in ("Linux", "macOS", "Windows"):
            modes = [
                job["mode"] for job in jobs if job["name"].endswith(f"({platform})")
            ]
            expected = [
                "clippy",
                "docs",
                "features",
                "tests",
                "graph",
                "signals",
                "statistics",
                "native",
            ]
            if platform == "Linux":
                expected += ["bench", "gpu-build"]
            self.assertCountEqual(modes, expected)
        for mode in {job["mode"] for job in jobs}:
            self.assertTrue(self.commands(mode, plan), mode)
        tested = []
        for mode in ("tests", "graph", "signals", "statistics"):
            (command,) = self.commands(mode, plan)
            self.assertEqual(command[1:3], ("scripts/run_bundled_tests.py", "--no-doc"))
            tested.extend(command[4::2])
        self.assertCountEqual(tested, plan["tests"])
        self.assertIn("dsplib", self.commands("tests", plan)[0])
        self.assertTrue(
            all(cmd[1] == "clippy" for cmd in self.commands("clippy", plan))
        )
        self.assertTrue(
            all(
                "--doc" in cmd or cmd[1] == "doc" for cmd in self.commands("docs", plan)
            )
        )

    def test_data_lock_runs_once(self):
        plan = dict(tests=[GRAPH, "dsplib-stats"], docs=[], benches=[], tasks=["data"])
        commands = self.commands("statistics", plan) + self.commands("graph", plan)
        self.assertEqual(sum("data_lock" in cmd for cmd in commands), 1)


class WorkspaceToolchain(unittest.TestCase):
    def test_rustup_proxies_precede_system_rust(self):
        with (
            patch.dict(os.environ, PATH="system", RUSTUP_TOOLCHAIN="stable"),
            patch(
                "check_staged.shutil.which", return_value=str(Path("bin") / "rustup")
            ),
            patch("check_staged.Path.is_file", return_value=True),
            patch(
                "check_staged.Path.read_text",
                return_value='[toolchain]\nchannel="1.100.0"',
            ),
            patch("check_staged.subprocess.check_output", return_value="rustc 1.100.0"),
        ):
            use_workspace_toolchain()
            self.assertEqual(os.environ["PATH"].split(os.pathsep), ["bin", "system"])
            self.assertNotIn("RUSTUP_TOOLCHAIN", os.environ)


class ReleaseVersions(unittest.TestCase):
    def setUp(self):
        self.versions = {"crates/dsplib-core": "0.4.1", "crates/dsplib": "0.8.0"}
        self.metadata = {
            "workspace_root": ".",
            "packages": [
                {
                    "name": Path(path).name,
                    "version": version,
                    "manifest_path": f"{path}/Cargo.toml",
                }
                for path, version in self.versions.items()
            ],
        }
        self.config = {
            "release-type": "rust",
            "include-component-in-tag": True,
            "separate-pull-requests": False,
            "changelog-path": "CHANGELOG.md",
            "packages": {p: {"component": Path(p).name} for p in self.versions},
        }
        self.deps = {"dsplib-core": {"path": "crates/dsplib-core", "version": "0.4.1"}}

    def check(self):
        check_versions(self.metadata, self.config, self.versions, self.deps)

    def test_independent_versions(self):
        self.check()
        self.versions["crates/dsplib-core"] = "0.4.0"
        with self.assertRaisesRegex(SystemExit, "dsplib-core"):
            self.check()

    def test_shared_changelog(self):
        for config in (self.config["packages"]["crates/dsplib-core"], self.config):
            config["changelog-path"] = "/CHANGELOG.md"
            with self.assertRaisesRegex(SystemExit, "(?i)changelog"):
                self.check()
            del config["changelog-path"]

    def test_stale_dependency(self):
        self.deps["dsplib-core"]["version"] = "0.4.0"
        with self.assertRaisesRegex(SystemExit, "workspace.dependencies"):
            self.check()

    def test_missing_component(self):
        del self.config["packages"]["crates/dsplib-core"]
        with self.assertRaisesRegex(SystemExit, "dsplib-core"):
            self.check()
