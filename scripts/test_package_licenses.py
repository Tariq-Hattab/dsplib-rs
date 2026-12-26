"""
###########################################################################
Check how package license verification handles shared and crate-specific notices.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
checker = runpy.run_path(str(ROOT / ".github/scripts/check_package_licenses.py"))
index = checker["index"]
check_package = checker["check_package"]
required = [checker["AGPL"], "REUSE.toml"]
notices = (ROOT / checker["NOTICES"]).read_text(encoding="utf-8")


class PackageLicenses(unittest.TestCase):
    def test_ports_and_reproductions_have_distinct_requirements(self):
        scipy = index(notices, "dsplib-tapers")["SciPy 1.17.1"]
        self.assertIn(("src/kaiser.rs", "BSD-3-Clause"), scipy.ports)
        self.assertIn(("src/dpss/norm.rs", "BSD-3-Clause"), scipy.ports)
        self.assertNotIn(("src/dpss/sequences.rs", "BSD-3-Clause"), scipy.ports)
        self.assertIn("LICENSES/BSD-3-Clause.txt", scipy.notices)
        self.assertFalse(index(notices, "dsplib-interpolate")["SciPy 1.17.1"].ports)

    def test_port_cannot_lose_upstream_terms(self):
        folder = ROOT / "crates/dsplib-tapers"
        entries = index(notices, folder.name)
        paths = {path for entry in entries.values() for path, _ in entry.ports}
        read_text = Path.read_text

        def altered(path, *args, **kwargs):
            text = read_text(path, *args, **kwargs)
            if path.name == "kaiser.rs":
                return text.replace(" AND BSD-3-Clause", "")
            return text

        licenses = ["AGPL-3.0-or-later", "BSD-3-Clause"]
        with patch.object(Path, "read_text", altered):
            errors = list(checker["check_ports"](folder, entries, paths, licenses))
            self.assertEqual(len(errors), 1, errors)
            self.assertIn("kaiser.rs needs BSD-3-Clause", errors[0])

    def test_supplemental_terms_are_local_to_the_port(self):
        scipy = index(notices, "dsplib-filter")["SciPy 1.17.1"]
        custom = {p for p, term in scipy.ports if term == "LicenseRef-SciPy-optimize"}
        self.assertEqual(custom, {"src/primitives/design/order.rs"})
        self.assertIn(
            ("scripts/make_reference_minimum_phase.py", "BSD-3-Clause"), scipy.ports
        )

    def test_project_and_component_notices(self):
        expected = [e.notices for e in index(notices, "dsplib-filter").values()]
        self.assertIn(
            {
                "NOTICES/LICENSE-SciPy.txt",
                "LICENSES/LicenseRef-SciPy-optimize.txt",
                "LICENSES/BSD-3-Clause.txt",
            },
            expected,
        )
        self.assertIn(
            {
                "NOTICES/LICENSE-NumPy.txt",
                "NOTICES/LICENSE-NumPy-msun.txt",
                "LICENSES/BSD-2-Clause.txt",
            },
            expected,
        )
        self.assertIn({"NOTICES/LICENSE-FieldTrip.txt", checker["GPL"]}, expected)

    def test_each_local_index_matches_its_workspace_entries(self):
        checker["check_workspace"](notices)
        for folder in (ROOT / "crates").iterdir():
            path = folder / checker["NOTICES"]
            with self.subTest(crate=folder.name):
                local = (
                    index(path.read_text(encoding="utf-8")) if path.is_file() else {}
                )
                self.assertEqual(local, index(notices, folder.name))

    def test_recording_licenses_must_be_included(self):
        for filename in ("LICENSES/CC0-1.0.txt", "LICENSES/ODC-By-1.0.txt"):
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                index(
                    notices.replace(
                        f"Notices: {filename}", "Notices: NOTICES/LICENSE-SciPy.txt"
                    )
                )

    def test_invalid_pointer(self):
        for name in [
            "../SciPy.txt",
            "C:/SciPy.txt",
            "NOTICES/THIRD-PARTY-NOTICES.txt",
            "NOTICES/LICENSE-../SciPy.txt",
            "LICENSES/../SciPy.txt",
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                index(
                    notices.replace(
                        "Notices: NOTICES/LICENSE-SciPy.txt", f"Notices: {name}"
                    )
                )

    def test_stale_port_path(self):
        with self.assertRaisesRegex(ValueError, "missing path"):
            checker["check_workspace"](
                notices.replace("src/band_power.rs", "src/missing_band_power.rs")
            )

    def test_missing_package_license(self):
        for license_id in (None, "MIT"):
            package = {
                "name": "dsplib-core",
                "manifest_path": ROOT / "crates/dsplib-core/Cargo.toml",
                "license": license_id,
            }
            with (
                self.subTest(license=license_id),
                patch("subprocess.check_output", return_value="\n".join(required)),
            ):
                errors = list(check_package(package, notices))
                self.assertEqual(len(errors), 1, errors)
                self.assertIn("does not declare AGPL", errors[0])

    def test_crate_must_ship_reuse_metadata_and_license(self):
        package = {
            "name": "dsplib-core",
            "manifest_path": ROOT / "crates/dsplib-core/Cargo.toml",
            "license": "AGPL-3.0-or-later",
        }
        for missing in required:
            listing = "\n".join(path for path in required if path != missing)
            with (
                self.subTest(missing=missing),
                patch("subprocess.check_output", return_value=listing),
            ):
                self.assertEqual(
                    list(check_package(package, notices)),
                    [f"dsplib-core omits {missing} from its package"],
                )

    def test_supplement_is_the_workspace_license(self):
        for name, source in checker["SUPPLEMENTS"].items():
            with self.subTest(crate=name):
                copy = ROOT / "crates" / name / checker["package_path"](name, source)
                self.assertEqual(copy.read_bytes(), (ROOT / source).read_bytes())

    def test_matching_notice_files_cannot_mask_wrong_attribution(self):
        folder = ROOT / "crates/dsplib-interpolate"
        package = {
            "name": folder.name,
            "manifest_path": folder / "Cargo.toml",
            "license": "AGPL-3.0-or-later",
        }
        listing = [
            *required,
            checker["NOTICES"].as_posix(),
            "NOTICES/LICENSE-SciPy.txt",
        ]
        local = (folder / checker["NOTICES"]).read_text(encoding="utf-8")
        for key, before, after in (
            ("source", "github.com/scipy/scipy", "example.org/other"),
            ("license", "BSD-3-Clause", "MIT"),
            ("paths", "src/", "src/other/"),
        ):
            with (
                self.subTest(field=key),
                patch("subprocess.check_output", return_value="\n".join(listing)),
                patch.object(
                    Path, "read_text", return_value=local.replace(before, after)
                ),
            ):
                errors = list(check_package(package, notices))
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(f"{key} for SciPy", errors[0])

    def test_package_omits_a_component(self):
        name = "dsplib-multirate"
        folder = ROOT / "crates" / name
        package = {
            "name": name,
            "manifest_path": folder / "Cargo.toml",
            "license": "AGPL-3.0-or-later",
        }
        listing = [*required, checker["NOTICES"].as_posix()]
        listing.extend(["NOTICES/LICENSE-SciPy.txt", "NOTICES/LICENSE-MNE-Python.txt"])
        with patch("subprocess.check_output", return_value="\n".join(listing)):
            self.assertEqual(
                list(check_package(package, notices)),
                [f"{name} omits NOTICES/LICENSE-SciPy-upfirdn.txt from its package"],
            )

    def test_package_modifies_the_notice(self):
        name = "dsplib-interpolate"
        folder = ROOT / "crates" / name
        package = {
            "name": name,
            "manifest_path": folder / "Cargo.toml",
            "license": "AGPL-3.0-or-later",
        }
        listing = [
            *required,
            checker["NOTICES"].as_posix(),
            "NOTICES/LICENSE-SciPy.txt",
        ]
        read_bytes = Path.read_bytes

        def altered(path):
            if path == folder / "NOTICES/LICENSE-SciPy.txt":
                return b"truncated"
            return read_bytes(path)

        with (
            patch("subprocess.check_output", return_value="\n".join(listing)),
            patch.object(Path, "read_bytes", altered),
        ):
            self.assertEqual(
                list(check_package(package, notices)),
                [f"{name} has a different copy of NOTICES/LICENSE-SciPy.txt"],
            )
