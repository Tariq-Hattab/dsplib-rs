"""
###########################################################################
Checks how the recording references split into the dataset folders.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch


REFERENCES = Path(__file__).resolve().parent / "references"
with patch.object(sys, "path", [str(REFERENCES), *sys.path]):
    import dataset


class RecordingGroups(unittest.TestCase):
    def setUp(self):
        self.sample = {"samples_sha256": "same"}
        self.eeg = {
            "samples_file": {"sha256": "same"},
            "versions": {"numpy": "1.26.4", "scipy": "1.17.1"},
            "sampling_frequency_hz": 500,
            "pca": {"loadings": [[1, 0], [0, 1]]},
            "cases": [{"expected": [1, 2]}],
        }
        self.filters = {
            **self.sample,
            "cases": {
                "gust_band_b": [1, 2],
                "but_lp40_twopass": [3],
                "firws_lp40_hamming": [4],
                "scipy_firwin_bp5_40_34": [5],
                "brickwall_lp40": [6],
            },
            "scipy_sos": {"lowpass": [[1, 0, 0, 1, 0, 0]]},
            "scipy_firls": {"lowpass": [0.5, 0.5]},
        }
        self.tf = {**self.sample, "cwt": [[1, 2]], "stft": [[3], [4]]}
        self.cone = self.sample.copy()

    def split(self):
        return dataset._recording_groups(
            self.eeg, self.sample, self.filters, self.tf, self.cone
        )

    def test_separate_outputs_preserve_short_arrays(self):
        pca, groups = self.split()
        self.assertNotIn("pca", self.eeg)
        self.assertNotIn("cases", self.eeg)
        self.assertEqual(pca["pca"]["loadings"], [[1, 0], [0, 1]])
        self.assertEqual(pca["versions"], {"numpy": "1.26.4"})
        self.assertEqual(
            groups["filter/iir/forward_backward"]["cases"], [{"expected": [1, 2]}]
        )
        self.assertEqual(groups["time_frequency/cwt"], self.sample | {"cwt": [[1, 2]]})
        self.assertEqual(
            groups["time_frequency/stft"], self.sample | {"stft": [[3], [4]]}
        )

    def test_each_design_has_one_destination(self):
        cases = self.filters["cases"]
        _, groups = self.split()
        iir = groups["filter/iir/design"]
        fir = groups["filter/fir"]
        wall = groups["filter/brickwall"]
        self.assertEqual(set(iir["cases"]), {"gust_band_b", "but_lp40_twopass"})
        self.assertEqual(
            set(fir["cases"]), {"firws_lp40_hamming", "scipy_firwin_bp5_40_34"}
        )
        self.assertEqual(wall, self.sample | {"cases": {"brickwall_lp40": [6]}})
        self.assertEqual(iir["cases"] | fir["cases"] | wall["cases"], cases)
        self.assertIn("scipy_sos", iir)
        self.assertNotIn("scipy_sos", fir)
        self.assertIn("scipy_firls", fir)
        self.assertNotIn("scipy_firls", iir)

    def test_unclassified_design_is_an_error(self):
        self.filters["cases"]["new_filter"] = [7]
        with self.assertRaisesRegex(ValueError, "new_filter"):
            self.split()

    def test_mismatched_cone_is_an_error(self):
        self.cone["samples_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different EEG samples"):
            self.split()
