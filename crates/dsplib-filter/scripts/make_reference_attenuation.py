"""
###########################################################################
Writes the stop-band attenuation that MNE measures for its FIR filters.

The output is ``crates/dsplib-filter/tests/data/attenuation_reference_mne.json``. Each
case calls ``mne.filter.create_filter`` with ``fir_design="firwin"``, the Hamming taper
and a fixed tap count. A wrapper around ``mne.filter._filter_attenuation`` records what
it returns, before MNE adds 6 dB for ``zero-double``. The case also records the taps MNE
applies and whether MNE warned.

    python crates/dsplib-filter/scripts/make_reference_attenuation.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys
import warnings

import mne
import mne.filter
import numpy as np

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 250.0
CASES = [
    # (name, low, high, taps, phase). MNE's firwin design rejects fewer taps
    # than a transition needs: 165 for the 10 Hz transitions at 40 Hz and
    # 825 for the 2 Hz transition at 5 Hz, with a Hamming window.
    ("lowpass", None, 40.0, 165, "zero"),
    ("lowpass_double", None, 40.0, 165, "zero-double"),
    ("lowpass_minimum", None, 40.0, 165, "minimum"),
    ("lowpass_minimum_half", None, 40.0, 165, "minimum-half"),
    ("highpass", 5.0, None, 825, "zero"),
    ("bandpass", 5.0, 40.0, 825, "zero"),
    ("bandstop", 80.0, 40.0, 165, "zero"),
    ("lowpass_long", None, 40.0, 401, "zero"),
    ("bandpass_long_minimum_half", 5.0, 40.0, 1001, "minimum-half"),
]


def main():
    recorded = []
    original = mne.filter._filter_attenuation

    def recording(h, freq, gain):
        att_db, att_freq = original(h, freq, gain)
        recorded.append((float(att_db), float(att_freq)))
        return att_db, att_freq

    mne.filter._filter_attenuation = recording
    mne.set_log_level("ERROR")
    cases = []
    for name, low, high, taps, phase in CASES:
        recorded.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            h = mne.filter.create_filter(
                None,
                RATE,
                low,
                high,
                filter_length=taps,
                method="fir",
                phase=phase,
                fir_window="hamming",
                fir_design="firwin",
                verbose=False,
            )
        assert len(recorded) == 1, name
        att_db, att_freq = recorded[0]
        cases.append(
            {
                "name": name,
                "low_hz": low,
                "high_hz": high,
                "taps": taps,
                "phase": phase,
                "applied": np.asarray(h).tolist(),
                "attenuation_db": att_db,
                "frequency_hz": att_freq * RATE / 2.0,
                "warned": any(
                    "Attenuation at stop frequency" in str(w.message) for w in caught
                ),
            }
        )
    out = {"mne_version": mne.__version__, "rate": RATE, "cases": cases}
    path = write_reference(__file__, "attenuation_reference_mne.json", out)
    print(path)
    for case in cases:
        print(case["name"], round(case["attenuation_db"], 3), case["warned"])


if __name__ == "__main__":
    main()
