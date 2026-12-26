"""
###########################################################################
Writes the FIR taps that MNE's ``create_filter`` designs.

The output is ``crates/dsplib-filter/tests/data/fir_design_reference_mne.json``. The
cases cover both values of ``fir_design`` ("firwin" and "firwin2"), every ``phase``,
automatic lengths, and lengths in seconds and in taps. The bands are low-pass,
high-pass, band-pass and band-stop, several stop bands at once, and band-stops whose
automatic transition widths meet a cap.

Each case holds the taps MNE designs before its minimum-phase conversion. A
converted case also holds the taps MNE returns. It records how far SciPy's
conversion moves when its input changes in the last place. A case that MNE
rejects holds the error message.

    python crates/dsplib-filter/scripts/make_reference_fir_design.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import mne
import mne.filter
import numpy as np
import scipy
from scipy.signal import minimum_phase

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 250.0
BANDS = [
    ("lowpass", None, 40.0, {}),
    ("highpass", 2.0, None, {}),
    ("bandpass", 2.0, 40.0, {}),
    ("bandstop", 55.0, 45.0, {"l_trans_bandwidth": 2.0, "h_trans_bandwidth": 2.0}),
    # Several stop bands: MNE's arrays of `l_freq` above `h_freq`.
    ("bandstops", [40.0, 110.0], [20.0, 70.0], {}),
    (
        "bandstops",
        [40.0, 80.0, 110.0],
        [20.0, 55.0, 95.0],
        {"l_trans_bandwidth": [2.0, 3.0, 4.0], "h_trans_bandwidth": [1.0, 1.5, 2.5]},
    ),
    ("bandstops", [40.0, 60.0], [20.0, 28.0], {}),
]
PHASES = ["zero", "zero-double", "minimum", "minimum-half", "linear"]
LENGTHS = ["auto", "2.3s", 500, 501, 101]
WINDOWS = ["hamming", "hann"]
# Band-stops whose automatic transition widths meet a cap: the lower passband
# edge below 2 Hz, or the upper one near the Nyquist frequency. Each has its
# own sampling rate. The first has crossed stop edges.
CAP_RATE = 100.0
CAP_BANDS = [
    ("bandstop", 3.0, 1.0),
    ("bandstop", 8.0, 1.0),
    ("bandstop", 45.0, 30.0),
    ("bandstop", 48.0, 0.5),
    ("bandstop", 49.5, 30.0),
    ("bandstop", 49.5, 42.0),
]

RNG = np.random.default_rng(20261108)
EPS = np.finfo(float).eps
designed = []
sensitivity = []


def recording_minimum_phase(h, *args, **kwargs):
    """MNE's ``minimum_phase``, recording the taps it converts and how far
    its result moves when each tap changes in the last place."""
    h = np.asarray(h)
    designed.append(h.copy())
    result = minimum_phase(h, *args, **kwargs)
    worst = 0.0
    for _ in range(20):
        nudged = h * (1.0 + RNG.choice([-1.0, 1.0], h.size) * EPS)
        moved = minimum_phase(nudged, *args, **kwargs)
        worst = max(worst, float(np.max(np.abs(moved - result))))
    sensitivity.append(worst)
    return result


def main():
    mne.filter.minimum_phase = recording_minimum_phase
    cases = []
    for band, l_freq, h_freq, widths in BANDS:
        for design in ("firwin", "firwin2"):
            for phase in PHASES:
                for length in LENGTHS:
                    for window in WINDOWS:
                        if window == "hann" and (length != "auto" or phase != "zero"):
                            continue
                        case = {
                            "band": band,
                            "low_hz": l_freq,
                            "high_hz": h_freq,
                            "fir_design": design,
                            "phase": phase,
                            "length": length,
                            "window": window,
                            **widths,
                        }
                        designed.clear()
                        sensitivity.clear()
                        try:
                            h = mne.filter.create_filter(
                                None,
                                RATE,
                                l_freq,
                                h_freq,
                                filter_length=length,
                                phase=phase,
                                fir_window=window,
                                fir_design=design,
                                verbose=False,
                                **widths,
                            )
                        except (ValueError, RuntimeError) as error:
                            case["error"] = str(error)
                            cases.append(case)
                            continue
                        case["design"] = (designed[0] if designed else h).tolist()
                        if designed:
                            case["taps"] = h.tolist()
                            case["scipy_ulp_sensitivity"] = sensitivity[0]
                        cases.append(case)
    # These use no minimum-phase conversion, so the seeded draws above keep
    # their order.
    for band, l_freq, h_freq in CAP_BANDS:
        for design in ("firwin", "firwin2"):
            for phase in ("zero", "zero-double", "linear"):
                case = {
                    "band": band,
                    "sample_rate_hz": CAP_RATE,
                    "low_hz": l_freq,
                    "high_hz": h_freq,
                    "fir_design": design,
                    "phase": phase,
                    "length": "auto",
                    "window": "hamming",
                }
                try:
                    h = mne.filter.create_filter(
                        None,
                        CAP_RATE,
                        l_freq,
                        h_freq,
                        phase=phase,
                        fir_design=design,
                        verbose=False,
                    )
                # MNE divides by a zero-width transition when crossed stop
                # edges tie, and fails with an OverflowError.
                except (ValueError, RuntimeError, OverflowError) as error:
                    case["error"] = f"{type(error).__name__}: {error}"
                    cases.append(case)
                    continue
                case["design"] = h.tolist()
                cases.append(case)
    document = {
        "mne_version": mne.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "sample_rate_hz": RATE,
        "cases": cases,
    }
    path = write_reference(__file__, "fir_design_reference_mne.json", document)
    print(path, len(cases), sum("error" in c for c in cases))


if __name__ == "__main__":
    main()
