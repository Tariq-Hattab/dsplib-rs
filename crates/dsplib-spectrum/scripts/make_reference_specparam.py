"""
###########################################################################
Writes FOOOF 1.1.1 fits of recorded spectra.

The recording is ``NihonKohden/DA00100E.EDF`` from mne-testing-data (CC0).
The output is ``crates/dsplib-spectrum/tests/data/specparam_reference_fooof.json``. The
spectra are SciPy Welch estimates of the 19 scalp channels of the EEG
recording in ``crates/dsplib/scripts/make_reference_recording.py``.
That recording has 1000 samples at 500 Hz. The Hann segments have 500 samples
and overlap by half, so the grid has a step of 1 Hz.

FOOOF fits each spectrum from 1 to 45 Hz with its default settings and with a
knee. The first-pass background of each fit is stored too.

    python crates/dsplib-spectrum/scripts/make_reference_specparam.py --baseline <recording reference.json>

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
import pathlib
import sys
import warnings

import numpy as np
import scipy
from scipy.signal import welch

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from nihon_kohden import RECORDING_SHA256, SAMPLES_SHA256, read_samples
from reference_json import write_reference

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import fooof
    from fooof import FOOOF

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", type=pathlib.Path, required=True)
args = parser.parse_args()
x = read_samples(args.baseline)[:19]
RANGE = [1.0, 45.0]
frequencies, power = welch(x, fs=500.0, window="hann", nperseg=500, axis=1)

spectra = []
for channel, row in enumerate(power):
    fits = {}
    for mode in ["fixed", "knee"]:
        model = FOOOF(aperiodic_mode=mode, verbose=False)
        model.fit(frequencies, row, RANGE)
        # FOOOF does not keep its first-pass background, so its own
        # deterministic method recomputes it.
        robust = model._robust_ap_fit(model.freqs, model.power_spectrum)
        fits[mode] = {
            "robust_aperiodic": robust.tolist(),
            "aperiodic": model.aperiodic_params_.tolist(),
            "gaussians": model.gaussian_params_.tolist(),
            "peaks": model.peak_params_.tolist(),
            "r_squared": float(model.r_squared_),
            "error": float(model.error_),
        }
    spectra.append({"channel": channel, "power": row.tolist(), "fits": fits})

out = {
    "fooof_version": fooof.__version__,
    "scipy_version": scipy.__version__,
    "numpy_version": np.__version__,
    "samples_sha256": SAMPLES_SHA256,
    "source_edf_sha256": RECORDING_SHA256,
    "frequencies": frequencies.tolist(),
    "freq_range": RANGE,
    "spectra": spectra,
}
path = write_reference(__file__, "specparam_reference_fooof.json", out)
print(path)
