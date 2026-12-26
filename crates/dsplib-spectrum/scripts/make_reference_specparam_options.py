"""
###########################################################################
Writes FOOOF 1.1.1 fits with settings away from their defaults.

The recording is ``NihonKohden/DA00100E.EDF`` from mne-testing-data (CC0).
The output is
``crates/dsplib-spectrum/tests/data/specparam_options_reference_fooof.json``. The cases
change the private settings one at a time and use each error metric. The file also holds
a ``FOOOFGroup`` fit and results of the analysis and data utilities. The spectra are the
first four of ``crates/dsplib-spectrum/tests/data/specparam_reference_fooof.json``.
``--fooof`` adds an unpacked FOOOF wheel to the import path.

    python crates/dsplib-spectrum/scripts/make_reference_specparam_options.py [--fooof <folder>]

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
import json
import pathlib
import sys
import warnings

import numpy as np
import scipy

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import data_folder, write_reference

parser = argparse.ArgumentParser()
parser.add_argument("--fooof", type=pathlib.Path)
args = parser.parse_args()
if args.fooof:
    sys.path.insert(0, str(args.fooof))

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    import fooof
    from fooof import FOOOF, FOOOFGroup
    from fooof.analysis.error import compute_pointwise_error
    from fooof.analysis.periodic import get_band_peak
    from fooof.utils.data import interpolate_spectrum, trim_spectrum
    from fooof.utils.params import (
        compute_fwhm,
        compute_gauss_std,
        compute_knee_frequency,
        compute_time_constant,
    )

INF = float("inf")
base = json.loads(
    (data_folder(__file__) / "specparam_reference_fooof.json").read_text()
)
frequencies = np.array(base["frequencies"])
RANGE = base["freq_range"]
spectra = [np.array(s["power"]) for s in base["spectra"][:4]]


def optional(values):
    return [None if not np.isfinite(v) else float(v) for v in values]


def result(model):
    return {
        "aperiodic": model.aperiodic_params_.tolist(),
        "gaussians": model.gaussian_params_.tolist(),
        "peaks": model.peak_params_.tolist(),
        "r_squared": float(model.r_squared_),
        "error": float(model.error_),
    }


SETTINGS = [
    ("fixed", {}),
    ("fixed", {"_error_metric": "MSE"}),
    ("fixed", {"_error_metric": "RMSE"}),
    ("fixed", {"_ap_percentile_thresh": 0.2}),
    ("fixed", {"_ap_guess": (None, 0, 1.3)}),
    ("fixed", {"_ap_guess": (-11.0, 0, None)}),
    ("knee", {"_ap_guess": (None, 4.0, None)}),
    ("fixed", {"_ap_bounds": ((-INF, -INF, 0.2), (INF, INF, 4.0))}),
    ("knee", {"_ap_bounds": ((-INF, -1.0, 0.0), (INF, 500.0, 5.0))}),
    ("fixed", {"_cf_bound": 0.5}),
    ("fixed", {"_bw_std_edge": 3.0}),
    ("fixed", {"_gauss_overlap_thresh": 2.0}),
    ("fixed", {"_maxfev": 400}),
]

cases = []
for mode, private in SETTINGS:
    fits = []
    for power in spectra:
        model = FOOOF(aperiodic_mode=mode, verbose=False)
        for key, value in private.items():
            setattr(model, key, value)
        model.fit(frequencies, power, RANGE)
        fits.append(result(model) if model.has_model else None)
    options = {
        "peak_width_limits": [0.5, 12.0],
        "max_peaks": None,
        "min_peak_height": 0.0,
        "peak_threshold": 2.0,
        "aperiodic_mode": mode,
    }
    if "_error_metric" in private:
        options["error_metric"] = private["_error_metric"]
    if "_ap_percentile_thresh" in private:
        options["aperiodic_percentile"] = private["_ap_percentile_thresh"]
    if "_ap_guess" in private:
        options["aperiodic_start"] = list(private["_ap_guess"])
    if "_ap_bounds" in private:
        options["aperiodic_lower_bounds"] = optional(private["_ap_bounds"][0])
        options["aperiodic_upper_bounds"] = optional(private["_ap_bounds"][1])
    for ours, theirs in [
        ("center_bound_std", "_cf_bound"),
        ("edge_distance_std", "_bw_std_edge"),
        ("overlap_distance_std", "_gauss_overlap_thresh"),
        ("max_evaluations", "_maxfev"),
    ]:
        if theirs in private:
            options[ours] = private[theirs]
    cases.append({"options": options, "fits": fits})

group = FOOOFGroup(verbose=False)
group.fit(frequencies, np.array(spectra), RANGE)
group_fits = [
    {
        "aperiodic": r.aperiodic_params.tolist(),
        "gaussians": r.gaussian_params.tolist(),
        "r_squared": float(r.r_squared),
        "error": float(r.error),
    }
    for r in group.group_results
]

model = FOOOF(verbose=False)
model.fit(frequencies, spectra[0], RANGE)
peaks = model.peak_params_
bands = []
for band, select_highest, threshold, thresh_param in [
    ((8.0, 13.0), True, None, "PW"),
    ((1.0, 45.0), True, None, "PW"),
    ((1.0, 45.0), False, None, "PW"),
    ((1.0, 45.0), False, 0.3, "PW"),
    ((1.0, 45.0), True, 2.0, "BW"),
    ((60.0, 70.0), True, None, "PW"),
]:
    found = np.atleast_2d(
        get_band_peak(peaks, band, select_highest, threshold, thresh_param)
    )
    found = found[~np.isnan(found).any(axis=1)]
    bands.append(
        {
            "band": list(band),
            "select_highest": select_highest,
            "threshold": threshold,
            "thresh_param": thresh_param,
            "peaks": found.tolist(),
        }
    )
trim_freqs, trim_power = trim_spectrum(frequencies, spectra[0], [3.0, 30.0])
_, interpolated = interpolate_spectrum(frequencies, spectra[0], [18.0, 22.0], buffer=3)
utilities = {
    "peaks": peaks.tolist(),
    "bands": bands,
    "pointwise_error": compute_pointwise_error(
        model.fooofed_spectrum_, model.power_spectrum
    ).tolist(),
    "model": model.fooofed_spectrum_.tolist(),
    "log_power": model.power_spectrum.tolist(),
    "knee_frequency": float(compute_knee_frequency(120.0, 1.7)),
    "time_constant": float(compute_time_constant(12.5)),
    "fwhm": float(compute_fwhm(1.3)),
    "gauss_std": float(compute_gauss_std(4.2)),
    "trim_freqs": trim_freqs.tolist(),
    "trim_power": trim_power.tolist(),
    "interpolated": interpolated.tolist(),
}

out = {
    "fooof_version": fooof.__version__,
    "scipy_version": scipy.__version__,
    "numpy_version": np.__version__,
    "frequencies": frequencies.tolist(),
    "freq_range": RANGE,
    "spectra": [s.tolist() for s in spectra],
    "cases": cases,
    "group": group_fits,
    "utilities": utilities,
}
path = write_reference(__file__, "specparam_options_reference_fooof.json", out)
print(path, path.stat().st_size)
for case in cases:
    print([None if fit is None else len(fit["gaussians"]) for fit in case["fits"]])
