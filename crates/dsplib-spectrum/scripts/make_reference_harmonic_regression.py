"""
###########################################################################
Writes the lines of nitime's Thomson regression on an EEG recording.

The output is
``crates/dsplib-spectrum/tests/data/harmonic_regression_reference_nitime.json``. The
input is ``crates/dsplib-spectrum/tests/data/eegmmidb_signals.json``, 60 s of the first
eight channels of EEGMMIDB S001R04 in whole microvolts.

``nitime.utils.detect_lines`` runs on each channel with ``NW = 4`` and seven
tapers. ``p`` is 0.5, since the default false-positive rate gives an empty result.
Every line it reports is kept.

``detect_lines`` does not return the F statistic. It reports a line when F
exceeds ``scipy.stats.f.isf(p, 2, K - 1)``. Bisection on ``p`` finds the
statistic, until the bracket is 1e-13 of its value. Both ends are written.

    python crates/dsplib-spectrum/scripts/make_reference_harmonic_regression.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import json
import pathlib
import sys

import nitime
import nitime.utils
import numpy as np
import scipy
import scipy.stats

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import data_folder, write_reference

TIME_BANDWIDTH = 4.0
TAPERS = 7
REPORTED_P = 0.5
VOLTS_PER_COUNT = 1e-6


def bins_of(signal, tapers, p=None):
    lines = nitime.utils.detect_lines(signal, tapers, p=p)
    if len(lines) == 0:
        return {}
    frequencies, beta = lines
    return {int(round(f * signal.size)): b for f, b in zip(frequencies, beta)}


def reported(signal, tapers, index, threshold):
    p = scipy.stats.f.sf(threshold, 2, TAPERS - 1)
    if p <= 0.0:
        # detect_lines reads p = 0 as its default.
        raise RuntimeError(f"no false-positive rate reaches the threshold {threshold}")
    return index in bins_of(signal, tapers, p)


def statistic(signal, tapers, index):
    """The F statistic of a reported bin, as a bracket of nitime's threshold."""
    low = scipy.stats.f.isf(REPORTED_P, 2, TAPERS - 1)
    high = 2.0 * low
    while reported(signal, tapers, index, high):
        low, high = high, 2.0 * high
    while high - low > 1e-13 * high:
        middle = 0.5 * (low + high)
        if reported(signal, tapers, index, middle):
            low = middle
        else:
            high = middle
    return low, high


def main():
    recording = json.loads(
        (data_folder(__file__) / "eegmmidb_signals.json").read_text()
    )
    rate = recording["rate"]
    signals = np.array(recording["microvolts"]) * VOLTS_PER_COUNT
    frames = signals.shape[1]
    tapers, _ = nitime.utils.dpss_windows(frames, TIME_BANDWIDTH, TAPERS)
    lines = []
    for channel, signal in enumerate(signals):
        for index, beta in sorted(bins_of(signal, tapers, REPORTED_P).items()):
            low, high = statistic(signal, tapers, index)
            lines.append(
                {
                    "channel": channel,
                    "frequency_hz": index * rate / frames,
                    "beta": [float(beta.real), float(beta.imag)],
                    "f_statistic_bracket": [float(low), float(high)],
                }
            )
    document = {
        "nitime_version": nitime.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "time_bandwidth": TIME_BANDWIDTH,
        "tapers": TAPERS,
        "p": REPORTED_P,
        "lines": lines,
    }
    path = "harmonic_regression_reference_nitime.json"
    print(write_reference(__file__, path, document), len(lines))


if __name__ == "__main__":
    main()
