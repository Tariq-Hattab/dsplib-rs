"""
###########################################################################
Writes FFT resampling results of MNE and padded signals of NumPy.

The output is ``crates/dsplib-multirate/tests/data/fft_resample_reference_mne.json``.
The resampling cases cover every ``window`` kind and ``pad`` mode. Each one runs MNE's
own kernel, ``mne.cuda._fft_resample``, with MNE's window construction and the crate's
pad lengths. Where those lengths are MNE's own, the case also holds
``mne.filter.resample``. The script then checks that the two agree exactly.

The pad cases hold ``np.pad`` of a short signal in every mode, for pads
shorter and longer than the signal. For ``reflect_limited`` they hold MNE's
``_smart_pad``.

    python crates/dsplib-multirate/scripts/make_reference_fft_resample.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys
from fractions import Fraction

import mne
import numpy as np
import scipy
from mne.cuda import _fft_resample, _setup_cuda_fft_resample, _smart_pad
from scipy.signal import get_window

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RNG = np.random.default_rng(20261108)

# MNE's ``pad`` name, the crate's ``PadMode`` name, and np.pad's arguments.
PADS = [
    ("reflect_limited", "reflect_limited"),
    ("reflect", "reflect"),
    ("symmetric", "symmetric"),
    ("wrap", "wrap"),
    ("edge", "edge"),
    ("constant", "zeros"),
    ("linear_ramp", "linear_ramp"),
    ("mean", "mean"),
    ("median", "median"),
    ("minimum", "minimum"),
    ("maximum", "maximum"),
]

# SciPy's ``get_window`` argument and the crate's ``Window`` in JSON.
WINDOWS = [
    ("boxcar", "rectangular"),
    ("hann", "hann"),
    ("hamming", "hamming"),
    ("blackman", "blackman"),
    ("bartlett", "bartlett"),
    (("kaiser", 8.0), {"kaiser": {"beta": 8.0}}),
    (("tukey", 0.25), {"tukey": {"alpha": 0.25}}),
]

# Input rate, output rate, frames, and the crate's ``FftPadding``. In the
# first three the pads and lengths are MNE's own. The last two use the
# crate's whole-period pads, which MNE's public call does not.
CONFIGS = [
    (500, 200, 200, 100, True),
    (500, 1000, 40, 100, True),
    (500, 200, 40, 100, True),
    (500, 256, 200, "auto", False),
    (500, 333, 199, 30, False),
]


def fft_pads(frames, down, npad):
    """The crate's pads, as in ``src/resample/fft/segment.rs``."""
    least, fast = (min(frames // 8, 100), True) if npad == "auto" else (npad, False)
    left = -(-least // down) * down
    periods = -(-(frames + left + least) // down)
    if fast:
        while True:
            rest = periods
            for prime in (2, 3, 5, 7):
                while rest % prime == 0:
                    rest //= prime
            if rest == 1:
                break
            periods += 1
    spare = periods * down - frames
    left = max(left, spare // 2 // down * down)
    return left, spare - left


def kernel(rows, in_rate, out_rate, npad, window, pad):
    """MNE's FFT kernel with MNE's window and the crate's lengths."""
    ratio = Fraction(out_rate, in_rate)
    up, down = ratio.numerator, ratio.denominator
    frames = rows.shape[1]
    final = max(round(frames * ratio), 1)
    left, right = fft_pads(frames, down, npad)
    orig_len = frames + left + right
    new_len = orig_len // down * up
    removes = np.array([left // down * up, new_len - final - left // down * up])
    weights = np.fft.ifftshift(get_window(window, orig_len)) * (new_len / orig_len)
    _, setup = _setup_cuda_fft_resample(None, weights, new_len)
    return np.array(
        [
            _fft_resample(row, new_len, np.array([left, right]), removes, setup, pad)
            for row in rows
        ]
    )


def resample_case(rows, config, window, pad):
    in_rate, out_rate, frames, npad, public = config
    rows = rows[:, :frames]
    result = kernel(rows, in_rate, out_rate, npad, window[0], pad[0])
    case = {
        "input_rate_hz": in_rate,
        "output_rate_hz": out_rate,
        "frames": frames,
        "padding": "auto" if npad == "auto" else {"at_least": npad},
        "window": window[1],
        "pad": pad[1],
        "resampled": result.tolist(),
    }
    if public:
        mne_result = mne.filter.resample(
            rows,
            up=out_rate,
            down=in_rate,
            npad=npad,
            window=window[0],
            pad=pad[0],
            method="fft",
            verbose=False,
        )
        assert np.array_equal(mne_result, result), (config, window, pad)
        case["mne_public"] = True
    return case


def main():
    rows = RNG.standard_normal((2, 200)) + np.array([[3.0], [-1.0]])
    cases = []
    for config in CONFIGS:
        for pad in PADS:
            cases.append(resample_case(rows, config, WINDOWS[0], pad))
        for window in WINDOWS[1:]:
            for pad in PADS[:2]:
                cases.append(resample_case(rows, config, window, pad))
    for pad in PADS[2:]:
        cases.append(resample_case(rows, CONFIGS[0], WINDOWS[1], pad))

    signal = np.array([1.5, -2.0, 0.25, 4.0, 3.0])
    pads = []
    for left, right in [(0, 3), (2, 0), (4, 4), (7, 2), (13, 11)]:
        for mne_name, name in PADS + [("reflect_even", "reflect_even")]:
            if mne_name == "reflect_limited":
                padded = _smart_pad(signal, np.array([left, right]))
            elif mne_name == "reflect":
                padded = np.pad(signal, (left, right), "reflect", reflect_type="odd")
            elif mne_name == "reflect_even":
                padded = np.pad(signal, (left, right), "reflect")
            else:
                padded = np.pad(signal, (left, right), mne_name)
            pads.append(
                {"left": left, "right": right, "pad": name, "padded": padded.tolist()}
            )

    document = {
        "mne_version": mne.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "input": rows.tolist(),
        "cases": cases,
        "pad_signal": signal.tolist(),
        "pads": pads,
    }
    path = write_reference(__file__, "fft_resample_reference_mne.json", document)
    print(path, len(cases), len(pads))


if __name__ == "__main__":
    main()
