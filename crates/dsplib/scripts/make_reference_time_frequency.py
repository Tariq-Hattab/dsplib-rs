"""
###########################################################################
Writes time-frequency transforms of an EEG recording, computed with SciPy.

The input is the output of
``crates/dsplib/scripts/make_reference_recording.py``.
``scripts/verify.ps1`` runs this script.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy import fft, interpolate, optimize, signal, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/references"))
from nihon_kohden import SAMPLES_SHA256, read_samples
from reference_arrays import write_new_with_arrays
from reference_json import description


def response(family, w):
    """Returns the peak frequency, the frequency response and whether it is analytic.

    The response is complex and its largest magnitude is one. It follows the published
    Fourier forms and uses the distributions and splines of SciPy.
    """
    positive = np.maximum(w, 0)
    name = family["family"]
    if name == "analytic_morlet":
        mu = family["omega0"]
        peak = optimize.brentq(lambda x: mu / -np.expm1(-mu * x) - x, mu, mu + 1)
        r = stats.norm.pdf(w - mu) - np.exp(-mu * mu / 2) * stats.norm.pdf(w)
        r /= stats.norm.pdf(peak - mu) - np.exp(-mu * mu / 2) * stats.norm.pdf(peak)
    elif name in ("generalized_morse", "paul"):
        beta, gamma = (
            (family["beta"], family["gamma"])
            if name == "generalized_morse"
            else (family["order"], 1)
        )
        peak = (beta / gamma) ** (1 / gamma)
        distribution = stats.gengamma((beta + 1) / gamma, gamma)
        r = distribution.pdf(positive) / distribution.pdf(peak)
    elif name in ("gaussian_derivative", "analytic_gaussian_derivative", "mexican_hat"):
        order = 2 if name == "mexican_hat" else family["order"]
        peak = np.sqrt(order)
        r = (
            np.abs(w) ** order
            * stats.norm.pdf(w)
            / (peak**order * stats.norm.pdf(peak))
        )
        if name != "analytic_gaussian_derivative":
            r = r * -((1j * np.sign(w)) ** order)
    else:
        peak = family["omega0"]
        width = family["bandwidth"]
        if name == "bump":
            u = (w - peak) / width
            r = np.zeros_like(w)
            mask = np.abs(u) < 1
            r[mask] = np.exp(1 - 1 / (1 - u[mask] ** 2))
        elif name == "shannon":
            r = (np.abs(w - peak) < width / 2).astype(float)
        else:
            order = family["order"]
            spline = interpolate.BSpline.basis_element(
                np.arange(order + 1), extrapolate=False
            )
            r = np.nan_to_num(spline(order * ((w - peak) / width + 0.5))) / spline(
                order / 2
            )
        if name == "shannon" or (name == "frequency_b_spline" and family["order"] == 1):
            # Fourier rectangle convention: half height at its discontinuities.
            error = 8 * np.finfo(float).eps * (np.abs(w) + abs(peak) + width / 2)
            edge = (np.abs(np.abs(w - peak) - width / 2) <= error) & (w != peak)
            r[edge] = 0.5
    analytic = name not in ("gaussian_derivative", "mexican_hat")
    r = np.asarray(r, dtype=complex)
    r[w == 0] = 0
    if analytic:
        r[w < 0] = 0
    return peak, r, analytic


def main():
    parser = argparse.ArgumentParser(
        description=description(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = read_samples(args.reference)[:3]
    cases = []
    families = [
        {"family": "analytic_morlet", "omega0": 6.0},
        {"family": "generalized_morse", "beta": 20.0, "gamma": 3.0},
        {"family": "paul", "order": 4},
        {"family": "gaussian_derivative", "order": 3},
        {"family": "analytic_gaussian_derivative", "order": 4},
        {"family": "mexican_hat"},
        {"family": "bump", "omega0": 5.0, "bandwidth": 0.6},
        {"family": "shannon", "omega0": 5.0, "bandwidth": 2.0},
        {"family": "frequency_b_spline", "order": 4, "omega0": 5.0, "bandwidth": 2.0},
        {"family": "analytic_morlet", "omega0": 1.0},
        {"family": "paul", "order": 1},
        {"family": "gaussian_derivative", "order": 2},
        {"family": "frequency_b_spline", "order": 1, "omega0": 5.0, "bandwidth": 2.0},
        {"family": "frequency_b_spline", "order": 2, "omega0": 5.0, "bandwidth": 2.0},
        {"family": "frequency_b_spline", "order": 8, "omega0": 5.0, "bandwidth": 2.0},
    ]
    frequencies = [8.0, 30.0, 90.0]
    for family in families:
        for boundary in ("periodic", "zero", "odd_reflect"):
            pad = 0 if boundary == "periodic" else 120
            nfft = 1000 if boundary == "periodic" else 1280
            extended = (
                np.pad(data, ((0, 0), (pad, pad)), mode="reflect", reflect_type="odd")
                if boundary == "odd_reflect"
                else np.pad(data, ((0, 0), (pad, pad)))
            )
            spectra = fft.fft(extended, n=nfft, axis=1)
            for normalization in ("peak_amplitude", "unit_energy"):
                rows = []
                interior = []
                for frequency in frequencies:
                    peak, _, analytic = response(family, np.array([1.0]))
                    w = fft.fftfreq(nfft) * peak * 500 / frequency
                    _, r, _ = response(family, w)
                    if not analytic and nfft % 2 == 0:
                        r[nfft // 2] = r[nfft // 2].real
                    r *= (
                        (2 if analytic else 1)
                        if normalization == "peak_amplitude"
                        else 1 / np.sqrt(np.sum(np.abs(r) ** 2) / nfft)
                    )
                    kernel = fft.ifft(r)
                    energy = np.abs(kernel) ** 2
                    distances = np.minimum(np.arange(nfft), nfft - np.arange(nfft))
                    cumulative = np.cumsum(np.bincount(distances, weights=energy))
                    radius = int(np.searchsorted(cumulative, 0.99 * energy.sum()))
                    interior.append(
                        [radius, 1000 - radius] if radius < 1000 - radius else [0, 0]
                    )
                    # A circular convolution through the FFT. It keeps the
                    # coefficient of every sample, edge effects included.
                    filtered = fft.ifft(spectra * r, axis=1)
                    if frequency == frequencies[0]:
                        periodic = np.pad(extended[0], (0, nfft - extended.shape[1]))
                        direct = signal.convolve(
                            np.tile(periodic, 3), kernel, method="direct"
                        )[nfft : 2 * nfft]
                        np.testing.assert_allclose(
                            filtered[0], direct, rtol=2e-10, atol=2e-10
                        )
                    rows.append(filtered[:, pad : pad + 1000])
                result = np.stack(rows, axis=1)
                cases.append(
                    {
                        "wavelet": family,
                        "options": {
                            "sample_rate_hz": 500.0,
                            "frequencies_hz": frequencies,
                            "normalization": normalization,
                            "boundary": {
                                "boundary": boundary,
                                **({"pad_samples": pad} if pad else {}),
                            },
                            "fft_samples": nfft,
                            "edge_energy_fraction": 0.01,
                        },
                        "interior": interior,
                        "real": result.real,
                        "imag": result.imag,
                    }
                )
    stft = []
    for window_samples, fft_samples, detrend in (
        (128, 256, "constant"),
        (129, 257, "linear"),
    ):
        for scaling in ("spectrum", "density"):
            f, t, z = signal.stft(
                data,
                fs=500,
                window="hann",
                nperseg=window_samples,
                noverlap=window_samples - 43,
                nfft=fft_samples,
                detrend=detrend,
                boundary=None,
                padded=False,
                scaling="psd" if scaling == "density" else "spectrum",
            )
            stft.append(
                {
                    "options": {
                        "sample_rate_hz": 500.0,
                        "window_samples": window_samples,
                        "hop_samples": 43,
                        "fft_samples": fft_samples,
                        "window": "hann",
                        "detrend": detrend,
                        "scaling": scaling,
                    },
                    "frequencies": f.tolist(),
                    "times": t.tolist(),
                    "real": z.real,
                    "imag": z.imag,
                }
            )
    payload = {
        "samples_sha256": SAMPLES_SHA256,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cwt": cases,
        "stft": stft,
    }
    write_new_with_arrays(args.output, payload)
    print(f"Wrote {len(cases)} CWT and {len(stft)} STFT cases to {args.output}")


if __name__ == "__main__":
    main()
