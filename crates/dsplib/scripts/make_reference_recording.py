#!/usr/bin/env python3
"""
###########################################################################
Writes reference values of SciPy for an EEG recording.

The recording is ``NihonKohden/DA00100E.EDF`` from mne-testing-data (CC0).
The script checks its digest before it decodes the samples. With
``--long-output-dir``, the script writes only the reference of the recursive
(IIR) filters on a long synthetic signal.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyedflib
import scipy
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/references"))
from nihon_kohden import RECORDING_SHA256, SAMPLES_SHA256, check_samples
from reference_arrays import write_new_with_arrays
from reference_json import description, write_new

# The synthetic signal: 489 seconds at 2048 Hz.
LONG_RATE_HZ = 2048.0
LONG_FRAMES = 1_001_472
# Odd padding of the forward-backward cases in the long IIR reference.
LONG_PAD_SAMPLES = 6144


def write_f64(path, samples):
    """Write raw little-endian float64, exclusively, and return its entry."""
    data = np.asarray(samples, dtype="<f8").tobytes()
    with path.open("xb") as target:
        target.write(data)
    return {"name": path.name, "sha256": hashlib.sha256(data).hexdigest()}


def long_signal():
    """Two channels: a sine at 8 or 10 Hz, a 60 Hz sine and white noise."""
    generator = np.random.default_rng(7)
    seconds = np.arange(LONG_FRAMES) / LONG_RATE_HZ
    line = 15.0 * np.sin(2 * np.pi * 60.0 * seconds)
    return np.vstack(
        [
            40.0 * np.sin(2 * np.pi * frequency * seconds)
            + line
            + generator.normal(scale=20.0, size=LONG_FRAMES)
            for frequency in (8.0, 10.0)
        ]
    )


def long_iir_reference(output_dir):
    """SciPy `sosfilt` and `sosfiltfilt` on the long synthetic signal."""
    output_dir.mkdir(parents=False, exist_ok=False)
    rate = LONG_RATE_HZ
    rows = long_signal()
    designs = {
        "highpass_0.1_order_2": signal.butter(
            2, 0.1, btype="highpass", fs=rate, output="sos"
        ),
        "highpass_0.1_order_8": signal.butter(
            8, 0.1, btype="highpass", fs=rate, output="sos"
        ),
        "highpass_0.5_order_2": signal.butter(
            2, 0.5, btype="highpass", fs=rate, output="sos"
        ),
        "highpass_0.5_order_4": signal.butter(
            4, 0.5, btype="highpass", fs=rate, output="sos"
        ),
        "highpass_1_order_4": signal.butter(
            4, 1.0, btype="highpass", fs=rate, output="sos"
        ),
        "lowpass_100_order_4": signal.butter(4, 100.0, fs=rate, output="sos"),
        "bandpass_0.5_100_order_4": signal.butter(
            4, [0.5, 100.0], btype="bandpass", fs=rate, output="sos"
        ),
        "notch_60": signal.tf2sos(*signal.iirnotch(60.0, 30.0, fs=rate)),
    }
    cases = []
    for name, sections in designs.items():
        steady = signal.sosfilt_zi(sections)
        forward = np.vstack(
            [signal.sosfilt(sections, row, zi=steady * row[0])[0] for row in rows]
        )
        both = signal.sosfiltfilt(
            sections, rows, axis=1, padtype="odd", padlen=LONG_PAD_SAMPLES
        )
        for direction, pad, expected in [
            ("forward", 0, forward),
            ("forward_backward", LONG_PAD_SAMPLES, both),
        ]:
            cases.append(
                {
                    "name": f"{name}_{direction}",
                    "filter": {
                        "sections": sections.tolist(),
                        "padding": "odd",
                        "pad_samples": pad,
                        "initial_conditions": "steady_state",
                        "direction": direction,
                    },
                    "expected_file": write_f64(
                        output_dir / f"{name}_{direction}.f64", expected
                    ),
                }
            )
    payload = {
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "sampling_frequency_hz": rate,
        "channels": rows.shape[0],
        "frames": rows.shape[1],
        "samples_file": write_f64(output_dir / "samples.f64", rows),
        "cases": cases,
    }
    write_new(output_dir / "reference.json", payload)
    print(
        json.dumps(
            {
                "status": "completed",
                "cases": len(cases),
                "frames": rows.shape[1],
                "versions": payload["versions"],
                "output": str(output_dir),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(
        description=description(__doc__),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--recording", type=Path, help="path of DA00100E.EDF")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--long-output-dir",
        type=Path,
        help="write only the IIR reference of the synthetic signal to this new directory",
    )
    args = parser.parse_args()
    if args.long_output_dir:
        long_iir_reference(args.long_output_dir)
        return
    if not (args.recording and args.output):
        parser.error("--recording and --output are required")
    with args.recording.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != RECORDING_SHA256:
        raise ValueError(f"{args.recording} is not the expected DA00100E.EDF")
    cases = []
    with pyedflib.EdfReader(str(args.recording)) as recording:
        sample_rate = recording.getSampleFrequency(0)
        # pyEDFlib opens a path. Check the decoded block itself before using it.
        decoded = np.vstack(
            [recording.readSignal(i) for i in range(recording.signals_in_file)]
        ).astype("<f8")
        samples_bytes = decoded.tobytes()
        check_samples(samples_bytes)
        if sample_rate != 500 or decoded.shape != (32, 1000):
            raise ValueError("Unexpected DA00100E.EDF dimensions or sample rate")
        designs = {
            "lowpass": signal.butter(4, 40, fs=sample_rate, output="sos"),
            "highpass": signal.butter(
                4, 1, btype="highpass", fs=sample_rate, output="sos"
            ),
            "bandpass": signal.butter(
                4, [0.5, 80], btype="bandpass", fs=sample_rate, output="sos"
            ),
            "notch": signal.tf2sos(*signal.iirnotch(50, 30, fs=sample_rate)),
        }
        for channel, start, count in [(0, 0, 1000), (1, 137, 731)]:
            samples = decoded[channel, start : start + count]
            if len(samples) != count or not np.isfinite(samples).all():
                raise ValueError("the recording lacks the required finite segment")
            for design, sections in designs.items():
                for padding in ["odd", "even", "constant"]:
                    pad_lengths = [27]
                    if design == "lowpass" and padding == "odd":
                        pad_lengths += [0, 1, count - 1]
                    for pad_samples in pad_lengths:
                        expected = signal.sosfiltfilt(
                            sections,
                            samples,
                            padtype=padding,
                            padlen=pad_samples,
                        )
                        cases.append(
                            {
                                "name": f"{design}-{padding}-{pad_samples}-ch{channel}-start{start}",
                                "segment": {
                                    "channel": channel,
                                    "start_sample": start,
                                    "sample_count": count,
                                },
                                "filter": {
                                    "sections": sections.tolist(),
                                    "padding": padding,
                                    "pad_samples": pad_samples,
                                },
                                "input": samples.tolist(),
                                "expected": expected.tolist(),
                            }
                        )
        pca_channels = [0, 1, 2]
        pca_frames = 1000
        pca_samples = decoded[pca_channels, :pca_frames]
        if (
            pca_samples.shape != (len(pca_channels), pca_frames)
            or not np.isfinite(pca_samples).all()
        ):
            raise ValueError("the recording lacks the required finite PCA block")
        pca_means = pca_samples.mean(axis=1)
        pca_centered = pca_samples - pca_means[:, np.newaxis]
        pca_covariance = pca_centered @ pca_centered.T / (pca_frames - 1)
        pca_eigenvalues, pca_eigenvectors = np.linalg.eigh(pca_covariance)
        order = np.argsort(pca_eigenvalues)[::-1]
        pca_eigenvalues = pca_eigenvalues[order]
        pca_eigenvectors = pca_eigenvectors[:, order]
        for component in range(pca_eigenvectors.shape[1]):
            pivot = int(np.argmax(np.abs(pca_eigenvectors[:, component])))
            if pca_eigenvectors[pivot, component] < 0:
                pca_eigenvectors[:, component] *= -1
        pca_loadings = pca_eigenvectors.T
        pca_scores = pca_loadings @ pca_centered
        score_frames = [0, 1, 17, 250, 999]
        pca_reference = {
            "channels": pca_channels,
            "frames": pca_frames,
            "means": pca_means.tolist(),
            "eigenvalues": pca_eigenvalues.tolist(),
            "loadings": pca_loadings.tolist(),
            "score_frames": score_frames,
            "scores": pca_scores[:, score_frames].tolist(),
        }
        # The Rust tests read these decoded samples directly. They compare
        # against this reference without depending on any format. The
        # file is raw little-endian float64, channel 0's trace first.
        samples_path = args.output.with_name("samples.f64")
        # Create the file exclusively, as for the reference file below.
        with samples_path.open("xb") as target:
            target.write(samples_bytes)
        samples_file = {
            "name": samples_path.name,
            "channels": int(decoded.shape[0]),
            "samples": int(decoded.shape[1]),
            "sha256": SAMPLES_SHA256,
        }
    payload = {
        "recording_sha256": digest,
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pyedflib": pyedflib.__version__,
        },
        "sampling_frequency_hz": sample_rate,
        "value_domain": "physical samples in the EDF-declared units (pyEDFlib readSignal)",
        "pca": pca_reference,
        "samples_file": samples_file,
        "cases": cases,
    }
    write_new_with_arrays(args.output, payload)
    print(
        json.dumps(
            {
                "status": "completed",
                "cases": len(cases),
                "versions": payload["versions"],
                "recording_sha256": digest,
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
