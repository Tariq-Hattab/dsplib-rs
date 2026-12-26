"""
###########################################################################
Checks the DA00100E.EDF recording and its decoded samples.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import hashlib
import json

import numpy as np

RECORDING_SHA256 = "b55e6bf78fcdcd49c3e0e2cf9ed74f04218f2e5bfd532f6e2384700d2a0495ef"
SAMPLES_SHA256 = "0826df49c26ed25ec870d415c8adbc6bfee0bf14e959802514bbff34f556cc25"


def check_samples(samples):
    """Check the little-endian doubles that pyEDFlib decoded from DA00100E.EDF."""
    if hashlib.sha256(samples).hexdigest() != SAMPLES_SHA256:
        raise ValueError("The decoded samples do not match DA00100E.EDF")


def read_samples(reference):
    """Read the verified 32-channel block at 500 Hz."""
    baseline = json.loads(reference.read_text())
    info = baseline["samples_file"]
    if (
        baseline["recording_sha256"] != RECORDING_SHA256
        or baseline["sampling_frequency_hz"] != 500
        or info["name"] != "samples.f64"
        or info["sha256"] != SAMPLES_SHA256
        or (info["channels"], info["samples"]) != (32, 1000)
    ):
        raise ValueError("The baseline does not describe DA00100E.EDF")
    samples = reference.with_name("samples.f64").read_bytes()
    check_samples(samples)
    return np.frombuffer(samples, dtype="<f8").reshape(32, 1000)


def matlab_rows(samples):
    """Encode the verified rows as exact MATLAB doubles without reopening a file."""
    rows = []
    for row in samples:
        bits = row.astype(">f8").tobytes().hex()
        rows.append(f"hex2num(reshape('{bits}',16,[])')'")
    return "[" + ";\n".join(rows) + "]"
