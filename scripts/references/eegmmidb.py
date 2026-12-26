"""
###########################################################################
Reads whole microvolts from PhysioNet EEGMMIDB 1.0.0, S001R04.edf.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

import mne
import numpy as np

from reference_json import description

RECORDING_SHA256 = "3d161f88e1c00632585287d2ce584c2bc0f08862438eb255ea8723e00fac693d"


def read_recording(doc, channels, seconds):
    """Read the first ``seconds`` of the first ``channels`` signals in the EDF."""
    parser = argparse.ArgumentParser(description=description(doc))
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    recording = args.recording.read_bytes()
    if hashlib.sha256(recording).hexdigest() != RECORDING_SHA256:
        parser.error(
            "the recording does not match PhysioNet EEGMMIDB 1.0.0 S001R04.edf"
        )
    with mne.io.read_raw_edf(BytesIO(recording), preload=True, verbose="ERROR") as raw:
        mne.datasets.eegbci.standardize(raw)
        rate = raw.info["sfreq"]
        samples = raw.get_data(
            picks=list(range(channels)), stop=int(rate * seconds), units="uV"
        )
        return args.output, rate, raw.ch_names[:channels], np.rint(samples)
