"""
###########################################################################
Writes the first minute of eight EEG channels from PhysioNet EEGMMIDB 1.0.0.

The source is https://physionet.org/files/eegmmidb/1.0.0/S001/S001R04.edf
under ODC-By-1.0. MNE 1.11.0 reads the EDF and standardizes its channel names.
The output holds whole microvolts and must be a new file.

    python crates/dsplib-spectrum/scripts/make_reference_eegmmidb.py \
        --recording S001R04.edf --output eegmmidb_signals.json

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/references"))
from eegmmidb import RECORDING_SHA256, read_recording
from reference_json import write_new


def main():
    seconds = 60
    output, rate, labels, samples = read_recording(__doc__, 8, seconds)
    document = {
        "source": {
            "dataset": "PhysioNet EEG Motor Movement/Imagery Dataset 1.0.0",
            "file": "S001/S001R04.edf",
            "edf_sha256": RECORDING_SHA256,
            "license": "ODC-By-1.0",
            "channels": "the first eight",
            "seconds": seconds,
        },
        "unit": "uV",
        "rate": rate,
        "labels": labels,
        "microvolts": samples.astype(int).tolist(),
    }
    write_new(output, document)


if __name__ == "__main__":
    main()
