"""
###########################################################################
Writes the Riemannian means of pyriemann for covariances of an EEG recording.

The matrices are the second moments of seven two-second blocks of the
first 16 channels of PhysioNet EEGMMIDB S001R04, in square microvolts.
The data lock gives the recording URL and checksum. Choose a new output file.

    python crates/dsplib-stats/scripts/make_reference_mean_riemann.py
        --recording S001R04.edf --output mean_riemann_reference_pyriemann.json

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np
import pyriemann
from pyriemann.geometry import base as riemann_base
from pyriemann.geometry.mean import gmean

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from eegmmidb import read_recording
from reference_json import write_new

# pyriemann 0.12 reads ``ndarray.mT``, which NumPy 1.26 lacks.
riemann_base.ctranspose = lambda X: np.conj(np.swapaxes(X, -1, -2))


def main():
    count = 7
    output, _, _, samples = read_recording(__doc__, 16, count * 2)
    blocks = np.stack(np.split(samples, count, axis=1))
    matrices = blocks @ blocks.transpose(0, 2, 1) / blocks.shape[-1]
    weights = np.arange(1, count + 1, dtype=float)
    document = {
        "pyriemann_version": pyriemann.__version__,
        "numpy_version": np.__version__,
        "matrices": matrices.tolist(),
        "weights": weights.tolist(),
        "mean": gmean(matrices, metric="riemann").tolist(),
        "weighted_mean": gmean(
            matrices, metric="riemann", sample_weight=weights
        ).tolist(),
    }
    write_new(output, document)


if __name__ == "__main__":
    main()
