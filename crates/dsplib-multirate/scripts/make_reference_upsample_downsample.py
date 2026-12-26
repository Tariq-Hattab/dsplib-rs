"""
###########################################################################
Writes the outputs of MATLAB's ``upsample`` and ``downsample``.

The output is
``crates/dsplib-multirate/tests/data/upsample_downsample_reference_matlab.json``. The
input has two channels. MATLAB takes them as columns, and the file holds them one after
the other. An empty output stands for a phase past the last sample.

    python crates/dsplib-multirate/scripts/make_reference_upsample_downsample.py \
        --matlab matlab

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from matlab import literal, matlab_argument, run_matlab
from reference_json import write_reference

CHANNELS = 2
SIGNAL = [1.5, -2, 3.25, 0, 5, -6.5, 7, 0.1, 20, -30, 40, -50, 60, -70, 80, -90]
SETTINGS = [(1, 0), (2, 0), (2, 1), (3, 0), (3, 2), (5, 4), (8, 7), (9, 0), (9, 8)]


def main():
    code = f"x=reshape({literal(SIGNAL)},[],{CHANNELS});\n" + "\n".join(
        f"emit('{name}_{factor}_{phase}',{name}(x,{factor},{phase}));"
        for name in ["upsample", "downsample"]
        for factor, phase in SETTINGS
    )
    version, arrays = run_matlab(matlab_argument(), code)
    cases = [
        {
            "factor": factor,
            "phase": phase,
            "upsample": arrays[f"upsample_{factor}_{phase}"],
            "downsample": arrays[f"downsample_{factor}_{phase}"],
        }
        for factor, phase in SETTINGS
    ]
    document = {
        "matlab_version": version,
        "channels": CHANNELS,
        "signal": SIGNAL,
        "cases": cases,
    }
    print(
        write_reference(__file__, "upsample_downsample_reference_matlab.json", document)
    )


if __name__ == "__main__":
    main()
