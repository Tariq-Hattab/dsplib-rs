"""
###########################################################################
Write absolute and relative powers from YASA for a spectrum with half-hertz bins.

    python crates/dsplib-spectrum/scripts/make_reference_band_power.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np
from yasa.spectral import bandpower_from_psd

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def main():
    frequencies = np.arange(13) / 2
    power = [100, 2, 3, 7, 1, 20, 12, 9, 2, 8, 5, 3, 100]
    # Deliberate gaps, a shared edge and bands with one to four bins.
    bands = [(4, 5.5, "High"), (0.5, 1.5, "Low"), (1.5, 2, "Pair"), (3, 3, "Point")]
    data = {
        "frequencies": frequencies.tolist(),
        "power": power,
        "bands": [
            {"low_hz": low, "high_hz": high, "name": name} for low, high, name in bands
        ],
    }
    for relative, key in [(False, "absolute"), (True, "relative")]:
        row = bandpower_from_psd(
            power, frequencies, bands=bands, relative=relative
        ).iloc[0]
        data[key] = [float(row[name]) for _, _, name in bands]
        data["total"] = float(row["TotalAbsPow"])
        data["resolution_hz"] = float(row["FreqRes"])
    write_reference(__file__, "band_power_reference.json", data)


if __name__ == "__main__":
    main()
