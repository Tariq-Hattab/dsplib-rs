"""
###########################################################################
Groups reference results by module and keeps the two input signals separate.

Each reference folder holds the output of one generator. Only the samples,
expected results and their metadata go into the new dataset.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import stat

from reference_json import description, write_new


def _check_path(path):
    """Reject links and Windows reparse points along an existing path."""
    path = path.absolute()
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Unexpected link: {part}")
    return info


def _read(path):
    """Read a regular file without following links."""
    info = _check_path(path)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Expected a single regular file: {path}")
    return path.read_bytes()


def _expand(value, data):
    """Restore the original shape of each array stored in the binary file."""
    if isinstance(value, list):
        return [_expand(item, data) for item in value]
    if not isinstance(value, dict):
        return value
    if value.keys() != {"offset", "shape"}:
        return {key: _expand(item, data) for key, item in value.items()}
    start, shape = value["offset"], value["shape"]
    if any(type(n) is not int or n < 0 for n in (start, *shape)):
        raise ValueError(f"Invalid array coordinates: {value}")
    end = start + math.prod(shape)
    if end > data.size:
        raise ValueError(f"Array extends past the end of the file: {value}")
    return data[start:end].reshape(shape)


def _reference(folder, stem="reference"):
    """Read the paired JSON and little-endian array files from one generator."""
    import numpy as np

    doc = json.loads(_read(folder / f"{stem}.json"))
    binary = folder / f"{stem}.f64"
    data = np.frombuffer(_read(binary), dtype="<f8")
    if doc.pop("arrays") != {"file": binary.name, "dtype": "<f8", "count": data.size}:
        raise ValueError(f"Array header does not match {binary}")
    return _expand(doc, data)


def _copy_signal(source, target, record, name):
    """Check a signal against its recorded digest before writing a new file."""
    if record["name"] != name or Path(name).name != name or ":" in name or "\\" in name:
        raise ValueError(f"Unexpected signal name: {record['name']}")
    data = _read(source / name)
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Digest mismatch: {source / name}")
    with (target / name).open("xb") as stream:
        stream.write(data)


def _filter_groups(filters):
    """Split the recorded filter cases without dropping unknown designs."""
    cases = filters.pop("cases")
    firls = filters.pop("scipy_firls")
    sos = filters.pop("scipy_sos")
    groups = {
        "filter/iir/design": {"cases": {}, "scipy_sos": sos},
        "filter/fir": {"cases": {}, "scipy_firls": firls},
        "filter/brickwall": {"cases": {}},
    }
    for name, case in cases.items():
        if name.startswith(("gust_", "but_")):
            group = "filter/iir/design"
        elif name.startswith(("fir", "scipy_firwin")):
            group = "filter/fir"
        elif name.startswith("brickwall"):
            group = "filter/brickwall"
        else:
            raise ValueError(f"Unknown filter case: {name}")
        groups[group]["cases"][name] = case
    return {name: filters | values for name, values in groups.items()}


def _recording_groups(eeg, transforms, filters, tf, cone):
    """Group results for the same recording and leave its metadata in eeg."""
    digest = eeg["samples_file"]["sha256"]
    pca = {
        "samples_sha256": digest,
        "versions": {"numpy": eeg["versions"]["numpy"]},
        "pca": eeg.pop("pca"),
    }
    groups = {
        "filter/iir/forward_backward": {
            "sampling_frequency_hz": eeg["sampling_frequency_hz"],
            "samples_sha256": digest,
            "versions": eeg["versions"],
            "cases": eeg.pop("cases"),
        },
        "utils/transform": transforms,
        **_filter_groups(filters),
    }
    results = {key: tf.pop(key) for key in ("cwt", "stft")}
    for key, result in results.items():
        groups[f"time_frequency/{key}"] = tf | {key: result}
    for doc in [*groups.values(), cone]:
        if doc["samples_sha256"] != digest:
            raise ValueError("The references use different EEG samples")
    return pca, groups


def write_dataset_from_folders(
    target: Path,
    *,
    recording: Path,
    long_signal: Path,
    transforms: Path,
    filters: Path,
    time_frequency: Path,
    existing_folders: bool = False,
):
    """Write new files from five generator folders.

    By default the entire dataset directory must be new. Set existing_folders
    only when the case folders already contain their source and licence records.
    """
    from reference_arrays import write_new_with_arrays

    eeg = _reference(recording)
    long = json.loads(_read(long_signal / "reference.json"))
    cone = _reference(time_frequency, "cone_of_influence")
    pca, groups = _recording_groups(
        eeg,
        _reference(transforms),
        _reference(filters),
        _reference(time_frequency),
        cone,
    )

    folders = [
        *groups,
        "decomposition/pca",
        "signals/eeg",
        "signals/synthetic",
        "filter/iir/long_signal",
    ]
    _check_path(target.parent)
    if not existing_folders:
        target.mkdir()
    for name in folders:
        folder = target / name
        if not existing_folders:
            folder.mkdir(parents=True)
        if not stat.S_ISDIR(_check_path(folder).st_mode):
            raise NotADirectoryError(folder)

    for kind, source, doc in (
        ("eeg", recording, eeg),
        ("synthetic", long_signal, long),
    ):
        folder = target / "signals" / kind
        _copy_signal(source, folder, doc["samples_file"], "samples.f64")
        metadata = {key: val for key, val in doc.items() if key != "cases"}
        write_new(folder / "metadata.json", metadata)

    folder = target / "filter/iir/long_signal"
    for case in long["cases"]:
        _copy_signal(long_signal, folder, case["expected_file"], f"{case['name']}.f64")
    write_new(folder / "reference.json", long)
    write_new(target / "decomposition/pca/reference.json", pca)
    for name, doc in groups.items():
        write_new_with_arrays(target / name / "reference.json", doc)
    write_new_with_arrays(target / "time_frequency/cwt/cone_of_influence.json", cone)


def write_dataset(source: Path, target: Path):
    """Write a new dataset from the reference folders created by verify.ps1."""
    write_dataset_from_folders(
        target,
        recording=source / "recording",
        long_signal=source / "long_signal",
        transforms=source / "transforms",
        filters=source / "filters",
        time_frequency=source / "time_frequency",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=description(__doc__))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    write_dataset(args.source, args.target)
