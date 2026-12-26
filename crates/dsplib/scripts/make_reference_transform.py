"""
###########################################################################
Writes signal transforms of an EEG recording from FieldTrip and MNE.

The input is the output of
``crates/dsplib/scripts/make_reference_recording.py``. The script needs
MATLAB and FieldTrip. ``scripts/verify.ps1`` runs it. The script writes
``reference.json`` and ``reference.f64`` to ``--output-dir``, which must be a new directory.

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
import subprocess

import numpy as np
import mne

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/references"))
from nihon_kohden import RECORDING_SHA256, SAMPLES_SHA256, matlab_rows, read_samples
from reference_arrays import write_new_with_arrays

parser = argparse.ArgumentParser()
parser.add_argument("--recording", type=Path, required=True)
parser.add_argument("--baseline", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--fieldtrip", type=Path, required=True)
parser.add_argument("--matlab", type=Path, required=True)
args = parser.parse_args()
x = read_samples(args.baseline)
digest = SAMPLES_SHA256
with args.recording.open("rb") as source:
    recording_digest = hashlib.file_digest(source, "sha256").hexdigest()
if recording_digest != RECORDING_SHA256:
    raise RuntimeError("The recording is not DA00100E.EDF")
args.output_dir.mkdir(parents=False, exist_ok=False)
# MATLAB rejects private directories on the search path, so the script copies
# the installed helper unchanged into the scratch directory and runs it there.
helper = args.fieldtrip / "private" / "standardise.m"
with (args.output_dir / "standardise.m").open("xb") as stream:
    stream.write(helper.read_bytes())


def literal(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


script = f"""addpath('{literal(args.fieldtrip)}');
ft_defaults;
addpath('{literal(args.output_dir)}');
a={matlab_rows(x[:5])};
x=a(1:3,:);
r=a(4:5,:);
out=struct();
out.matlab_version=version;
out.fieldtrip_version=ft_version;
out.cases=struct();
out.cases.rectify=reshape(ft_preproc_rectify(x)',1,[]);
for order=[0 1 2 3]
  y=ft_preproc_derivative(x,order,1/500);
  out.cases.(sprintf('derivative_%d',order))=reshape(y',1,[]);
end
for order=[0 1 2 4]
  y=ft_preproc_polyremoval(x,order,1,1000,true);
  out.cases.(sprintf('polynomial_%d',order))=reshape(y',1,[]);
end
out.cases.polynomial_fit=reshape(ft_preproc_polyremoval(x,4,101,800,true)',1,[]);
out.cases.standardize=reshape(ft_preproc_standardize(x)',1,[]);
out.cases.standardize_fit=reshape(ft_preproc_standardize(x,101,800)',1,[]);
for width=[1 4 7 25]
  y=ft_preproc_medianfilter(x,width);
  out.cases.(sprintf('median_%d',width))=reshape(y',1,[]);
end
for width=[1 7 25]
  for norm=[0 1]
    y=ft_preproc_slidingrange(x,width,norm);
    out.cases.(sprintf('range_%d_%d',width,norm))=reshape(y',1,[]);
  end
end
out.cases.regression=reshape(ft_preproc_denoise(x,r,0)',1,[]);
out.cases.regression_duplicate=reshape(ft_preproc_denoise(x,[r(1,:);r(1,:)],0)',1,[]);
f=fopen('{literal(args.output_dir / "fieldtrip.json")}','w');
assert(f>=0);
fprintf(f,'%s',jsonencode(out));
fclose(f);
"""
script_path = args.output_dir / "oracle.m"
with script_path.open("x") as stream:
    stream.write(script)
subprocess.run(
    [str(args.matlab), "-batch", f"run('{literal(script_path)}')"], check=True
)
out = json.loads((args.output_dir / "fieldtrip.json").read_text())
out["samples_sha256"] = digest
out["mne_version"] = mne.__version__
out["standardise_sha256"] = hashlib.sha256(helper.read_bytes()).hexdigest()
out["source_edf_sha256"] = recording_digest
out["numpy_version"] = np.__version__
three = x[:3]
centered = three - three.mean(axis=1, keepdims=True)
population = centered / three.std(axis=1, keepdims=True)
out["cases"]["population"] = population.ravel().tolist()
for boundary in ["shrink", "edge"]:
    for width in [4, 7]:
        before, after = width // 2, (width - 1) // 2
        rows = []
        for row in three:
            if boundary == "edge":
                padded = np.pad(row, (before, after), mode="edge")
                spans = [padded[i : i + width] for i in range(1000)]
            else:
                spans = [row[max(0, i - before) : i + after + 1] for i in range(1000)]
            rows.append([float(np.median(span)) for span in spans])
        out["cases"][f"median_{boundary}_{width}"] = np.asarray(rows).ravel().tolist()
out["fieldtrip_source_sha256"] = {
    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (args.fieldtrip / "preproc").glob("ft_preproc_*.m")
}
info = mne.create_info([f"source{i}" for i in range(5)], 500, "misc")
raw = mne.io.RawArray(x[:5], info, verbose=False)
model = mne.preprocessing.EOGRegression(
    picks=[0, 1, 2], picks_artifact=[3, 4], proj=False
)
model.fit(raw)
out["cases"]["mne_regression"] = model.apply(raw.copy()).get_data()[:3].ravel().tolist()
fit = raw.copy().crop(tmin=0, tmax=499 / 500)
model.fit(fit)
out["cases"]["mne_regression_fit"] = (
    model.apply(raw.copy()).get_data()[:3].ravel().tolist()
)
out["cases"] = {
    name: np.reshape(values, (3, -1)) for name, values in out["cases"].items()
}
write_new_with_arrays(args.output_dir / "reference.json", out)
print(
    json.dumps(
        {
            "output": str(args.output_dir / "reference.json"),
            "cases": len(out["cases"]),
            "mne_version": out["mne_version"],
        }
    )
)
