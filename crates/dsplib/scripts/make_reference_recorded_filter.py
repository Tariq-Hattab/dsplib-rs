"""
###########################################################################
Writes an EEG recording filtered by FieldTrip and SciPy.

FieldTrip gives its filter types and directions. SciPy gives Gustafsson's
forward-backward filter, the least-squares FIR design, and the elliptic and
Bessel sections with their ``sosfiltfilt`` output. The input is the output of
``crates/dsplib/scripts/make_reference_recording.py``.

The script needs MATLAB. ``--fieldtrip`` is the folder of an installed
FieldTrip. ``scripts/verify.ps1`` runs this script. The script writes
``reference.json`` and ``reference.f64`` to ``--output-dir``, which must be a new directory.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import subprocess

import numpy as np
from scipy.signal import bessel, butter, ellip, filtfilt, firls, firwin, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/references"))
from nihon_kohden import SAMPLES_SHA256, matlab_rows, read_samples
from reference_arrays import LIMIT, write_new_with_arrays

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--fieldtrip", type=Path, required=True)
parser.add_argument("--matlab", type=Path, required=True)
args = parser.parse_args()
x = read_samples(args.baseline)
digest = SAMPLES_SHA256
args.output_dir.mkdir(parents=False, exist_ok=False)
three = x[:3]
cases = {}

# Gustafsson's initial conditions, over the whole signal and over the edges only.
for name, btype, cutoff in [
    ("highpass_5", "highpass", 5.0),
    ("bandpass_5_40", "bandpass", [5.0, 40.0]),
]:
    b, a = butter(4, cutoff, btype=btype, fs=500.0)
    cases[f"gust_{name}_b"] = b.tolist()
    cases[f"gust_{name}_a"] = a.tolist()
    for irlen in [None, 200]:
        y = filtfilt(b, a, three, axis=1, method="gust", irlen=irlen)
        cases[f"gust_{name}_{irlen or 'all'}"] = y.ravel().tolist()

# SciPy's elliptic and Bessel sections, and sosfiltfilt with odd padding of the
# length sosfiltfilt picks by default, stated explicitly.
# (name, design, order, cutoff, btype, parameters)
SCIPY_SOS = [
    ("ellip_lp40", "ellip", 4, 40.0, "lowpass", {"rp": 0.5, "rs": 40.0}),
    ("ellip_hp5", "ellip", 5, 5.0, "highpass", {"rp": 1.0, "rs": 60.0}),
    ("ellip_bp5_40", "ellip", 4, [5.0, 40.0], "bandpass", {"rp": 0.5, "rs": 50.0}),
    ("ellip_bs45_55", "ellip", 3, [45.0, 55.0], "bandstop", {"rp": 0.1, "rs": 40.0}),
    ("bessel_mag_lp40", "bessel", 4, 40.0, "lowpass", {"norm": "mag"}),
    ("bessel_delay_hp5", "bessel", 5, 5.0, "highpass", {"norm": "delay"}),
    ("bessel_mag_bp5_40", "bessel", 4, [5.0, 40.0], "bandpass", {"norm": "mag"}),
    ("bessel_delay_bs45_55", "bessel", 3, [45.0, 55.0], "bandstop", {"norm": "delay"}),
]
sos_cases = {}
for name, design, order, cutoff, btype, parameters in SCIPY_SOS:
    sos = (ellip if design == "ellip" else bessel)(
        order, Wn=cutoff, btype=btype, output="sos", fs=500.0, **parameters
    )
    padlen = 3 * (
        2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    )
    sos_cases[name] = {
        "design": design,
        "order": order,
        "cutoff": cutoff if isinstance(cutoff, list) else [cutoff],
        "btype": btype,
        "parameters": parameters,
        "sos": sos.tolist(),
        "padlen": int(padlen),
        "filtered": sosfiltfilt(sos, three, axis=1, padtype="odd", padlen=padlen),
    }


# SciPy's least-squares design with explicit bands, and firwin's band scaling.
SCIPY_FIRLS = {
    "bandpass_5_40": (
        301,
        [[0, 4], [5, 40], [45, 250]],
        [[0, 0], [1, 1], [0, 0]],
        None,
    ),
    "lowpass_30_weighted": (101, [[0, 30], [40, 250]], [[1, 1], [0, 0]], [1, 20]),
    "sloped_highpass": (
        151,
        [[0, 2], [6, 120], [130, 250]],
        [[0, 0], [0.5, 1], [1, 1]],
        None,
    ),
}
firls_cases = {}
for name, (numtaps, bands, desired, weight) in SCIPY_FIRLS.items():
    taps = firls(numtaps, bands, desired, weight=weight, fs=500.0)
    firls_cases[name] = {
        "taps": numtaps,
        "bands": bands,
        "desired": desired,
        "weight": weight or [],
        "coefficients": taps.tolist(),
    }
cases["scipy_firwin_bp5_40_34"] = firwin(
    34, [5.0, 40.0], pass_zero=False, fs=500.0
).tolist()


def literal(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def fieldtrip_case(
    name,
    source,
    kind,
    band,
    order="[]",
    kind_type="but",
    direction="twopass",
    fix="no",
    width="[]",
    window="[]",
):
    """One filter call of FieldTrip. ``fix`` is the instability fix."""
    return name, source, kind, band, order, kind_type, direction, fix, width, window


FIELDTRIP = [
    fieldtrip_case("but_lp40_twopass", "x", "low", "40"),
    fieldtrip_case("but_hp5_onepass", "x", "high", "5", direction="onepass"),
    fieldtrip_case(
        "but_hp5_onepass_reverse", "x", "high", "5", direction="onepass-reverse"
    ),
    fieldtrip_case(
        "but_bp5_40_twopass_reverse", "x", "band", "[5 40]", direction="twopass-reverse"
    ),
    fieldtrip_case(
        "but_bp5_40_twopass_average", "x", "band", "[5 40]", direction="twopass-average"
    ),
    fieldtrip_case("but_bs45_55_twopass", "x", "stop", "[45 55]"),
    fieldtrip_case(
        "but_bp1_2_order10_split", "x", "band", "[1 2]", order="10", fix="split"
    ),
    fieldtrip_case(
        "but_bp1_2_order10_reduce", "x", "band", "[1 2]", order="10", fix="reduce"
    ),
    fieldtrip_case(
        "firws_lp40_hamming",
        "x",
        "low",
        "40",
        kind_type="firws",
        direction="onepass-zerophase",
        window="'hamming'",
    ),
    fieldtrip_case(
        "firws_hp5_kaiser",
        "x",
        "high",
        "5",
        kind_type="firws",
        direction="onepass-zerophase",
        window="'kaiser'",
    ),
    fieldtrip_case(
        "firws_bp5_40_blackman_minphase",
        "x",
        "band",
        "[5 40]",
        kind_type="firws",
        direction="onepass-minphase",
        window="'blackman'",
    ),
    fieldtrip_case(
        "firws_bs45_55_hann",
        "x",
        "stop",
        "[45 55]",
        kind_type="firws",
        direction="onepass-zerophase",
        window="'hann'",
    ),
    fieldtrip_case(
        "firws_lp40_hamming_reverse_zerophase",
        "x",
        "low",
        "40",
        kind_type="firws",
        direction="onepass-reverse-zerophase",
        window="'hamming'",
    ),
    fieldtrip_case(
        "firws_bp5_40_hamming_df3",
        "x",
        "band",
        "[5 40]",
        kind_type="firws",
        direction="onepass-zerophase",
        width="3",
        window="'hamming'",
    ),
    fieldtrip_case(
        "firws_hp1_hann_df0_5",
        "x",
        "high",
        "1",
        kind_type="firws",
        direction="onepass-zerophase",
        width="0.5",
        window="'hann'",
    ),
    fieldtrip_case(
        "firws_lp100_kaiser_df7",
        "x",
        "low",
        "100",
        kind_type="firws",
        direction="onepass-zerophase",
        width="7",
        window="'kaiser'",
    ),
    fieldtrip_case("fir_lp40_twopass", "x", "low", "40", kind_type="fir"),
    fieldtrip_case(
        "fir_hp5_onepass", "x", "high", "5", kind_type="fir", direction="onepass"
    ),
    fieldtrip_case(
        "fir_bp5_40_onepass",
        "x",
        "band",
        "[5 40]",
        kind_type="fir",
        direction="onepass",
    ),
    fieldtrip_case(
        "fir_bs45_55_onepass",
        "x",
        "stop",
        "[45 55]",
        kind_type="fir",
        direction="onepass",
    ),
    fieldtrip_case(
        "fir_hp5_onepass_reverse",
        "x",
        "high",
        "5",
        kind_type="fir",
        direction="onepass-reverse",
    ),
    fieldtrip_case(
        "fir_bp5_40_twopass_reverse",
        "x",
        "band",
        "[5 40]",
        kind_type="fir",
        direction="twopass-reverse",
    ),
    fieldtrip_case(
        "fir_lp40_twopass_average",
        "x",
        "low",
        "40",
        kind_type="fir",
        direction="twopass-average",
    ),
    fieldtrip_case("firls_bp5_40_twopass", "x", "band", "[5 40]", kind_type="firls"),
    fieldtrip_case(
        "brickwall_bp5_40",
        "x",
        "band",
        "[5 40]",
        kind_type="brickwall",
        direction="onepass",
    ),
    fieldtrip_case(
        "brickwall_bs45_55",
        "x",
        "stop",
        "[45 55]",
        kind_type="brickwall",
        direction="onepass",
    ),
    fieldtrip_case(
        "brickwall_lp40", "x", "low", "40", kind_type="brickwall", direction="onepass"
    ),
    fieldtrip_case(
        "brickwall_hp5", "x", "high", "5", kind_type="brickwall", direction="onepass"
    ),
    fieldtrip_case(
        "brickwall_bp5_40_odd",
        "x(:,1:999)",
        "band",
        "[5 40]",
        kind_type="brickwall",
        direction="onepass",
    ),
]
FUNCTIONS = {
    "low": "ft_preproc_lowpassfilter",
    "high": "ft_preproc_highpassfilter",
    "band": "ft_preproc_bandpassfilter",
    "stop": "ft_preproc_bandstopfilter",
}


def matlab_lines(case):
    """The call of one filter and the lines that keep its results."""
    name, source, kind, band, order, kind_type, direction, fix, width, window = case
    arguments = (
        f"{source},500,{band},{order},'{kind_type}','{direction}','{fix}',"
        f"{width},{window}"
    )
    call = f"{FUNCTIONS[kind]}({arguments});"
    keep = f"out.cases.{name}=reshape(y',1,[]);"
    # The brickwall filter has no coefficients to return.
    if kind_type == "brickwall":
        return [f"y={call}", keep]
    coefficients = [f"out.cases.{name}_b=B;", f"out.cases.{name}_a=A;"]
    return [f"[y,B,A]={call}", keep, *coefficients]


lines = "\n".join(line for case in FIELDTRIP for line in matlab_lines(case))
script = f"""addpath('{literal(args.fieldtrip)}');
ft_defaults;
a={matlab_rows(x[:3])};
x=a(1:3,:);
out=struct();
out.matlab_version=version;
out.fieldtrip_version=ft_version;
out.cases=struct();
{lines}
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
fieldtrip = json.loads((args.output_dir / "fieldtrip.json").read_text())
cases.update(fieldtrip["cases"])
# The names of filter coefficients end in ``_b`` and ``_a``. Other long lists hold
# three channels.
cases = {
    name: np.reshape(values, (3, -1))
    if isinstance(values, list) and len(values) > LIMIT and not name.endswith("_b")
    else values
    for name, values in cases.items()
}
out = {
    "samples_sha256": digest,
    "matlab_version": fieldtrip["matlab_version"],
    "fieldtrip_version": fieldtrip["fieldtrip_version"],
    "fieldtrip_source_sha256": {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((args.fieldtrip / "preproc").glob("ft_preproc_*filter.m"))
    },
    "versions": {package: version(package) for package in ["numpy", "scipy"]},
    "cases": cases,
    "scipy_firls": firls_cases,
    "scipy_sos": sos_cases,
}
write_new_with_arrays(args.output_dir / "reference.json", out)
print(
    json.dumps({"output": str(args.output_dir / "reference.json"), "cases": len(cases)})
)
