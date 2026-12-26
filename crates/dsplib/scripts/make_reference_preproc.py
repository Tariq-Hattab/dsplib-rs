"""
###########################################################################
Writes preprocessing results for an EEG recording.

The methods are smoothing, despiking, robust detrending, wavelets, canonical
correlation analysis (CCA), resampling, FIR filtering, one-period averages and
denoising source separation (DSS). The input is the output of
``crates/dsplib/scripts/make_reference_recording.py``.

The references come from SciPy, PyWavelets, scikit-image, meegkit and MNE, and
from MATLAB's Signal Processing, Wavelet and Statistics toolboxes. The script
writes ``reference.json`` to ``--output-dir``, which must be a new directory.
``crates/dsplib/tests/data/preprocessing_reference.json`` is a copy of that file.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import argparse
from fractions import Fraction
from importlib.metadata import version
import json
from pathlib import Path
import sys
import subprocess

from meegkit.detrend import detrend
from meegkit.dss import dss0, dss1
from meegkit.utils import mean_over_trials, smooth, tscov
import mne
from mne.cuda import _fft_resample, _setup_cuda_fft_resample
import numpy as np
import pywt
from scipy.signal import firwin, get_window, minimum_phase, resample_poly, savgol_filter
from skimage.restoration import denoise_wavelet

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/references"))
from nihon_kohden import SAMPLES_SHA256, matlab_rows, read_samples
from reference_json import write_new

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", type=Path, required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--matlab", type=Path, required=True)
args = parser.parse_args()
x = read_samples(args.baseline)
digest = SAMPLES_SHA256
args.output_dir.mkdir(parents=False, exist_ok=False)
# PyWavelets needs a writable buffer for the discrete wavelet transform.
three = x[:3].copy()
cases = {}

# Savitzky-Golay: (window, order, derivative, mode, constant value).
for window, order, deriv, mode, cval in [
    (11, 3, 0, "interp", 0.0),
    (11, 3, 1, "interp", 0.0),
    (25, 5, 2, "interp", 0.0),
    (25, 5, 0, "mirror", 0.0),
    (7, 2, 0, "nearest", 0.0),
    (9, 4, 1, "wrap", 0.0),
    (15, 3, 0, "constant", 0.5),
]:
    y = savgol_filter(
        three, window, order, deriv=deriv, delta=1 / 500, mode=mode, cval=cval, axis=1
    )
    cases[f"savgol_{window}_{order}_{deriv}_{mode}"] = y.ravel().tolist()

# Robust detrending, one channel at a time, as in crates/dsplib-filter/src/detrend/robust.rs.
for order, threshold in [(1, 3), (3, 3), (5, 3), (1, 2), (3, 2)]:
    ys, ws = [], []
    for row in three:
        y, w, _ = detrend(row[:, None].copy(), order, threshold=threshold, n_iter=4)
        ys.append(y[:, 0])
        ws.append(w[:, 0])
    cases[f"robust_{order}_{threshold}"] = np.ravel(ys).tolist()
    cases[f"robust_{order}_{threshold}_inliers"] = np.ravel(ws).tolist()

# meegkit's one-period moving average (utils.smooth), which dss_line uses. It
# ends at each sample, over an odd and an even whole period.
for period in (9, 10):
    cases[f"meegkit_smooth_{period}"] = (
        smooth(three.T.copy(), period, axis=0).T.ravel().tolist()
    )

# DSS with the trial mean as the bias (dss.dss1): eight channels cut into ten
# trials of 100 samples, with the covariances dss1 computes.
trials = x[:8].T.reshape(10, 100, 8).transpose(1, 2, 0)
mean, mean_weights = mean_over_trials(trials, None)
c0, n0 = tscov(trials, None, None)
c1, n1 = tscov(mean, None, mean_weights)
c0, c1 = c0 / n0, c1 / n1
todss, _, pwr0, pwr1 = dss1(trials)
if not np.array_equal(todss, dss0(c0, c1)[0]):
    raise RuntimeError("dss1 used other covariances than the ones recorded")
cases["meegkit_dss1_c0"] = c0.ravel().tolist()
cases["meegkit_dss1_c1"] = c1.ravel().tolist()
cases["meegkit_dss1_filters"] = todss.T.ravel().tolist()
cases["meegkit_dss1_pwr0"] = pwr0.tolist()
cases["meegkit_dss1_pwr1"] = pwr1.tolist()

# Wavelet transforms and denoising.
DWT = [("db4", 5), ("sym8", 3), ("coif3", 2), ("db1", 9), ("db20", 3)]
for name, level in DWT:
    cases[f"wavedec_{name}_{level}"] = np.concatenate(
        [
            np.concatenate(pywt.wavedec(row, name, level=level, mode="symmetric"))
            for row in three
        ]
    ).tolist()
for name, method, mode, levels in [
    ("db4", "BayesShrink", "soft", None),
    ("sym8", "BayesShrink", "hard", 3),
    ("db4", "VisuShrink", "soft", 4),
    ("coif3", "VisuShrink", "hard", None),
]:
    y = [
        denoise_wavelet(
            row, wavelet=name, method=method, mode=mode, wavelet_levels=levels
        )
        for row in three
    ]
    cases[f"denoise_{name}_{method}_{mode}_{levels}"] = np.ravel(y).tolist()


# Resampling from 500 Hz. The factors come from the rates and the padding from
# crates/dsplib-multirate/src/resample/fft/segment.rs. MNE's resample takes the factors from the lengths,
# so the two agree only when the ratio divides the length.
def fft_pads(frames, down, npad):
    least, fast = (min(frames // 8, 100), True) if npad == "auto" else (npad, False)
    left = -(-least // down) * down
    periods = -(-(frames + left + least) // down)
    if fast:
        while True:
            rest = periods
            for prime in (2, 3, 5, 7):
                while rest % prime == 0:
                    rest //= prime
            if rest == 1:
                break
            periods += 1
    spare = periods * down - frames
    left = max(left, spare // 2 // down * down)
    return left, spare - left


for method, npad, rate, frames in [
    ("fft", "auto", 200, 1000),
    ("fft", 100, 256, 1000),
    ("fft", "auto", 1000, 1000),
    ("fft", "auto", 333, 999),
    ("fft", "auto", 200, 999),
    ("polyphase", "auto", 200, 1000),
    ("polyphase", "auto", 256, 1000),
    ("polyphase", "auto", 1000, 1000),
    ("polyphase", "auto", 200, 999),
]:
    ratio = Fraction(rate, 500)
    up, down = ratio.numerator, ratio.denominator
    final = max(round(frames * ratio), 1)
    rows = three[:, :frames]
    if method == "fft":
        # MNE's own FFT kernel, given the crate's padding and lengths.
        left, right = fft_pads(frames, down, npad)
        new_len = (frames + left + right) // down * up
        removes = np.array([left // down * up, new_len - final - left // down * up])
        window = (
            np.fft.ifftshift(get_window("boxcar", frames + left + right))
            * new_len
            / (frames + left + right)
        )
        _, setup = _setup_cuda_fft_resample(None, window, new_len)
        y = np.array(
            [
                _fft_resample(row, new_len, np.array([left, right]), removes, setup)
                for row in rows
            ]
        )
    else:
        # SciPy's resample_poly with MNE's filter design and padding.
        taps = firwin(
            2 * 10 * max(up, down) + 1, 1 / max(up, down), window=("kaiser", 5.0)
        )
        y = resample_poly(rows, up, down, axis=1, window=taps, padtype="reflect")[
            :, :final
        ]
        if frames * ratio == final:
            public = mne.filter.resample(rows, rate, 500, method="polyphase")
            cases[f"mne_polyphase_{rate}_{frames}"] = public.ravel().tolist()
    cases[f"resample_{method}_{npad}_{rate}_{frames}"] = y.ravel().tolist()


# FIR filtering by MNE's filter_data at 500 Hz. The taps are MNE's linear-phase
# design. The crate applies its own minimum-phase conversion to them.
for name, l_freq, h_freq, phase, pad, widths in [
    ("highpass_1", 1.0, None, "zero", "reflect_limited", {}),
    ("lowpass_40", None, 40.0, "zero-double", "edge", {}),
    ("bandpass_1_40", 1.0, 40.0, "minimum", "constant", {}),
    ("highpass_1_half", 1.0, None, "minimum-half", "reflect_limited", {}),
    (
        "bandstop_45_55",
        55.0,
        45.0,
        "linear",
        "reflect_limited",
        {"l_trans_bandwidth": 2.0, "h_trans_bandwidth": 2.0},
    ),
]:
    if phase == "minimum-half":
        # MNE converts a design of 2n - 1 taps to n.
        converted = mne.filter.create_filter(
            three, 500.0, l_freq, h_freq, phase=phase, verbose=False, **widths
        )
        taps = mne.filter.create_filter(
            three,
            500.0,
            l_freq,
            h_freq,
            filter_length=2 * len(converted) - 1,
            phase="zero",
            verbose=False,
            **widths,
        )
        if not np.array_equal(minimum_phase(taps), converted):
            raise RuntimeError("The minimum-half design taps differ from MNE's")
    else:
        design_phase = "zero" if phase == "minimum" else phase
        taps = mne.filter.create_filter(
            three, 500.0, l_freq, h_freq, phase=design_phase, verbose=False, **widths
        )
    y = mne.filter.filter_data(
        three, 500.0, l_freq, h_freq, phase=phase, pad=pad, verbose=False, **widths
    )
    cases[f"mne_fir_taps_{name}"] = taps.tolist()
    cases[f"mne_fir_{name}_{phase}_{pad}"] = y.ravel().tolist()


def literal(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


wavedec_lines = "\n".join(
    f"c=[];\nfor ch=1:3\n  c=[c wavedec(x(ch,:),{level},'{name}')];\nend\n"
    f"out.cases.matlab_wavedec_{name}_{level}=c;"
    for name, level in DWT
)
script = f"""a={matlab_rows(x[:8])};
x=a(1:3,:);
out=struct();
out.matlab_version=version;
out.cases=struct();
for fit=[3 11; 5 25]'
  y=sgolayfilt(x',fit(1),fit(2))';
  out.cases.(sprintf('matlab_sgolay_%d_%d',fit(1),fit(2)))=reshape(y',1,[]);
end
for setting=[3 3; 5 2; 1 0]'
  [y,i]=hampel(x',setting(1),setting(2));
  name=sprintf('matlab_hampel_%d_%d',setting(1),setting(2));
  out.cases.(name)=reshape(y,1,[]);
  out.cases.([name '_outliers'])=double(reshape(i,1,[]));
end
dwtmode('sym','nodisp');
{wavedec_lines}
y=zeros(size(x));
for ch=1:3
  y(ch,:)=wdenoise(x(ch,:),4,'Wavelet','sym4', ...
    'DenoisingMethod','UniversalThreshold', ...
    'ThresholdRule','Soft', ...
    'NoiseEstimate','LevelIndependent');
end
out.cases.matlab_wdenoise_sym4_universal_soft_4=reshape(y',1,[]);
e=a(1:8,:)';
[A,~,r]=canoncorr(e(1:end-1,:),e(2:end,:));
out.cases.matlab_canoncorr_a=reshape(A,1,[]);
out.cases.matlab_canoncorr_r=r;
f=fopen('{literal(args.output_dir / "matlab.json")}','w');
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
matlab = json.loads((args.output_dir / "matlab.json").read_text())
cases.update(matlab["cases"])
out = {
    "samples_sha256": digest,
    "matlab_version": matlab["matlab_version"],
    # Package metadata, since pywt.__version__ lags the package version.
    "versions": {
        package: version(package)
        for package in [
            "numpy",
            "scipy",
            "PyWavelets",
            "scikit-image",
            "meegkit",
            "mne",
        ]
    },
    "cases": cases,
}
write_new(args.output_dir / "reference.json", out)
print(
    json.dumps({"output": str(args.output_dir / "reference.json"), "cases": len(cases)})
)
