# Choosing a method

| Goal | Methods |
| --- | --- |
| Clean a signal | [Filtering](#filtering), [smoothing and trend removal](#smoothing-and-trend-removal) |
| Change the sample times | [Resampling and interpolation](#resampling-and-interpolation) |
| Measure oscillations | [Spectral estimation](#spectral-estimation), [time and frequency](#time-and-frequency), [wavelets](#wavelets) |
| Compare channels | [Summary statistics](#summary-statistics), [correlation and covariance](#correlation-and-covariance) |
| Fit a model | [Regression](#regression), [state estimation](#state-estimation), [source separation](#source-separation) |
| Group connected nodes | [Graph clustering](#graph-clustering) |
| Work with samples | [Numerical methods](#numerical-methods), [channel layout and streaming](#channel-layout-and-streaming) |

## Filtering

For a live signal, a [causal filter](../crates/dsplib-filter/docs/apply.md)
uses only current and past samples.
Carry the filter state across blocks of the same segment. Reset the state at a gap.

For a complete segment, [filtering forward and backward](../crates/dsplib/docs/getting-started.md)
cancels the phase shift.
The two passes square the magnitude response. A gain of 0.5 per pass becomes 0.25.

| Requirement | Method | Reference |
| --- | --- | --- |
| A sharp transition with few coefficients | Infinite impulse response (IIR) filter in second-order sections | SciPy, FieldTrip |
| A constant delay across frequencies | Symmetric finite impulse response (FIR) filter | SciPy, MNE |
| Suppression of a single tone | Notch filter | SciPy |
| Suppression of a tone and its harmonics | Comb filter | SciPy |
| A response that matches measured magnitudes | Yule-Walker design | MATLAB |
| A response that matches a measured impulse | Prony or Steiglitz-McBride fit | Parks and Burrus (1987), Steiglitz and McBride (1965) |
| An auditory filter bank | Gammatone filters | SciPy |

### Cutoff frequencies

The same cutoff in hertz can give different gains. For example, at the cutoff
a Butterworth filter passes about 71% of the amplitude. A windowed-sinc filter passes about 50%.

| Design | Meaning of the edge |
| --- | --- |
| Butterworth | Half power |
| Chebyshev I or elliptic | End of the passband ripple |
| Chebyshev II | Start of the stopband |
| Windowed sinc with a cutoff | Half amplitude |
| MNE band design with a transition width | Passband edge. Half amplitude falls halfway through the transition. |

For an elliptic filter, both bands allow ripple. The design follows
S. J. Orfanidis, *Lecture Notes on Elliptic Filter Design* (2006).

### Filter design and application

| Requirement | Method | Reference |
| --- | --- | --- |
| Smooth delay near zero frequency | Bessel filter | SciPy |
| A transition width and attenuation target | Kaiser window design | SciPy, FieldTrip |
| Minimize the largest weighted error | Equiripple design | SciPy `remez` |
| Small integrated squared error | Least-squares design | SciPy `firls` |
| Several gains at specified frequencies | Frequency sampling | SciPy `firwin2` |
| Less delay near the start of an impulse response | Minimum-phase conversion | SciPy |

Second-order sections reduce sensitivity to rounding at high orders and low cutoffs.
A sharp cutoff made by zeroing frequency bins can cause ringing across the whole segment.

## Smoothing and trend removal

A moving window limits the effect of an outlier to its neighborhood.
A fitted trend can span a whole segment. If the signal jumps at a known time,
fit the two sides separately.

| Signal or goal | Method | Reference |
| --- | --- | --- |
| Preserve a local polynomial shape | Savitzky-Golay smoothing | SciPy |
| Suppress isolated spikes | Moving median or rank filter | MATLAB, SciPy |
| Replace only samples far from the local median | Hampel filter | MATLAB |
| Adapt smoothing to local variance | Wiener filter | SciPy |
| Average over a line-noise period | Centered moving average | meegkit |
| Smooth with little lag | Super Smoother or Ultimate Smoother | Ehlers (2024) |
| Suppress ringing after an event | Ringing suppression | meegkit `reduce_ringing` |
| Remove drift between known breakpoints | [Piecewise linear detrending](../crates/dsplib-filter/docs/detrend.md) | SciPy |
| Reduce the influence of outliers on a trend | Robust polynomial detrending | NoiseTools |
| Remove a known waveform | Regression on polynomial, sinusoidal or supplied basis functions | meegkit |

## Resampling and interpolation

Resampling sets a new rate for the whole signal.
[Interpolation](../crates/dsplib-interpolate/docs/interpolation.md) estimates
values at selected times. Before lowering the rate, suppress frequencies above
half the new rate to prevent them from appearing at lower frequencies.

| Input or goal | Method | Reference |
| --- | --- | --- |
| One period of a repeating signal | Fourier resampling | SciPy |
| A complete segment with padding at both ends | Fourier or polyphase resampling | MNE |
| A long signal at a fixed rate ratio | [Streaming polyphase resampling](../crates/dsplib-multirate/docs/resample.md) | SciPy, MNE |
| An integer reduction in rate | Low-pass filtering followed by decimation | SciPy |
| Insert zeros or retain every nth sample without filtering | Upsampling or downsampling | MATLAB |
| Values between evenly spaced samples | Nearest, linear or spline interpolation | SciPy |
| Uneven coordinates with monotone sections | Shape-preserving cubic interpolation | SciPy `PchipInterpolator` |
| A band-limited signal on a uniform grid | Sinc interpolation | Shannon (1949) |

A Fourier resampler treats the ends as adjacent. If the ends differ,
[padding](differences.md#resampling) can reduce distortion at the edges.
Polyphase filters have a transition band.
Frequencies in that band can still alias.

## Spectral estimation

Use power spectral density for power per hertz. Integrate the density over a band
to estimate band power. For an isolated tone centered on a frequency bin,
spectrum scaling estimates the tone's power at that bin.

| Input or goal | Method | Reference |
| --- | --- | --- |
| One spectrum at the full recording length | Periodogram | SciPy |
| A stable estimate from overlapping segments | [Welch's method](../crates/dsplib-spectrum/docs/welch.md) | SciPy, MNE |
| Several estimates over the same time interval | Multitaper spectrum | MNE |
| Uneven sample times | Lomb-Scargle periodogram | SciPy |
| Power within a frequency interval | Band integration | YASA |
| Shared oscillations across channels | Cross spectrum, coherence or cross-spectral matrix | SciPy, MNE |
| Peak location, width or prominence | Local peak detection | SciPy, MATLAB |
| Peaks above an aperiodic background | Spectral parameterization | FOOOF, FieldTrip |
| Detect a sinusoid in noise | Thomson's F test and sinusoid fit | Thomson (1982), nitime |

### Windows and tapers

Longer Welch segments separate closer frequencies. For a fixed recording length,
longer segments also leave fewer spectra to average.

A taper weights the samples before the Fourier transform. Use a
[periodic window](../crates/dsplib-tapers/docs/windows.md) for a spectrum
and a symmetric window for a symmetric filter.
[Slepian tapers](../crates/dsplib-tapers/docs/windows.md#several-spectra-from-one-segment)
concentrate energy in a chosen frequency band.
Adaptive weights combine the taper estimates. The jackknife estimates their
uncertainty by leaving out one taper at a time.

## Time and frequency

A short Fourier window locates a brief event in time. A longer window
distinguishes frequencies that lie close together. A wavelet transform varies the
window length with scale.

| Goal | Method | Reference |
| --- | --- | --- |
| Track the amplitude or phase of one band | [Hilbert transform](../crates/dsplib-time-frequency/docs/envelope.md) | SciPy |
| Use the same time window at each frequency | Short-time Fourier transform or spectrogram | SciPy |
| Measure power and phase across trials | Morlet or multitaper transform | MNE |
| Estimate mean power and phase consistency across trials | Stockwell transform | MNE |

The Hilbert transform treats the signal as one period. A jump between the endpoints
can distort the envelope near both ends.

## Wavelets

Use a [continuous wavelet transform](../crates/dsplib-wavelets/docs/wavelets.md)
to follow a frequency over time.
Use a discrete transform to split the signal into bands for reconstruction or denoising.

| Goal | Method | Reference |
| --- | --- | --- |
| Analyze a sampled wavelet at several scales | Integrated continuous wavelet transform | PyWavelets |
| Measure oscillations with an analytic wavelet | Generalized Morse wavelets | [Lilly and Olhede (2012)](https://doi.org/10.1109/TSP.2012.2210890) |
| Locate features at several scales | Paul wavelets or Gaussian derivatives | Torrence and Compo (1998) |
| Separate coarse structure from detail | [Discrete wavelet decomposition](../crates/dsplib-time-frequency/docs/dwt.md) | PyWavelets |
| Keep the sample count at every level | Stationary wavelet transform | PyWavelets |
| Split both detail and approximation bands | Wavelet packets | PyWavelets |
| Choose different depths along array axes | Fully separable wavelet decomposition | PyWavelets |
| Suppress small detail coefficients | Wavelet thresholding | scikit-image, MATLAB |

## Summary statistics

A few extreme samples can move the mean far from the center of the data.
For a typical level and spread in that setting, pair the median with the
median absolute deviation.

| Goal | Method | Reference |
| --- | --- | --- |
| Average all samples | Arithmetic mean | Python `statistics.mean` |
| Describe an asymmetric distribution | Median and quantiles | NumPy, MATLAB |
| Measure spread with little influence from outliers | Median absolute deviation or interquartile range | SciPy |
| Measure local peak-to-peak amplitude | [Sliding range](../crates/dsplib-stats/docs/getting-started.md#measure-local-variation) | FieldTrip |
| Express samples in baseline standard deviations | Per-channel standardization | FieldTrip |
| Estimate a distribution from the clean part of a sample | Truncated generalized Gaussian fit | meegkit |

## Correlation and covariance

Covariance retains the units of both channels. Correlation removes the scale.
A change from volts to millivolts changes covariance and leaves correlation unchanged.

| Goal | Method | Reference |
| --- | --- | --- |
| Measure a linear association | Pearson correlation | NumPy |
| Measure a monotone association | Spearman rank correlation | SciPy |
| Account for the other channels | Partial correlation from the inverse covariance matrix | Whittaker (1990) |
| Estimate covariance from few samples | Shrinkage estimators | pyRiemann |
| Reduce the influence of extreme observations | Robust covariance estimators | pyRiemann |
| Estimate a sparse inverse covariance matrix | Graphical lasso | scikit-learn |
| Compare positive definite covariance matrices | Riemannian mean, distance and tangent space | pyRiemann |

If the full correlation matrix exceeds memory, compute correlations in blocks.
Keep only [selected pairs](../crates/dsplib-stats/docs/correlation.md), row summaries
or the product with another matrix. The block calculations use single precision.
Rounding near a threshold can change which pairs qualify.

## Regression

| Goal | Method | Reference |
| --- | --- | --- |
| Remove signals measured on reference channels | Linear regression | MNE |
| Estimate drift on each channel | Polynomial regression | FieldTrip |
| [Fit a curve](../crates/dsplib-stats/docs/least-squares.md) with parameter bounds | Trust region reflective or dogleg least squares | SciPy |
| Fit an unbounded model with at least as many residuals as parameters | Levenberg-Marquardt with squared error | SciPy, MINPACK |

For outliers, choose a robust loss and set its scale in the units of the residuals.
A custom loss can give different weights to different observations.

If each observation depends on only a few parameters, supply a
[sparsity pattern](../crates/dsplib-stats/docs/least-squares.md#sparse-jacobians).
The solver stores only the listed derivatives. It can vary parameters
together when they affect disjoint sets of observations.

## State estimation

A [Kalman filter](../crates/dsplib-state-space/docs/kalman.md) combines a
prediction with each new measurement. A smoother also uses observations
from later in the recording.

| Goal | Method | Reference |
| --- | --- | --- |
| Estimate a hidden state as measurements arrive | Linear Kalman filter | kalmanfilt |
| Refine a past estimate after the recording ends | Rauch-Tung-Striebel smoother | kalmanfilt |
| Fit a nonlinear measurement model | Iterated extended Kalman update | Local linearization |
| Track a changing relationship between signals | [Time-varying regression](../crates/dsplib-state-space/docs/getting-started.md) | Kalman filter |

## Source separation

Principal component analysis ranks components by variance. Denoising source
separation can isolate a signal that repeats across trials even when it
explains little of the total variance.

| Goal | Method | Reference |
| --- | --- | --- |
| Retain directions with the most variance | [Principal component analysis](../crates/dsplib-decomposition/docs/pca.md) | Linfa, scikit-learn |
| Update components as batches arrive | Incremental principal component analysis | scikit-learn |
| Whiten channels while keeping the output close to the input | Zero-phase component analysis | Singular value decomposition |
| Recover statistically independent sources | Infomax, FastICA or Picard | EEGLAB, MNE, scikit-learn, python-picard |
| Isolate signals that repeat across trials | Denoising source separation | meegkit |
| Find components that persist across a time lag | Canonical correlation analysis | MATLAB |
| Express nonnegative observations as sums of nonnegative parts | Nonnegative matrix factorization | scikit-learn |
| Cluster directions on a sphere | von Mises-Fisher mixture | spherecluster |

## Graph clustering

| Goal | Method | Reference |
| --- | --- | --- |
| Find groups with more internal edge weight than expected from node strengths | Leiden modularity optimization | Traag, Waltman and van Eck (2019) |
| Group nodes by connection pattern for a fixed number of blocks | Degree-corrected stochastic block model | Karrer and Newman (2011), Peixoto (2014) |
| Minimize the bits per step needed to describe a random walk | Two-level Infomap | Rosvall and Bergstrom (2008) |

For undirected graphs, [Leiden](../crates/dsplib-graph-cluster/docs/leiden.md)
and Infomap use edge weights. The block model counts each distinct edge once.
Higher Leiden resolution favors smaller groups. Infomap requires the
[`infomap` feature](building.md#native-solvers).

## Numerical methods

| Goal | Method | Reference |
| --- | --- | --- |
| [Integrate evenly spaced samples](../crates/dsplib-utils/docs/integration.md) | Simpson's rule | SciPy |
| [Estimate the rate of change](../crates/dsplib-utils/docs/transforms.md) | Finite differences | MATLAB `gradient` |
| Measure magnitude without regard to sign | Full-wave rectification | FieldTrip |
| [Solve several systems](../crates/dsplib-utils/docs/getting-started.md) with one positive definite matrix | Cholesky factorization | Cholesky decomposition |
| Reproduce a seeded sequence of random draws | Mersenne Twister | NumPy `RandomState` |

## Channel layout and streaming

Planar storage keeps each channel contiguous. Interleaved storage groups samples
that share a time point. A [sample window](../crates/dsplib-core/docs/samples.md)
selects channels and a range of frames.

For long recordings, a streaming filter carries state between blocks.
A [streaming resampler](../crates/dsplib-multirate/docs/resample.md) reads neighboring
samples around each output window. Split the signal at each gap before streaming.

The [worker limit](../crates/dsplib-core/docs/worker-limits.md) applies to work on
the shared pool. Blocked correlation, filter batches and time-frequency transforms
have separate controls.

## Reference versions

[Validation](validation.md) lists the numerical comparisons and tolerances.
[Differences](differences.md) covers results that depend on the implementation.
The [data lock](../crates/dsplib/tests/data/data-lock.json) lists the versions
for each bundled reference file.

| Package | Version |
| --- | --- |
| FieldTrip | 20251218 |
| FOOOF | 1.1.1 |
| Infomap | 2.16.1 |
| kalmanfilt | 0.3.0 |
| libleidenalg | 0.13.0 |
| Linfa | 0.8.1 |
| MATLAB | R2026a |
| meegkit | 0.2.0 |
| MNE | 1.11.0 |
| NetworkX | 3.5 and 3.6.1 |
| nitime | 0.12.1 |
| NumPy | 1.17.5, 1.26.4, 2.4.6 and 2.5.5 |
| pyRiemann | 0.12 |
| python-picard | 0.8.2 |
| PyWavelets | 1.8.0 and 1.9.0 |
| scikit-image | 0.26.0 |
| scikit-learn | 0.21.3, 1.8.0 and 1.9.1 |
| SciPy | 1.3.3, 1.17.1 and 1.18.1 |
| spherecluster | 0.1.7 |
| YASA | 0.6.5 |
