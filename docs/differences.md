# Differences from reference packages

See the [reference versions](methods.md#reference-versions) and [test tolerances](validation.md).

## Resampling

MNE rounds the padded output length and the trim separately. For Fourier resampling,
dsplib pads to preserve the ratio of the two sampling rates. The difference can shift sample times.

The [padding test](../crates/dsplib-multirate/src/resample/whole.rs) uses 5,000 samples
of a 30 Hz sine wave. The rate drops from 500 Hz to 200 Hz.
The test uses a rectangular window and reflected ends.

| Padding | Largest error relative to amplitude in MNE 1.11.0 | In dsplib |
| --- | --- | --- |
| Automatic | 52.1% | 0.27% |
| 125 samples at each end | 0.27% | 0.27% |

With 125 samples of padding, the error in the middle 200 samples is about 0.019%.

For a custom Fourier window, supply one weight per padded frequency bin or a function
of signed frequency in cycles per sample. MNE passes the full frequency array to the
function. The [dsplib comparison](../crates/dsplib-multirate/tests/resample_fft_vs_mne.rs)
uses one frequency per call.

For polyphase resampling, MNE derives the factors from the input and output lengths.
dsplib derives them from the sampling rates. Rounding the output length can make the ratios differ.

## Filtering and trend removal

| Method | Effect on results |
| --- | --- |
| Robust detrending | dsplib and NoiseTools estimate residual deviation per channel. meegkit pools channels. |
| Centered moving average | Edge values and fractional window widths can differ from meegkit. |
| Rank filter | dsplib includes only samples in the mask. SciPy also uses unmarked samples for intermediate ranks. |
| Gustafsson initialization | dsplib solves for states on second-order sections. SciPy uses transfer coefficients. Rounding can differ. |
| Transfer function to second-order sections | dsplib preserves a leading zero in the numerator as a one-sample delay. SciPy drops the zero. |
| Direct filtering | With a scalar denominator, the summation order can differ from SciPy's. Long numerators can give different rounding. |
| Initial state for a constant input | dsplib uses a recurrence. SciPy solves a linear system. The last bits can differ. |
| Equiripple filter | dsplib searches without a fixed grid. The test permits a difference from SciPy of 0.1% of the largest tap. |
| Least-squares filter | dsplib requires explicit band edges and selects the minimum-norm solution. FieldTrip can select edges automatically. |
| Minimum phase | dsplib follows SciPy. FieldTrip can produce different taps with the same magnitude response. |
| Ringing length | The default search stops at 100,000 samples, as in MNE. dsplib also accepts a custom limit. |

## Spectra and statistical models

| Method | Effect on results |
| --- | --- |
| Peak detection | When equal peaks violate the minimum distance, SciPy's choice can depend on the processor. dsplib uses a fixed order that can differ from sample order. |
| FastICA | dsplib uses eigendecomposition for whitening by default. scikit-learn defaults to singular value decomposition. |
| Infomax | Nonfinite weights or changes trigger a restart. The result counts completed passes even when a small change ends the fit. |
| Extended Picard | For a custom density, dsplib updates the starting loss when component signs change. [Adding a constant](../crates/dsplib-decomposition/tests/ica_custom_density.rs) leaves the first step unchanged. |
| Nonnegative matrix factorization | dsplib defaults to seed zero. scikit-learn draws from the current random state. |
| Nonlinear least squares | For sparse fits, `Auto` tightens the LSMR tolerances when the fit needs more precision or loss weights increase the residual norm. Select `Lsmr` to use `atol` and `btol` directly. |
| Degree-corrected block model | For `k` requested blocks, dsplib starts with `min(8 * k, node_count)` and merges blocks. Karrer and Newman start with `k`. |

### Input formats

- [Sparse factorization](../crates/dsplib-decomposition/tests/nmf_csr_vs_sklearn.rs)
  takes compressed sparse rows. Column indices must increase strictly within each row.
  The fitted factors are dense.
- [Sparse least squares](../crates/dsplib-stats/docs/least-squares.md#sparse-jacobians)
  takes row offsets and strictly increasing column indices for each row.
  A custom loss returns the value and two derivatives for one residual at a time.
- [Custom Picard densities](../crates/dsplib-decomposition/tests/ica_custom_density.rs)
  supply the negative log density, score and score derivative for each sample.

## Input checks

| Method | Requirement |
| --- | --- |
| Independent component analysis | Without whitening, the component count must equal the channel count. For eigenvalue whitening, retain only positive eigenvalues. |
| Infomax | Each block needs at least two samples. A restart must leave room to reduce the learning rate. |
| Band power and spectral fitting | Frequency bins must increase at equal intervals. |
| Lomb-Scargle periodogram | Weights must be finite and nonnegative. At least one weight must be positive. |
| Peak detection and width | Distance and relative height must be finite. Supplied prominences must be nonnegative. |
| Polyphase padding | Smooth, linear, reflected and antireflected padding need at least two samples. |
| Windowed-sinc band design | Stop edges must stay outside the opposite passband edge. Hann, Hamming and Blackman windows need positive transition widths. |
| Roots to coefficients | Each root must be finite. Each complex root needs its conjugate. SciPy can drop an imaginary coefficient when the real parts differ. |
| Blocked correlation | Each row must contain finite values and have nonzero variance. NumPy and SciPy return NaN for constant rows. |

## Boundary cases

| Input | Reference | dsplib |
| --- | --- | --- |
| Bessel prototype of order 85 through 135 | SciPy 1.17.1 raises an error. | The [prototype tests](../crates/dsplib-filter/src/bessel.rs) check stability and all three normalizations. |
| Garrote thresholding of zero at a zero threshold | PyWavelets returns NaN. | The result is zero. |
| Wavelet packet reconstruction with an odd axis length | PyWavelets can raise an error when trimming a node. | Each node returns to its original size. |

## Gaps and memory

A shared gap splits the multichannel Welch estimate into runs. If gap positions
differ by channel, a missing sample gives that channel a NaN spectrum.
A run shorter than one segment needs more samples than the overlap.
For longer runs, only complete segments contribute.

Fourier resampling needs the whole channel in memory.
An infinite impulse response filter needs the full segment for backward-first
filtering, averaging both orders, detrending or Gustafsson initialization.
With positive padding, wrapping or using the channel mean, median or extrema
also requires the full segment.

Incremental filtering rejects padding that needs the full channel.
Disk storage for recursive filters works on Windows and on Linux file systems
with `O_TMPFILE`.
