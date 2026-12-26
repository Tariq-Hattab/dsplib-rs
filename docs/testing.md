# Testing

## Bundled tests

Install the [Infomap build tools](building.md#native-solvers), then run
the suite from the workspace root.

```sh
python scripts/run_bundled_tests.py
```

Use `-p dsplib-filter` to run one crate. Repeat `-p` to select several.
The runner enables Infomap for `dsplib` and `dsplib-graph-cluster`.
Without `DSPLIB_TEST_DATA`, it skips the
[`recording_` tests](#test-dataset). A plain `cargo test --workspace` includes
them and needs the dataset. To run one comparison, see
[numerical validation](validation.md#repeat-a-comparison).

## Run the examples

Run all [crate examples](methods.md) or select [graph clustering](../crates/dsplib/docs/graph-cluster.md)
with or without Infomap.

```sh
cargo test --locked --workspace --doc
cargo test --locked -p dsplib --doc graph_cluster
cargo test --locked -p dsplib --doc --features infomap graph_cluster
```

## Regenerate reference values

The Rust tests read saved values. To regenerate a file, look up its
`path` in the [data lock](../crates/dsplib/tests/data/data-lock.json).
Use the versions in `toolboxes`. The script named in `generator` lists
its inputs and any required MATLAB toolboxes.

For example, in a fresh Python 3.11 environment, replace the
Savitzky-Golay reference and compare the Rust output with it.

```sh
python -m pip install numpy==1.26.4 scipy==1.17.1
python crates/dsplib-filter/scripts/make_reference_savgol.py
cargo test --locked -p dsplib-filter --test savgol_vs_scipy
```

Use separate environments when versions differ. The spherecluster comparison
uses Python 3.7 and NumPy 1.17.5. The Thomson F test uses NumPy 2.5.5, which
requires Python 3.12 or later.

Use PyWavelets 1.9.0 for `spectrum_reference.json` and
`complex_window_and_wavelet_spectra_reference.json`. The wheel reports
`pywt.__version__` as 1.8.0. Check the installed package with
`python -m pip show PyWavelets`. Version 1.8.0 lacks the `precision`
argument to `cwt`.

For `eegmmidb_signals.json` and `mean_riemann_reference_pyriemann.json`,
download `S001R04.edf` from the `source.url` in the lock. Both scripts check
the recording's SHA-256. Pass `--recording S001R04.edf` and use `--output`
to name a new file. The Riemannian means use seven two-second blocks from
the first 16 channels.

## Test dataset

The `recording_` tests compare dsplib with FieldTrip, SciPy, NumPy, MNE and
wavelib on an EEG recording and a synthetic signal. The
[dsplib test data](https://huggingface.co/datasets/Tariq-Hattab/dsplib-test-data)
keeps the inputs in `signals/` and groups the results by Rust module and
test case, such as `filter/iir/forward_backward/` and `decomposition/pca/`.

```sh
python scripts/download_test_data.py Tariq-Hattab/dsplib-test-data test-data --revision v0.1.0
```

The downloader creates `test-data/`, checks file names, sizes and SHA-256
digests and saves `checksums.json`. Set `DSPLIB_TEST_DATA` to the absolute
path of that directory before running the [test suite](#bundled-tests).

CI caches the data by repository and revision. Set `DSPLIB_TEST_DATA_REPOSITORY`
to `Tariq-Hattab/dsplib-test-data` and `DSPLIB_TEST_DATA_REVISION` to a tag or
commit. CI skips the recording tests if either variable is unset.

To regenerate the signals and results, use [verify.ps1](../scripts/verify.ps1).
It writes the generator output to `references/` and groups the test files
under `dataset/` in the run directory. It requires
clang, MATLAB with Signal Processing Toolbox, FieldTrip, wavelib and
the [Nihon Kohden recording](https://huggingface.co/datasets/Tariq-Hattab/neurophysiology-test-data/blob/main/nihon_kohden/common_case/DA00100E.EDF)
from [mne-testing-data](https://github.com/mne-tools/mne-testing-data/blob/33ef2a6f6345a1adf8764f8f63725f0ed9e4bb92/NihonKohden/DA00100E.EDF).
The script lists the source revisions. Use `-CheckInputsOnly` to verify
inputs before generating the dataset.

For that script and [preprocessing](../crates/dsplib/scripts/make_reference_preproc.py),
use Python 3.11 or 3.12 and run
`python -m pip install -r scripts/references/requirements.txt`.
Pass the Python executable to `verify.ps1` with `-Python`.

## GPU tests

Install the [GPU build tools](building.md#gpu-and-storage) and configure
the [test dataset](#test-dataset). Set `DSPLIB_ANALYSIS_SCRATCH` to a writable
local folder for Arrow files. The storage tests leave their files there.

Set `DSPLIB_CUDA_UUID` and `DSPLIB_OPENCL_UUID` to the device UUIDs for the
wavelet tests. On NVIDIA cards, `nvidia-smi -L` lists the UUIDs. For OpenCL,
use the 16 bytes from `dsplib::opencl_devices` as 32 hexadecimal digits.
The correlation tests use CUDA device 0. Run each test program with one test thread.

```sh
cargo test --locked -p dsplib -p dsplib-stats --features dsplib/cuda,dsplib/opencl,dsplib/arrow --test recording_time_frequency_storage --test recording_time_frequency_vs_scipy_wavelib --test blocks_vs_numpy --test ranks_vs_scipy -- --nocapture --test-threads=1
```

The wavelet tests compare both components of the complex coefficients with
the recording reference in 90 cases per backend. Each component must agree
within `2e-10 * (1 + abs(reference))`. The storage tests check recovery after
cancellation and a disk limit. The CUDA tests compare blocked correlations
and ranks with NumPy and SciPy.

## Checks

The pre-commit hook and [CI](../.github/workflows/validate.yml) select
checks from the [changed files](../.github/scripts/changes.py).
For a partial commit the hook prints the path of the staged copy it keeps.
Pushing another commit to a pull request cancels its previous CI run.
CI records the Git tree it tests on each pull request to `main`. After a merge,
CI reuses the latest run only if it passed and its tree matches the merged files.
If the run failed or the record is missing, CI checks the push.
The first push and manual runs check the whole workspace.

The hook saves successful checks in `dsplib-checks.sqlite3` under the Git
directory. A retry reuses a result when the command, tools and staged inputs
match. Rust checks include the selected crates and their dependencies.
The hook always checks identity settings, whitespace and secrets. Cargo
checks dependency metadata and advisories whenever the change requires them.

CI checks formatting, prose and secrets first. Clippy and dependency checks
run next. Once they pass, CI runs the selected tests, documentation builds
and benchmarks in separate jobs. Each platform runs the graph, signal
processing, statistics and workspace API tests in separate groups.

Use **Re-run failed jobs** in GitHub Actions to retry a run. A failed job
starts from its first step. It can restore its Cargo build from the failed
attempt. Successful jobs keep their results for that run.

| Change | Checks |
| --- | --- |
| Markdown | Prose, spelling and links |
| Rust comments | Formatting, prose and spelling |
| Rust documentation and embedded guides | Rustdoc and doctests for the crate |
| Rust code | Clippy, Rustdoc and tests for the crate and its dependents |
| Integration tests | Clippy and tests for the crate |
| Benchmarks | Clippy and the affected benchmarks |
| Scripts and workflows | Language-specific checks and the Python suite for Python edits |
| Dependencies | Cargo Deny, licenses and affected Rust checks |
| Crate versions | Cargo lockfile, workspace dependencies and [release metadata](releases.md) |
| New or removed files and license changes | REUSE and package contents |

CI runs Rust tests on Linux, Windows and macOS. Disk storage for IIR filters
requires Linux or Windows. The native comparisons cover Infomap, libleidenalg,
MINPACK and ARPACK. Pull requests run each selected benchmark once.
Pushes to `main` and manual runs collect Criterion timings.

CI builds and links the [GPU tests](#gpu-tests) on Linux when GPU code or
its dependencies change. The hook runs them locally when a device UUID is set.
To run them on hardware through GitHub Actions, start
[GPU tests](../.github/workflows/gpu.yml) on `main`. The self-hosted runner
needs the `dsplib-gpu` label, CUDA, OpenCL and the test dataset.

### Tools

The [Git hooks](../CONTRIBUTING.md#development) require Python 3.11 or newer.
They try the virtual environment in `.deps/checks` first, then `python3`,
`python` and `py` on `PATH`. The pre-commit hook also looks for the tools
below in that environment. Install
[Gitleaks 8.30.1](https://github.com/gitleaks/gitleaks/releases/tag/v8.30.1)
on `PATH`.

| Files | Tools |
| --- | --- |
| Python | Ruff 0.15.0 |
| C, C++ and CUDA | clang-format 21.1.7 |
| Shell hooks | ShellCheck and shfmt 3.12.0 |
| PowerShell | PSScriptAnalyzer 1.25.0 |
| GitHub Actions | actionlint 1.7.12 |
| Dependencies | `cargo install cargo-deny --locked --version 0.20.2` |

Install the REUSE tool with `python -m pip install "reuse[charset-normalizer]==6.3.0"`.
Run it in a Git checkout or a clean source tree. Without Git, REUSE also sees
local build outputs and other files that Git would ignore.

```sh
gitleaks git --log-opts="--all --full-history" --redact --no-banner
cargo fmt --all --check
cargo clippy --locked --workspace --features dsplib/infomap --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps --features dsplib/infomap
python .github/scripts/prose_lint.py full
python .github/scripts/prose_lint.py links
ruff check scripts crates .github/scripts
ruff format --check scripts crates .github/scripts
reuse lint
for crate in crates/*/; do reuse --root "$crate" lint || exit 1; done
python .github/scripts/check_package_licenses.py
shfmt -d -i 2 .github/hooks/*
shellcheck .github/hooks/*
git ls-files -z '*.c' '*.cpp' '*.cu' | xargs -0 clang-format --dry-run --Werror
```

The prose script downloads missing versions of Vale, typos and lychee
into `.deps`. The link check runs offline. For PowerShell, CI compares
the scripts with the output of PSScriptAnalyzer's `Invoke-Formatter`.
