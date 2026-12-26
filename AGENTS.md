# Working on dsplib

Keep recording formats, device conventions and project workflows in the calling project.
Pass samples, rates and method parameters to dsplib.

## Where code belongs

Each directory under `crates/` holds one crate. Group methods and tests by subject.
For example, `dsplib-spectrum` fits spectral peaks with the nonlinear
least-squares solver from `dsplib-stats`.

- `dsplib-core` defines sample layouts, streaming, errors and worker limits.
  It has no workspace dependencies.
- `dsplib-utils` holds shared numerical routines and depends only on
  `dsplib-core` within the workspace.
- Keep dependencies one way. For example, `dsplib-spectrum` can use
  `dsplib-time-frequency`. A transform must work without `dsplib-spectrum`.
- Expose the public API through `dsplib`. Its default build includes every crate.
  Check [feature combinations](docs/building.md#default-features) when changing exports.

## Numerical changes

Compare each method's public output with a named reference package and version.
Cover boundary cases and invalid inputs. Explain the error metric and tolerance.
If a comparison fails, check the inputs, defaults and rounding before changing the tolerance.

Follow [Adding a method](docs/adding-a-method.md) for generators and reference data.
For speed changes, benchmark the same inputs and settings before and after the change.
Repeat the [numerical comparison](docs/validation.md#repeat-a-comparison) on both versions.

## Ports and native libraries

dsplib uses AGPL-3.0-or-later. Port or link code under GPL-3.0-or-later,
AGPL-3.0, MIT, Apache-2.0 or BSD terms. Keep GPL-3.0-or-later headers on ports from
FieldTrip, clean_rawdata and libleidenalg. Follow the [porting rules](docs/adding-a-method.md#third-party-code)
for license terms and attribution. Record each port in `NOTICES/THIRD-PARTY-NOTICES.txt`
at the workspace root and in the crate.

Keep native libraries optional. For Linux-only libraries, check both the target and the feature.
When a build fetches C, C++ or CUDA sources, pin the version, verify the SHA-256
digest and check that each patch applies. Let callers enable NVIDIA kernels with
`cuda` and OpenCL kernels with `opencl`.

## Checks

Run the affected crate's tests first. Use `python scripts/run_bundled_tests.py`
for the workspace. The runner skips recording tests if `DSPLIB_TEST_DATA` is unset.
See [Testing](docs/testing.md) for GPU tests, recording data and package checks.

Write short, plain sentences. Run `python .github/scripts/prose_lint.py full`
and `python .github/scripts/prose_lint.py links` after editing documentation.
