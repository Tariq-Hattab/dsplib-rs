# Adding a method

1. Choose a reference implementation and record its version. Document input
   shapes, units, boundary conditions and errors in rustdoc.
2. Put the generator in the crate's `scripts/` directory.
   Use [reference_json.py](../scripts/references/reference_json.py) for bundled
   JSON in `tests/data/` and [reference_arrays.py](../scripts/references/reference_arrays.py)
   for the recording dataset.
3. Record bundled files in the [data lock](../crates/dsplib/tests/data/data-lock.json).
   Check the paths and digests with `cargo test --locked -p dsplib --test data_lock`.
4. Compare the public result with the reference in the crate's `tests/` directory.
   Put tests that span crates in [dsplib](../crates/dsplib/tests).
   Include boundary cases and invalid inputs. Explain the error metric and tolerance.
5. Add the method and reference to the [methods guide](methods.md).
   Document [numerical differences](differences.md) that affect callers.

## Third-party code

dsplib accepts ports under GPL-3.0-or-later, AGPL-3.0, MIT, Apache-2.0 or BSD terms.
Keep upstream copyright notices and SPDX license identifiers. For a port
that covers part of a file, use [REUSE snippet tags](https://reuse.software/spec-3.3/).
For data without a header, use the nearest `REUSE.toml`.

Record the source, affected files and changes in the
[workspace notices](../NOTICES/THIRD-PARTY-NOTICES.txt) and the crate's notices.
Use `Files, ported` for ports and `Files, reproduced` for independent implementations.
List extra terms for specific files under `Port license`.

Keep license texts in `LICENSES/` and upstream notices in `NOTICES/` at both
levels. Include the applicable licenses in the crate's `Cargo.toml`.
Run the [package and REUSE checks](testing.md#checks).

Keep native dependencies optional. General NVIDIA GPU kernels use `cuda`.
