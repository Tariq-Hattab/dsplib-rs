# Contributing to dsplib

Keep algorithms independent of recording formats and data sources.
For each [new method](docs/adding-a-method.md), compare the public result
with a named reference implementation.

## Development

The [workspace toolchain](rust-toolchain.toml) pins Rust, rustfmt and Clippy
for local checks and CI. The crates support Rust 1.95 or newer.
See [Building](docs/building.md) for native libraries and
[Testing](docs/testing.md#checks) for the checks and their prerequisites.

Enable the [Git hooks](.github/hooks) with `git config --local core.hooksPath .github/hooks`.

## Commits

Follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/).
For a change to one crate, use its short name as the scope, as in
`fix(filter): keep the last sample`.

The [release workflow](docs/releases.md) includes `fix`, `feat` and `perf` changes
in the changelog. For a breaking change, include migration instructions in
the `BREAKING CHANGE` footer.

## License

dsplib uses [AGPL-3.0-or-later](LICENSES/AGPL-3.0-or-later.txt) and follows
[REUSE 3.3](https://reuse.software/spec-3.3/).
Preserve upstream licenses and credits when [porting code](docs/adding-a-method.md#third-party-code).
