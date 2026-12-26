# Releases

Each crate has its own version. [Release Please](https://github.com/googleapis/release-please)
groups all pending releases in one pull request and updates each crate's
changelog. The [index](../CHANGELOG.md) links to each crate's history.

## Version numbers

Release Please selects crates by the files a commit changes. The commit type
determines the version increment for each crate. Before 1.0, the
[release configuration](../.github/release-please-config.json) applies these rules.

| Change | Version after 0.8.0 |
| --- | --- |
| Bug fix, new feature or performance improvement | 0.8.1 |
| Breaking change | 0.9.0 |

For example, a fix in `crates/dsplib-filter` can take `dsplib-filter` from
`0.8.0` to `0.8.1` while `dsplib` stays at `0.8.0`. The pull request updates
the crate manifest, the [workspace dependency](../Cargo.toml), the lockfile
and the [release manifest](../.github/release-please-manifest.json).

## Release checks

[CI](testing.md#checks) starts [Release Please](../.github/workflows/release.yml)
on the current tip of `main`. If the merged files match a passing pull request
run, CI goes straight to Release Please. Otherwise, it checks the push first.
A version bump and changelog update run the metadata and text checks.
Any code in the same change gets its usual tests.

After the pull request merges, Release Please drafts a GitHub release for
each updated crate. The workflow attaches the Cargo package (`.crate`) and
its checksum (`.sha256`). It verifies both files before publishing the
releases. Tags include the crate name, as in `dsplib-filter-v0.8.1`.

Download the `.crate` file for a single crate. GitHub's source archives
contain the entire workspace.

## Publishing to crates.io

The release workflow creates GitHub releases. Publishing to crates.io is a
separate step. To check the first release of all crates, run
`cargo publish --workspace --locked --dry-run` from the workspace root.

For the first publication, start with `cargo publish --locked -p dsplib-core`.
Publish each crate after its dependencies appear on crates.io and publish
`dsplib` last. The [registry limits](https://crates.io/docs/rate-limits)
allow five new crates at once, then one every ten minutes. If a publish
stops, check which versions reached the registry before resuming.

For later releases, select the crates that changed. For example, run
`cargo publish --locked -p dsplib-filter` to publish just the filter crate.
