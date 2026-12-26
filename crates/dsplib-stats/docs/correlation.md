# Find correlated pairs

`CpuCorrelation` selects pairs of rows that meet a correlation threshold.
`UnitRows` centers each row and scales it to unit length.

- `Pearson` measures the linear relationship between the values.
- `Spearman` measures the linear relationship between their ranks.

Here the second row is the cube of the first. The ranks match exactly,
so Spearman gives 1. Pearson gives about 0.94, below the 0.99 threshold.

```rust
use dsplib_stats::{
    BlockCorrelation, CorrelationMethod, CpuCorrelation, DspError, EdgeRule, UnitRows,
};

fn main() -> Result<(), DspError> {
    let values = [
        -2.0, -1.0, 0.0, 1.0, 2.0, // First row.
        -8.0, -1.0, 0.0, 1.0, 8.0, // Its cube.
        1.0, -1.0, 0.0, -1.0, 1.0, // Unrelated to both.
    ];
    let mut engine = CpuCorrelation::default();

    let ranked = UnitRows::new(&values, 5, CorrelationMethod::Spearman)?;
    let edges = engine.edges(&ranked.rows(), EdgeRule::AtLeast(0.99))?;
    assert_eq!(edges.offsets, [0, 1, 2, 2]);
    assert_eq!(edges.columns, [1, 0]);
    assert!(edges.values.iter().all(|r| (r - 1.0).abs() < 1e-6));

    let linear = UnitRows::new(&values, 5, CorrelationMethod::Pearson)?;
    let edges = engine.edges(&linear.rows(), EdgeRule::AtLeast(0.99))?;
    assert!(edges.columns.is_empty());
    Ok(())
}
```

Row `i` spans entries `offsets[i]..offsets[i + 1]` in both `columns` and
`values`. Each row excludes itself. The last row has an empty range.
The first two rows report the same pair in opposite directions.
In `dsplib-graph-cluster`, `UndirectedGraph::from_csr` needs both entries.
For an edge list, pass the pair once to `UndirectedGraph::from_edges`
to avoid doubling its weight.

With the `cuda` feature, `CudaCorrelation` takes the same rows.
Use `CorrelationRows` for frame weights or rows that are already centered.

## Account for a shared signal

Two channels can move together when both contain a third signal. To
measure the correlation left after a linear adjustment for the other
channels, compute a partial correlation. This takes a full covariance
matrix. A list of pairs above a threshold loses information needed for
the adjustment.

Here the first two channels share the third. Their Pearson correlation
is 0.5. Their partial correlation is zero.

```rust
use dsplib_stats::{
    CovarianceEstimator, CovarianceEstimatorOptions, DspError, Planar,
    covariances, partial_correlation, precision_matrix,
};

fn main() -> Result<(), DspError> {
    let samples = [
        2.0, 0.0, 0.0, -2.0,
        2.0, 0.0, -2.0, 0.0,
        1.0, 1.0, -1.0, -1.0,
    ];
    let data = Planar::new(&samples, 3)?;
    let options = CovarianceEstimatorOptions::default();
    let pairs = covariances(data, CovarianceEstimator::Corr, &options)?;
    let precision = precision_matrix(&pairs, 3)?;
    let partial = partial_correlation(&precision, 3)?;
    assert!((pairs[1] - 0.5).abs() < 1e-12);
    assert!(partial[1].abs() < 1e-12);
    Ok(())
}
```

Each matrix stores entry `(i, j)` at `i * 3 + j`. The precision matrix
requires a positive definite input. Duplicate channels make the sample
matrix singular. Remove duplicates or consider a shrinkage estimator
such as `CovarianceEstimator::Lwf` when samples are scarce.
