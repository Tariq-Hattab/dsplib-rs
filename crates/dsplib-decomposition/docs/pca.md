# Extract a common signal with PCA

Principal component analysis (PCA) takes one row per channel and returns one
row per retained component. Here the second channel is twice the first. A
single component captures all their variation.

```rust
use dsplib_decomposition::{DspError, PcaRequest, PcaScaling, Planar, pca, plan_pca};
use std::mem::size_of_val;
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), DspError> {
    let samples = [1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0];
    let input = Planar::new(&samples, 2)?;
    let request = PcaRequest {
        channels: input.channels(),
        frames: input.frames(),
        components: 1,
        scaling: PcaScaling::Scores,
        max_channels: 2,
        max_frames: 4,
        max_components: 1,
        max_block_bytes: size_of_val(&samples) as u64,
    };
    let cancel = AtomicBool::new(false);
    let plan = plan_pca(&request, &cancel)?;
    let fit = pca(input, &plan, &cancel)?;
    assert_eq!(fit.means(), &[2.5, 5.0]);
    assert_eq!(fit.scores().channels(), 1);
    assert!((fit.eigenvalues()[0] - 25.0 / 3.0).abs() < 1e-10);
    Ok(())
}
```

The two sample variances sum to `25 / 3`, the leading eigenvalue.
`max_block_bytes` limits each checked array individually. Set the shape
limits to bound the fit's workspace. To keep the axes fixed across blocks,
save `fit.into_model()` and use `plan_pca_transform` and `transform_pca`
for later samples in the same channel order.

## Fit a table of samples

Use `FittedPca` when each row holds the features of one observation.
The table below has the same values as the planar example. Its four rows
are consecutive pairs of channel readings.

```rust
use dsplib_decomposition::{DspError, FittedPca, PcaComponents, PcaOptions};

fn main() -> Result<(), DspError> {
    let table = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0];
    let options = PcaOptions {
        n_components: PcaComponents::Count(1),
        ..PcaOptions::default()
    };
    let fit = FittedPca::fit(&table, 4, 2, &options)?;
    let scores = fit.transform(&table)?;
    assert_eq!(scores.len(), 4);
    let restored = fit.inverse_transform(&scores)?;
    for (value, original) in restored.iter().zip(table) {
        assert!((value - original).abs() < 1e-10);
    }
    Ok(())
}
```

Each output row has one score per retained component. The inverse adds
the fitted feature means back. Here the reconstruction is exact up to
rounding. In general, dropping a component loses its variation.

For a table that arrives in batches, call `IncrementalPca::partial_fit`
on each batch. The axes can change after each call. To compare scores
across batches, transform them all with the final `model()`.
