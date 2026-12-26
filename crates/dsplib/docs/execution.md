# Limit parallel work

`with_stage_limit` caps the worker count for one closure. To limit the
default pool across the process, call `set_worker_ceiling` before the
first parallel operation. Executors with their own pools have separate limits.

```rust
use dsplib::{DspError, StageLimit, map_parallel, with_stage_limit};

fn main() -> Result<(), DspError> {
    let samples = [-3.0_f64, 2.0, -1.0];
    let magnitudes = with_stage_limit(&StageLimit::new(2), || {
        map_parallel(&samples, |x| Ok::<_, DspError>(x.abs()))
    })?;
    assert_eq!(magnitudes, [3.0, 2.0, 1.0]);
    Ok(())
}
```
