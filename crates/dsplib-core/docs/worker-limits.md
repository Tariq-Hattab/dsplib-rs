# Limit workers for one operation

Use `with_stage_limit` to limit the number of workers a parallel operation can
use. This example squares each sample with at most two workers. `map_parallel`
keeps the input order.

```rust
use dsplib_core::{DspError, StageLimit, map_parallel, with_stage_limit};

fn main() -> Result<(), DspError> {
    let levels = [2.0, -3.0, 1.0];
    let powers = with_stage_limit(&StageLimit::new(2), || {
        map_parallel(&levels, |&x| Ok::<_, DspError>(x * x))
    })?;
    assert_eq!(powers, [4.0, 9.0, 1.0]);
    Ok(())
}
```

The stage limit ends when the closure returns. For a process-wide limit,
call `set_worker_ceiling` once before starting parallel work. A later
attempt to set the ceiling returns the value already in force.
