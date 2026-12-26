# dsplib-core changelog

## 0.4.0

### Added

- `WorkerPool::entered` lets a thread submit parallel work to a pool while the
  thread itself stays free to wait for input.
- `copy_block` and `copy_rows_into` copy channels in parallel and reuse the
  destination buffer when it has enough space.

## Before separate crate versions

### 2026-12-24 (dsplib 0.8.0)

#### Fixed

- All parallel operations respect the worker limit.
- `PlanarBuf::zeros` rejects buffers whose byte count exceeds the address limit.
- A copy job smaller than one sample can still copy a planar block. A zero sampling stride
  returns an error.
- Aligned reads check the returned block before allocating a trimmed copy.

### 2026-11-17 (dsplib 0.6.0)

#### Added

- `set_worker_ceiling` limits the number of workers across the process.
- `process_memory` reports peak memory use and page faults.

#### Performance

- Large recordings copy faster with streaming stores.

### 2026-11-07 (dsplib 0.5.0)

#### Added

- `WorkerPool` schedules work on one processor with a separate worker limit for each stage.

### 2026-09-08 (dsplib 0.1.0)

#### Added

- `SampleSource` reads long recordings one window at a time.
