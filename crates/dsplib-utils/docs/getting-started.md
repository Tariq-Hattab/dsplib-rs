# Get started with dsplib-utils

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-utils = { path = "../dsplib-rs/crates/dsplib-utils" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Solve a linear system

Use Cholesky factorization for a symmetric positive definite matrix.
Store the matrix one row at a time. Here the equations are
`4x + 2y = 8` and `2x + 5y = 12`.

```rust
use dsplib_utils::DspError;
use dsplib_utils::linalg::{cholesky, cholesky_solve};

fn main() -> Result<(), DspError> {
    let matrix = [4.0, 2.0, 2.0, 5.0];
    let mut factor = [0.0; 4];
    cholesky(&matrix, &mut factor, 2)?;
    let mut rhs = [8.0, 12.0];
    cholesky_solve(&factor, &mut rhs, 2);
    assert_eq!(rhs, [1.0, 2.0]);
    println!("x = {}, y = {}", rhs[0], rhs[1]);
    Ok(())
}
```

The solution replaces the right-hand side. Reuse the factor to solve
the same system with a different right-hand side.
