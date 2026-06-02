//! Simulate fractional Brownian motion at a range of Hurst exponents and
//! recover each from the moment-scaling estimator.
//!
//! ```text
//! cargo run --release --example estimate_hurst
//! ```

use hurst::estimator::{estimate_hurst, log_spaced_lags};
use hurst::fbm::fbm_path;

fn main() {
    let n = 4_096;
    let lags = log_spaced_lags(n / 8, 14);

    println!("H_true   H_hat    abs_err");
    println!("-------  -------  -------");
    for (i, h_true) in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        .into_iter()
        .enumerate()
    {
        let path = fbm_path(n, 1.0, h_true, 1000 + i as u64).unwrap();
        let h_hat = estimate_hurst(&path, &lags).unwrap();
        println!("{h_true:.3}    {h_hat:.3}    {:.3}", (h_hat - h_true).abs());
    }
}
