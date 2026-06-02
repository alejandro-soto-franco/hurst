//! Hurst-exponent estimation by moment scaling.
//!
//! For a self-similar process with stationary increments, the `q`-th absolute
//! moment of an increment over a lag `Δ` grows like a power law,
//!
//! ```text
//! m(q, Δ) = E |X_{t+Δ} − X_t|^q  ∝  Δ^{qH}.
//! ```
//!
//! Regressing `log m(q, Δ)` on `log Δ` gives a slope `qH`, hence `H`. This is
//! the estimator behind the Gatheral-Jaisson-Rosenbaum "volatility is rough"
//! analysis. The `q = 2` case (the quadratic variation scaling) is the default;
//! averaging the per-`q` estimates of `H` over several `q` is more robust.
//!
//! Caveat (Cont-Das 2022): a measured `H` is sensitive to the sampling
//! frequency and to microstructure noise, so a roughness reading should be
//! checked across a range of lags rather than read off a single scale.

use crate::error::HurstError;

/// `m(q, Δ)`: the mean `q`-th absolute moment of increments at lag `lag`.
pub fn moment(series: &[f64], lag: usize, q: f64) -> f64 {
    let n = series.len();
    if lag == 0 || lag >= n {
        return 0.0;
    }
    let count = n - lag;
    let s: f64 = (0..count)
        .map(|i| (series[i + lag] - series[i]).abs().powf(q))
        .sum();
    s / count as f64
}

/// Estimate the Hurst exponent of `series` from the `q`-th moment scaling over
/// the given `lags`, by ordinary least squares of `log m(q, Δ)` on `log Δ`.
///
/// Needs at least two lags. Returns the slope divided by `q`.
pub fn estimate_hurst_q(series: &[f64], lags: &[usize], q: f64) -> Result<f64, HurstError> {
    if lags.len() < 2 {
        return Err(HurstError::TooFewSamples {
            got: lags.len(),
            need: 2,
        });
    }
    let xs: Vec<f64> = lags.iter().map(|&l| (l as f64).ln()).collect();
    let ys: Vec<f64> = lags
        .iter()
        .map(|&l| moment(series, l, q).max(f64::MIN_POSITIVE).ln())
        .collect();
    let slope = ols_slope(&xs, &ys);
    Ok(slope / q)
}

/// Estimate the Hurst exponent by averaging the per-`q` estimates over a small
/// spread of moment orders (default `q ∈ {0.5, 1, 1.5, 2, 3}`), which is less
/// sensitive to heavy tails than any single `q`.
pub fn estimate_hurst(series: &[f64], lags: &[usize]) -> Result<f64, HurstError> {
    let qs = [0.5, 1.0, 1.5, 2.0, 3.0];
    let mut acc = 0.0;
    for &q in &qs {
        acc += estimate_hurst_q(series, lags, q)?;
    }
    Ok(acc / qs.len() as f64)
}

/// A geometric spread of lags `base · r^k` within `[1, max_lag]`, deduplicated.
/// Convenient default input to the estimators.
pub fn log_spaced_lags(max_lag: usize, count: usize) -> Vec<usize> {
    if max_lag < 1 || count == 0 {
        return vec![];
    }
    let mut out = Vec::with_capacity(count);
    let ln_max = (max_lag as f64).ln();
    for k in 0..count {
        let f = k as f64 / (count.max(2) - 1) as f64;
        let lag = (f * ln_max).exp().round() as usize;
        let lag = lag.clamp(1, max_lag);
        if out.last() != Some(&lag) {
            out.push(lag);
        }
    }
    out
}

fn ols_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in xs.iter().zip(ys) {
        num += (x - mean_x) * (y - mean_y);
        den += (x - mean_x) * (x - mean_x);
    }
    if den == 0.0 { 0.0 } else { num / den }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fbm::fbm_path;

    /// The estimator recovers a known Hurst exponent from simulated fBm.
    /// fBm Hurst estimation from a single path is noisy, so we average a few
    /// paths and keep the tolerance loose; the point is unbiased recovery across
    /// the interval. `n` is kept modest because the exact generator is an
    /// O(n^3) Cholesky (Davies-Harte FFT is the planned generator for long paths).
    #[test]
    fn recovers_known_hurst() {
        let n = 512;
        let paths_per_h = 4;
        let lags = log_spaced_lags(n / 8, 10);
        for (&h_true, seed0) in [0.3_f64, 0.5, 0.7].iter().zip((1u64..).step_by(10)) {
            let mut acc = 0.0;
            for s in 0..paths_per_h {
                let path = fbm_path(n, 1.0, h_true, seed0 + s).unwrap();
                acc += estimate_hurst(&path, &lags).unwrap();
            }
            let h_hat = acc / paths_per_h as f64;
            assert!(
                (h_hat - h_true).abs() < 0.12,
                "H_hat={h_hat:.3} vs H={h_true}"
            );
        }
    }

    #[test]
    fn too_few_lags_errors() {
        let series = [0.0, 1.0, 2.0];
        assert!(estimate_hurst(&series, &[1]).is_err());
    }

    #[test]
    fn log_spaced_lags_are_sorted_and_in_range() {
        let lags = log_spaced_lags(1000, 12);
        assert!(lags.len() >= 2);
        assert!(lags.windows(2).all(|w| w[0] < w[1]));
        assert!(*lags.last().unwrap() <= 1000);
        assert!(*lags.first().unwrap() >= 1);
    }
}
