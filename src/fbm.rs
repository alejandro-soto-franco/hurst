//! Fractional Brownian motion and the fractional Ornstein-Uhlenbeck process.
//!
//! Fractional Brownian motion `B^H` is the centred Gaussian process with
//! covariance `E[B^H_s B^H_t] = 1/2 (|s|^{2H} + |t|^{2H} - |s-t|^{2H})`. Its
//! increments (fractional Gaussian noise, fGn) are stationary with
//! autocovariance
//!
//! ```text
//! γ(k) = 1/2 (|k+1|^{2H} - 2|k|^{2H} + |k-1|^{2H}).
//! ```
//!
//! We generate an exact path on a uniform grid by Cholesky-factorising the
//! `n × n` fGn covariance matrix and applying it to i.i.d. standard normals.
//! This is `O(n^2)` memory / `O(n^3)` time, which is the right tool for the
//! moderate `n` used in estimator validation; Davies-Harte (FFT) is the
//! planned drop-in for long paths.

use nalgebra::{Cholesky, DMatrix, DVector};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

use crate::error::HurstError;

/// Autocovariance `γ(k)` of unit-variance fractional Gaussian noise.
pub fn fgn_autocovariance(k: i64, hurst: f64) -> f64 {
    let h2 = 2.0 * hurst;
    let kf = k.unsigned_abs() as f64;
    0.5 * ((kf + 1.0).powf(h2) - 2.0 * kf.powf(h2) + (kf - 1.0).abs().powf(h2))
}

/// The `n × n` fGn covariance (Toeplitz) matrix for a given Hurst exponent.
pub fn fgn_covariance(n: usize, hurst: f64) -> DMatrix<f64> {
    DMatrix::from_fn(n, n, |i, j| fgn_autocovariance(i as i64 - j as i64, hurst))
}

/// Sample one fractional-Brownian-motion path on the grid `t_i = i·dt`,
/// `i = 0..=n`, returning `n + 1` points starting at `B^H_0 = 0`.
///
/// `hurst` must lie in `(0, 1)`.
pub fn fbm_path(n: usize, dt: f64, hurst: f64, seed: u64) -> Result<Vec<f64>, HurstError> {
    if !(0.0 < hurst && hurst < 1.0) {
        return Err(HurstError::InvalidHurst(hurst));
    }
    let increments = fgn_increments(n, dt, hurst, seed)?;
    let mut path = Vec::with_capacity(n + 1);
    let mut acc = 0.0;
    path.push(0.0);
    for x in increments {
        acc += x;
        path.push(acc);
    }
    Ok(path)
}

/// Sample `n` stationary fGn increments over steps of size `dt`.
///
/// The increment variance scales as `dt^{2H}`, so the cumulative sum is a
/// fractional Brownian motion with the correct self-similarity.
pub fn fgn_increments(n: usize, dt: f64, hurst: f64, seed: u64) -> Result<Vec<f64>, HurstError> {
    if !(0.0 < hurst && hurst < 1.0) {
        return Err(HurstError::InvalidHurst(hurst));
    }
    let cov = fgn_covariance(n, hurst);
    let chol = Cholesky::new(cov).ok_or(HurstError::NotPositiveDefinite)?;
    let l = chol.l();

    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).expect("unit normal is valid");
    let z = DVector::from_fn(n, |_, _| normal.sample(&mut rng));

    let scale = dt.powf(hurst);
    let path = (l * z) * scale;
    Ok(path.iter().copied().collect())
}

/// Sample a fractional Ornstein-Uhlenbeck path,
/// `dY_t = κ(θ − Y_t) dt + ν dB^H_t`, by Euler stepping against an exact fBm
/// driver. Used as the log-volatility process; `exp(Y)` is then a positive
/// rough volatility.
pub fn fou_path(
    n: usize,
    dt: f64,
    hurst: f64,
    kappa: f64,
    theta: f64,
    nu: f64,
    y0: f64,
    seed: u64,
) -> Result<Vec<f64>, HurstError> {
    let dincrements = fgn_increments(n, dt, hurst, seed)?;
    let mut y = Vec::with_capacity(n + 1);
    let mut cur = y0;
    y.push(cur);
    for dbh in dincrements {
        cur += kappa * (theta - cur) * dt + nu * dbh;
        y.push(cur);
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fgn_covariance_is_positive_definite() {
        // The defining analytic property that makes the Cholesky generator valid.
        for &h in &[0.1, 0.3, 0.5, 0.7, 0.9] {
            let cov = fgn_covariance(64, h);
            assert!(
                Cholesky::new(cov).is_some(),
                "fGn covariance not PD at H={h}"
            );
        }
    }

    #[test]
    fn fbm_starts_at_zero_and_has_right_length() {
        let path = fbm_path(100, 0.01, 0.3, 7).unwrap();
        assert_eq!(path.len(), 101);
        assert_eq!(path[0], 0.0);
    }

    #[test]
    fn increment_variance_scales_self_similarly() {
        // Var of an fBm increment over a unit step is 1 (unit-variance fGn).
        // Average the squared increments of a long path as a Monte Carlo check.
        let h = 0.4;
        let n = 1_024;
        let inc = fgn_increments(n, 1.0, h, 42).unwrap();
        let var: f64 = inc.iter().map(|x| x * x).sum::<f64>() / n as f64;
        assert!((var - 1.0).abs() < 0.1, "increment variance {var} != 1");
    }

    #[test]
    fn invalid_hurst_is_rejected() {
        assert_eq!(
            fbm_path(10, 1.0, 0.0, 0),
            Err(HurstError::InvalidHurst(0.0))
        );
        assert_eq!(
            fbm_path(10, 1.0, 1.0, 0),
            Err(HurstError::InvalidHurst(1.0))
        );
    }
}
