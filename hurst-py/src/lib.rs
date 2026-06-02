//! Python bindings for `hurst`.
//!
//! A thin wrapper over the simulation and estimation entry points of the Rust
//! crate: fractional Brownian motion, the fOU log-volatility process, and the
//! moment-scaling Hurst estimator. Series come in and out as plain Python lists,
//! so the module has no runtime dependency beyond the interpreter.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use hurst_core::estimator::{estimate_hurst as rs_estimate_hurst, log_spaced_lags as rs_lags};
use hurst_core::fbm::{fbm_path as rs_fbm, fou_path as rs_fou};

/// Sample one fractional-Brownian-motion path of `n + 1` points on a grid of
/// step `dt` with Hurst exponent `hurst` in `(0, 1)`.
#[pyfunction]
fn fbm_path(n: usize, dt: f64, hurst: f64, seed: u64) -> PyResult<Vec<f64>> {
    rs_fbm(n, dt, hurst, seed).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Sample a fractional Ornstein-Uhlenbeck path
/// `dY = κ(θ − Y) dt + ν dB^H`, the log-volatility driver.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn fou_path(
    n: usize,
    dt: f64,
    hurst: f64,
    kappa: f64,
    theta: f64,
    nu: f64,
    y0: f64,
    seed: u64,
) -> PyResult<Vec<f64>> {
    rs_fou(n, dt, hurst, kappa, theta, nu, y0, seed)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Estimate the Hurst exponent of `series` by moment scaling over a log-spaced
/// set of lags up to `max_lag` (`n_lags` of them).
#[pyfunction]
#[pyo3(signature = (series, max_lag=None, n_lags=16))]
fn estimate_hurst(series: Vec<f64>, max_lag: Option<usize>, n_lags: usize) -> PyResult<f64> {
    let max_lag = max_lag.unwrap_or(series.len() / 8).max(2);
    let lags = rs_lags(max_lag, n_lags);
    rs_estimate_hurst(&series, &lags).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn hurst(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fbm_path, m)?)?;
    m.add_function(wrap_pyfunction!(fou_path, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_hurst, m)?)?;
    Ok(())
}
