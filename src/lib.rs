//! hurst: rough volatility on the correlation manifold.
//!
//! The volatility of an asset is *rough*: its log-variance behaves like a
//! fractional process with Hurst exponent `H < 1/2`. For a single asset this is
//! the fractional Ornstein-Uhlenbeck (fOU) model. The aim of this crate is to
//! lift that scalar picture to the *multi-asset* setting, where the object of
//! interest is the instantaneous covariance matrix `Σ(t)`, a point on the
//! manifold of symmetric positive-definite matrices `SPD(N)`.
//!
//! Modelling a rough process directly on `SPD(N)` keeps it positive-definite by
//! construction: drive a fractional Ornstein-Uhlenbeck in the tangent space (the
//! symmetric matrices, unconstrained) and push it through the affine-invariant
//! exponential map. This is the matrix generalisation of the scalar
//! log-transform that keeps fOU well behaved across the whole Hurst interval.
//!
//! # What is implemented today
//!
//! - [`fbm`]: exact fractional Brownian motion (Cholesky of the fractional
//!   Gaussian-noise covariance) and the fOU process.
//! - [`estimator`]: the variation-scaling Hurst estimator
//!   (Gatheral-Jaisson-Rosenbaum), recovering `H` from the power-law growth of
//!   the absolute moments of increments.
//! - [`spd`]: the `SPD(N)` matrix exponential / logarithm and the
//!   affine-invariant exp/log maps that the rough-covariance model is built on.
//!
//! Every claim is pinned to a closed-form limit as a test (see each module):
//! the fGn covariance is positive-definite, the estimator recovers a known `H`
//! from simulated fBm, and the SPD exp/log maps invert one another.
//!
//! # Roadmap
//!
//! The estimation front-end (Fourier-Malliavin co-volatility), the
//! rough-`SPD(N)` model, and the Bismut-Elworthy-Li Greeks are tracked in the
//! roadmap in the README; they are not yet part of the public API.

pub mod error;
pub mod estimator;
pub mod fbm;
pub mod spd;

pub use error::HurstError;
