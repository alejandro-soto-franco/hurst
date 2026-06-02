//! Stochastic-analysis primitives on the manifold of symmetric
//! positive-definite matrices `SPD(N)`.
//!
//! The instantaneous covariance `Σ(t)` of a basket lives on `SPD(N)`. To build
//! a rough process there that stays positive-definite, we work through the
//! matrix exponential and the affine-invariant geometry:
//!
//! - [`logm`] / [`expm`]: the symmetric matrix logarithm and exponential
//!   (functional calculus via the symmetric eigendecomposition).
//! - [`log_map`] / [`exp_map`]: the Riemannian log/exp maps of the
//!   affine-invariant metric, which carry points of `SPD(N)` to and from the
//!   tangent space of symmetric matrices at a base point `P`,
//!
//! ```text
//! Log_P(Q) = P^{1/2} logm(P^{-1/2} Q P^{-1/2}) P^{1/2},
//! Exp_P(V) = P^{1/2} expm(P^{-1/2} V P^{-1/2}) P^{1/2}.
//! ```
//!
//! Driving a fractional Ornstein-Uhlenbeck in the (flat, unconstrained) tangent
//! space and mapping back with `Exp_P` is the matrix analogue of the scalar
//! log-transform: the result is positive-definite by construction. The full
//! rough-`SPD(N)` model is on the roadmap; this module provides the geometry it
//! stands on.

use nalgebra::{DMatrix, SymmetricEigen};

use crate::error::HurstError;

/// Apply a scalar function to a symmetric matrix via its eigendecomposition:
/// `f(M) = V diag(f(λ)) Vᵀ`.
fn apply_spectral<F: Fn(f64) -> f64>(m: &DMatrix<f64>, f: F) -> DMatrix<f64> {
    let eig = SymmetricEigen::new(m.clone());
    let fl = DMatrix::from_diagonal(&eig.eigenvalues.map(f));
    &eig.eigenvectors * fl * eig.eigenvectors.transpose()
}

/// Symmetric matrix logarithm. The argument must be symmetric positive-definite.
pub fn logm(m: &DMatrix<f64>) -> Result<DMatrix<f64>, HurstError> {
    let eig = SymmetricEigen::new(m.clone());
    if eig.eigenvalues.iter().any(|&l| l <= 0.0) {
        return Err(HurstError::NotPositiveDefinite);
    }
    let fl = DMatrix::from_diagonal(&eig.eigenvalues.map(f64::ln));
    Ok(&eig.eigenvectors * fl * eig.eigenvectors.transpose())
}

/// Symmetric matrix exponential of a symmetric matrix (always SPD).
pub fn expm(m: &DMatrix<f64>) -> DMatrix<f64> {
    apply_spectral(m, f64::exp)
}

/// Symmetric matrix square root. The argument must be SPD.
pub fn sqrtm(m: &DMatrix<f64>) -> Result<DMatrix<f64>, HurstError> {
    let eig = SymmetricEigen::new(m.clone());
    if eig.eigenvalues.iter().any(|&l| l < 0.0) {
        return Err(HurstError::NotPositiveDefinite);
    }
    let fl = DMatrix::from_diagonal(&eig.eigenvalues.map(f64::sqrt));
    Ok(&eig.eigenvectors * fl * eig.eigenvectors.transpose())
}

/// Inverse symmetric matrix square root, `P^{-1/2}`. The argument must be SPD.
pub fn inv_sqrtm(m: &DMatrix<f64>) -> Result<DMatrix<f64>, HurstError> {
    let eig = SymmetricEigen::new(m.clone());
    if eig.eigenvalues.iter().any(|&l| l <= 0.0) {
        return Err(HurstError::NotPositiveDefinite);
    }
    let fl = DMatrix::from_diagonal(&eig.eigenvalues.map(|l| 1.0 / l.sqrt()));
    Ok(&eig.eigenvectors * fl * eig.eigenvectors.transpose())
}

/// Affine-invariant Riemannian logarithm map at base point `p`:
/// `Log_P(Q) = P^{1/2} logm(P^{-1/2} Q P^{-1/2}) P^{1/2}`. Returns a symmetric
/// tangent vector at `p`. Both `p` and `q` must be SPD.
pub fn log_map(p: &DMatrix<f64>, q: &DMatrix<f64>) -> Result<DMatrix<f64>, HurstError> {
    if p.shape() != q.shape() {
        return Err(HurstError::DimensionMismatch {
            a: p.nrows(),
            b: q.nrows(),
        });
    }
    let p_half = sqrtm(p)?;
    let p_inv_half = inv_sqrtm(p)?;
    let inner = &p_inv_half * q * &p_inv_half;
    let log_inner = logm(&inner)?;
    Ok(&p_half * log_inner * &p_half)
}

/// Affine-invariant Riemannian exponential map at base point `p`:
/// `Exp_P(V) = P^{1/2} expm(P^{-1/2} V P^{-1/2}) P^{1/2}`. Maps a symmetric
/// tangent vector `v` at `p` back to a point of `SPD(N)`. `p` must be SPD.
pub fn exp_map(p: &DMatrix<f64>, v: &DMatrix<f64>) -> Result<DMatrix<f64>, HurstError> {
    if p.shape() != v.shape() {
        return Err(HurstError::DimensionMismatch {
            a: p.nrows(),
            b: v.nrows(),
        });
    }
    let p_half = sqrtm(p)?;
    let p_inv_half = inv_sqrtm(p)?;
    let inner = &p_inv_half * v * &p_inv_half;
    let exp_inner = expm(&inner);
    Ok(&p_half * exp_inner * &p_half)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, Normal};

    /// A random SPD matrix `A Aᵀ + n·I`.
    fn random_spd(n: usize, seed: u64) -> DMatrix<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let a = DMatrix::from_fn(n, n, |_, _| normal.sample(&mut rng));
        &a * a.transpose() + DMatrix::identity(n, n) * n as f64
    }

    #[test]
    fn expm_inverts_logm() {
        let x = random_spd(5, 1);
        let back = expm(&logm(&x).unwrap());
        assert_relative_eq!(back, x, epsilon = 1e-9);
    }

    #[test]
    fn sqrtm_squares_back() {
        let x = random_spd(4, 2);
        let s = sqrtm(&x).unwrap();
        assert_relative_eq!(&s * &s, x, epsilon = 1e-9);
    }

    #[test]
    fn exp_map_inverts_log_map() {
        // Round-trip through the affine-invariant tangent space.
        let p = random_spd(4, 3);
        let q = random_spd(4, 4);
        let v = log_map(&p, &q).unwrap();
        let back = exp_map(&p, &v).unwrap();
        assert_relative_eq!(back, q, epsilon = 1e-8);
    }

    #[test]
    fn exp_map_lands_in_spd() {
        // Any symmetric tangent vector maps to a positive-definite matrix.
        let p = random_spd(3, 5);
        let s = DMatrix::from_row_slice(3, 3, &[0.4, 0.2, -0.1, 0.2, -0.3, 0.05, -0.1, 0.05, 0.6]);
        let out = exp_map(&p, &s).unwrap();
        let eig = SymmetricEigen::new(out);
        assert!(eig.eigenvalues.iter().all(|&l| l > 0.0));
    }

    #[test]
    fn logm_rejects_non_pd() {
        let m = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, -1.0]);
        assert_eq!(logm(&m), Err(HurstError::NotPositiveDefinite));
    }
}
