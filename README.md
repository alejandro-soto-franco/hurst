# hurst

Rough volatility on the correlation manifold, in Rust.

Asset volatility is *rough*: its log-variance moves like a fractional process
with Hurst exponent `H < 1/2`. For one asset that is the fractional
Ornstein-Uhlenbeck (fOU) model. `hurst` is the groundwork for lifting that
scalar picture to a basket, where the object of interest is the instantaneous
covariance matrix `Σ(t)`, a point on the manifold of symmetric
positive-definite matrices `SPD(N)`.

The design choice that makes a rough multi-asset model well posed: drive a
fractional process in the **tangent space** of `SPD(N)` (the symmetric matrices,
unconstrained) and push it back with the affine-invariant **exponential map**.
The result is positive-definite by construction: the matrix generalisation of
the scalar log-transform that keeps fOU well behaved across the whole Hurst
interval.

Named for Harold Edwin Hurst, whose exponent measures the roughness.

## Relationship to Kunita

The numerical rough-process and covariance primitives from Hurst are being
consolidated into [Kunita](https://github.com/alejandro-soto-franco/kunita),
under its `rough` and `inference` namespaces. The
[current alpha](https://github.com/alejandro-soto-franco/kunita/releases/tag/v0.1.0-alpha.2)
exposes a fixed-base fractional covariance process and Hurst estimation; it
does not yet replace every possible rough multi-asset model. This repository
retains its original mathematical and implementation history.

See the [Tarskian release inventory](https://github.com/alejandro-soto-franco/tarskian/blob/main/docs/RELEASE-TRAIN.md)
for coordinated package provenance.

## Status

The crate ships the validated primitives the model is built on. Every claim is
pinned to a closed-form limit as a test, the same discipline used across this
toolchain.

| Capability | Check | Module |
| --- | --- | --- |
| Exact fractional Brownian motion | fGn covariance is positive-definite; increment variance is self-similar | `fbm` |
| Fractional Ornstein-Uhlenbeck driver | Euler step against an exact fBm path | `fbm` |
| Hurst estimation (moment scaling) | recovers a known `H` from simulated fBm across `(0,1)` | `estimator` |
| `SPD(N)` matrix exp / log / sqrt | `expm(logm(X)) = X`, `sqrtm(X)² = X` | `spd` |
| Affine-invariant exp / log maps | `Exp_P(Log_P(Q)) = Q`; `Exp_P` lands in `SPD(N)` | `spd` |

```
cargo test
cargo run --release --example estimate_hurst
```

## Design

- `fbm`        : fractional Brownian motion via Cholesky of the fGn covariance,
  and the fOU log-volatility process.
- `estimator`  : the Gatheral-Jaisson-Rosenbaum moment-scaling Hurst estimator,
  `m(q, Δ) ∝ Δ^{qH}`, fitted by least squares in log-log.
- `spd`        : the `SPD(N)` matrix functional calculus and the affine-invariant
  Riemannian exp/log maps the rough-covariance model stands on.

A measured `H` is sensitive to sampling frequency and microstructure noise
(Cont-Das 2022). Roughness is read across a spread of lags, never at a single
scale.

## Roadmap

The crate is the foundation for a multi-asset rough-volatility programme:

1. Fractional foundations (done): exact fBm/fOU, the moment-scaling Hurst
   estimator, and the `SPD(N)` geometry, each pinned to an analytic-limit test.
2. Greeks under roughness (next): Bismut-Elworthy-Li and Alòs-decomposition
   sensitivities for rough-volatility models, with a finite-difference oracle.
   This is the estimator that stays stable where the classical density-kernel
   approach degrades as `H` goes to 0.
3. Covariance estimation: Fourier-Malliavin instantaneous co-volatility,
   reconstructing `Σ(t) ∈ SPD(N)` from asynchronous high-frequency data, swept
   across sampling frequencies to separate roughness from microstructure.
4. Rough `SPD(N)` model: a tangent-space fractional Ornstein-Uhlenbeck pushed
   through the affine-invariant exp map, a covariant rough-covariance process,
   the matrix generalisation of log-fOU.

The Python bindings (`hurst-py`) expose the simulation and estimation entry
points; the geometry and Greeks layers are surfaced as they stabilise.

## License

Dual-licensed under MIT or Apache-2.0, at your option.
