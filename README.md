# hurst

![Rust · Rough volatility](https://img.shields.io/badge/Rust-Rough%20volatility-26675f?style=flat-square)

How can a covariance matrix fluctuate without losing positive definiteness? Hurst models the fluctuations in a tangent space of symmetric matrices. The affine-invariant exponential map sends them back to the positive-definite cone. The status table lists the processes and estimators implemented here.

[Status](#status) · [Design](#design) · [Roadmap](#roadmap)

<img src="docs/readme/scaling.png" width="610" alt="On logarithmic axes the root mean square increment grows with slope H. The nine lines span Hurst exponents from 0.1 to 0.9.">

Exact scaling for fractional Brownian motion over the unit interval. The [estimator example](examples/estimate_hurst.rs) uses 4,096 steps and tests these nine exponents. No sampled paths enter the curves. [Figure source](docs/readme/scaling.tex)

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

Each row pairs a numerical method with its check.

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
