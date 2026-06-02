# hurst (Python)

Python bindings for [`hurst`](https://github.com/alejandro-soto-franco/hurst):
rough volatility on the correlation manifold.

```python
import hurst

# simulate fractional Brownian motion and recover its Hurst exponent
path = hurst.fbm_path(n=16384, dt=1.0, hurst=0.3, seed=1)
print(hurst.estimate_hurst(path))   # ~0.3

# a fractional Ornstein-Uhlenbeck log-volatility path
y = hurst.fou_path(n=4096, dt=1/252, hurst=0.1, kappa=2.0,
                   theta=-1.0, nu=0.3, y0=-1.0, seed=7)
```

Dual-licensed under MIT or Apache-2.0.
