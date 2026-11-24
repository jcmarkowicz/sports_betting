"""Reproducible moving-block confidence intervals for event correlations."""
import numpy as np

def block_pearson_ci(x, y, draws=2000, block=5):
    x, y = (np.asarray(x, float), np.asarray(y, float))
    rng = np.random.default_rng(42)
    block = min(block, len(x))
    starts = rng.integers(0, len(x) - block + 1, size=(draws, int(np.ceil(len(x) / block))))
    ids = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :len(x)]
    a, b = (x[ids], y[ids])
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    correlations = np.divide((a * b).sum(axis=1), den, out=np.full(draws, np.nan), where=den > 0)
    return np.nanquantile(correlations, [0.025, 0.975])
