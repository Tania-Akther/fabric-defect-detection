"""Hand-made texture features for the classic baseline (no deep learning).

Each tile becomes a short vector: Local Binary Pattern histograms (texture), intensity
statistics, edge strength, and "how different is the most unusual 32x32 block from
the rest of the tile". The last group matters because most defects are small.
"""
from __future__ import annotations

import numpy as np
from skimage.feature import local_binary_pattern
from skimage.filters import sobel

BLOCK = 32


def _lbp_hist(tile: np.ndarray, points: int, radius: float) -> np.ndarray:
    codes = local_binary_pattern(tile, points, radius, method="uniform")
    hist, _ = np.histogram(codes, bins=points + 2, range=(0, points + 2), density=True)
    return hist


def tile_features(tile: np.ndarray) -> np.ndarray:
    t = tile.astype(np.float32)
    mean, std = t.mean(), t.std() + 1e-6
    p1, p5, p50, p95, p99 = np.percentile(t, [1, 5, 50, 95, 99])
    edges = sobel(t / 255.0)

    h, w = t.shape
    blocks = t[: h - h % BLOCK, : w - w % BLOCK].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK)
    b_mean = blocks.mean(axis=(1, 3))
    b_std = blocks.std(axis=(1, 3))
    b_edge = edges[: h - h % BLOCK, : w - w % BLOCK].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))

    def spread(a: np.ndarray) -> list[float]:
        med = np.median(a)
        mad = np.median(np.abs(a - med)) + 1e-6
        return [float(np.abs(a - med).max() / mad), float((a.max() - med) / mad), float((med - a.min()) / mad)]

    stats = [mean, std, p1, p5, p50, p95, p99, (p99 - p1) / std,
             edges.mean(), edges.std(), np.percentile(edges, 99)]
    stats += spread(b_mean) + spread(b_std) + spread(b_edge)
    return np.concatenate([
        _lbp_hist(tile, 8, 1),
        _lbp_hist(tile, 16, 2),
        np.array(stats, dtype=np.float64),
    ])


def features_for(X: np.ndarray) -> np.ndarray:
    return np.stack([tile_features(t) for t in X])
