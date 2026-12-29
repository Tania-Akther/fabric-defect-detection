"""Draw anomaly heatmaps over fabric images."""
from __future__ import annotations

import numpy as np
from matplotlib import colormaps


def overlay(gray: np.ndarray, heat: np.ndarray, lo: float = 6.0, hi: float = 20.0) -> np.ndarray:
    """RGB image: the fabric in gray, with the heatmap painted where it is above ``lo``.

    ``heat`` is on the per-fabric scale from ``PatchCore.heatmap`` (standard deviations of
    good-tile scores), so the same ``lo``/``hi`` suit every fabric. ``lo`` is a display
    choice: high enough that the general texture of a tile is not painted.
    """
    base = np.repeat(gray[..., None].astype(np.float32) / 255.0, 3, axis=2)
    level = np.clip((heat - lo) / (hi - lo), 0, 1)
    color = colormaps["inferno"](0.35 + 0.65 * level)[..., :3]
    alpha = (level > 0) * (0.35 + 0.5 * level)
    out = base * (1 - alpha[..., None]) + color * alpha[..., None]
    return (out * 255).round().astype(np.uint8)
