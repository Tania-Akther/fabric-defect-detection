"""Inspect one fabric image with the trained models. Used by predict.py and the demo app."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from .config import MODELS, REPORTS, TILE
from .data import tile_positions
from .patchcore import PatchCore


def prepare(img: Image.Image) -> np.ndarray:
    """Grayscale, height scaled to one tile (256 px). AITEX images are already this size."""
    g = img.convert("L")
    if g.height != TILE:
        g = g.resize((max(TILE, round(g.width * TILE / g.height)), TILE), Image.BILINEAR)
    return np.asarray(g, dtype=np.uint8)


def cut(arr: np.ndarray) -> tuple[np.ndarray, list[int]]:
    xs = tile_positions(arr.shape[1])
    return np.stack([arr[:, x:x + TILE] for x in xs]), xs


@dataclass
class Thresholds:
    tile: float
    image: float


def _thresholds(name: str) -> Thresholds:
    r = json.loads((REPORTS / f"{name}.json").read_text())
    return Thresholds(tile=r["tile"]["threshold"], image=r["image"]["threshold"])


class Inspector:
    def __init__(self):
        self.cnn = ort.InferenceSession(str(MODELS / "cnn_resnet18.onnx"), providers=["CPUExecutionProvider"])
        self.pc = PatchCore.from_state(torch.load(MODELS / "patchcore.pt", weights_only=False))
        self.t_cnn = _thresholds("cnn")
        self.t_pc = _thresholds("patchcore")

    @property
    def fabrics(self) -> list[str]:
        return sorted(self.pc.banks)

    def inspect(self, arr: np.ndarray, fabric: str) -> dict:
        tiles, xs = cut(arr)
        logits = self.cnn.run(None, {"tiles": (tiles[:, None].astype(np.float32) / 255.0)})[0]
        prob = 1 / (1 + np.exp(-logits))
        fabs = np.full(len(tiles), fabric)
        with torch.no_grad():
            pc_tile = self.pc.tile_scores(tiles, fabs)  # same scores the thresholds were set on
            heat_tiles = self.pc.heatmap(tiles, fabric)

        # Stitch tile heatmaps back into one map the size of the image.
        heat = np.full(arr.shape, -np.inf, dtype=np.float32)
        for h, x in zip(heat_tiles, xs):
            heat[:, x:x + TILE] = np.maximum(heat[:, x:x + TILE], h)  # max where the last tile overlaps

        cnn_flag = bool(prob.max() >= self.t_cnn.image)
        pc_flag = bool(pc_tile.max() >= self.t_pc.image)
        return {
            "fabric": fabric,
            "verdict": "DEFECT" if cnn_flag else "OK",
            "cnn": {"image_score": float(prob.max()), "threshold": self.t_cnn.image, "defect": cnn_flag},
            "anomaly": {"image_score": float(pc_tile.max()), "threshold": self.t_pc.image, "defect": pc_flag},
            "tiles": [
                {"x": int(x), "cnn_prob": round(float(p), 4), "anomaly_score": round(float(a), 3),
                 "flagged": bool(p >= self.t_cnn.tile)}
                for x, p, a in zip(xs, prob, pc_tile)
            ],
            "_heatmap": heat,
        }
