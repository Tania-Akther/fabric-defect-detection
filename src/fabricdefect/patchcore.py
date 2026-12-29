"""Unsupervised anomaly detection in the style of PatchCore (Roth et al., CVPR 2022).

Idea: describe every small patch of a tile with features from a pretrained CNN. Keep a
"memory bank" of patch features from defect-free fabric only. At test time a patch is
anomalous when it is far from everything in the memory bank. No defect labels are used,
which matters in a factory: a new fabric needs only a few rolls of good cloth to set up.

We keep one memory bank per fabric type, since the line knows which fabric it is running.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .cnn import IMAGENET_MEAN, IMAGENET_STD


class PatchFeatures(nn.Module):
    """ResNet-18 layer2 + layer3 features, averaged over 3x3 neighbourhoods.

    A 256x256 tile gives a 32x32 grid of 384-number patch descriptors (one per 8x8 pixels).
    """

    def __init__(self):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, 3, stride=1, padding=1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)  # (B, 384, H/8, W/8)


def greedy_coreset(feats: torch.Tensor, n_keep: int, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """Pick ``n_keep`` rows that cover the feature space (greedy k-centre).

    Distances are computed on a random projection to save time, as in the PatchCore paper.
    """
    n = feats.shape[0]
    if n_keep >= n:
        return torch.arange(n)
    g = torch.Generator().manual_seed(seed)
    proj = torch.randn(feats.shape[1], proj_dim, generator=g) / proj_dim ** 0.5
    z = feats @ proj
    chosen = [int(torch.randint(n, (1,), generator=g))]
    min_d = torch.cdist(z, z[chosen[-1]:chosen[-1] + 1]).squeeze(1)
    for _ in range(n_keep - 1):
        nxt = int(torch.argmax(min_d))
        chosen.append(nxt)
        min_d = torch.minimum(min_d, torch.cdist(z, z[nxt:nxt + 1]).squeeze(1))
    return torch.tensor(chosen)


class PatchCore:
    def __init__(self, coreset_ratio: float = 0.05, batch: int = 32):
        self.extractor = PatchFeatures().eval()
        self.coreset_ratio = coreset_ratio
        self.batch = batch
        self.banks: dict[str, torch.Tensor] = {}
        self.norm: dict[str, tuple[float, float]] = {}

    def _features(self, X: np.ndarray) -> torch.Tensor:
        out = []
        for i in range(0, len(X), self.batch):
            x = torch.from_numpy(X[i:i + self.batch]).float().div_(255.0).unsqueeze(1)
            out.append(self.extractor(x))
        return torch.cat(out)  # (N, C, h, w)

    def fit(self, X: np.ndarray, fabrics: np.ndarray) -> None:
        """Build one memory bank per fabric from defect-free tiles only."""
        for fab in sorted(set(fabrics)):
            f = self._features(X[fabrics == fab])
            flat = f.permute(0, 2, 3, 1).reshape(-1, f.shape[1])
            keep = greedy_coreset(flat, max(1, int(len(flat) * self.coreset_ratio)))
            self.banks[fab] = flat[keep].contiguous()

    def anomaly_maps(self, X: np.ndarray, fabric: str) -> np.ndarray:
        """Distance to nearest good patch, for each 8x8 patch: shape (N, h, w)."""
        bank = self.banks[fabric]
        f = self._features(X)
        n, c, h, w = f.shape
        flat = f.permute(0, 2, 3, 1).reshape(-1, c)
        d = torch.cat([torch.cdist(flat[i:i + 8192], bank).min(dim=1).values
                       for i in range(0, len(flat), 8192)])
        return d.reshape(n, h, w).numpy()

    def raw_tile_scores(self, X: np.ndarray, fabrics: np.ndarray) -> np.ndarray:
        scores = np.zeros(len(X), dtype=np.float32)
        for fab in sorted(set(fabrics)):
            idx = np.flatnonzero(fabrics == fab)
            scores[idx] = self.anomaly_maps(X[idx], fab).reshape(len(idx), -1).max(axis=1)
        return scores

    def calibrate(self, X_good: np.ndarray, fabrics: np.ndarray) -> None:
        """Put scores of different fabrics on one scale using good validation tiles.

        Some fabrics are naturally more irregular than others; after this step a score of
        3 means "3 standard deviations above typical good tiles of this fabric".
        """
        raw = self.raw_tile_scores(X_good, fabrics)
        for fab in sorted(set(fabrics)):
            r = raw[fabrics == fab]
            self.norm[fab] = (float(r.mean()), float(r.std() + 1e-6))

    def tile_scores(self, X: np.ndarray, fabrics: np.ndarray) -> np.ndarray:
        raw = self.raw_tile_scores(X, fabrics)
        out = np.empty_like(raw)
        for fab in sorted(set(fabrics)):
            m = fabrics == fab
            mu, sd = self.norm[fab]
            out[m] = (raw[m] - mu) / sd
        return out

    def _smooth_maps(self, X: np.ndarray, fabric: str, size: int = 256, sigma: float = 4.0) -> np.ndarray:
        """Patch distances upsampled to pixels and smoothed with a Gaussian: (N, size, size)."""
        maps = torch.from_numpy(self.anomaly_maps(X, fabric)).unsqueeze(1)
        up = F.interpolate(maps, size=(size, size), mode="bilinear", align_corners=False)
        k = int(sigma * 3) * 2 + 1
        ax = torch.arange(k) - k // 2
        g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
        g = (g / g.sum()).float()
        up = F.conv2d(F.pad(up, (k // 2,) * 4, mode="reflect"), g.view(1, 1, 1, k))
        up = F.conv2d(up, g.view(1, 1, k, 1))
        return up.squeeze(1).numpy()

    def heatmap(self, X: np.ndarray, fabric: str) -> np.ndarray:
        """Pixel anomaly map (N, 256, 256), on the same per-fabric scale as the tile scores.

        This scale was chosen on validation: pixel AUROC 0.856, against 0.711 for a separate
        per-fabric pixel percentile scale and 0.534 with no per-fabric scaling.
        """
        mu, sd = self.norm[fabric]
        return (self._smooth_maps(X, fabric) - mu) / sd

    def state(self) -> dict:
        return {"banks": self.banks, "norm": self.norm, "coreset_ratio": self.coreset_ratio}

    @classmethod
    def from_state(cls, state: dict) -> "PatchCore":
        pc = cls(coreset_ratio=state["coreset_ratio"])
        pc.banks, pc.norm = state["banks"], state["norm"]
        return pc
