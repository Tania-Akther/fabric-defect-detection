"""Supervised tile classifier: an ImageNet-pretrained ResNet-18, fine-tuned on fabric tiles."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TileClassifier(nn.Module):
    """Input: grayscale tiles, shape (B, 1, H, W), values 0..1. Output: one logit per tile.

    The grayscale-to-RGB step and ImageNet normalisation live inside the model, so the
    exported ONNX file needs no extra preprocessing code.
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, 1)
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        return self.net(x).squeeze(1)


def to_tensor(X: np.ndarray) -> torch.Tensor:
    """uint8 tiles (N, H, W) -> float tensor (N, 1, H, W) in 0..1."""
    return torch.from_numpy(X).float().div_(255.0).unsqueeze(1)


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Light, label-safe changes: flips, brightness/contrast, a little noise.

    No rotation: warp and weft directions are fixed on a real loom, so a rotated
    tile is not a realistic input.
    """
    b = x.shape[0]
    flip_h = torch.rand(b, generator=gen) < 0.5
    flip_v = torch.rand(b, generator=gen) < 0.5
    x = torch.where(flip_h.view(b, 1, 1, 1), x.flip(3), x)
    x = torch.where(flip_v.view(b, 1, 1, 1), x.flip(2), x)
    contrast = 1 + (torch.rand(b, 1, 1, 1, generator=gen) - 0.5) * 0.4
    bright = (torch.rand(b, 1, 1, 1, generator=gen) - 0.5) * 0.2
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean + bright
    x = x + torch.randn(x.shape, generator=gen) * 0.01
    return x.clamp_(0, 1)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, batch: int = 64) -> np.ndarray:
    """Defect probability for each tile."""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(torch.sigmoid(model(to_tensor(X[i:i + batch]))).numpy())
    return np.concatenate(out)
