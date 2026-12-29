import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fabricdefect.cnn import TileClassifier, augment, to_tensor  # noqa: E402
from fabricdefect.data import FabricImage, make_split, parse_name, tile_label, tile_positions  # noqa: E402
from fabricdefect.metrics import best_f1_threshold, image_scores  # noqa: E402
from fabricdefect.patchcore import greedy_coreset  # noqa: E402


def test_parse_name():
    assert parse_name("0030_019_02") == ("0030_019_02", 19, "02", False)
    assert parse_name("0030_019_02_mask") == ("0030_019_02", 19, "02", True)
    assert parse_name("0044_019_04_mask1") == ("0044_019_04", 19, "04", True)
    assert parse_name("0015_000_00") == ("0015_000_00", 0, "00", False)
    assert parse_name("readme") is None


def test_tile_positions_cover_whole_image():
    assert tile_positions(4096) == list(range(0, 4096, 256))
    xs = tile_positions(1000)
    assert xs[0] == 0 and xs[-1] + 256 == 1000


def test_tile_label():
    assert tile_label(0) == 0
    assert tile_label(3) == -1
    assert tile_label(500) == 1


def test_split_is_by_image_and_stratified():
    images = [FabricImage(f"{i:04d}_{c:03d}_{f}", Path("x"), c, f)
              for f in ("00", "01") for c in (0, 19) for i in range(10 * int(f) + c, 10 * int(f) + c + 10)]
    split = make_split(images)
    all_ids = [i for ids in split.values() for i in ids]
    assert len(all_ids) == len(set(all_ids)) == len(images)
    for part in ("train", "val", "test"):
        fabs_codes = {(i[-2:], i[5:8]) for i in split[part]}
        assert len(fabs_codes) == 4  # every fabric x (defect / no defect) group is present


def test_image_score_is_worst_tile():
    ids, s, y, _ = image_scores(np.array([0.1, 0.9, 0.2, 0.3]), np.array(["a", "a", "b", "b"]),
                                np.array([19, 19, 0, 0]))
    assert list(ids) == ["a", "b"] and list(s) == [0.9, 0.3] and list(y) == [1, 0]


def test_best_f1_threshold_separates():
    t = best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert 0.2 < t <= 0.8


def test_classifier_shapes_and_augment_range():
    x = to_tensor(np.random.randint(0, 255, (2, 256, 256), dtype=np.uint8))
    a = augment(x, torch.Generator().manual_seed(0))
    assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1
    m = TileClassifier(pretrained=False).eval()
    with torch.no_grad():
        assert m(x).shape == (2,)


def test_coreset_picks_spread_points():
    pts = torch.cat([torch.zeros(50, 4), torch.ones(50, 4) * 10])
    keep = greedy_coreset(pts, 2, proj_dim=4)
    assert len(set(keep.tolist())) == 2
    chosen = pts[keep]
    assert torch.cdist(chosen[:1], chosen[1:]).item() == pytest.approx(20.0)
