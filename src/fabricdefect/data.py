"""Reading the AITEX images, cutting them into tiles, and the train/val/test split.

File names follow the AITEX scheme ``nnnn_ddd_ff.png``: image number, defect code
(000 = no defect) and fabric code. Masks are ``nnnn_ddd_ff_mask.png``; a few images
have more than one mask file (``_mask1``, ``_mask2``), which we merge.
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .config import DATA_CACHE, DATA_RAW, MIN_DEFECT_PIXELS, SEED, SPLIT_FILE, TILE

NAME_RE = re.compile(r"^(\d{4})_(\d{3})_(\d{2})(?:_mask(\d*))?$", re.IGNORECASE)


@dataclass
class FabricImage:
    image_id: str  # "nnnn_ddd_ff"
    path: Path
    defect_code: int
    fabric: str
    mask_paths: list[Path] = field(default_factory=list)

    @property
    def defective(self) -> bool:
        return self.defect_code != 0


def parse_name(stem: str) -> tuple[str, int, str, bool] | None:
    """Return (image_id, defect_code, fabric, is_mask) for an AITEX file stem."""
    m = NAME_RE.match(stem)
    if not m:
        return None
    num, code, fabric, mask_suffix = m.groups()
    is_mask = "_mask" in stem.lower()
    return f"{num}_{code}_{fabric}", int(code), fabric, is_mask


def index_dataset(raw_dir: Path = DATA_RAW) -> list[FabricImage]:
    """Find every image and its masks under ``raw_dir``."""
    images: dict[str, FabricImage] = {}
    masks: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(raw_dir.rglob("*.png")):
        parsed = parse_name(p.stem)
        if parsed is None:
            continue
        image_id, code, fabric, is_mask = parsed
        if is_mask:
            masks[image_id].append(p)
        elif image_id in images:
            raise ValueError(f"duplicate image id {image_id}: {p} and {images[image_id].path}")
        else:
            images[image_id] = FabricImage(image_id, p, code, fabric)
    for image_id, paths in masks.items():
        if image_id in images:
            images[image_id].mask_paths = sorted(paths)
    return sorted(images.values(), key=lambda im: im.image_id)


def load_image(path: Path) -> np.ndarray:
    """Load an image as a 2-D uint8 grayscale array."""
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def load_mask(img: FabricImage, shape: tuple[int, int]) -> np.ndarray:
    """Union of all mask files for an image, as a bool array (all False if none)."""
    mask = np.zeros(shape, dtype=bool)
    for p in img.mask_paths:
        m = np.asarray(Image.open(p).convert("L")) > 127
        if m.shape != shape:
            raise ValueError(f"mask {p} has shape {m.shape}, image has {shape}")
        mask |= m
    return mask


def tile_positions(width: int, tile: int = TILE) -> list[int]:
    """Left x of each tile. The last tile is moved left so it stays inside the image."""
    if width <= tile:
        return [0]
    xs = list(range(0, width - tile + 1, tile))
    if xs[-1] + tile < width:
        xs.append(width - tile)
    return xs


def tile_label(defect_pixels: int, min_pixels: int = MIN_DEFECT_PIXELS) -> int:
    """1 = defective, 0 = clean, -1 = only touches a defect edge (ignored at tile level)."""
    if defect_pixels >= min_pixels:
        return 1
    if defect_pixels > 0:
        return -1
    return 0


def make_split(images: list[FabricImage], seed: int = SEED,
               fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> dict[str, list[str]]:
    """Split by whole image (never by tile, which would leak), stratified by fabric and defect/no defect."""
    groups: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for im in images:
        groups[(im.fabric, im.defective)].append(im.image_id)
    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    for key in sorted(groups):
        ids = sorted(groups[key])
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * fractions[2])) if n >= 3 else 0
        n_val = max(1, round(n * fractions[1])) if n >= 3 else 0
        split["test"] += ids[:n_test]
        split["val"] += ids[n_test:n_test + n_val]
        split["train"] += ids[n_test + n_val:]
    return {k: sorted(v) for k, v in split.items()}


def load_or_create_split(images: list[FabricImage]) -> dict[str, list[str]]:
    if SPLIT_FILE.exists():
        split = json.loads(SPLIT_FILE.read_text())
        known = {im.image_id for im in images}
        listed = {i for ids in split.values() for i in ids}
        if listed != known:
            raise ValueError(f"{SPLIT_FILE} does not match the images on disk; delete it to make a new split")
        return split
    split = make_split(images)
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split, indent=1))
    return split


def build_tiles(images: list[FabricImage]) -> dict[str, np.ndarray]:
    """Cut images into tiles. Returns arrays with one row per tile."""
    out = defaultdict(list)
    for im in images:
        arr = load_image(im.path)
        mask = load_mask(im, arr.shape)
        h, w = arr.shape
        if h != TILE:
            raise ValueError(f"{im.path}: expected height {TILE}, got {h}")
        for x in tile_positions(w):
            px = int(mask[:, x:x + TILE].sum())
            out["X"].append(arr[:, x:x + TILE])
            out["M"].append(mask[:, x:x + TILE])
            out["y"].append(tile_label(px))
            out["defect_pixels"].append(px)
            out["image_id"].append(im.image_id)
            out["x"].append(x)
            out["fabric"].append(im.fabric)
            out["defect_code"].append(im.defect_code)
    return {
        "X": np.stack(out["X"]).astype(np.uint8),
        "M": np.stack(out["M"]).astype(bool),
        "y": np.array(out["y"], dtype=np.int8),
        "defect_pixels": np.array(out["defect_pixels"], dtype=np.int32),
        "image_id": np.array(out["image_id"]),
        "x": np.array(out["x"], dtype=np.int32),
        "fabric": np.array(out["fabric"]),
        "defect_code": np.array(out["defect_code"], dtype=np.int16),
    }


def load_tiles(split_name: str) -> dict[str, np.ndarray]:
    """Tiles for one split, cached as .npz after the first call."""
    cache = DATA_CACHE / f"tiles_{split_name}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    images = index_dataset()
    if not images:
        raise FileNotFoundError(f"no AITEX images under {DATA_RAW}; run scripts/download_data.py first")
    split = load_or_create_split(images)
    wanted = set(split[split_name])
    tiles = build_tiles([im for im in images if im.image_id in wanted])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **tiles)
    return tiles


def image_labels(tiles: dict[str, np.ndarray]) -> dict[str, int]:
    """Image-level label (1 = has a defect) for every image in a tile set."""
    return {iid: int(code != 0) for iid, code in zip(tiles["image_id"], tiles["defect_code"])}
