"""Scoring helpers: tile-level and image-level metrics, thresholds and bootstrap intervals."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .config import DEFECT_NAMES, SEED


def image_scores(tile_scores: np.ndarray, image_ids: np.ndarray, defect_codes: np.ndarray):
    """An image is as defective as its worst tile: image score = max tile score."""
    best: dict[str, float] = {}
    code: dict[str, int] = {}
    for s, iid, c in zip(tile_scores, image_ids, defect_codes):
        best[iid] = max(best.get(iid, -np.inf), float(s))
        code[iid] = int(c)
    ids = sorted(best)
    return (np.array(ids), np.array([best[i] for i in ids]),
            np.array([int(code[i] != 0) for i in ids]), np.array([code[i] for i in ids]))


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold that gives the best F1 on (y, s). Chosen on validation data only."""
    cands = np.unique(s)
    best_t, best_f = float(cands[0]), -1.0
    for t in cands:
        f = f1_score(y, s >= t, zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def summary(y: np.ndarray, s: np.ndarray, threshold: float) -> dict[str, float]:
    pred = s >= threshold
    return {
        "auroc": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "false_positive_rate": float(pred[y == 0].mean()) if (y == 0).any() else float("nan"),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
    }


def bootstrap_auroc_ci(y: np.ndarray, s: np.ndarray, groups: np.ndarray | None = None,
                       n: int = 1000, seed: int = SEED) -> tuple[float, float]:
    """95% interval for AUROC.

    With ``groups`` (image ids for tiles) whole images are resampled, because tiles from
    the same image are not independent; otherwise single items are resampled.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(y))
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        b = np.concatenate([members[g] for g in pick])
        if y[b].min() == y[b].max():
            continue
        vals.append(roc_auc_score(y[b], s[b]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def recall_by_defect(codes: np.ndarray, y: np.ndarray, s: np.ndarray, threshold: float) -> dict[str, dict]:
    """Image-level recall for each defect type (how many defective images were caught)."""
    out = defaultdict(lambda: {"images": 0, "caught": 0})
    for c, yi, si in zip(codes, y, s):
        if yi != 1:
            continue
        name = DEFECT_NAMES.get(int(c), f"code {int(c)}")
        out[name]["images"] += 1
        out[name]["caught"] += int(si >= threshold)
    return {k: {**v, "recall": v["caught"] / v["images"]} for k, v in sorted(out.items())}


def evaluate(val: dict, test: dict, val_scores: np.ndarray, test_scores: np.ndarray) -> dict:
    """Full report for one model. Thresholds come from the validation split, numbers from test."""
    out = {}
    # Tile level: leave out edge-only tiles (label -1).
    vm, tm = val["y"] >= 0, test["y"] >= 0
    t_tile = best_f1_threshold(val["y"][vm], val_scores[vm])
    out["tile"] = summary(test["y"][tm], test_scores[tm], t_tile)
    out["tile"]["auroc_95ci"] = bootstrap_auroc_ci(test["y"][tm], test_scores[tm], groups=test["image_id"][tm])
    out["tile"]["threshold"] = t_tile
    # Image level.
    _, vs, vy, _ = image_scores(val_scores, val["image_id"], val["defect_code"])
    ids, ts, ty, tc = image_scores(test_scores, test["image_id"], test["defect_code"])
    t_img = best_f1_threshold(vy, vs)
    out["image"] = summary(ty, ts, t_img)
    out["image"]["auroc_95ci"] = bootstrap_auroc_ci(ty, ts)
    out["image"]["threshold"] = t_img
    out["image"]["recall_by_defect"] = recall_by_defect(tc, ty, ts, t_img)
    return out


def within_defect_images(tiles: dict, scores: np.ndarray) -> dict:
    """Scores that only compare tiles inside the same defective images.

    AITEX's defective and defect-free images were not captured identically for every
    fabric, so a model can separate them without looking at the defect. Comparing tiles
    of the *same* image removes that shortcut.

    - tile_auroc: defective vs clean tiles, defective images only.
    - top1_hit: share of defective images whose highest-scoring tile is a defective tile.
    """
    m = (tiles["defect_code"] != 0) & (tiles["y"] >= 0)
    auroc = float(roc_auc_score(tiles["y"][m], scores[m]))
    hits, n = 0, 0
    for iid in np.unique(tiles["image_id"][m]):
        j = np.flatnonzero(tiles["image_id"] == iid)
        if not (tiles["y"][j] == 1).any():
            continue
        n += 1
        hits += int(tiles["y"][j[np.argmax(scores[j])]] == 1)
    return {"tile_auroc": auroc, "tile_auroc_95ci": bootstrap_auroc_ci(tiles["y"][m], scores[m],
            groups=tiles["image_id"][m]), "top1_hit": hits / n, "images": n}
