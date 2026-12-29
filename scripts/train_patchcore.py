"""Model 3: unsupervised anomaly detection (PatchCore-style). Learns from defect-free fabric only."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fabricdefect.config import MODELS, REPORTS  # noqa: E402
from fabricdefect.data import load_tiles  # noqa: E402
from fabricdefect.metrics import evaluate  # noqa: E402
from fabricdefect.patchcore import PatchCore  # noqa: E402


def pixel_auroc(pc: PatchCore, tiles: dict, step: int = 4) -> float:
    """Pixel-level AUROC: how well the heatmap separates defect pixels from clean pixels."""
    ys, ss = [], []
    for fab in sorted(set(tiles["fabric"])):
        idx = np.flatnonzero(tiles["fabric"] == fab)
        for i in range(0, len(idx), 32):
            j = idx[i:i + 32]
            h = pc.heatmap(tiles["X"][j], fab)
            ys.append(tiles["M"][j][:, ::step, ::step].ravel())
            ss.append(h[:, ::step, ::step].ravel())
    return float(roc_auc_score(np.concatenate(ys), np.concatenate(ss)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coreset", type=float, default=0.05, help="share of patch features kept in memory")
    ap.add_argument("--reuse-bank", action="store_true",
                    help="keep the memory banks in models/patchcore.pt and only redo calibration and scoring")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    tr, va, te = (load_tiles(s) for s in ("train", "val", "test"))
    good_tr = tr["defect_code"] == 0
    good_va = va["defect_code"] == 0
    print(f"memory bank from {good_tr.sum()} defect-free training tiles (defect labels are not used)")

    if args.reuse_bank:
        pc = PatchCore.from_state(torch.load(MODELS / "patchcore.pt", weights_only=False))
    else:
        pc = PatchCore(coreset_ratio=args.coreset)
        t0 = time.time()
        pc.fit(tr["X"][good_tr], tr["fabric"][good_tr])
        print(f"fit in {time.time() - t0:.0f}s; bank sizes: { {k: len(v) for k, v in pc.banks.items()} }")
    pc.calibrate(va["X"][good_va], va["fabric"][good_va])

    t0 = time.time()
    va_s = pc.tile_scores(va["X"], va["fabric"])
    te_s = pc.tile_scores(te["X"], te["fabric"])
    print(f"scored {len(va_s) + len(te_s)} tiles in {time.time() - t0:.0f}s")

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    torch.save(pc.state(), MODELS / "patchcore.pt")
    np.savez(REPORTS / "scores_patchcore.npz", val=va_s, test=te_s)

    report = evaluate(va, te, va_s, te_s)
    report["model"] = "PatchCore-style anomaly detection (no defect labels)"
    report["pixel_auroc_test"] = pixel_auroc(pc, te)
    report["coreset_ratio"] = pc.coreset_ratio
    (REPORTS / "patchcore.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("tile", "image", "pixel_auroc_test")}, indent=2)[:1500])


if __name__ == "__main__":
    main()
