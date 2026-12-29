"""Model 1: classic baseline. Texture features + random forest (supervised)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fabricdefect.config import DATA_CACHE, MODELS, REPORTS, SEED  # noqa: E402
from fabricdefect.data import load_tiles  # noqa: E402
from fabricdefect.features import features_for  # noqa: E402
from fabricdefect.metrics import evaluate  # noqa: E402


def cached_features(split: str, X: np.ndarray) -> np.ndarray:
    path = DATA_CACHE / f"features_{split}.npy"
    if path.exists():
        return np.load(path)
    F = features_for(X)
    np.save(path, F)
    return F


def main() -> None:
    tr, va, te = (load_tiles(s) for s in ("train", "val", "test"))
    t0 = time.time()
    Ftr, Fva, Fte = (cached_features(s, d["X"]) for s, d in (("train", tr), ("val", va), ("test", te)))
    print(f"features: {Ftr.shape[1]} per tile, {time.time() - t0:.0f}s")

    keep = tr["y"] >= 0
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED)
    t0 = time.time()
    rf.fit(Ftr[keep], tr["y"][keep])
    print(f"trained in {time.time() - t0:.0f}s")

    va_s, te_s = rf.predict_proba(Fva)[:, 1], rf.predict_proba(Fte)[:, 1]
    report = evaluate(va, te, va_s, te_s)
    report["model"] = "Texture features + random forest"
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump(rf, MODELS / "baseline_rf.joblib")
    np.savez(REPORTS / "scores_baseline.npz", val=va_s, test=te_s)
    (REPORTS / "baseline.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("tile", "image")}, indent=2)[:1500])


if __name__ == "__main__":
    main()
