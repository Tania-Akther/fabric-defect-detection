"""Inspect fabric images from the command line and print JSON results.

    python scripts/predict.py data/raw/Defect_images/0030_019_02.png
    python scripts/predict.py photo.png --fabric 02 --overlay out.png

The fabric code is read from AITEX file names; for other files pass --fabric.
The JSON is shaped so another system (for example an ERP quality-control screen)
can store one inspection record per image.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fabricdefect.data import parse_name  # noqa: E402
from fabricdefect.inference import Inspector, prepare  # noqa: E402
from fabricdefect.viz import overlay  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--fabric", help="fabric code, e.g. 02 (default: from the AITEX file name)")
    ap.add_argument("--overlay", type=Path, help="save a heatmap image (only with one input image)")
    args = ap.parse_args()

    insp = Inspector()
    results = []
    for path in args.images:
        parsed = parse_name(path.stem)
        fabric = args.fabric or (parsed[2] if parsed else None)
        if fabric not in insp.fabrics:
            sys.exit(f"{path}: unknown fabric {fabric!r}; pass --fabric, one of {insp.fabrics}")
        arr = prepare(Image.open(path))
        r = insp.inspect(arr, fabric)
        heat = r.pop("_heatmap")
        if args.overlay and len(args.images) == 1:
            Image.fromarray(overlay(arr, heat)).save(args.overlay)
        results.append({"file": str(path), **r})
    print(json.dumps(results if len(results) > 1 else results[0], indent=2))


if __name__ == "__main__":
    main()
