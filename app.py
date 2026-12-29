"""Demo: upload a fabric image (or pick a test image) and see where the defects are.

    streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from fabricdefect.config import DATA_RAW, DEFECT_NAMES, SPLIT_FILE  # noqa: E402
from fabricdefect.data import index_dataset, parse_name  # noqa: E402
from fabricdefect.inference import Inspector, prepare  # noqa: E402
from fabricdefect.viz import overlay  # noqa: E402

st.set_page_config(page_title="Fabric defect inspection", layout="wide")


@st.cache_resource
def inspector() -> Inspector:
    return Inspector()


@st.cache_data
def test_images() -> dict[str, str]:
    """Test-split images only, so the demo never shows images the models trained on."""
    if not SPLIT_FILE.exists():
        return {}
    test_ids = set(json.loads(SPLIT_FILE.read_text())["test"])
    out = {}
    for im in index_dataset(DATA_RAW):
        if im.image_id in test_ids:
            kind = DEFECT_NAMES.get(im.defect_code, "No defect")
            out[f"{im.image_id}  (fabric {im.fabric}, {kind})"] = str(im.path)
    return dict(sorted(out.items(), key=lambda kv: (kv[0].endswith("No defect)"), kv[0])))


st.title("Fabric defect inspection")
st.caption("ResNet-18 classifier (supervised) for the pass/fail decision, plus a PatchCore-style "
           "anomaly map (trained on defect-free fabric only) to show where the problem is.")

insp = inspector()
left, right = st.columns([1, 2])
with left:
    source = st.radio("Image", ["Test image", "Upload"], horizontal=True)
    path, name = None, None
    if source == "Test image":
        options = test_images()
        if not options:
            st.warning("No test images found. Run scripts/download_data.py and the training scripts first.")
            st.stop()
        label = st.selectbox("Choose a test image", list(options))
        path, name = options[label], Path(options[label]).stem
        image = Image.open(path)
    else:
        up = st.file_uploader("Fabric image (grayscale works best)", type=["png", "jpg", "jpeg", "bmp"])
        if up is None:
            st.stop()
        image, name = Image.open(up), Path(up.name).stem
    parsed = parse_name(name)
    default_fab = parsed[2] if parsed and parsed[2] in insp.fabrics else insp.fabrics[0]
    fabric = st.selectbox("Fabric type", insp.fabrics, index=insp.fabrics.index(default_fab),
                          help="Each fabric has its own memory of what good cloth looks like.")

arr = prepare(image)
result = insp.inspect(arr, fabric)
heat = result.pop("_heatmap")

with right:
    if result["verdict"] == "DEFECT":
        st.error(f"DEFECT found (classifier score {result['cnn']['image_score']:.2f}, "
                 f"threshold {result['cnn']['threshold']:.2f})")
    else:
        st.success(f"OK (classifier score {result['cnn']['image_score']:.2f}, "
                   f"threshold {result['cnn']['threshold']:.2f})")
    st.write(f"Anomaly score {result['anomaly']['image_score']:.1f} "
             f"(flags at {result['anomaly']['threshold']:.1f}): "
             f"{'unusual area found' if result['anomaly']['defect'] else 'looks like normal fabric'}")
    st.image(arr, caption="Input", width="stretch", clamp=True)
    st.image(overlay(arr, heat), caption="Anomaly heatmap (brighter = less like good fabric)",
             width="stretch")
    flagged = [t["x"] for t in result["tiles"] if t["flagged"]]
    if flagged:
        st.write("Classifier flagged tiles starting at x = " + ", ".join(map(str, flagged)) + " px")
    if parsed and parsed[1] != 0 and path:
        st.caption(f"Ground truth: {DEFECT_NAMES.get(parsed[1], parsed[1])}")
    with st.expander("JSON result (what an ERP quality screen would store)"):
        st.json(result)
