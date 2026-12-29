"""Export the ResNet-18 classifier to ONNX, check it matches PyTorch, and time both models on CPU."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fabricdefect.cnn import TileClassifier, to_tensor  # noqa: E402
from fabricdefect.config import MODELS, REPORTS  # noqa: E402
from fabricdefect.data import load_tiles  # noqa: E402
from fabricdefect.patchcore import PatchCore  # noqa: E402


def median_ms(fn, runs: int = 20) -> float:
    fn()  # warm-up
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main() -> None:
    model = TileClassifier(pretrained=False)
    model.load_state_dict(torch.load(MODELS / "cnn_resnet18.pt", weights_only=True))
    model.eval()
    onnx_path = MODELS / "cnn_resnet18.onnx"
    dummy = torch.zeros(1, 1, 256, 256)
    torch.onnx.export(model, (dummy,), str(onnx_path), input_names=["tiles"], output_names=["logits"],
                      dynamic_axes={"tiles": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                      dynamo=False)

    te = load_tiles("test")
    image_tiles = te["X"][:16]  # one full 4096x256 image = 16 tiles
    x = to_tensor(image_tiles)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"tiles": x.numpy()})[0]
    max_diff = float(np.abs(ref - got).max())
    print(f"ONNX vs PyTorch max logit difference: {max_diff:.2e}")

    pc = PatchCore.from_state(torch.load(MODELS / "patchcore.pt", weights_only=False))
    fab = str(te["fabric"][0])
    with torch.no_grad():
        latency = {
            "cnn_pytorch_ms_per_image": median_ms(lambda: model(x)),
            "cnn_onnx_ms_per_image": median_ms(lambda: sess.run(None, {"tiles": x.numpy()})),
            "patchcore_pytorch_ms_per_image": median_ms(lambda: pc.anomaly_maps(image_tiles, fab), runs=10),
        }
    latency["onnx_max_abs_diff"] = max_diff
    latency["onnx_file_mb"] = round(onnx_path.stat().st_size / 1e6, 1)
    latency["note"] = "One AITEX image (4096x256 px, 16 tiles), batch of 16, CPU only, median of repeated runs."
    (REPORTS / "latency.json").write_text(json.dumps(latency, indent=2))
    print(json.dumps(latency, indent=2))


if __name__ == "__main__":
    main()
