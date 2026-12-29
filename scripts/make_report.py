"""Build reports/results.md and the figures used in the README from the saved results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fabricdefect.config import DEFECT_NAMES, FIGURES, MODELS, REPORTS  # noqa: E402
from fabricdefect.data import index_dataset, load_image, load_mask, load_tiles  # noqa: E402
from fabricdefect.metrics import image_scores, within_defect_images  # noqa: E402
from fabricdefect.patchcore import PatchCore  # noqa: E402
from fabricdefect.viz import overlay  # noqa: E402

MODELS_SHOWN = [("baseline", "Texture + random forest"), ("cnn", "ResNet-18 (supervised)"),
                ("patchcore", "PatchCore-style (no labels)")]


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def results_table(reports: dict) -> str:
    rows = ["| Model | Labels needed | Image AUROC (95% CI) | Image recall | Image false alarms | Tile AUROC | Tile AP |",
            "|---|---|---|---|---|---|---|"]
    for key, name in MODELS_SHOWN:
        r = reports[key]
        im, ti = r["image"], r["tile"]
        lo, hi = im["auroc_95ci"]
        labels = "none (good fabric only)" if key == "patchcore" else "defect masks"
        rows.append(f"| {name} | {labels} | {im['auroc']:.3f} ({lo:.2f}-{hi:.2f}) | {pct(im['recall'])} | "
                    f"{pct(im['false_positive_rate'])} | {ti['auroc']:.3f} | {ti['average_precision']:.3f} |")
    return "\n".join(rows)


def defect_table(reports: dict) -> str:
    names = sorted({n for k, _ in MODELS_SHOWN for n in reports[k]["image"]["recall_by_defect"]})
    rows = ["| Defect type | Test images | " + " | ".join(n for _, n in MODELS_SHOWN) + " |",
            "|---|---|" + "---|" * len(MODELS_SHOWN)]
    for n in names:
        cells = []
        count = 0
        for k, _ in MODELS_SHOWN:
            d = reports[k]["image"]["recall_by_defect"].get(n)
            count = d["images"] if d else count
            cells.append(f"{d['caught']}/{d['images']}" if d else "-")
        rows.append(f"| {n} | {count} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def shift_table(te: dict) -> str:
    rows = ["| Model | Tile AUROC inside defective images (95% CI) | Worst tile is the defect |",
            "|---|---|---|"]
    for key, name in MODELS_SHOWN:
        w = within_defect_images(te, np.load(REPORTS / f"scores_{key}.npz")["test"])
        lo, hi = w["tile_auroc_95ci"]
        rows.append(f"| {name} | {w['tile_auroc']:.3f} ({lo:.2f}-{hi:.2f}) | "
                    f"{round(w['top1_hit'] * w['images'])}/{w['images']} images |")
    return "\n".join(rows)


def clean_tile_gap(va: dict, te: dict) -> str:
    """Median PatchCore score of clean tiles: inside defective images vs in defect-free images."""
    sc = np.load(REPORTS / "scores_patchcore.npz")
    rows = ["| Fabric | Clean tiles in defective images | Tiles in defect-free images |", "|---|---|---|"]
    for fab in sorted(set(te["fabric"])):
        a, b = [], []
        for t, s in ((va, sc["val"]), (te, sc["test"])):
            fabric_present = ((t["X"] >= 250) | (t["X"] <= 5)).mean(axis=(1, 2)) <= 0.5
            m = (t["fabric"] == fab) & (t["y"] == 0) & fabric_present
            a += list(s[m & (t["defect_code"] != 0)])
            b += list(s[m & (t["defect_code"] == 0)])
        if a:
            rows.append(f"| {fab} | {np.median(a):.2f} | {np.median(b):.2f} |")
    return "\n".join(rows)


def roc_figure(te: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for key, name in MODELS_SHOWN:
        s = np.load(REPORTS / f"scores_{key}.npz")["test"]
        m = te["y"] >= 0
        fpr, tpr, _ = roc_curve(te["y"][m], s[m])
        axes[0].plot(fpr, tpr, label=name)
        _, si, yi, _ = image_scores(s, te["image_id"], te["defect_code"])
        fpr, tpr, _ = roc_curve(yi, si)
        axes[1].plot(fpr, tpr, label=name)
    for ax, title in zip(axes, ["Tile level (256x256 px)", "Image level (whole 4096x256 image)"]):
        ax.plot([0, 1], [0, 1], color="0.7", lw=1, ls="--")
        ax.set(title=title, xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
        ax.grid(alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=9)
    fig.suptitle("ROC curves on the held-out test images")
    fig.tight_layout()
    fig.savefig(FIGURES / "roc.png", dpi=130)
    plt.close(fig)


def example_figure(n: int = 4) -> None:
    """Test images with the defect: input crop, ground-truth outline, and the anomaly heatmap."""
    split = json.loads((REPORTS.parent / "data" / "split.json").read_text())
    pc = PatchCore.from_state(torch.load(MODELS / "patchcore.pt", weights_only=False))
    test_ids = set(split["test"])
    cands = [im for im in index_dataset() if im.image_id in test_ids and im.defective and im.mask_paths]
    # Pick different defect types so the figure shows variety.
    seen, chosen = set(), []
    for im in sorted(cands, key=lambda i: i.image_id):
        if im.defect_code not in seen:
            seen.add(im.defect_code)
            chosen.append(im)
        if len(chosen) == n:
            break
    fig, axes = plt.subplots(len(chosen), 2, figsize=(10, 2.3 * len(chosen)))
    for row, im in zip(np.atleast_2d(axes), chosen):
        arr = load_image(im.path)
        mask = load_mask(im, arr.shape)
        cx = int(np.flatnonzero(mask.any(axis=0)).mean())
        x0 = int(np.clip(cx - 384, 0, arr.shape[1] - 768))
        x0 -= x0 % 256  # line the crop up with tiles: 3 tiles
        crop = arr[:, x0:x0 + 768]
        tiles = np.stack([crop[:, i:i + 256] for i in range(0, 768, 256)])
        heat = np.concatenate(list(pc.heatmap(tiles, im.fabric)), axis=1)
        row[0].imshow(crop, cmap="gray", vmin=0, vmax=255)
        row[0].contour(mask[:, x0:x0 + 768], levels=[0.5], colors="lime", linewidths=1)
        row[0].set_title(f"{im.image_id}: {DEFECT_NAMES[im.defect_code]} (green = true defect)", fontsize=9)
        row[1].imshow(overlay(crop, heat))
        row[1].set_title("Anomaly heatmap (model never saw a defect)", fontsize=9)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "examples.png", dpi=110)
    plt.close(fig)


def training_figure(cnn: dict) -> None:
    h = cnn["training"]["history"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot([e["epoch"] for e in h], [e["loss"] for e in h], label="train loss")
    ax2 = ax.twinx()
    ax2.plot([e["epoch"] for e in h], [e["val_ap"] for e in h], color="C1", label="val AP")
    ax.set(xlabel="epoch", ylabel="train loss")
    ax2.set_ylabel("validation average precision")
    fig.legend(loc="upper center", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "cnn_training.png", dpi=120)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    reports = {k: json.loads((REPORTS / f"{k}.json").read_text()) for k, _ in MODELS_SHOWN}
    latency = json.loads((REPORTS / "latency.json").read_text())
    va, te = load_tiles("val"), load_tiles("test")
    roc_figure(te)
    example_figure()
    training_figure(reports["cnn"])

    n_img = len(set(te["image_id"]))
    n_def = len({i for i, c in zip(te["image_id"], te["defect_code"]) if c})
    md = [
        "# Results",
        "",
        f"Held-out test split: {n_img} images ({n_def} with a defect, {n_img - n_def} without), "
        f"{int((te['y'] >= 0).sum())} tiles. Thresholds were chosen on the validation split, never on test.",
        "",
        "## Main comparison",
        "",
        results_table(reports),
        "",
        f"PatchCore-style pixel-level AUROC on test: {reports['patchcore']['pixel_auroc_test']:.3f}",
        "",
        "## Shortcut check: comparing tiles inside the same defective image",
        "",
        "In AITEX, defective and defect-free images of some fabrics were not captured identically, so a",
        "model can tell them apart without finding the defect. The PatchCore-style model is affected: on",
        "fabrics 00 and 02, even the clean parts of defective images score far above defect-free images",
        "(median score, validation + test, clean tiles only, leaving out tiles that are mostly blank",
        "background with no fabric in them):",
        "",
        clean_tile_gap(va, te),
        "",
        "The ResNet-18 is not affected, because it was trained with clean tiles from defective images",
        "labelled as clean. The scores below compare tiles of the same image only, which removes the",
        "shortcut:",
        "",
        shift_table(te),
        "",
        "## Defective test images caught, by defect type",
        "",
        defect_table(reports),
        "",
        "## Speed on CPU (one 4096x256 image)",
        "",
        "| Model | Time |",
        "|---|---|",
        f"| ResNet-18, PyTorch | {latency['cnn_pytorch_ms_per_image']:.0f} ms |",
        f"| ResNet-18, ONNX Runtime | {latency['cnn_onnx_ms_per_image']:.0f} ms |",
        f"| PatchCore-style, PyTorch | {latency['patchcore_pytorch_ms_per_image']:.0f} ms |",
        "",
        f"ONNX model: {latency['onnx_file_mb']} MB; largest difference from PyTorch: {latency['onnx_max_abs_diff']:.1e}.",
        "",
    ]
    (REPORTS / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
