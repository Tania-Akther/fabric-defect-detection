"""Model 2: supervised deep learning. Fine-tune a pretrained ResNet-18 on labelled tiles."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fabricdefect.cnn import TileClassifier, augment, predict, to_tensor  # noqa: E402
from fabricdefect.config import MODELS, REPORTS, SEED  # noqa: E402
from fabricdefect.data import load_tiles  # noqa: E402
from fabricdefect.metrics import evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--pos-share", type=float, default=0.3, help="share of defective tiles in each batch")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    gen = torch.Generator().manual_seed(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    tr, va, te = (load_tiles(s) for s in ("train", "val", "test"))
    keep = tr["y"] >= 0
    X, y = tr["X"][keep], tr["y"][keep].astype(np.float32)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    print(f"train tiles: {len(pos)} defective, {len(neg)} clean")

    # Defects are rare, so every epoch is resampled to hold about pos_share defective tiles.
    w = np.where(y == 1, args.pos_share / len(pos), (1 - args.pos_share) / len(neg))
    w /= w.sum()

    model = TileClassifier(pretrained=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(y) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    vm = va["y"] >= 0
    best_ap, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        order = rng.choice(len(y), size=(len(y) // args.batch) * args.batch, replace=True, p=w)
        for i in range(0, len(order), args.batch):
            idx = order[i:i + args.batch]
            xb = augment(to_tensor(X[idx]), gen)
            yb = torch.from_numpy(y[idx])
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        val_p = predict(model, va["X"][vm])
        val_ap = average_precision_score(va["y"][vm], val_p)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_ap": float(val_ap)})
        print(f"epoch {epoch:2d}  loss {np.mean(losses):.4f}  val AP {val_ap:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        if val_ap > best_ap:
            best_ap = val_ap
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    torch.save(best_state, MODELS / "cnn_resnet18.pt")

    va_s, te_s = predict(model, va["X"]), predict(model, te["X"])
    np.savez(REPORTS / "scores_cnn.npz", val=va_s, test=te_s)
    report = evaluate(va, te, va_s, te_s)
    report["model"] = "ResNet-18 fine-tuned (supervised)"
    report["training"] = {"epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                          "best_val_ap": float(best_ap), "history": history}
    (REPORTS / "cnn.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("tile", "image")}, indent=2)[:1500])


if __name__ == "__main__":
    main()
