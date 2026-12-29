# Results

Held-out test split: 48 images (20 with a defect, 28 without), 768 tiles. Thresholds were chosen on the validation split, never on test.

## Main comparison

| Model | Labels needed | Image AUROC (95% CI) | Image recall | Image false alarms | Tile AUROC | Tile AP |
|---|---|---|---|---|---|---|
| Texture + random forest | defect masks | 0.814 (0.69-0.92) | 100.0% | 53.6% | 0.771 | 0.242 |
| ResNet-18 (supervised) | defect masks | 0.912 (0.79-1.00) | 80.0% | 3.6% | 0.978 | 0.946 |
| PatchCore-style (no labels) | none (good fabric only) | 0.907 (0.79-0.99) | 90.0% | 25.0% | 0.834 | 0.238 |

PatchCore-style pixel-level AUROC on test: 0.899

## Shortcut check: comparing tiles inside the same defective image

In AITEX, defective and defect-free images of some fabrics were not captured identically, so a
model can tell them apart without finding the defect. The PatchCore-style model is affected: on
fabrics 00 and 02, even the clean parts of defective images score far above defect-free images
(median score, validation + test, clean tiles only, leaving out tiles that are mostly blank
background with no fabric in them):

| Fabric | Clean tiles in defective images | Tiles in defect-free images |
|---|---|---|
| 00 | 7.51 | -0.14 |
| 01 | 0.80 | -0.18 |
| 02 | 3.57 | -0.59 |
| 03 | 0.26 | -0.07 |
| 04 | -0.02 | -0.36 |
| 06 | -0.52 | -0.16 |

The ResNet-18 is not affected, because it was trained with clean tiles from defective images
labelled as clean. The scores below compare tiles of the same image only, which removes the
shortcut:

| Model | Tile AUROC inside defective images (95% CI) | Worst tile is the defect |
|---|---|---|
| Texture + random forest | 0.672 (0.59-0.81) | 9/20 images |
| ResNet-18 (supervised) | 0.976 (0.91-1.00) | 17/20 images |
| PatchCore-style (no labels) | 0.666 (0.53-0.79) | 9/20 images |

## Defective test images caught, by defect type

| Defect type | Test images | Texture + random forest | ResNet-18 (supervised) | PatchCore-style (no labels) |
|---|---|---|---|---|
| Broken end | 2 | 2/2 | 2/2 | 2/2 |
| Broken pick | 2 | 2/2 | 2/2 | 2/2 |
| Broken yarn | 4 | 4/4 | 4/4 | 4/4 |
| Cut selvage | 1 | 1/1 | 1/1 | 1/1 |
| Fuzzyball | 7 | 7/7 | 4/7 | 5/7 |
| Nep | 2 | 2/2 | 1/2 | 2/2 |
| Warp ball | 2 | 2/2 | 2/2 | 2/2 |

## Speed on CPU (one 4096x256 image)

| Model | Time |
|---|---|
| ResNet-18, PyTorch | 320 ms |
| ResNet-18, ONNX Runtime | 182 ms |
| PatchCore-style, PyTorch | 785 ms |

ONNX model: 44.7 MB; largest difference from PyTorch: 2.4e-06.
