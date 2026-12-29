# Fabric Defect Detection

Finding weaving defects (broken yarn, knots, fuzzyballs, neps and more) in images of fabric,
with three approaches compared on the same held-out test images:

1. **Classic computer vision:** hand-made texture features and a random forest.
2. **Supervised deep learning:** a pretrained ResNet-18 fine-tuned on labeled tiles.
3. **Unsupervised anomaly detection** in the style of PatchCore. It learns only from
   **defect-free** fabric and needs no defect labels at all.

I work on ERP software for a garments manufacturer, where fabric inspection is still mostly
done by eye. This project asks a practical question: how far can a model that runs on an
ordinary CPU go, and what does it need from the factory (labeled defects, or just good cloth)?

## Results

Held-out test split: 48 images (20 defective, 28 defect-free). Thresholds were set on the
validation split. Full tables: [reports/results.md](reports/results.md).

| Model | Labels needed | Image AUROC (95% CI) | Defective images caught | False alarms on good images | Tile AUROC inside defective images | Worst tile is the defect |
|---|---|---|---|---|---|---|
| Texture + random forest | defect masks | 0.814 (0.69-0.92) | 20/20 | 15/28 (54%) | 0.672 | 9/20 |
| **ResNet-18 (supervised)** | defect masks | **0.912** (0.79-1.00) | 16/20 | **1/28 (4%)** | **0.976** | **17/20** |
| PatchCore-style | none (good fabric only) | 0.907 (0.79-0.99) | 18/20 | 7/28 (25%) | 0.666 | 9/20 |

On CPU (Intel Core Ultra 7, no GPU), the ONNX ResNet-18 checks one full 4096 x 256 image
in **182 ms**: fast enough for an inspection station.

![ROC curves](reports/figures/roc.png)

### What I learned

1. **The fine-tuned ResNet-18 is the model to use.** It catches 16 of 20 defective test images
   with one false alarm in 28 good images. Inside a defective image it ranks the defective
   tile highest 17 times out of 20, so it is finding the defect, not just the image.
2. **The unsupervised model looked as good as the supervised one, but it isn't.** At image
   level, PatchCore scores 0.907 without seeing a single defect. Then I checked the clean parts of
   defective images. On fabrics 00 and 02 they score far above defect-free images (median 7.5
   and 3.6, against about 0). In this dataset the defective and defect-free photos of those
   fabrics were not captured the same way, and the anomaly model picks up on that difference.
   Comparing tiles inside the same image removes the shortcut, and PatchCore drops to 0.67.
   The ResNet-18 is not fooled because it was trained on clean tiles *from defective images*.
   For a factory: an anomaly model needs reference cloth photographed exactly like production
   cloth, or its alarms will mean "different camera day", not "defect".
3. **Small defects are the hard part.** Fuzzyballs and neps can be under 20 pixels. Most of the
   misses are these: the ResNet-18 caught 4 of 7 fuzzyball images and 1 of 2 nep images.
4. **Hand-made features are not enough here.** The texture baseline only catches every defect
   by flagging half of the good images too.

### Where the anomaly model looks

The PatchCore-style heatmap, from a model that never saw a defect. The first two rows are clear
hits. The last two are misses: a fuzzyball of a few pixels, and a faint broken pick.

![Example heatmaps](reports/figures/examples.png)

## How it works

**Data.** [AITEX Fabric Image Database](https://www.aitex.es/afid/): 246 grayscale images
(4096 x 256 px) of 7 fabric types; 106 contain one of 12 defect types and come with a pixel mask.
Each image is cut into 16 tiles of 256 x 256 px.

**Split.** 60 / 20 / 20 by **whole image**, stratified by fabric type and defect / no defect
([data/split.json](data/split.json)). Splitting by tile would put neighbouring tiles of the same
image in training and test, which inflates the scores. Every threshold is chosen on the validation
split. The test split is used once, for the numbers above.

**Labels.** A tile counts as defective if its mask has at least 5 defect pixels. Defects here are
tiny: half the defective images have under 100 defect pixels out of about a million. Tiles with
1-4 pixels are left out of tile-level scoring only. An image's score is its worst tile's score.

**Models.**

| | Input | Training | Output |
|---|---|---|---|
| Texture + random forest | 48 numbers per tile: LBP texture histograms, intensity and edge statistics, and how much the most unusual 32 x 32 block differs from the rest | 500 trees, class-balanced | defect probability |
| ResNet-18 | the tile (ImageNet weights, grayscale repeated to 3 channels) | 15 epochs, AdamW, one-cycle LR; each batch resampled to about 30% defective tiles; flips, brightness, contrast and noise augmentation (no rotation, since warp and weft direction is fixed on a loom); best epoch by validation AP | defect probability |
| PatchCore-style | ResNet-18 layer2 + layer3 features for every 8 x 8 patch | none: stores a memory bank of 5% of the patch features from defect-free training tiles (greedy coreset), **one bank per fabric** | distance to the nearest good patch, scaled per fabric on good validation tiles; gives a pixel heatmap |

**Deployment.** The ResNet-18 is exported to ONNX with its preprocessing built in, and checked
against PyTorch. `scripts/predict.py` returns a JSON record per image (verdict, scores, flagged
tiles) that a quality-control screen in an ERP could store directly.

## Run it

Python 3.12. CPU only; no GPU needed.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python scripts/download_data.py     # about 180 MB from aitex.es
python scripts/train_baseline.py    # about 1 minute
python scripts/train_cnn.py         # about 40 minutes on CPU
python scripts/train_patchcore.py   # about 50 minutes (mostly choosing the coreset)
python scripts/export_onnx.py       # ONNX export, parity check, CPU timing
python scripts/make_report.py       # reports/results.md and figures

python scripts/predict.py data/raw/Defect_images/0030_019_02.png --overlay heat.png
streamlit run app.py                # demo app
pytest                              # unit tests
```

## Project layout

```
src/fabricdefect/
  data.py        file names, masks, tiles, image-level split
  features.py    texture features for the baseline
  cnn.py         ResNet-18 classifier and augmentation
  patchcore.py   patch features, coreset, memory banks, heatmaps
  metrics.py     tile/image metrics, thresholds, bootstrap intervals
  inference.py   loads the trained models for predict.py and the app
scripts/         download, train, export, report, predict
reports/         results.md, JSON results per model, figures
app.py           Streamlit demo
tests/           unit tests
```

## Limits

- **Small test set.** 48 test images, 20 of them defective. The 95% intervals in the table come
  from resampling whole images (1,000 bootstrap rounds) and they are wide. Treat differences
  inside them as unproven.
- **Capture differences in the dataset.** See "What I learned", point 2. Image-level scores of
  models that never saw clean tiles from defective images are inflated on this dataset.
- **One dataset, one camera setup.** Real lines vary in lighting, fabric and camera. A model
  would need to be checked on the factory's own images before use.
- **Rare defect types.** Several defect types have only one or two test images, so per-type
  numbers are anecdotes, not estimates.
- **Fabric type must be known.** The anomaly model keeps one memory bank per fabric, which fits a
  production line (it knows what it is weaving) but not a mixed pile of images.

## Data and citation

The images belong to AITEX and are **not** included here; `scripts/download_data.py` fetches them
from the AITEX website. If you use them, please cite:

> J. Silvestre-Blanes, T. Albero-Albero, I. Miralles, R. Pérez-Llorens, J. Moreno.
> *AFID: a public fabric image database for defect detection.* AUTEX Research Journal, No. 4, 2019.

The PatchCore idea comes from K. Roth et al., *Towards Total Recall in Industrial Anomaly
Detection*, CVPR 2022. This is a simplified re-implementation, not the authors' code.

Code: MIT license.
