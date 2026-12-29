"""Paths and settings shared by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_CACHE = ROOT / "data" / "cache"
SPLIT_FILE = ROOT / "data" / "split.json"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42

# AITEX images are 4096 x 256 grayscale. We cut each one into 16 square tiles.
TILE = 256

# A tile counts as defective when its mask has at least this many defect pixels.
# AITEX defects are tiny (half the defective images have under 100 defect pixels in
# total), so the bar is low. Tiles with 1-4 pixels only touch the edge of a defect;
# they are left out of tile-level training and scoring (they still count in the
# image-level result, where the whole image is judged).
MIN_DEFECT_PIXELS = 5

# Defect codes from the AITEX documentation.
DEFECT_NAMES = {
    2: "Broken end",
    6: "Broken yarn",
    10: "Broken pick",
    16: "Weft curling",
    19: "Fuzzyball",
    22: "Cut selvage",
    23: "Crease",
    25: "Warp ball",
    27: "Knots",
    29: "Contamination",
    30: "Nep",
    36: "Weft crack",
}
