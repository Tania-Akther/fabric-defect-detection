"""Download and unpack the AITEX Fabric Image Database (AFID) into data/raw.

The images are not stored in this repository. They belong to AITEX; if you use them,
please cite: J. Silvestre-Blanes, T. Albero-Albero, I. Miralles, R. Pérez-Llorens,
J. Moreno, "AFID: a public fabric image database for defect detection", AUTEX Research
Journal, No. 4, 2019. https://www.aitex.es/afid/

The AITEX server can be slow, so each archive is fetched in parallel parts.
"""
from __future__ import annotations

import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import py7zr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fabricdefect.config import DATA_RAW  # noqa: E402

BASE = "https://www.aitex.es/wp-content/uploads/2019/07/"
ARCHIVES = ["Defect_images.7z", "NODefect_images.7z", "Mask_images.7z"]
PARTS = 8


def _size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def _get_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    if len(data) != end - start + 1:
        raise IOError(f"short read for bytes {start}-{end} of {url}")
    return data


def download(name: str) -> Path:
    dest = DATA_RAW / name
    url = BASE + name
    total = _size(url)
    if dest.exists() and dest.stat().st_size == total:
        print(f"{name}: already downloaded")
        return dest
    step = -(-total // PARTS)
    ranges = [(i, min(i + step, total) - 1) for i in range(0, total, step)]
    print(f"{name}: {total / 1e6:.1f} MB in {len(ranges)} parts ...")
    with ThreadPoolExecutor(len(ranges)) as pool:
        chunks = list(pool.map(lambda r: _get_range(url, *r), ranges))
    dest.write_bytes(b"".join(chunks))
    return dest


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        path = download(name)
        with py7zr.SevenZipFile(path) as z:
            z.extractall(DATA_RAW)
        print(f"{name}: unpacked")
    n = sum(1 for p in DATA_RAW.rglob("*.png") if "_mask" not in p.stem)
    print(f"done: {n} fabric images in {DATA_RAW}")


if __name__ == "__main__":
    main()
