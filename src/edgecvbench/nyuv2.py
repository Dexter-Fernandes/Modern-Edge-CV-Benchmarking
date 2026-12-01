"""NYU Depth V2 official 654-image test split (Eigen et al. 2014 protocol).

Source files (official NYU site):
- labelled dataset (1449 images, ~2.8 GB, MATLAB v7.3/HDF5):
  https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
- splits file with `testNdxs` (654 1-based indices into the 1449 labelled images):
  https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat

Layout written under <data-dir>/nyuv2/:
  images/<id:04d>.png   RGB, 640x480
  depths/<id:04d>.png   uint16 depth in millimetres (labelled, in-painted depth)
  test_ids.json         the 654 1-based ids
where <id> is the 1-based index into the labelled .mat (the splits.mat convention).
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Iterable

LABELED_URL = "https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"
SPLITS_URL = "https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat"
TEST_COUNT = 654
LABELED_COUNT = 1449
ROOT = Path("nyuv2")


def select_test_ids(test_ndxs: Iterable[int]) -> list[int]:
    """Validate splits.mat `testNdxs` (1-based) and return sorted unique ids."""
    ids = sorted({int(i) for i in test_ndxs})
    if len(ids) != TEST_COUNT:
        raise ValueError(f"Expected {TEST_COUNT} unique test ids, got {len(ids)}")
    if ids[0] < 1 or ids[-1] > LABELED_COUNT:
        raise ValueError(f"Test ids must be within 1..{LABELED_COUNT}")
    return ids


def validate_nyuv2(root: Path) -> dict[str, Any]:
    base = root / ROOT
    missing: list[str] = []
    ids: list[int] = []
    ids_file = base / "test_ids.json"
    if not ids_file.exists():
        missing.append(f"{ROOT}/test_ids.json")
    else:
        try:
            ids = select_test_ids(json.loads(ids_file.read_text()))
        except (ValueError, TypeError) as exc:
            missing.append(f"{ROOT}/test_ids.json valid ({exc})")
    for sub in ("images", "depths"):
        found = sum((base / sub / f"{i:04d}.png").exists() for i in ids)
        if found != TEST_COUNT:
            missing.append(f"{ROOT}/{sub}: {found}/{TEST_COUNT} files")
    return {
        "dataset": "nyuv2",
        "split": "test654",
        "status": "ready" if not missing else "missing",
        "root": str(root),
        "layout": {"path": str(ROOT), "test_count": len(ids)},
        "sources": {"labeled": LABELED_URL, "splits": SPLITS_URL},
        "missing": missing,
        "warnings": [],
    }


def download_nyuv2(root: Path, *, force: bool = False) -> list[dict[str, Any]]:
    """Download the .mat files, extract the 654 test pairs, delete the big .mat."""
    import cv2  # vision extra
    import h5py
    import numpy as np
    from scipy.io import loadmat

    base = root / ROOT
    dl = root / "downloads" / "nyuv2"
    dl.mkdir(parents=True, exist_ok=True)
    (base / "images").mkdir(parents=True, exist_ok=True)
    (base / "depths").mkdir(parents=True, exist_ok=True)
    events = []
    paths = {}
    for name, url in (("splits.mat", SPLITS_URL), ("nyu_depth_v2_labeled.mat", LABELED_URL)):
        path = dl / name
        if force or not path.exists():
            tmp = path.with_suffix(".tmp")
            with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            tmp.replace(path)
        paths[name] = path
        events.append({"file": name, "url": url, "path": str(path)})

    ids = select_test_ids(loadmat(paths["splits.mat"])["testNdxs"].ravel())
    with h5py.File(paths["nyu_depth_v2_labeled.mat"], "r") as mat:
        for i in ids:
            # HDF5 axes are transposed vs MATLAB: images (N,3,W,H), depths (N,W,H).
            rgb = np.ascontiguousarray(np.asarray(mat["images"][i - 1]).transpose(2, 1, 0))
            depth_mm = np.round(np.asarray(mat["depths"][i - 1]).T * 1000.0)
            cv2.imwrite(str(base / "images" / f"{i:04d}.png"), rgb[..., ::-1])
            cv2.imwrite(str(base / "depths" / f"{i:04d}.png"), depth_mm.astype(np.uint16))
    (base / "test_ids.json").write_text(json.dumps(ids))
    for path in paths.values():  # ponytail: re-download needed for --force; saves ~3 GB of disk
        path.unlink()
    return events
