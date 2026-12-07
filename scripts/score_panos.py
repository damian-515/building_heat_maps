"""Give every Street View photo a quality score and write it to the manifest as a `quality` column.

The score is `score_geo` of notebooks/score_panos.ipynb, computed from the masks mask_panos.py saved under --root:
    semantic/   {stem}_semantic.png    what SegFormer calls a building
    projection/ {stem}_projection.png  where the target building should be (its projected footprint)

For every photo:
    coverage        = |semantic & projection| / |projection|   how much of the target building is seen as building
    projection_size = |projection| / photo area                how large the target building is in the photo
Each component is normalized to 0-1 (NORMALIZE), bent by a convex curve x' = x ** k (CURVES), and the two are
combined with a weighted geometric mean (weights WEIGHTS, W = w_cov + w_size):
    quality = cov' ** (w_cov / W) * size' ** (w_size / W)
so a photo where either component is 0 gets 0.

With "minmax" normalization the bounds come from all scored photos, so the photo with the lowest coverage (or
the smallest projection) gets quality 0. Scores are relative to this set of photos and change when photos are
added; re-run the script after fetching or masking new photos.

Photos without both masks, or with an empty projection, get an empty `quality`. The manifest keeps all its
rows and columns; `quality` is added as the last column (so fetch_panos.py can keep appending rows) or
overwritten when it is already there. The file is replaced only after the new one is fully written.

Requires numpy and pillow.

Usage:
    python scripts/score_panos.py [--root data/gsv] [--raw data/gsv/raw] [--column quality] [--dry-run]
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "data/gsv"
DEFAULT_RAW = ROOT / "data/gsv/raw"

# the settings of notebooks/score_panos.ipynb
WEIGHTS = {"coverage": 0.8, "projection_size": 0.2}
NORMALIZE = {"coverage": "minmax", "projection_size": "minmax"}    # "minmax", "max", (low, high) or None
CURVES = {"coverage": 1.3, "projection_size": 1.2}


def saved_mask(root, stage, stem):
    """The mask PNG of mask_panos.py as a boolean array (white = True), or None when it is missing."""
    path = Path(root) / stage / f"{stem}_{stage}.png"
    if not path.exists():
        return None
    with Image.open(path) as img:
        return np.array(img.convert("L")) > 127


def measure(root, stem):
    """-> (coverage, projection_size) of one photo, or None when a mask is missing or the projection is empty."""
    semantic, projection = saved_mask(root, "semantic", stem), saved_mask(root, "projection", stem)
    if semantic is None or projection is None or not projection.any():
        return None
    return (semantic & projection).sum() / projection.sum(), projection.mean()


def normalize(values, how):
    """Map raw values to 0-1; the bounds of "minmax" and "max" come from the values themselves."""
    values = np.asarray(values, dtype=float)
    if how is None:
        return values
    if how == "minmax":
        low, high = values.min(), values.max()
    elif how == "max":
        low, high = 0.0, values.max()
    else:
        low, high = how
    if not high > low:                 # all values equal: nothing to tell apart
        return np.ones_like(values)
    return np.clip((values - low) / (high - low), 0, 1)


def score_geo(coverage, projection_size):
    """Weighted geometric mean of the normalized, curved components (score_geo of the notebook)."""
    components = {"coverage": coverage, "projection_size": projection_size}
    used = {c: w for c, w in WEIGHTS.items() if w}
    total = sum(used.values())
    score = np.ones(len(coverage))
    for c, w in used.items():
        score *= (normalize(components[c], NORMALIZE[c]) ** CURVES[c]) ** (w / total)
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="folder with the semantic/ and projection/ masks")
    ap.add_argument("--raw", default=str(DEFAULT_RAW), help="folder with manifest.csv")
    ap.add_argument("--column", default="quality", help="name of the manifest column the score is written to")
    ap.add_argument("--dry-run", action="store_true", help="print the summary, do not write the manifest")
    args = ap.parse_args()

    manifest_path = Path(args.raw) / "manifest.csv"
    with open(manifest_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns, rows = list(reader.fieldnames), list(reader)
    if args.column not in columns:
        columns.append(args.column)

    measured = {}          # row index -> (coverage, projection_size)
    for i, row in enumerate(rows):
        m = measure(args.root, Path(row["file"]).stem)
        if m is not None:
            measured[i] = m
        if (i + 1) % 1000 == 0:
            print(f"measured {i + 1} / {len(rows)}")
    if not measured:
        raise SystemExit(f"no photo of {manifest_path} has both masks under {args.root}")

    index = list(measured)
    coverage, projection_size = (np.array(v) for v in zip(*measured.values()))
    scores = dict(zip(index, score_geo(coverage, projection_size)))
    for i, row in enumerate(rows):
        row[args.column] = f"{scores[i]:.4f}" if i in scores else ""

    q = np.array(list(scores.values()))
    print(f"{len(rows)} photos in the manifest, {len(scores)} scored, {len(rows) - len(scores)} without masks")
    print(f"{args.column}: min {q.min():.3f}  25% {np.percentile(q, 25):.3f}  median {np.median(q):.3f}  "
          f"75% {np.percentile(q, 75):.3f}  max {q.max():.3f}")
    if args.dry_run:
        return

    tmp = manifest_path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, manifest_path)
    print(f"wrote {args.column} to {manifest_path}")


if __name__ == "__main__":
    main()
