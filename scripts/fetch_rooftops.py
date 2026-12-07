"""Fetch one square aerial image of every building's roof per year from the free GUGiK orthophotos (geoportal.gov.pl).

For every building of dataset.csv and every year the image is cut out of the orthophoto sheets: north up, PL-1992
(EPSG:2180), native pixel size (0.05, 0.10 or 0.25 m). Only the part around the building is read from the GeoTIFF sheets
(HTTP range requests), never a whole sheet (up to 1.3 GB). Nothing is masked here.

The photos are not corrected for leaning buildings, so a roof can lie up to height * --lean away from its footprint. The
square is the footprint's bounding square plus --margin-m and that distance on every side. A building without a
measured height counts as 12 m high.

A year without sheets is left out, never replaced with another year (the archive WMS of geoportal does replace it
silently, which is one reason it is not used; its terms also forbid bulk downloading). For a building and year the
finest product that covers the whole square is used, otherwise the one that covers most of it, and none that does not
cover the whole footprint. A square across sheet edges is put together from several sheets. An image that comes back
with more empty pixels than the sheets' outlines explain is an error, it is not saved.

Written to --out (default data/satellites):
    raw/{bdot_id}_{year}.jpg   the images
    manifest.csv               one row per image: flight date, pixel size, the PL-1992 coordinates of the top left corner.
                               A point (x, y) is at pixel ((x - left) / pixel_m, (top - y) / pixel_m)
    sheets.csv                 the official index of the sheets (WFS), kept so that it is asked for only once;
                               --refresh-index asks again (needed after raising --margin-m or --lean)

The manifest is written after every image. Images already in it and on disk are skipped, so a run that was stopped is
continued by starting it again. The manifest does not remember --margin-m and --lean: after changing them use --overwrite
(or another --out), or old and new squares get mixed.

Collecting in batches: --batch N takes the next N buildings that still miss an image, with all their years, then stops.
Run the same command again for the next batch. With --overwrite --batch would start over every time, so the two cannot be
combined; use --address to fetch single buildings again.

Requires requests, numpy, pillow, shapely >= 2, rasterio.

Usage:
    python scripts/fetch_rooftops.py --dry-run               # what is missing, fetches no image
    python scripts/fetch_rooftops.py --batch 50              # the next 50 buildings
    python scripts/fetch_rooftops.py                         # everything that is missing
    python scripts/fetch_rooftops.py [--batch N] [--years 2012 2020-2025] [--address "1 Maja 2" ...] [--out DIR]
                                     [--margin-m 5] [--lean 0.6] [--workers 4] [--jpeg-quality 95] [--overwrite]
                                     [--refresh-index] [--dry-run]
"""
import argparse
import csv
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# GDAL settings for reading remote files, set before rasterio is imported
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                  GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")
import numpy as np
import rasterio
import requests
import shapely
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import Polygon, box

from build_addresses import DEFAULT_BUILDINGS, load_buildings

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data/dataset.csv"
DEFAULT_OUT = ROOT / "data/satellites"
FIRST_YEAR, LAST_YEAR = 2011, 2025
DEFAULT_HEIGHT_M = 12           # no measured height, as in mask_panos.py

WFS = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ORTO/WFS/Skorowidze"
GUGIK, GML = "{http://www.gugik.gov.pl}", "{http://www.opengis.net/gml/3.2}"
EPSG = {"PL-1992": 2180, "PL-2000:S7": 2178}
COLOR = "RGB"
WFS_LIMIT = 5000
RETRIES, BACKOFF_S = 3, 2
MAX_FAILED_IN_A_ROW = 10
FULL = 0.999                    # share of the square from which it counts as covered
MAX_UNEXPLAINED_EMPTY = 0.01    # share of empty pixels beyond what the outlines leave out

SHEET_COLUMNS = ["year", "sheet", "px", "color", "crs", "date", "url", "wkt"]
MANIFEST_COLUMNS = ["bdot_id", "mpec_addresses", "year", "file", "date", "pixel_m", "size_px", "left", "top",
                    "empty_share", "sheets", "url"]


# ---- buildings ----

def square(polygon, height, margin_m, lean):
    """-> (left, bottom, right, top) in metres"""
    x0, y0, x1, y1 = polygon.bounds
    half = max(x1 - x0, y1 - y0) / 2 + margin_m + lean * (height or DEFAULT_HEIGHT_M)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - half, cy - half, cx + half, cy + half


def load_targets(dataset, margin_m, lean):
    """-> {bdot_id: {city, addresses, polygon, square}} of the buildings in dataset.csv, sorted by id"""
    missing = [str(p) for p in DEFAULT_BUILDINGS if not Path(p).exists()]
    if missing:
        sys.exit(f"BDOT files not found, unzip data/raw/BDOT10k.zip into data/raw/BDOT10k: {missing}")
    targets = {}
    with open(dataset, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["bdot_id"]:
                t = targets.setdefault(r["bdot_id"], {"city": r["city"], "addresses": set(), "height": None})
                t["addresses"].add(r["mpec_address"])
                if r["measured_height"]:
                    t["height"] = float(r["measured_height"])
    by_upper = {i.upper(): i for i in targets}
    for path in DEFAULT_BUILDINGS:
        for b in load_buildings(path):
            if b["id"].upper() in by_upper:
                t = targets[by_upper[b["id"].upper()]]
                t["polygon"] = Polygon(b["exterior"], b["holes"])
                t["square"] = square(t["polygon"], t["height"], margin_m, lean)
    without = [i for i, t in targets.items() if "polygon" not in t]
    if without:
        print(f"{len(without)} buildings have no BDOT footprint and are left out: {', '.join(without)}")
    return {i: targets[i] for i in sorted(targets) if "polygon" in targets[i]}


# ---- index of the sheets ----

def query_sheets(year, bounds):
    """-> the records of all sheets of one year that touch bounds"""
    x0, y0, x1, y1 = bounds
    crs = "urn:ogc:def:crs:EPSG::2180"      # in this notation the axes are northing, easting
    params = dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=f"gugik:SkorowidzOrtofomapy{year}",
                  BBOX=f"{y0},{x0},{y1},{x1},{crs}", SRSNAME=crs, COUNT=str(WFS_LIMIT))
    for attempt in range(RETRIES + 1):
        try:
            r = requests.get(WFS, params=params, timeout=120)
            r.raise_for_status()
            root = ET.fromstring(r.content)
            if not root.tag.endswith("FeatureCollection"):
                raise ValueError(f"unexpected answer: {r.text[:200]}")
            break
        except (requests.RequestException, ET.ParseError, ValueError) as e:
            if attempt == RETRIES:
                sys.exit(f"The sheet index cannot be read for {year}: {type(e).__name__}: {e}")
            time.sleep(BACKOFF_S * 2 ** attempt)
    rows = []
    for f in root.iter(f"{GUGIK}SkorowidzOrtofomapy{year}"):
        values = np.array(f.find(f".//{GML}posList").text.split(), dtype=float).reshape(-1, 2)
        rows.append({"year": year, "sheet": f.findtext(GUGIK + "godlo", ""), "px": f.findtext(GUGIK + "piksel"),
                     "color": f.findtext(GUGIK + "kolor", ""), "crs": f.findtext(GUGIK + "uklad_xy", ""),
                     "date": f.findtext(f"{GUGIK}akt_data/{GML}timePosition", "")[:10],
                     "url": f.findtext(GUGIK + "url_do_pobrania", ""), "wkt": Polygon(values[:, ::-1]).wkt})
    if len(rows) >= WFS_LIMIT:
        sys.exit(f"The sheet index returned {WFS_LIMIT} or more sheets for {year}, the list may be cut")
    return rows


def load_sheets(path, targets, refresh):
    """-> {year: [sheet]} of the usable (RGB) sheets, from sheets.csv or, the first time, from the index"""
    if refresh or not path.exists():
        print("Reading the sheet index ...")
        by_city = defaultdict(list)
        for t in targets.values():
            by_city[t["city"]].append(t["square"])
        rows = {}
        for squares in by_city.values():
            s = np.array(squares)
            bounds = (*s[:, :2].min(0), *s[:, 2:].max(0))
            for year in range(FIRST_YEAR, LAST_YEAR + 1):
                for row in query_sheets(year, bounds):
                    rows[row["url"]] = row
                time.sleep(0.2)
        write_csv(path, SHEET_COLUMNS, rows.values())
    sheets = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["color"] == COLOR and r["crs"] in EPSG:
                sheets[int(r["year"])].append({**r, "px": float(r["px"]),
                                               "polygon": shapely.make_valid(shapely.from_wkt(r["wkt"]))})
    return sheets


def choose(polygon, bounds, sheets):
    """-> (sheets of the best product, the one covering most of the square first; covered share of the square),
    or None when no product covers the footprint"""
    area = box(*bounds)
    products = defaultdict(list)
    for s in sheets:
        if s["polygon"].intersects(area):
            products[s["px"], s["crs"]].append(s)
    best = None
    for (px, crs), group in products.items():
        union = shapely.union_all([s["polygon"] for s in group])
        if polygon.difference(union).area > 0.001 * polygon.area:
            continue
        covered = area.intersection(union).area / area.area
        key = (covered >= FULL, 0 if covered >= FULL else covered, -px, crs == "PL-1992")
        if best is None or key > best[0]:
            best = (key, group, covered)
    if best is None:
        return None
    overlap = lambda s: s["polygon"].intersection(area).area
    return sorted((s for s in best[1] if overlap(s) > 0), key=overlap, reverse=True), best[2]


# ---- images ----

def read_square(group, bounds):
    """-> (image as an array, left, top, pixel size, share of empty pixels)"""
    px, epsg = group[0]["px"], EPSG[group[0]["crs"]]
    size = math.ceil((bounds[2] - bounds[0]) / px)
    left, top = math.floor(bounds[0] / px) * px, math.ceil(bounds[3] / px) * px
    transform = from_origin(left, top, px, px)
    out = np.zeros((3, size, size), np.uint8)
    done = np.zeros((size, size), bool)
    layers = []
    for s in group:
        with rasterio.open("/vsicurl/" + s["url"]) as src:
            # older sheets have no CRS written in them, so it comes from the index
            with WarpedVRT(src, src_crs=f"EPSG:{epsg}", crs="EPSG:2180", transform=transform, width=size, height=size,
                           resampling=Resampling.nearest if epsg == 2180 else Resampling.cubic, add_alpha=True) as vrt:
                data = vrt.read()
        rgb, valid = data[:3], (data[3] > 0) & (data[:3].max(0) > 0)
        use = valid & rasterize([s["polygon"]], out_shape=(size, size), transform=transform).astype(bool) & ~done
        out[:, use] = rgb[:, use]
        done |= use
        layers.append((rgb, valid))
    for rgb, valid in layers:           # pixels just outside every outline: the sheets reach a little over theirs
        use = valid & ~done
        out[:, use] = rgb[:, use]
        done |= use
    return np.moveaxis(out, 0, -1), left, top, px, 1 - float(done.mean())


def fetch(job, targets, raw, quality):
    """Read and save one image -> its manifest row."""
    bdot_id, year, group, covered = job
    t = targets[bdot_id]
    img, left, top, px, empty = read_square(group, t["square"])
    if empty > 1 - covered + MAX_UNEXPLAINED_EMPTY:
        raise ValueError(f"{empty:.1%} of the image is empty although the sheets cover {covered:.1%}")
    path = raw / f"{bdot_id}_{year}.jpg"
    part = path.with_suffix(".part")    # so that a stopped run leaves no half-written image
    Image.fromarray(img).save(part, "JPEG", quality=quality, subsampling=0)
    part.replace(path)
    return {"bdot_id": bdot_id, "mpec_addresses": "; ".join(sorted(t["addresses"])), "year": year, "file": path.name,
            "date": ", ".join(dict.fromkeys(s["date"] for s in group)), "pixel_m": px, "size_px": img.shape[0],
            "left": round(left, 3), "top": round(top, 3), "empty_share": round(empty, 4), "sheets": len(group),
            "url": "; ".join(s["url"] for s in group)}


# ---- csv ----

def write_csv(path, columns, rows):
    part = path.with_suffix(".part")
    with open(part, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)
    part.replace(path)


def load_manifest(path):
    """-> {(bdot_id, year): row}; the last row counts when an image was fetched twice"""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["bdot_id"], int(r["year"])): r for r in csv.DictReader(f)}


# ---- command line ----

def parse_years(values):
    years = set()
    for v in values:
        try:
            a, _, b = v.partition("-")
            span = range(int(a), int(b or a) + 1)
        except ValueError:
            sys.exit(f"--years: {v!r} is not a year or a range like 2020-2025")
        if not span or span[0] < FIRST_YEAR or span[-1] > LAST_YEAR:
            sys.exit(f"--years: {v!r} is not within {FIRST_YEAR}-{LAST_YEAR}")
        years.update(span)
    return sorted(years)


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--batch", type=positive_int, metavar="N", help="only the next N buildings that miss an image")
    ap.add_argument("--years", nargs="+", default=[f"{FIRST_YEAR}-{LAST_YEAR}"], help="years and / or ranges")
    ap.add_argument("--address", nargs="+", help="only the buildings of these MPEC addresses")
    ap.add_argument("--margin-m", type=float, default=5)
    ap.add_argument("--lean", type=float, default=0.6, help="roof shift per metre of height")
    ap.add_argument("--workers", type=positive_int, default=4, help="images at the same time; it is a public server")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--overwrite", action="store_true", help="fetch images again that are already there")
    ap.add_argument("--refresh-index", action="store_true", help="ask for the sheet index again")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, fetch no image")
    args = ap.parse_args()
    if args.batch and args.overwrite:
        ap.error("--batch cannot be combined with --overwrite, every batch would be the same buildings")
    years = parse_years(args.years)

    out = Path(args.out)
    raw, manifest_path = out / "raw", out / "manifest.csv"
    raw.mkdir(parents=True, exist_ok=True)
    targets = load_targets(args.dataset, args.margin_m, args.lean)
    sheets = load_sheets(out / "sheets.csv", targets, args.refresh_index)

    selected = list(targets)
    if args.address:
        unknown = set(args.address) - {a for t in targets.values() for a in t["addresses"]}
        if unknown:
            sys.exit(f"Not in {args.dataset}: {', '.join(sorted(unknown))}")
        selected = [i for i in selected if targets[i]["addresses"] & set(args.address)]

    manifest = load_manifest(manifest_path)
    jobs, have, unpublished = defaultdict(list), 0, Counter()
    for bdot_id in selected:
        for year in years:
            if not args.overwrite and (bdot_id, year) in manifest and (raw / manifest[bdot_id, year]["file"]).exists():
                have += 1
                continue
            found = choose(targets[bdot_id]["polygon"], targets[bdot_id]["square"], sheets[year])
            if found:
                jobs[bdot_id].append((bdot_id, year, *found))
            else:
                unpublished[year] += 1

    missing = sum(map(len, jobs.values()))
    print(f"{len(selected)} buildings: {have} images already there, {missing} to fetch (of {len(jobs)} buildings)")
    if unpublished:
        print("No orthophoto of the building published: " +
              ", ".join(f"{y} ({n} buildings)" for y, n in sorted(unpublished.items())))
    todo = [job for bdot_id in list(jobs)[:args.batch] for job in jobs[bdot_id]]
    if args.batch:
        print(f"This batch: {len(todo)} images of {min(args.batch, len(jobs))} buildings")
    if args.dry_run or not todo:
        return

    start, fetched, failed, in_a_row, stopped = time.time(), 0, [], 0, None
    new_file = not manifest_path.exists()
    pool = ThreadPoolExecutor(args.workers)
    futures = {pool.submit(fetch, job, targets, raw, args.jpeg_quality): job for job in todo}
    try:
        with open(manifest_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, MANIFEST_COLUMNS)
            if new_file:
                w.writeheader()
            for future in as_completed(futures):
                bdot_id, year = futures[future][:2]
                try:
                    row = future.result()
                except Exception as e:
                    failed.append((bdot_id, year))
                    in_a_row += 1
                    print(f"[failed] {bdot_id} {year}: {type(e).__name__}: {str(e)[:200]}")
                    if in_a_row >= MAX_FAILED_IN_A_ROW:
                        stopped = f"{in_a_row} failures in a row"
                        break
                    continue
                w.writerow(row)
                f.flush()
                in_a_row = 0
                fetched += 1
                if fetched % 50 == 0 or fetched == len(todo):
                    print(f"{fetched}/{len(todo)} images, {time.time() - start:.0f} s", flush=True)
    except KeyboardInterrupt:
        stopped = "interrupted"
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        rows = load_manifest(manifest_path)
        for future, job in futures.items():     # images that were finished while the run was being stopped
            if future.done() and not future.cancelled() and future.exception() is None:
                rows[job[0], job[1]] = future.result()
        write_csv(manifest_path, MANIFEST_COLUMNS, [rows[k] for k in sorted(rows)])

    if stopped:
        print(f"Stopped: {stopped}. Run the same command again to continue.")
    left = missing - sum((job[0], job[1]) in rows and (raw / rows[job[0], job[1]]["file"]).exists()
                         for js in jobs.values() for job in js) if not args.overwrite else None
    print(f"{fetched} fetched, {len(failed)} failed, {time.time() - start:.0f} s"
          + (f"; {left} images still to fetch" if left is not None else ""))
    if failed or stopped:
        sys.exit(1)


if __name__ == "__main__":
    main()
