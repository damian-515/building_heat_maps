"""Download the Street View photos of the panoramas in panos_3_final.csv, with guards against
spending too much (Street View Static API image requests are billed; metadata requests are not).

For every building the nearest MAX_PHOTOS_PER_BUILDING panoramas (by distance_m, front and back together)
are chosen, whatever the rest of the file holds (panoramas of users, official = 0, are never chosen, so they
take no place among the nearest and nothing is paid for them), and aimed as the file says (heading, pitch, fov;
640x640).
Photos go to data/gsv/raw/{bdot_id}_{pano_id}.jpg and every download is written at once to
data/gsv/raw/manifest.csv. A building is one address for this purpose (an MPEC address that shares a
building shares its photos).

Nothing is requested for a photo that is already collected, checked before every request and before the
run is planned:
  - the same panorama for the same building is already in the output folder (the file exists), or is in
    one of the --known manifests (none by default) with its image
    still on disk. A panorama that was collected for another building is NOT skipped by default, since
    another building needs another heading, pitch and fov of it; --pano-once skips those as well.
  - a photo that is already collected still counts towards the building's limit of 10, so a building never
    ends up with more than 10 photos, however often the script is run.

Guards:
  - --dry-run prints the plan and makes no request; otherwise the plan is printed and has to be
    confirmed (or --yes);
  - at most MAX_PHOTOS_PER_BUILDING photos per building, enforced on every request;
  - at most --max-images image requests per run (default 500, retries count), then it stops cleanly and the
    next run carries on where it stopped;
  - network errors, HTTP 429 and 5xx are retried with a growing wait; a building that still fails is skipped
    and the run stops after 5 such buildings in a row;
  - HTTP 403 (bad key, API off, quota used up) stops the run at once, and so do 10 answers in a row that
    are not an image (for instance panoramas that no longer exist).

Needs the aim columns (fov_needed and wall_fits) that aim_panos.py writes; run it on a file that
has no aim first. --only-fitting leaves out the panoramas that cannot
frame the whole wall (wall_fits = no): the nearest ones often are those, and they cost the same.

Usage:
    python scripts/fetch_panos.py [--panos data/gis/panos_3_final.csv] [--out data/gsv/raw]
                                  [--max-images 500] [--max-photos 10] [--only-fitting] [--pano-once]
                                  [--address "Bema 22" ...] [--limit-buildings N] [--dry-run] [--yes]
"""
import argparse
import csv
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import requests

from find_facade_panos import (API_KEY, BACKOFF_S, BASE, MAX_FAILED_BUILDINGS_IN_A_ROW, RETRIES, FatalApiError,
                               TransientApiError)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PANOS = str(ROOT / "data/gis/panos_3_final.csv")
DEFAULT_OUT = str(ROOT / "data/gsv/raw")
MANIFEST = "manifest.csv"
MANIFEST_COLUMNS = ["bdot_id", "mpec_addresses", "file", "pano_id", "pano_date", "view", "distance_m", "heading",
                    "pitch", "fov", "wall_fits", "size", "downloaded_at"]
REQUIRED = ["bdot_id", "mpec_addresses", "view", "pano_id", "pano_date", "distance_m", "heading", "pitch", "fov",
            "fov_needed", "wall_fits"]

MAX_PHOTOS_PER_BUILDING = 10
MAX_IMAGES_PER_RUN = 500        # default of --max-images
MAX_NOT_AN_IMAGE_IN_A_ROW = 10
PAUSE_S = 0.1


class RunLimitReached(Exception):
    pass


def photo_name(bdot_id, pano_id):
    return f"{bdot_id}_{re.sub(r'[^A-Za-z0-9._-]', '_', pano_id)}.jpg"


def load_collected(out_dir, known_manifests):
    """-> {(bdot_id, pano_id)} of photos that already exist: in the output folder (read from its manifest, the
    image has to be on disk) and in the older manifests (same check, in their own folder)."""
    collected = set()
    for manifest in [out_dir / MANIFEST] + [Path(p) for p in known_manifests]:
        if not manifest.exists():
            continue
        with open(manifest, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("pano_id") and r.get("file") and (manifest.parent / r["file"]).exists():
                    collected.add((r["bdot_id"].upper(), r["pano_id"]))
    return collected


def choose(rows, max_photos, only_fitting):
    """-> {bdot_id: [rows]}: the nearest max_photos distinct panoramas of every building, nearest first,
    without the panoramas of users (official = 0)."""
    by_building = defaultdict(dict)
    for r in rows:
        if not r["pano_id"] or r.get("official") == "0" or (only_fitting and r["wall_fits"] != "yes"):
            continue
        best = by_building[r["bdot_id"]].get(r["pano_id"])
        if best is None or float(r["distance_m"]) < float(best["distance_m"]):
            by_building[r["bdot_id"]][r["pano_id"]] = r
    return {b: sorted(p.values(), key=lambda r: float(r["distance_m"]))[:max_photos] for b, p in by_building.items()}


class Run:
    """The counters of one run, and the one place where an image is requested."""

    def __init__(self, max_images, max_photos):
        self.max_images, self.max_photos = max_images, max_photos
        self.requested = 0                 # image requests made, retries included
        self.per_building = defaultdict(int)
        self.not_an_image_in_a_row = 0

    def fetch(self, bdot_id, params):
        """-> the response of one image request (retried on network errors, HTTP 429 and 5xx)."""
        if self.per_building[bdot_id] >= self.max_photos:
            raise RuntimeError(f"Safety limit: more than {self.max_photos} photos requested for {bdot_id}")
        self.per_building[bdot_id] += 1
        why = ""
        for attempt in range(RETRIES + 1):
            if self.requested >= self.max_images:
                raise RunLimitReached(f"Safety limit reached: {self.max_images} image requests in this run")
            self.requested += 1
            try:
                r = requests.get(f"{BASE}/streetview", params=params, timeout=60)
            except requests.RequestException as e:
                why = type(e).__name__
            else:
                if r.status_code == 403:
                    raise FatalApiError("HTTP 403 on an image request: key rejected, API not enabled or quota used up")
                if r.status_code != 429 and r.status_code < 500:
                    return r
                why = f"HTTP {r.status_code}"
            if attempt < RETRIES:
                delay = BACKOFF_S * 2 ** attempt
                print(f"[retry] {why}; waiting {delay} s")
                time.sleep(delay)
        raise TransientApiError(f"{why} after {RETRIES + 1} attempts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panos", default=DEFAULT_PANOS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--known", nargs="*", default=[], help="older manifests of photos "
                    "that are already collected")
    ap.add_argument("--max-photos", type=int, default=MAX_PHOTOS_PER_BUILDING, help="per building, nearest first")
    ap.add_argument("--max-images", type=int, default=MAX_IMAGES_PER_RUN, help="image requests per run, retries count")
    ap.add_argument("--size", default="640x640")
    ap.add_argument("--only-fitting", action="store_true", help="skip panoramas that cannot frame the whole wall")
    ap.add_argument("--pano-once", action="store_true", help="also skip a panorama collected for another building")
    ap.add_argument("--address", action="append", help="only the building of this MPEC address (repeatable)")
    ap.add_argument("--limit-buildings", type=int, help="only the first N buildings of the file")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, request nothing")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--verbose", action="store_true", help="list the plan building by building")
    args = ap.parse_args()

    panos_path = Path(args.panos)
    if not panos_path.exists():
        raise SystemExit(f"{panos_path} not found; run aim_panos.py first")
    with open(panos_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{panos_path} lacks {missing}: run aim_panos.py first")
        rows = list(reader)
    order = list(dict.fromkeys(r["bdot_id"] for r in rows))
    if args.address:
        addresses = defaultdict(set)
        for r in rows:
            addresses[r["bdot_id"]].update(r["mpec_addresses"].split(" | "))
        order = [b for b in order if set(args.address) & addresses[b]]
    if args.limit_buildings:
        order = order[:args.limit_buildings]
    in_scope = set(order)
    chosen = choose([r for r in rows if r["bdot_id"] in in_scope], args.max_photos, args.only_fitting)

    out_dir = Path(args.out)
    collected = load_collected(out_dir, args.known)
    collected_panos = {p for _, p in collected} if args.pano_once else set()

    todo, already = [], 0
    for bdot_id in order:
        fetch_here = 0
        for r in chosen.get(bdot_id, []):
            on_disk = (out_dir / photo_name(bdot_id, r["pano_id"])).exists()
            if on_disk or (bdot_id.upper(), r["pano_id"]) in collected or r["pano_id"] in collected_panos:
                already += 1
            else:
                todo.append((bdot_id, r))
                fetch_here += 1
        if args.verbose and chosen.get(bdot_id):
            print(f"  {chosen[bdot_id][0]['mpec_addresses']}: {len(chosen[bdot_id])} chosen, {fetch_here} to fetch")
    selected = already + len(todo)
    in_run = min(len(todo), args.max_images)
    print(f"{panos_path.name}: {len(order)} buildings, up to {args.max_photos} nearest panoramas each")
    print(f"  chosen: {selected} photos | already collected: {already} | to fetch: {len(todo)}")
    print(f"  this run would make at most {in_run} image requests (limit {args.max_images}, retries count)"
          + (f", the other {len(todo) - in_run} next time" if len(todo) > in_run else ""))
    if args.dry_run or not todo:
        print("Dry run, nothing requested." if args.dry_run else "Nothing to fetch.")
        return
    if not args.yes:
        if not sys.stdin.isatty():
            raise SystemExit("Not a terminal: pass --yes to start the download")
        if input(f"Request up to {in_run} billed images now? [y/N] ").strip().lower() != "y":
            raise SystemExit("Cancelled")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST
    new_file = not manifest_path.exists()
    run = Run(args.max_images, args.max_photos)
    saved = failed_buildings_in_a_row = 0
    with open(manifest_path, "a", encoding="utf-8", newline="") as f:
        manifest = csv.writer(f)
        if new_file:
            manifest.writerow(MANIFEST_COLUMNS)
        try:
            for bdot_id, r in todo:
                name = photo_name(bdot_id, r["pano_id"])
                if (out_dir / name).exists():       # checked again right before the request
                    continue
                params = {"pano": r["pano_id"], "size": args.size, "heading": r["heading"], "pitch": r["pitch"],
                          "fov": r["fov"], "source": "outdoor", "return_error_code": "true", "key": API_KEY}
                try:
                    resp = run.fetch(bdot_id, params)
                    failed_buildings_in_a_row = 0
                except TransientApiError as e:
                    failed_buildings_in_a_row += 1
                    print(f"[fail] {r['mpec_addresses']} / {r['pano_id']} skipped: {e}")
                    if failed_buildings_in_a_row >= MAX_FAILED_BUILDINGS_IN_A_ROW:
                        print(f"[stop] {failed_buildings_in_a_row} requests failed in a row; run again later")
                        break
                    continue
                if resp.status_code != 200 or not resp.headers.get("Content-Type", "").startswith("image"):
                    run.not_an_image_in_a_row += 1
                    print(f"[warn] {r['mpec_addresses']} / {r['pano_id']}: HTTP {resp.status_code}, not an image")
                    if run.not_an_image_in_a_row >= MAX_NOT_AN_IMAGE_IN_A_ROW:
                        print(f"[stop] {run.not_an_image_in_a_row} answers in a row that are not an image")
                        break
                    continue
                run.not_an_image_in_a_row = 0
                (out_dir / name).write_bytes(resp.content)
                manifest.writerow([bdot_id, r["mpec_addresses"], name, r["pano_id"], r["pano_date"], r["view"],
                                   r["distance_m"], r["heading"], r["pitch"], r["fov"], r["wall_fits"], args.size,
                                   datetime.now().isoformat(timespec="seconds")])
                f.flush()
                saved += 1
                print(f"[ok] {r['mpec_addresses']}: {r['view']} {r['distance_m']} m -> {name}")
                time.sleep(PAUSE_S)
        except RunLimitReached as e:
            print(f"[stop] {e}; run again to continue")
        except FatalApiError as e:
            print(f"[stop] {e}")
    print(f"Saved {saved} photos; image requests this run: {run.requested}")


if __name__ == "__main__":
    main()
