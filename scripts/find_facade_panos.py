"""Find the Street View panoramas in front of each building's facade wall, with metadata calls only.

For every building of data/gis/buildings.csv that has a facade wall, the line through the wall center
perpendicular to the wall is searched on both sides of the building:
  front  from the facade wall outwards (BDOT_facade_center + t * BDOT_facade_out), t = 10, 20, 30 m
  back   from the far side of the building outwards: the line runs through the building for
         BDOT_facade_depth_m and the same distances are measured from where it leaves the footprint
Each sample is snapped to the nearest outdoor panorama within 10 m (NORMAL_RADIUS_M). The search is
heuristic: a panorama found on the normal means a road, so before going on with the next sample on the
normal, two samples are taken on each side of it along the perpendicular line (parallel to the wall,
10 m and 20 m from the panorama, snapping within 10 m), to catch the neighbouring panoramas of that
road. Then the next sample on the normal follows.

Fallback, per side: when a side ends up with no usable panorama (one at least 2 m in front of that
wall), its ray is turned 60 degrees clockwise and then 60 degrees counter-clockwise about the center
of the building (BDOT_center, for both sides, not about the wall; the front ray turns from the direction
out of the facade, the back one from the opposite direction) and sampled every 10 m from 10 to 40 m
from that center with a 10 m snap radius: 8 more requests, added to the budget of
that side. When a sample on a rotated ray finds a new panorama, two more samples are taken on the line
through it that is parallel to the normal, 10 m and 20 m further away from the building (snapping within
10 m); their 2 requests are added to the budget too.

Every panorama is tagged with how it was found: "normal", "perpendicular", "rotated_cw_60",
"rotated_ccw_60" or "parallel".

Metadata requests are free and use no quota (Street View Static API docs); no image is requested, so
nothing is billed. Without a limit one side could take 3 + 3 * 4 = 15 requests; the limit is
MAX_REQUESTS_PER_BUILDING = 30, half for each side, and it drops the farthest samples first. The
fallback comes on top of that, 8 per side plus 2 for each panorama found on a rotated ray.

The panoramas found are written to data/gis/panos_1_found.csv, one row per building and panorama: every
usable panorama found, in front of and behind the building (PANOS_PER_BUILDING and BACK_PANOS_PER_BUILDING
can limit that), nearest first. A panorama needs to be on that side of the wall (at least 2 m along the
outward direction). Where the camera should look is not worked out here: heading, pitch, fov, fov_needed,
wall_fits and maps_url are left empty, and aim_panos.py fills them in and ranks again.
Buildings with no panorama on either side get one row with an empty pano_id. Buildings already in the
output are skipped, so the run can be stopped and continued (--redo starts over).

Columns: bdot_id, mpec_addresses, view (front / back), rank (within the view), pano_id, pano_date,
pano_lat, pano_lon, found_on (normal / perpendicular / rotated_cw_60 / rotated_ccw_60 / parallel),
sample_t_m (distance along the ray of the sample that found it; for a perpendicular or parallel one, of
the sample that found the road), sample_s_m (offset from that road panorama: along the perpendicular
line, or for a parallel one the distance away from the building; 0 otherwise),
distance_m (to the wall center),
front_m (along the outward direction of that wall), side_m (across it), off_axis_deg, then the aim, empty
here: heading, pitch, fov, fov_needed, wall_fits, maps_url, and last official: 1 when the copyright the metadata
gives for the panorama is Google's (the Street View car), 0 when it is a user's (a photo sphere someone
posted, the copyright names the author), empty when the answer has no copyright. The later scripts leave out
the panoramas with official = 0.

Every metadata request is also written to data/gis/panos_search_log.csv (next to --out, or --samples-out),
one row per request in the order they were made, for review_panos.py to draw: bdot_id, order, view,
found_on, sample_t_m, sample_s_m (as above), radius_m, lat, lon (where it was sent), status (OK /
ZERO_RESULTS), pano_id, pano_lat, pano_lon (the panorama it snapped to), pano_distance_m (from the
sample), result (new = a panorama not seen before on this building, known = one already found,
outside = the API returned a panorama farther away than the radius and it was ignored, see
ENFORCE_RADIUS, none = nothing found).

Usage:
    python scripts/find_facade_panos.py [--input data/gis/buildings.csv] [--out data/gis/panos_1_found.csv]
                                        [--samples-out data/gis/panos_search_log.csv]
                                        [--address "Bema 22" ...] [--limit-buildings N] [--redo] [--verbose]
"""
import argparse
import csv
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import requests
from dotenv import load_dotenv
from pyproj import Transformer

from build_addresses import TO_WGS84

BASE = "https://maps.googleapis.com/maps/api"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

load_dotenv(HERE / ".env")
load_dotenv(ROOT / ".env")
API_KEY = os.getenv("GSV_API")
if not API_KEY:
    raise RuntimeError("GSV_API not found in .env (looked in scripts/ and the project root)")

RETRIES = 5                 # extra attempts after a network error / HTTP 429 / HTTP 5xx / OVER_QUERY_LIMIT
BACKOFF_S = 2               # first wait; doubles on every retry (2, 4, 8, 16, 32 s)
DEFAULT_INPUT = str(ROOT / "data/gis/buildings.csv")
DEFAULT_OUT = str(ROOT / "data/gis/panos_1_found.csv")
COLUMNS = ["bdot_id", "mpec_addresses", "view", "rank", "pano_id", "pano_date", "pano_lat", "pano_lon",
           "found_on", "sample_t_m", "sample_s_m", "distance_m", "front_m", "side_m", "off_axis_deg",
           "heading", "pitch", "fov", "fov_needed", "wall_fits", "maps_url", "official"]
AIM_COLUMNS = 6             # the six before the last one (official), filled in by aim_panos.py
# one row per metadata request, in order: where it was sent, with which radius and what came back
SAMPLE_COLUMNS = ["bdot_id", "order", "view", "found_on", "sample_t_m", "sample_s_m", "radius_m", "lat", "lon",
                  "status", "pano_id", "pano_lat", "pano_lon", "pano_distance_m", "result"]

FROM_WGS84 = Transformer.from_crs(4326, 2180, always_xy=True)

RAY_LENGTH_M = 30           # how far the line is searched from the wall (front) and from the far side (back)
SAMPLES_PER_SIDE = 3        # the same number in front and behind, evenly spaced along the ray (every 10 m)
SAMPLE_DISTANCES_M = tuple(RAY_LENGTH_M * i / SAMPLES_PER_SIDE for i in range(1, SAMPLES_PER_SIDE + 1))
# The metadata API does not keep to `radius` for the position it reports: the same panorama 22 m from a point
# came back with radius 10 and not with radius 8. With ENFORCE_RADIUS a panorama farther from the sample than
# the radius (plus the tolerance) is ignored, so the circle of a sample means what it says. False keeps them.
ENFORCE_RADIUS = True
RADIUS_TOLERANCE_M = 0.5
NORMAL_RADIUS_M = 10        # a sample on the normal snaps to the nearest panorama within this many metres
SIDE_RADIUS_M = 10          # a sample on a perpendicular (or parallel) line, within this many metres
SIDE_STEP_M = 10            # perpendicular (and parallel) samples: this far from the found panorama and from each other
SIDE_SAMPLES = 2            # on each side of the found panorama
# Fallback, per side, when that side has no usable panorama: the ray from the wall (front) or from the far
# side (back) is turned by +-ROTATION_DEG and sampled at FALLBACK_DISTANCES_M with a wide radius.
ROTATION_DEG = 60
FALLBACK_RAY_M = 40
FALLBACK_DISTANCES_M = tuple(range(10, FALLBACK_RAY_M + 1, 10))   # 10, 20, 30, 40
FALLBACK_RADIUS_M = 10
FALLBACK_REQUESTS_PER_SIDE = 2 * len(FALLBACK_DISTANCES_M)   # 8, added to the budget of the side when it is used
# A panorama found on a rotated ray gets PARALLEL_SAMPLES more samples on the line through it that runs parallel
# to the normal, going away from the building; their requests are added to the budget when they are made.
PARALLEL_SAMPLES = 2
PARALLEL_STEP_M = SIDE_STEP_M
PARALLEL_RADIUS_M = SIDE_RADIUS_M
# Worst case without the cap: per side 6 normal samples, each followed by 4 perpendicular ones = 30, so 60.
MAX_REQUESTS_PER_BUILDING = 30   # split evenly between front and back (15 each), the fallback comes on top
VERBOSE = False             # --verbose: print every metadata request
PANOS_PER_BUILDING = None   # in front of the facade: None = every usable panorama found
BACK_PANOS_PER_BUILDING = None  # behind the building: None = every usable panorama found
MIN_FRONT_M = 2.0           # a panorama this far in front of the wall at least
MAX_FAILED_BUILDINGS_IN_A_ROW = 5


class FatalApiError(Exception):
    """The API refuses us (key, quota, API disabled); retrying or going on would not help."""


class TransientApiError(Exception):
    """A request kept failing after all retries (network down, server errors)."""


def _wait(attempt, why):
    delay = BACKOFF_S * 2 ** attempt
    print(f"[retry] {why}; waiting {delay} s")
    time.sleep(delay)


def api_get(url, params, timeout):
    """requests.get with retries on network errors, HTTP 429 and HTTP 5xx."""
    for attempt in range(RETRIES + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as e:
            why = f"{type(e).__name__}"
        else:
            if r.status_code == 429 or r.status_code >= 500:
                why = f"HTTP {r.status_code}"
            else:
                return r
        if attempt < RETRIES:
            _wait(attempt, why)
    raise TransientApiError(f"{why} after {RETRIES + 1} attempts: {url}")


def official_of(m):
    """-> "1" when the metadata answer `m` says the panorama is Google's own, "0" when it is a user's, "" when
    the answer has no copyright."""
    copyright_ = m.get("copyright")
    return "" if not copyright_ else "1" if "google" in copyright_.lower() else "0"


def metadata(params):
    """-> the metadata JSON; retries OVER_QUERY_LIMIT / UNKNOWN_ERROR, stops the run on a refusal."""
    for attempt in range(RETRIES + 1):
        r = api_get(f"{BASE}/streetview/metadata", params, timeout=30)
        try:
            m = r.json()
        except ValueError:
            m = {"status": "UNKNOWN_ERROR"}
        status = m.get("status")
        if status in ("REQUEST_DENIED", "INVALID_REQUEST"):
            raise FatalApiError(f"{status}: {m.get('error_message', 'check the key and the enabled APIs')}")
        if status not in ("OVER_QUERY_LIMIT", "UNKNOWN_ERROR"):
            return m
        if attempt < RETRIES:
            _wait(attempt, status)
    if status == "OVER_QUERY_LIMIT":
        raise FatalApiError("OVER_QUERY_LIMIT on metadata requests: quota used up")
    raise TransientApiError(f"{status} after {RETRIES + 1} attempts")


def find_panos_on_line(x, y, out, view, pivot):
    """-> ({pano_id: {lat, lng, date, found_on, along, across}}, samples) for the line out of (x, y), EPSG:2180.
    `samples` has one dict per metadata request, in the order they were made (see SAMPLE_COLUMNS).

    Samples go outwards along the normal of the wall (found_on = "normal", along = distance from the
    wall, across = 0). Every new panorama found that way is a road: before going on, two samples on each
    side of it along the perpendicular line, i.e. parallel to the wall (found_on = "perpendicular",
    along = the distance of the normal sample that found the road, across = the offset from that
    panorama), to catch the neighbouring panoramas of the same road. The requests stop at the budget
    of this side, so it is the farthest samples that are dropped.

    When none of the panoramas is usable (at least MIN_FRONT_M in front of the wall), the fallback adds
    FALLBACK_REQUESTS_PER_SIDE to the budget and samples the ray turned clockwise and then
    counter-clockwise by ROTATION_DEG about `pivot`, the center of the building, not about the wall
    (found_on = "rotated_cw_60" / "rotated_ccw_60", along = distance from the pivot, across = 0). For every new panorama found there, PARALLEL_SAMPLES requests are
    added to the budget and made on the line through it parallel to the normal, away from the building
    (found_on = "parallel", along = distance on the rotated ray, across = distance from that panorama)."""
    budget = MAX_REQUESTS_PER_BUILDING // 2
    parallel = (-out[1], out[0])
    found, samples = {}, []

    def usable(p):
        px, py = FROM_WGS84.transform(p["lng"], p["lat"])
        return (px - x) * out[0] + (py - y) * out[1] >= MIN_FRONT_M

    def query(px, py, radius, found_on, along, across):
        """One metadata request -> the id of the panorama if it is new on this building, else None."""
        lon, lat = TO_WGS84.transform(px, py)
        m = metadata({"location": f"{lat},{lon}", "radius": radius, "source": "outdoor", "key": API_KEY})
        time.sleep(0.05)
        status = m.get("status")
        ok = status == "OK"
        distance = ""
        if ok:
            pano_x, pano_y = FROM_WGS84.transform(m["location"]["lng"], m["location"]["lat"])
            distance = math.hypot(pano_x - px, pano_y - py)
        # The API applies `radius` to something else than the position it reports (probably the distance to
        # the road the panorama is on), so it can return a panorama far outside the circle.
        outside = ok and ENFORCE_RADIUS and distance > radius + RADIUS_TOLERANCE_M
        new = ok and not outside and m["pano_id"] not in found
        samples.append({"view": view, "found_on": found_on, "t": along, "s": across, "radius": radius,
                        "lat": lat, "lon": lon, "status": status,
                        "pano_id": m["pano_id"] if ok else "",
                        "pano_lat": m["location"]["lat"] if ok else "", "pano_lon": m["location"]["lng"] if ok else "",
                        "pano_distance": f"{distance:.1f}" if ok else "",
                        "result": "outside" if outside else "new" if new else "known" if ok else "none"})
        if VERBOSE:
            detail = ""
            if ok:
                detail = (f" {m['pano_id']} {m.get('date', '')} {distance:.1f} m away"
                          f"{' (outside the radius, ignored)' if outside else '' if new else ' (already found)'}")
            print(f"    {view:5} {found_on:13} t={along:g} s={across:g} r={radius}: {status}{detail}")
        if not new:
            return None
        found[m["pano_id"]] = {"lat": m["location"]["lat"], "lng": m["location"]["lng"], "date": m.get("date"),
                               "found_on": found_on, "along": along, "across": across, "official": official_of(m)}
        return m["pano_id"]

    for t in SAMPLE_DISTANCES_M:
        if len(samples) >= budget:
            break
        pano_id = query(x + t * out[0], y + t * out[1], NORMAL_RADIUS_M, "normal", t, 0)
        if pano_id is None:
            continue
        road_x, road_y = FROM_WGS84.transform(found[pano_id]["lng"], found[pano_id]["lat"])
        for step in range(1, SIDE_SAMPLES + 1):
            for sign in (1, -1):
                if len(samples) >= budget:
                    break
                s = sign * step * SIDE_STEP_M
                query(road_x + s * parallel[0], road_y + s * parallel[1], SIDE_RADIUS_M, "perpendicular", t, s)

    if not any(usable(p) for p in found.values()):
        budget += FALLBACK_REQUESTS_PER_SIDE
        for name, angle in (("rotated_cw", ROTATION_DEG), ("rotated_ccw", -ROTATION_DEG)):
            theta = math.radians(angle)       # clockwise on the map: north turns towards east
            direction = (out[0] * math.cos(theta) + out[1] * math.sin(theta),
                         -out[0] * math.sin(theta) + out[1] * math.cos(theta))
            for t in FALLBACK_DISTANCES_M:
                if len(samples) >= budget:
                    break
                pano_id = query(pivot[0] + t * direction[0], pivot[1] + t * direction[1], FALLBACK_RADIUS_M,
                                f"{name}_{ROTATION_DEG}", t, 0)
                if pano_id is None:
                    continue
                # a road found at an angle: look for more of it further out, on the line through the panorama
                # that is parallel to the normal, away from the building
                budget += PARALLEL_SAMPLES
                road_x, road_y = FROM_WGS84.transform(found[pano_id]["lng"], found[pano_id]["lat"])
                for step in range(1, PARALLEL_SAMPLES + 1):
                    d = step * PARALLEL_STEP_M
                    query(road_x + d * out[0], road_y + d * out[1], PARALLEL_RADIUS_M, "parallel", t, d)
    return found, samples


def best_panos(panos, center, out, limit):
    """-> up to `limit` (None: all) output rows (from pano_id on), nearest first, for the wall at `center`
    (EPSG:2180) that faces `out`: the panoramas at least MIN_FRONT_M in front of it. The aim columns (from
    heading to maps_url) stay empty, see aim_panos.py; the last one is official."""
    ax, ay = center
    candidates = []
    for pano_id, p in panos.items():
        px, py = FROM_WGS84.transform(p["lng"], p["lat"])
        dx, dy = px - ax, py - ay
        front = dx * out[0] + dy * out[1]
        if front < MIN_FRONT_M:
            continue
        side = -dx * out[1] + dy * out[0]
        candidates.append((math.hypot(dx, dy), pano_id, p, front, side, math.degrees(math.atan2(abs(side), front))))
    candidates.sort(key=lambda c: c[0])
    return [[pano_id, p["date"] or "", p["lat"], p["lng"], p["found_on"], f"{p['along']:g}", f"{p['across']:g}",
             f"{dist:.1f}", f"{front:.1f}", f"{side:.1f}", f"{off_axis:.0f}"] + [""] * AIM_COLUMNS + [p["official"]]
            for dist, pano_id, p, front, side, off_axis in candidates[:limit]]


def panos_for_building(b):
    """-> (front rows, back rows, samples in the order they were made, {found_on: panoramas found})."""
    # the fallback rays turn around the center of the building, on both sides
    pivot = b["bdot_center"]
    front_panos, front_samples = find_panos_on_line(*b["center"], b["out"], "front", pivot)
    front = best_panos(front_panos, b["center"], b["out"], PANOS_PER_BUILDING)

    # the line goes on through the building; the back wall is where it leaves the footprint
    east, north = b["out"]
    back_center = (b["center"][0] - b["depth"] * east, b["center"][1] - b["depth"] * north)
    back_out = (-east, -north)
    back_panos, back_samples = find_panos_on_line(*back_center, back_out, "back", pivot)
    back = best_panos(back_panos, back_center, back_out, BACK_PANOS_PER_BUILDING)
    found_on = defaultdict(int)
    for p in list(front_panos.values()) + list(back_panos.values()):
        found_on[p["found_on"]] += 1
    return front, back, front_samples + back_samples, found_on


def load_buildings(path):
    """-> {bdot_id: {...}} for every building with a facade wall, in file order."""
    buildings = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if not r["BDOT_id"] or not r["BDOT_facade_center"]:
                continue
            b = buildings.get(r["BDOT_id"])
            if b is None:
                x, y = map(float, r["BDOT_facade_center"].split())
                east, north = map(float, r["BDOT_facade_out"].split())
                b = buildings[r["BDOT_id"]] = {
                    "center": (x, y), "out": (east, north), "depth": float(r["BDOT_facade_depth_m"]),
                    "bdot_center": tuple(map(float, r["BDOT_center"].split())), "addresses": []}
            if r["MPEC_addresses"] not in b["addresses"]:
                b["addresses"].append(r["MPEC_addresses"])
    return buildings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--samples-out", help="every metadata request, one row each; default: panos_search_log.csv "
                                          "next to --out")
    ap.add_argument("--address", action="append", help="only the building of this MPEC address (repeatable)")
    ap.add_argument("--limit-buildings", type=int, help="process at most this many buildings")
    ap.add_argument("--redo", action="store_true", help="ignore buildings already in the output and start over")
    ap.add_argument("--verbose", action="store_true", help="print every metadata request and what it returned")
    args = ap.parse_args()
    global VERBOSE
    VERBOSE = args.verbose
    buildings = load_buildings(args.input)
    if args.address:
        wanted = set(args.address)
        buildings = {i: b for i, b in buildings.items() if wanted & set(b["addresses"])}
    if args.limit_buildings:
        buildings = dict(list(buildings.items())[:args.limit_buildings])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples_path = Path(args.samples_out) if args.samples_out else out_path.with_name("panos_search_log.csv")
    done = set()
    if out_path.exists() and not args.redo:
        with open(out_path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != COLUMNS:
                print(f"{out_path} was written by an older version of this script (different columns); "
                      f"run with --redo to write it again")
                return
            done = {r["bdot_id"] for r in reader}
        header = open(samples_path, encoding="utf-8").readline().strip().split(",") if samples_path.exists() else []
        if header != SAMPLE_COLUMNS:
            print(f"{samples_path} is missing or from an older version, so the buildings already in {out_path} "
                  f"would have no samples; run with --redo to write both again")
            return
    todo = {i: b for i, b in buildings.items() if i not in done}
    per_building = MAX_REQUESTS_PER_BUILDING + 2 * FALLBACK_REQUESTS_PER_SIDE
    print(f"{len(buildings)} buildings, {len(todo)} still to do, up to {len(todo) * per_building} "
          f"metadata requests (free)")

    stats = defaultdict(int)
    total_requests = 0
    new_file = args.redo or not out_path.exists()
    mode = "w" if new_file else "a"
    with open(out_path, mode, encoding="utf-8", newline="") as f, \
            open(samples_path, mode, encoding="utf-8", newline="") as sf:
        writer, sample_writer = csv.writer(f), csv.writer(sf)
        if new_file:
            writer.writerow(COLUMNS)
            sample_writer.writerow(SAMPLE_COLUMNS)
        failed_in_a_row = 0
        try:
            for bdot_id, b in todo.items():
                if VERBOSE:
                    print(f"[bld] {' | '.join(b['addresses'])}")
                try:
                    front, back, samples, found_on = panos_for_building(b)
                    requests = len(samples)
                    total_requests += requests
                    failed_in_a_row = 0
                except TransientApiError as e:
                    failed_in_a_row += 1
                    print(f"[fail] {bdot_id} skipped: {e}")
                    if failed_in_a_row >= MAX_FAILED_BUILDINGS_IN_A_ROW:
                        print(f"[stop] {failed_in_a_row} buildings failed in a row; run again later")
                        break
                    continue
                addresses = " | ".join(b["addresses"])
                for view, rows in (("front", front), ("back", back)):
                    for rank, row in enumerate(rows, 1):
                        writer.writerow([bdot_id, addresses, view, rank] + row)
                if not front and not back:
                    writer.writerow([bdot_id, addresses, "", ""] + [""] * (len(COLUMNS) - 4))
                for order, s in enumerate(samples, 1):
                    sample_writer.writerow([bdot_id, order, s["view"], s["found_on"], f"{s['t']:g}", f"{s['s']:g}",
                                            s["radius"], f"{s['lat']:.7f}", f"{s['lon']:.7f}", s["status"],
                                            s["pano_id"], s["pano_lat"], s["pano_lon"], s["pano_distance"],
                                            s["result"]])
                stats[f"{len(front)} front + {len(back)} back"] += 1
                how = ", ".join(f"{n} {k}" for k, n in sorted(found_on.items())) or "nothing"
                print(f"[ok] {addresses}: {requests} requests, found {how}; kept {len(front)} in front, {len(back)} behind")
                f.flush()
                sf.flush()
        except FatalApiError as e:
            print(f"[stop] {e}")
    print(f"Metadata requests this run: {total_requests}")
    print("Buildings by panoramas kept: " + ", ".join(f"{k}: {v}" for k, v in sorted(stats.items())))


if __name__ == "__main__":
    main()
