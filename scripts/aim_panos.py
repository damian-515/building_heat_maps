"""Work out the geometry and the camera aim of the panoramas in a panoramas csv, with no request at all.

Takes panos_2_history.csv (find_historic_panos.py: the panoramas found through the official API plus the older
panoramas found by the RPC, none of them aimed) and fills in, for each row, from the position of the panorama and the wall of the building
(data/gis/buildings.csv, the heights from data/dataset.csv) alone:
    distance_m, front_m, side_m, off_axis_deg   where the panorama is, seen from the wall center
    heading, pitch, fov, fov_needed, wall_fits  the camera aimed at the center of the building: the heading
                                                goes to the center of the building, front and back alike.
                                                The four corners of the wall (ground and roof, both ends;
                                                the back one at the far side of the building, assumed as
                                                wide as the facade) are projected into the camera: the
                                                pitch is the one at which the top and the bottom of the
                                                wall are equally far from the middle of the frame (found by
                                                bisection), and the fov is the smallest one that holds all
                                                the corners, plus 10% (fov_needed, uncapped; wall_fits = no
                                                when it is more than 120, or when a corner is behind the
                                                camera, then fov is 120)
    maps_url                                    the link that opens that view in the browser (no key, no
                                                cost); it takes at most fov 100
Then the ranks are worked out again within each building and view: the ones that can frame the whole wall
first (wall_fits = yes), then those within 50 degrees of the wall's normal, nearest first. The date plays no
part in it.

A panorama found by the RPC (source = js) keeps the view (front / back) of the api panorama it was found next
to. Like in find_facade_panos.py it has to be at least MIN_FRONT_M in front of that wall; an older panorama
that ended up closer to the wall than that is left out (api rows are never left out). Rows of buildings that
are no longer in buildings.csv are kept as they are.

--only-missing aims only the rows that have no aim yet (an empty distance_m, off_axis_deg, heading, pitch, fov or
wall_fits); the
others are copied as they are, so the work already done is not repeated and the aim of a row never changes
under it. The ranks are still worked out for the whole view, from the values in the file.

Panoramas of users (official = 0, see find_facade_panos.py) are skipped: they are not aimed and not written. A
building that is left with no row keeps one with an empty pano_id.

Columns of the input that are not part of panos_1_found.csv (source, parent_pano_id, parent_distance_m,
history_checked) are kept at the end. The output, panos_3_final.csv, is what fetch_panos.py reads.

Usage:
    python scripts/aim_panos.py [--panos data/gis/panos_2_history.csv]
                                [--out data/gis/panos_3_final.csv] [--only-missing]
                                [--input data/gis/buildings.csv] [--dataset data/dataset.csv]
"""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = str(ROOT / "data/gis/buildings.csv")
DEFAULT_DATASET = str(ROOT / "data/dataset.csv")
DEFAULT_PANOS = str(ROOT / "data/gis/panos_2_history.csv")
DEFAULT_OUT = str(ROOT / "data/gis/panos_3_final.csv")
# the columns of panos_1_found.csv (the same as COLUMNS in find_facade_panos.py)
COLUMNS = ["bdot_id", "mpec_addresses", "view", "rank", "pano_id", "pano_date", "pano_lat", "pano_lon",
           "found_on", "sample_t_m", "sample_s_m", "distance_m", "front_m", "side_m", "off_axis_deg",
           "heading", "pitch", "fov", "fov_needed", "wall_fits", "maps_url", "official"]
REQUIRED = ["bdot_id", "mpec_addresses", "view", "pano_id", "pano_date", "pano_lat", "pano_lon"]
AIM_FIELDS = ["distance_m", "off_axis_deg", "heading", "pitch", "fov", "wall_fits"]    # empty in a row with no aim yet

TO_WGS84 = Transformer.from_crs(2180, 4326, always_xy=True)
FROM_WGS84 = Transformer.from_crs(4326, 2180, always_xy=True)
EARTH_R = 6371000.0

CAMERA_HEIGHT_M = 2.5       # approximate Street View camera height above ground
DEFAULT_HEIGHT_M = 12       # used when dataset.csv has no measured height for the building
MIN_FRONT_M = 2.0           # a panorama this far in front of the wall at least
MAX_OFF_AXIS_DEG = 50       # preferred: panoramas within this angle of the wall's normal
# Camera aim, for the image that will be downloaded (Street View Static API, 640x640, fov 10 - 120)
IMAGE_ASPECT = 1.0          # width / height of that image
MIN_FOV, MAX_FOV = 10, 120
FIT_MARGIN = 1.10           # the wall fills about 1 / 1.10 of the frame on its tighter side
LINK_MAX_FOV = 100          # Google Maps URLs (the review links) accept 10 - 100
PITCH_SEARCH_DEG = (-60, 85)    # pitches tried to find where the wall is balanced vertically
PITCH_STEP_DEG = 5.0


def bearing(lat1, lng1, lat2, lng2):
    """Compass bearing (0-360) from point 1 to point 2."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lng2 - lng1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def haversine_m(lat1, lng1, lat2, lng2):
    """Great-circle distance in meters."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def wall_ends(center, out, length):
    """The two ends of the wall of the given length at `center` (EPSG:2180) that faces `out`, as (lat, lng)."""
    wx, wy = -out[1], out[0]
    ends = []
    for s in (-1, 1):
        lon, lat = TO_WGS84.transform(center[0] + s * wx * length / 2, center[1] + s * wy * length / 2)
        ends.append((lat, lon))
    return ends


def camera_corners(pano_lat, pano_lng, ends, height):
    """The four corners of the wall (ground and roof at both ends) as (east, north, up) metres from a camera
    at the panorama, which is CAMERA_HEIGHT_M above the ground."""
    k = math.cos(math.radians(pano_lat))
    corners = []
    for lat, lng in ends:
        east = math.radians(lng - pano_lng) * k * EARTH_R
        north = math.radians(lat - pano_lat) * EARTH_R
        for up in (-CAMERA_HEIGHT_M, height - CAMERA_HEIGHT_M):
            corners.append((east, north, up))
    return corners


def extents(corners, heading, pitch):
    """Project the corners into a camera looking at `heading` / `pitch` (radians): -> (largest horizontal and
    vertical tangent of the angle from the optical axis, the vertical tangents), or None when a corner is
    behind the camera."""
    forward = (math.sin(heading) * math.cos(pitch), math.cos(heading) * math.cos(pitch), math.sin(pitch))
    right = (math.cos(heading), -math.sin(heading), 0.0)
    up = (-math.sin(heading) * math.sin(pitch), -math.cos(heading) * math.sin(pitch), math.cos(pitch))
    tan_x = tan_y = 0.0
    verticals = []
    for corner in corners:
        z = sum(a * b for a, b in zip(corner, forward))
        if z <= 0.5:
            return None
        tan_x = max(tan_x, abs(sum(a * b for a, b in zip(corner, right))) / z)
        v = sum(a * b for a, b in zip(corner, up)) / z
        tan_y = max(tan_y, abs(v))
        verticals.append(v)
    return tan_x, tan_y, verticals


def best_pitch(corners, heading, preferred):
    """-> (pitch, extents): the pitch (radians) at which the top and the bottom of the wall are equally far
    from the middle of the frame (the highest corner above the optical axis is as high as the lowest one is
    low), or (None, None) when no pitch shows all the corners (one is always behind the camera).

    When the pitch goes up every corner moves down in the frame, so the balance is crossed exactly once and a
    bisection finds it; if there are several places (corners dropping out of view in between), the one nearest
    `preferred` is taken. A fixed-point step (move by half the imbalance) is not safe: close to a wall the
    corners are almost beside the camera and it overshoots, and can end up looking at the ground."""
    def imbalance(pitch):
        ex = extents(corners, heading, pitch)
        return None if ex is None else max(ex[2]) + min(ex[2])

    low, high = PITCH_SEARCH_DEG
    samples = []
    for i in range(int((high - low) / PITCH_STEP_DEG) + 1):
        pitch = math.radians(low + i * PITCH_STEP_DEG)
        value = imbalance(pitch)
        if value is not None:
            samples.append((pitch, value))
    if not samples:
        return None, None
    step = math.radians(PITCH_STEP_DEG)
    crossings = [(a, b) for a, b in zip(samples, samples[1:]) if abs(b[0] - a[0] - step) < 1e-9 and a[1] >= 0 >= b[1]]
    if crossings:
        a, b = min(crossings, key=lambda c: abs((c[0][0] + c[1][0]) / 2 - preferred))
        lo, hi = a[0], b[0]
        for _ in range(30):
            mid = (lo + hi) / 2
            value = imbalance(mid)
            if value is None:
                break
            lo, hi = (mid, hi) if value >= 0 else (lo, mid)
        pitch = (lo + hi) / 2
    else:       # never balanced: the closest the search got
        pitch = min(samples, key=lambda s: abs(s[1]))[0]
    return pitch, extents(corners, heading, pitch)


def aim(pano_lat, pano_lng, ends, target, height):
    """Heading, pitch and fov of a camera at the panorama that looks at `target` (lat, lng), the center of
    the building, and frames the wall with the given `ends` (see wall_ends) and `height`.

    The corners of the wall are projected into the camera. The pitch balances the top and the bottom of the
    wall in the frame (see best_pitch), and the fov is the smallest one that holds them all, with FIT_MARGIN to spare, for an
    image IMAGE_ASPECT wide as it is tall. -> (heading, pitch, fov, fov needed, "yes" / "no" the wall fits within
    MAX_FOV); the fov is capped to MIN_FOV - MAX_FOV, and when a corner is behind the camera nothing can
    frame the wall: MAX_FOV, the pitch at half the height, fov needed empty."""
    heading = bearing(pano_lat, pano_lng, *target)
    hd = math.radians(heading)
    corners = camera_corners(pano_lat, pano_lng, ends, height)
    dist = max(haversine_m(pano_lat, pano_lng, *target), 1.0)
    half_height_pitch = math.atan2(height * 0.5 - CAMERA_HEIGHT_M, dist)     # the middle of the building
    pitch, ex = best_pitch(corners, hd, half_height_pitch)
    if ex is None:
        return round(heading, 1) % 360, round(math.degrees(half_height_pitch), 1), MAX_FOV, "", "no"
    needed = 2 * math.degrees(math.atan(max(ex[0], ex[1] * IMAGE_ASPECT) * FIT_MARGIN))
    fov = max(MIN_FOV, min(MAX_FOV, needed))
    # heading and pitch to a tenth of a degree and the fov rounded up, so that rounding never takes a corner
    # out of the frame (half a degree is 6% of the half-width at a 16 degree fov)
    return (round(heading, 1) % 360, round(math.degrees(pitch), 1), math.ceil(fov), math.ceil(needed),
            "yes" if needed <= MAX_FOV else "no")


def maps_url(pano_id, lat, lng, heading, pitch, fov):
    # viewpoint is the fallback when Google has renamed the panorama id; the link takes at most LINK_MAX_FOV
    return ("https://www.google.com/maps/@?api=1&map_action=pano"
            f"&pano={quote(pano_id, safe='')}&viewpoint={lat},{lng}&heading={heading}&pitch={pitch}"
            f"&fov={min(fov, LINK_MAX_FOV)}")


def rank_key(wall_fits, off_axis, dist):
    """Best first: panoramas that can frame the whole wall, then those within MAX_OFF_AXIS_DEG of the normal,
    then the nearest."""
    return wall_fits == "no", off_axis > MAX_OFF_AXIS_DEG, dist


def load_buildings(path, dataset_path):
    """-> {bdot_id: {...}} for every building with a facade wall, in file order."""
    heights = {}
    with open(dataset_path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["measured_height"] and r["bdot_id"] not in heights:
                heights[r["bdot_id"]] = float(r["measured_height"])
    buildings = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if not r["BDOT_id"] or not r["BDOT_facade_center"] or r["BDOT_id"] in buildings:
                continue
            x, y = map(float, r["BDOT_facade_center"].split())
            east, north = map(float, r["BDOT_facade_out"].split())
            buildings[r["BDOT_id"]] = {
                "center": (x, y), "out": (east, north), "length": float(r["BDOT_facade_length_m"]),
                "depth": float(r["BDOT_facade_depth_m"]),
                "bdot_latlng": (float(r["BDOT_center_lat"]), float(r["BDOT_center_lon"])),
                "height": heights.get(r["BDOT_id"], DEFAULT_HEIGHT_M)}
    return buildings


def wall_of(b, view):
    """-> (center, out) in EPSG:2180 of the wall that `view` looks at: the facade, or where the line out of
    it leaves the building on the far side, facing away from it."""
    if view == "front":
        return b["center"], b["out"]
    return ((b["center"][0] - b["depth"] * b["out"][0], b["center"][1] - b["depth"] * b["out"][1]),
            (-b["out"][0], -b["out"][1]))


def has_aim(r):
    return all(r.get(c) not in (None, "") for c in AIM_FIELDS)


def drop_user_panos(rows):
    """-> (the rows without the panoramas of users (official = 0), how many were left out). A building that would
    be left with no row keeps one with an empty pano_id, in the place of its first user panorama."""
    has_kept = {r["bdot_id"] for r in rows if r.get("official") != "0"}
    kept, left_out = [], 0
    for r in rows:
        if r.get("official") != "0":
            kept.append(r)
            continue
        left_out += 1
        if r["bdot_id"] not in has_kept:
            has_kept.add(r["bdot_id"])
            kept.append(dict.fromkeys(r, "") | {"bdot_id": r["bdot_id"], "mpec_addresses": r["mpec_addresses"]})
    return kept, left_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panos", default=DEFAULT_PANOS, help="panoramas csv with the columns of panos_1_found.csv")
    ap.add_argument("--out", default=DEFAULT_OUT, help="never the file that is read")
    ap.add_argument("--only-missing", action="store_true",
                    help="aim only the rows that have no aim yet; copy the others as they are")
    ap.add_argument("--input", default=DEFAULT_INPUT, help="buildings.csv, for the walls")
    ap.add_argument("--dataset", default=DEFAULT_DATASET, help="for the building heights")
    args = ap.parse_args()

    in_path = Path(args.panos)
    out_path = Path(args.out)
    if out_path.resolve() == in_path.resolve():
        raise SystemExit(f"{out_path} is the file that is being read; give --out another path")
    with open(in_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{in_path} lacks the columns {missing}")
        extra = [c for c in reader.fieldnames if c not in COLUMNS]
        rows = list(reader)
    rows, left_out = drop_user_panos(rows)
    if left_out:
        print(f"{left_out} rows of panoramas made by users (official = 0) are skipped")
    buildings = load_buildings(args.input, args.dataset)

    order = list(dict.fromkeys(r["bdot_id"] for r in rows))
    groups = defaultdict(lambda: {"front": [], "back": [], "empty": []})
    for r in rows:
        groups[r["bdot_id"]]["empty" if not r["pano_id"] else r["view"]].append(r)

    stats = Counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS + extra)
        writer.writeheader()
        for bdot_id in order:
            g, b = groups[bdot_id], buildings.get(bdot_id)
            writer.writerows(g["empty"])
            for view in ("front", "back"):
                if b is None:       # not in the buildings file any more: kept as it was
                    stats["unknown building"] += len(g[view])
                    writer.writerows(g[view])
                    continue
                center, out = wall_of(b, view)
                ends = wall_ends(center, out, b["length"])
                entries = []
                for r in g[view]:
                    if args.only_missing and has_aim(r):
                        stats["kept"] += 1
                        entries.append(r)
                        continue
                    lat, lon = float(r["pano_lat"]), float(r["pano_lon"])
                    px, py = FROM_WGS84.transform(lon, lat)
                    dx, dy = px - center[0], py - center[1]
                    front = dx * out[0] + dy * out[1]
                    js = r.get("source") == "js"
                    if js and front < MIN_FRONT_M:
                        stats["js left out: closer to the wall than MIN_FRONT_M"] += 1
                        continue
                    side = -dx * out[1] + dy * out[0]
                    off_axis = math.degrees(math.atan2(abs(side), front))
                    dist = math.hypot(dx, dy)
                    heading, pitch, fov, needed, fits = aim(lat, lon, ends, b["bdot_latlng"], b["height"])
                    r.update(distance_m=f"{dist:.1f}", front_m=f"{front:.1f}", side_m=f"{side:.1f}",
                             off_axis_deg=f"{off_axis:.0f}", heading=heading, pitch=pitch, fov=fov,
                             fov_needed=needed, wall_fits=fits,
                             maps_url=maps_url(r["pano_id"], r["pano_lat"], r["pano_lon"], heading, pitch, fov))
                    entries.append(r)
                    stats["js aimed" if js else "api aimed"] += 1
                    stats["fits" if fits == "yes" else "unframed" if needed == "" else "cropped"] += 1
                # ranked by the values as written in the file (rounded), so the order is the same whether a row
                # was aimed now or earlier
                entries.sort(key=lambda r: rank_key(r["wall_fits"], float(r["off_axis_deg"]), float(r["distance_m"])))
                for rank, r in enumerate(entries, 1):
                    r["rank"] = rank
                    writer.writerow(r)
    print(f"Aimed {stats['api aimed']} api and {stats['js aimed']} js panoramas of {len(order)} buildings"
          + (f", kept {stats['kept']} that were aimed already" if args.only_missing else "")
          + f"; written to {out_path} (no requests made)")
    print(f"  of those aimed now, the whole wall fits for {stats['fits']}, is cropped even at {MAX_FOV} degrees "
          f"for {stats['cropped']}, and cannot be framed (a corner behind the camera) for {stats['unframed']}")
    for key in ("js left out: closer to the wall than MIN_FRONT_M", "unknown building"):
        if stats[key]:
            print(f"  {stats[key]} rows: {key}")


if __name__ == "__main__":
    main()
