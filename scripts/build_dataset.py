"""Build the long-format dataset, one row per address, year and month, and its reduced version.

Two files are written from the same rows: data/dataset.csv with every column, and data/clean_dataset.csv
with the columns used for modelling (CLEAN_COLUMNS): city, address, year, month, heat_efficiency,
heat_consumption, the building center (latitude, longitude from the BDOT polygon), height, number of
floors, function and the building shape features. Rows are the same in both, including any empty heat
or height values.

Joins
  - data/mpec/mpec.csv                     (monthly heat_consumption and heat_efficiency per address)
  - data/gis/buildings.csv  (city, PRG address and coordinates, BDOT id, function,
                                            building center; made by build_addresses.py)
  - BDOT10k OT_BUBD_A  (number of floors, footprint), keyed by BDOT_id; Tarnów city and county files
  - LoD1 CityGML tiles (measured height), keyed by the same id; Tarnów city and county tiles

The address and building columns repeat on every month row of an address. Addresses without a
BDOT id are skipped; a missing floor count or LoD1 height is left empty. An MPEC address that
covers several PRG points (e.g. "Bora-Komorowskiego 6-8") gets its consumption rows once per
point, with address_points_for_mpec telling how many; the consumption is NOT split between them.

Added per building (from the BDOT10k footprint,
EPSG:2180 metres, neighbours searched among ALL buildings of the given files):
  footprint_area_m2   polygon area
  perimeter_m         outline length (courtyard holes included)
  compactness         4*pi*area / perimeter^2 (circle 1, square 0.785, lower = more elongated)
  shared_walls_m      outline length within 0.1 m of a neighbouring building (party walls)
  exposed_perimeter_m perimeter_m - shared_walls_m
  volume_m3           footprint area * LoD1 measured height (a box: upper bound for pitched roofs)
  facade_azimuth_deg  direction the main facade faces, clockwise from north, 0-360: the outward
                      normal of the longest outline edge that is not mostly a shared wall.
                      Empty when every edge is shared.
Requires shapely (pip install shapely) and pyproj (used by build_addresses).

Usage:
    python scripts/build_dataset.py [--output data/dataset.csv] [--clean-output data/clean_dataset.csv]
"""
import argparse
import csv
import glob
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from shapely import STRtree
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from build_addresses import SHARED_BUFFER_M, TOUCH_BUFFER_M, load_buildings

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONSUMPTION = str(ROOT / "data/mpec/mpec.csv")
DEFAULT_ADDRESSES = str(ROOT / "data/gis/buildings.csv")
DEFAULT_BUILDINGS = [str(ROOT / "data/raw/BDOT10k/PL.PZGiK.283.1263__OT_BUBD_A.xml"),
                     str(ROOT / "data/raw/BDOT10k/PL.PZGiK.283.1216__OT_BUBD_A.xml")]
DEFAULT_LOD1 = [str(ROOT / "data/raw/LoD1/*.gml")]
DEFAULT_OUTPUT = str(ROOT / "data/dataset.csv")
DEFAULT_CLEAN_OUTPUT = str(ROOT / "data/clean_dataset.csv")

OT ="{urn:gugik:specyfikacje:gmlas:bazaDanychObiektowTopograficznych10k:2.0}"
GML = "{http://www.opengis.net/gml/3.2}"
CITYGML = "{http://www.opengis.net/citygml/2.0}"
BLDG = "{http://www.opengis.net/citygml/building/2.0}"
GEN = "{http://www.opengis.net/citygml/generics/2.0}"

COLUMNS = ["mpec_address", "year", "month", "heat_consumption", "heat_efficiency",
           "city", "prg_address", "prg_x_easting", "prg_y_northing", "prg_latitude", "prg_longitude",
           "bdot_id", "bdot_function", "bdot_center_x_easting", "bdot_center_y_northing",
           "bdot_center_latitude", "bdot_center_longitude", "bdot_center_method",
           "number_of_floors", "measured_height"]

SHAPE_COLUMNS = ["footprint_area_m2", "perimeter_m", "compactness", "shared_walls_m",
                 "exposed_perimeter_m", "volume_m3", "facade_azimuth_deg"]
COLUMNS = COLUMNS + SHAPE_COLUMNS + ["address_points_for_mpec"]

# column in clean_dataset.csv -> column in dataset.csv
CLEAN_COLUMNS = {
    "city": "city",
    "address": "prg_address",
    "year": "year",
    "month": "month",
    "heat_efficiency": "heat_efficiency",
    "heat_consumption": "heat_consumption",
    "latitude": "bdot_center_latitude",
    "longitude": "bdot_center_longitude",
    "height": "measured_height",
    "number_of_floors": "number_of_floors",
    "function": "bdot_function",
    "footprint_area_m2": "footprint_area_m2",
    "perimeter_m": "perimeter_m",
    "compactness": "compactness",
    "shared_walls_m": "shared_walls_m",
    "exposed_perimeter_m": "exposed_perimeter_m",
    "volume_m3": "volume_m3",
    "facade_azimuth_deg": "facade_azimuth_deg",
}


def load_floors(path):
    attrs = {}
    for _, member in ET.iterparse(path):
        if member.tag != GML + "featureMember":
            continue
        feature = member[0]
        attrs[feature.findtext(OT + "lokalnyId", "").upper()] = feature.findtext(OT + "liczbaKondygnacji", "")
        member.clear()
    return attrs


def load_lod1_heights(patterns):
    heights = {}
    for path in (p for pattern in patterns for p in glob.glob(pattern)):
        for _, member in ET.iterparse(path):
            if member.tag != CITYGML + "cityObjectMember":
                continue
            building = member[0]
            for attr in building.findall(GEN + "stringAttribute"):
                if attr.get("name") == "buildingId":
                    height = building.findtext(BLDG + "measuredHeight", "")
                    heights[attr.findtext(GEN + "value", "").upper()] = height
            member.clear()
    return heights


def facade_azimuth(polygon, neighbours):
    """Outward normal of the longest edge less than half covered by neighbours; None if none."""
    ring = list(orient(polygon, 1.0).exterior.coords)  # counter-clockwise: outside is to the right
    best, best_length = None, 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        length = math.hypot(x2 - x1, y2 - y1)
        if length <= best_length:
            continue
        if neighbours is not None and LineString([(x1, y1), (x2, y2)]).intersection(neighbours).length > length / 2:
            continue
        best, best_length = (y2 - y1, -(x2 - x1)), length  # (east, north) of the outward normal
    if best is None:
        return None
    return math.degrees(math.atan2(best[0], best[1])) % 360


def shape_features(polygon, tree, polygons, height):
    near = [polygons[i] for i in tree.query(polygon.buffer(TOUCH_BUFFER_M), predicate="intersects")
            if polygons[i] is not polygon]
    neighbours = unary_union([n.buffer(SHARED_BUFFER_M) for n in near]) if near else None
    area, perimeter = polygon.area, polygon.length
    shared = min(polygon.boundary.intersection(neighbours).length, perimeter) if neighbours else 0.0
    azimuth = facade_azimuth(polygon, neighbours)
    return {
        "footprint_area_m2": f"{area:.2f}",
        "perimeter_m": f"{perimeter:.2f}",
        "compactness": f"{4 * math.pi * area / perimeter ** 2:.3f}",
        "shared_walls_m": f"{shared:.2f}",
        "exposed_perimeter_m": f"{perimeter - shared:.2f}",
        "volume_m3": f"{area * float(height):.1f}" if height else "",
        "facade_azimuth_deg": "" if azimuth is None else f"{azimuth:.1f}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--consumption", default=DEFAULT_CONSUMPTION)
    ap.add_argument("--addresses", default=DEFAULT_ADDRESSES)
    ap.add_argument("--buildings", nargs="+", default=DEFAULT_BUILDINGS)
    ap.add_argument("--lod1", nargs="+", default=DEFAULT_LOD1)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--clean-output", default=DEFAULT_CLEAN_OUTPUT)
    args = ap.parse_args()

    footprints = [b for path in args.buildings for b in load_buildings(path)]
    floors = {}
    for path in args.buildings:
        floors.update(load_floors(path))
    heights = load_lod1_heights(args.lod1)
    print(f"{len(footprints)} BDOT buildings, {len(heights)} LoD1 heights")

    polygons = [Polygon(b["exterior"], b["holes"]) for b in footprints]
    by_id = {b["id"].upper(): polygons[i] for i, b in enumerate(footprints)}
    tree = STRtree(polygons)

    addresses = defaultdict(list)
    with open(args.addresses, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["BDOT_id"]:
                addresses[r["MPEC_addresses"]].append(r)

    features = {}
    for points in addresses.values():
        for info in points:
            key = info["BDOT_id"].upper()
            if key not in features:
                features[key] = shape_features(by_id[key], tree, polygons, heights.get(key, ""))
    print(f"Computed shape features for {len(features)} buildings")

    rows = 0
    written, skipped = set(), set()
    with open(args.consumption, encoding="utf-8", newline="") as src, \
            open(args.output, "w", encoding="utf-8", newline="") as dst, \
            open(args.clean_output, "w", encoding="utf-8", newline="") as clean_dst:
        writer = csv.writer(dst)
        writer.writerow(COLUMNS)
        clean_writer = csv.writer(clean_dst)
        clean_writer.writerow(CLEAN_COLUMNS)
        for row in csv.DictReader(src):
            address = row["MPEC_addresses"]
            points = addresses.get(address)
            if not points:
                skipped.add(address)
                continue
            for info in points:
                key = info["BDOT_id"].upper()
                x, y = info["PRG_coordinates"].split()
                center_x, center_y = info["BDOT_center"].split()
                shape = features[key]
                out = [address, row["year"], row["month"], row["heat_consumption"], row["heat_efficiency"],
                       info["city"], info["PRG_address"], x, y, info["PRG_lat"], info["PRG_lon"],
                       info["BDOT_id"], info["BDOT_function"], center_x, center_y,
                       info["BDOT_center_lat"], info["BDOT_center_lon"], info["BDOT_center_method"],
                       floors.get(key, ""), heights.get(key, ""),
                       *[shape[c] for c in SHAPE_COLUMNS], len(points)]
                writer.writerow(out)
                values = dict(zip(COLUMNS, out))
                clean_writer.writerow([values[c] for c in CLEAN_COLUMNS.values()])
                rows += 1
            written.add(address)
    print(f"Wrote {rows} rows for {len(written)} addresses to {args.output} and {args.clean_output}")
    print(f"Skipped {len(skipped)} addresses without a BDOT id: {sorted(skipped)[:10]}")


if __name__ == "__main__":
    main()
