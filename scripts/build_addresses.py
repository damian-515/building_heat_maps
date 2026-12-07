"""Build data/gis/buildings.csv, one row per MPEC address: MPEC address -> PRG point -> BDOT building, plus
a building category and the line that leaves the facade with the most windows. build_dataset.py reads the
address and building columns, find_facade_panos.py and aim_panos.py the facade ones.

Four steps in one run (this replaces prg_extract_addresses.py, mpec_add_prg_coordinates.py and
mpec_add_bdot_ids.py):

1. PRG extract: Tarnów, Żabno and Niedomice address points from the PRG voivodeship GML
   (new prgad schema). Points reference their locality (miejscowosc) and street (ulica2) by
   xlink:href, so everything is collected in one pass and joined after. PRG stores EPSG:2180 as
   "northing easting"; BDOT10k stores "easting northing", and the extract uses the BDOT10k order.
   Reading the GML takes about 40 s, so the extract is cached in --prg-extract and only redone
   when that file is missing or --reextract-prg is given.
2. Address matching: every address in --input (data/raw/mpec_addresses.csv) is matched to a PRG
   point by (street, number, city). MPEC `(Town)` suffix without digits = that town, otherwise
   --default-city; a bracket with a number is an alternate address and is ignored. Addresses the
   parser cannot match are looked up in the --edge-cases file, one "mpec address, prg address" pair
   per line; a PRG number with a dash ('4-8') stays one number, and an MPEC address listed on
   several lines gets one output row per line. PRG_coordinates is "x y" = easting northing in
   EPSG:2180; PRG_lat / PRG_lon are the same point in WGS84.
3. BDOT matching: each PRG point (EPSG:2180, same as BDOT10k) is tested against the OT_BUBD_A
   building polygons:
     inside  - the point lies in a building (ray casting, interior rings = holes);
               if several contain it, the residential one, then the smallest, wins
     nearest - outside every polygon, but a building is within --max-distance metres
     none    - no building close enough
   Added: BDOT_id (lokalnyId), BDOT_EGiB_id, BDOT_match, BDOT_distance_m, BDOT_function, and the
   building's center: BDOT_center ("x y", EPSG:2180), BDOT_center_lat / BDOT_center_lon (WGS84)
   and BDOT_center_method. The center is the area centroid of the footprint (holes subtracted);
   for L/U-shaped buildings the centroid can fall outside, so the method is then "balanced": the middle of
   the longest path one can walk inside the footprint (its geodesic diameter), 3 m inside the walls. In an
   L that is at the corner or just along the longer leg, in a U in the middle of the base that joins the arms.
4. Category and facade wall: described below, for every matched building. Geometry is the BDOT10k
   footprint in EPSG:2180 (metres); neighbours are searched among ALL buildings of the given files, like
   in build_dataset.py. Rows without a BDOT building get empty values.

Walls: edges of the outer ring that continue in one direction (within 5 degrees) are one wall; walls
of courtyard holes are ignored. A wall is shared when more than half of it lies within 0.1 m of a
neighbouring building (party wall). The free length of a wall is the part that does not touch a
neighbour; a wall needs at least 4 m of it to count as a facade candidate.

BDOT_category, from the footprint only:
  small_outbuilding   footprint under 30 m2 (shed, garage)
  irregular_shape     not a rectangle (footprint fills less than 92% of its smallest bounding
                      rectangle, or it has a courtyard): L / U shapes, extensions
  For rectangles, by the number of shared walls:
  0  detached_square      long side under 1.3 x the short side
     detached_elongated   long side 1.3 - 2.5 x the short side
     block_of_flats       long side at least 2.5 x the short side and at least 30 m
  1  end_of_row           one party wall (semi-detached house, end of a terrace)
  2  middle_of_row        two opposite party walls (terraced house, tenement in a street front)
     corner_building      two adjacent party walls (corner tenement)
  3+ enclosed             party walls on three or more sides

Facade wall (the one assumed to have the most windows), BDOT_facade_rule says how it was chosen:
  longest_free_wall        the longest free wall; walls within 1 m of each other in length are a tie,
                           broken by the distance to the PRG address point(s). Used for every
                           non-rectangle, and for rectangles with no address point on a wall.
  entrance_wall            rectangles: the free wall that an address point lies within 2 m of (most
                           points win), when it is at least 0.7 x as long as the longest free wall
  long_wall_over_entrance  rectangles: the address point is on a wall shorter than 0.7 x the longest
                           free wall (entrance in the gable end); the longest free wall is used, and of
                           equally long ones the one nearer the address point (front, not back)
  Buildings where every wall is shared or shorter than 4 m get BDOT_facade_rule = no_free_wall.

Added columns: BDOT_category, BDOT_aspect_ratio (long / short side of the smallest bounding
rectangle), BDOT_free_walls (walls with at least 4 m free), BDOT_facade_rule, BDOT_facade_length_m
(free length of the wall), BDOT_facade_center ("x y" of the middle of the free part, EPSG:2180),
BDOT_facade_lat / BDOT_facade_lon (same point in WGS84), BDOT_facade_out ("east north": unit vector
pointing away from the building, perpendicular to the wall), BDOT_facade_line_a / _b / _c and
BDOT_facade_depth_m.

The line is the normal of the wall through its center, a*x + b*y + c = 0 in EPSG:2180 with
a^2 + b^2 = 1 (a = out_north, b = -out_east, c = -(a*x + b*y) at the center): the points
center + t * out. It runs through both sides of the building: t > 0 is the street side in front of the
facade, t < 0 goes into the building and out of its far side, the back. BDOT_facade_depth_m is where
that happens: the distance along the line from the facade wall to the far side of the footprint
(t = -depth), so the back of the building is at center - depth * out.

Output columns: MPEC_addresses, city, PRG_address, PRG_coordinates, PRG_lat, PRG_lon, then the
BDOT columns above and the added columns. Requires pyproj and shapely (pip install pyproj shapely).

Usage:
    python scripts/build_addresses.py [--input data/raw/mpec_addresses.csv] \\
        [--output data/gis/buildings.csv] [--gml data/raw/12_malopolskie_*.gml] \\
        [--prg-extract data/prg/prg_addresses.csv] [--reextract-prg] [--default-city Tarnów] \\
        [--edge-cases data/raw/edge_case_addresses.csv] [--buildings A_OT_BUBD_A.xml [B_OT_BUBD_A.xml ...]] \\
        [--max-distance 10]
"""
import argparse
import csv
import glob
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import shapely
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union
from shapely.prepared import prep

from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GML = str(ROOT / "data/raw/12_malopolskie_*.gml")
DEFAULT_PRG_EXTRACT = str(ROOT / "data/prg/prg_addresses.csv")
DEFAULT_INPUT = str(ROOT / "data/raw/mpec_addresses.csv")
DEFAULT_OUTPUT = str(ROOT / "data/gis/buildings.csv")
DEFAULT_EDGE_CASES = str(ROOT / "data/raw/edge_case_addresses.csv")
DEFAULT_BUILDINGS = [str(ROOT / "data/raw/BDOT10k/PL.PZGiK.283.1263__OT_BUBD_A.xml"),
                     str(ROOT / "data/raw/BDOT10k/PL.PZGiK.283.1216__OT_BUBD_A.xml")]

NS = "{https://geoportal.gov.pl/schemas/prgad/1.0}"
GML = "{http://www.opengis.net/gml/3.2}"
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
OT = "{urn:gugik:specyfikacje:gmlas:bazaDanychObiektowTopograficznych10k:2.0}"

TARNOW_TERYT = "1263011"
VILLAGE_NAMES = ("Żabno", "Niedomice")
STREET_PREFIXES = ("ulica", "ul", "aleja", "al", "plac", "pl", "osiedle", "os")
RESIDENTIAL = "budynki mieszkalne"
PRG_COLUMNS = ["city", "locality", "street_full", "street_name", "street_prefix",
               "number", "postal_code", "x", "y"]
BDOT_COLUMNS = ["BDOT_id", "BDOT_EGiB_id", "BDOT_match", "BDOT_distance_m", "BDOT_function",
                "BDOT_center", "BDOT_center_lat", "BDOT_center_lon", "BDOT_center_method"]
FACADE_COLUMNS = ["BDOT_category", "BDOT_aspect_ratio", "BDOT_free_walls", "BDOT_facade_rule",
                  "BDOT_facade_length_m", "BDOT_facade_center", "BDOT_facade_lat", "BDOT_facade_lon",
                  "BDOT_facade_out", "BDOT_facade_line_a", "BDOT_facade_line_b", "BDOT_facade_line_c",
                  "BDOT_facade_depth_m"]
COLUMNS = ["MPEC_addresses", "city", "PRG_address", "PRG_coordinates", "PRG_lat", "PRG_lon"] + BDOT_COLUMNS + FACADE_COLUMNS

TOUCH_BUFFER_M = 0.5        # neighbours: buildings intersecting the footprint grown by this
SHARED_BUFFER_M = 0.1       # a wall counts as shared when it lies within this distance of a neighbour
STRAIGHT_DEG = 5            # consecutive edges turning less than this are one wall
MIN_FREE_WALL_M = 4.0       # a facade candidate has at least this much wall without a neighbour
MIN_SHARED_WALL_M = 2.0     # shorter walls are not counted when sorting a building into a category
SMALL_BUILDING_M2 = 30
RECTANGLE_FIT = 0.92        # footprint area / area of its smallest bounding rectangle
SQUARE_ASPECT = 1.3
BLOCK_ASPECT = 2.5
BLOCK_LENGTH_M = 30
SIMILAR_LENGTH = 0.7        # a wall this long, relative to the longest, is as good a facade
ENTRANCE_DISTANCE_M = 2.0   # an address point this close to a wall is its entrance
CENTER_SIMPLIFY_M = 0.5     # the footprint is simplified this much to find its geodesic center
CENTER_CLEARANCES_M = (3.0, 1.5, 0.5)   # how far inside the walls the center is put, thinnest building last
# EPSG:2180 "x y" = easting northing; always_xy gives (lon, lat) back
TO_WGS84 = Transformer.from_crs(2180, 4326, always_xy=True)


# ---- 1. PRG extract ----

def text(elem, name):
    child = elem.find(NS + name)
    return child.text.strip() if child is not None and child.text else ""


def href(elem, name):
    child = elem.find(NS + name)
    return child.get(XLINK_HREF, "").lstrip("#") if child is not None else ""


def read_prg_gml(path):
    localities, streets, points = {}, {}, []
    for _, member in ET.iterparse(path):
        if member.tag != GML + "featureMember":
            continue
        feature = member[0]
        kind = feature.tag.removeprefix(NS)
        if kind == "AD_Miejscowosc":
            localities[feature.get(GML + "id")] = (text(feature, "nazwa"), text(feature, "TERYTGminy"))
        elif kind == "AD_UlicaPlac":
            streets[feature.get(GML + "id")] = (
                text(feature, "nazwaPelna"), text(feature, "TERYTNazwa1"), text(feature, "TERYTNazwa2"))
        elif kind == "AD_PunktAdresowy":
            pos = feature.find(f"{NS}georeferencja/{GML}Point/{GML}pos")
            if pos is not None and pos.text:
                points.append((href(feature, "miejscowosc"), href(feature, "ulica2"),
                               text(feature, "numerPorzadkowy"), text(feature, "kodPocztowy"),
                               pos.text.split()))
        member.clear()
    return localities, streets, points


def write_prg_extract(gml_path, output):
    print(f"Reading {gml_path} ...")
    localities, streets, points = read_prg_gml(gml_path)
    print(f"{len(localities)} localities, {len(streets)} streets, {len(points)} address points")
    rows = 0
    with open(output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(PRG_COLUMNS)
        for loc_ref, street_ref, number, postal, (northing, easting) in points:
            locality, teryt = localities.get(loc_ref, ("", ""))
            if teryt == TARNOW_TERYT:
                city = "Tarnów"
            elif locality in VILLAGE_NAMES:
                city = locality
            else:
                continue
            street_full, name, prefix = streets.get(street_ref, ("", "", ""))
            writer.writerow([city, locality, street_full, name, prefix, number, postal, easting, northing])
            rows += 1
    print(f"Wrote {rows} points to {output}")


def load_prg_addresses(path):
    """{'x y': (city, 'Street 12')}; PRG points are unique by coordinates. The street's full name
    already starts with its prefix ('Aleja Piłsudskiego'); points without a street use the locality."""
    points = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            street = r["street_full"] or r["locality"]
            points[f'{r["x"]} {r["y"]}'] = (r["city"], f'{street} {r["number"]}')
    return points


# ---- 2. MPEC address -> PRG point ----

def norm(text):
    text = unicodedata.normalize("NFKD", text.casefold().replace("ł", "l"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def norm_street(street):
    words = norm(street).split()
    if len(words) > 1 and words[0] in STREET_PREFIXES:
        words = words[1:]
    return " ".join(words)


def norm_number(number):
    return re.sub(r"[^a-z0-9/]", "", number.casefold())


def parse_mpec(address, default_city):
    """'Bema 22 (Urszulańska 12)' -> ('bema', '22', city); '3 Maja 3 (Żabno)' -> town Żabno."""
    city = default_city
    m = re.search(r"\(([^)]*)\)\s*$", address)
    if m:
        if not re.search(r"\d", m.group(1)):
            city = m.group(1)
        address = address[: m.start()]
    m = re.match(r"^(.*?)\s+(\d+\s*[A-Za-z]?(?:/\d+\s*[A-Za-z]?)?)$", address.strip())
    if not m:
        return None
    return norm_street(m.group(1)), norm_number(m.group(2)), norm(city)


def parse_prg_address(address, city):
    """'Generała Józefa Bema 4-8' -> ('generala jozefa bema', '48', city); last token is the number."""
    street, _, number = address.strip().rpartition(" ")
    return norm_street(street), norm_number(number), norm(city)


def load_edge_cases(path, default_city):
    """{mpec address: [(prg address, city), ...]} in file order; city from '(Żabno)' in the MPEC address."""
    cases = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as f:
        for line in f:
            if not line.strip():
                continue
            mpec, prg = (part.strip() for part in line.rstrip("\n").split(",", 1))
            m = re.search(r"\(([^)]*)\)\s*$", mpec)
            city = m.group(1) if m and not re.search(r"\d", m.group(1)) else default_city
            cases[mpec].append((prg, city))
    return cases


def street_keys(row):
    """Name variants a street can be written as, e.g. 'Św. Floriana' / 'Floriana'."""
    names = {row["street_full"], row["street_name"]}
    if row["street_prefix"]:
        names.add(f'{row["street_prefix"]} {row["street_name"]}')
    return {norm_street(n) for n in names if n}


def index_prg_points(path):
    """Index the extract by (street, number, city) -> ['x y', ...].

    The second index keys on the street's last word only (PRG has 'Stefana Batorego',
    MPEC has 'Batorego'); it maps to (full street, 'x y') so ambiguous names can be rejected.
    """
    index = defaultdict(list)
    loose = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            streets = street_keys(row) or {norm_street(row["locality"])}
            for street in streets:
                key = (street, norm_number(row["number"]), norm(row["city"]))
                coords = f'{row["x"]} {row["y"]}'
                index[key].append(coords)
                loose[(street.split()[-1], key[1], key[2])].append((street, coords))
    return index, loose


def lookup(parsed, index, loose):
    if parsed in index:
        return index[parsed][0]
    street, number, city = parsed
    candidates = loose.get((street.split()[-1], number, city), [])
    if len({s for s, _ in candidates}) == 1:
        return candidates[0][1]
    return ""


def to_lat_lon(coords):
    """'642094.53 240228.01' -> ('50.012365', '20.983876'), WGS84 as used by Google Maps."""
    if not coords:
        return "", ""
    lon, lat = TO_WGS84.transform(*map(float, coords.split()))
    return f"{lat:.6f}", f"{lon:.6f}"


# ---- 3. PRG point -> BDOT10k building ----

def ring(elem):
    nums = [float(n) for n in elem.find(f"{GML}LinearRing/{GML}posList").text.split()]
    return list(zip(nums[0::2], nums[1::2]))


def load_buildings(path):
    buildings = []
    for _, member in ET.iterparse(path):
        if member.tag != GML + "featureMember":
            continue
        feature = member[0]
        polygon = feature.find(f"{OT}geometria/{GML}Polygon")
        if polygon is not None:
            exterior = ring(polygon.find(f"{GML}exterior"))
            holes = [ring(h) for h in polygon.findall(f"{GML}interior")]
            xs = [p[0] for p in exterior]
            ys = [p[1] for p in exterior]
            buildings.append({
                "id": feature.findtext(OT + "lokalnyId", ""),
                "egib": feature.findtext(OT + "identyfikatorEGiB", ""),
                "function": feature.findtext(OT + "funkcjaOgolnaBudynku", ""),
                "bbox": (min(xs), min(ys), max(xs), max(ys)),
                "exterior": exterior,
                "holes": holes,
                "area": abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(exterior, exterior[1:]))) / 2,
            })
        member.clear()
    return buildings


def in_ring(x, y, points):
    """Ray casting: count edges crossed by a horizontal ray to the right of the point."""
    inside = False
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def contains(building, x, y):
    x0, y0, x1, y1 = building["bbox"]
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return False
    return in_ring(x, y, building["exterior"]) and not any(in_ring(x, y, h) for h in building["holes"])


def segment_distance(x, y, a, b):
    (x1, y1), (x2, y2) = a, b
    dx, dy = x2 - x1, y2 - y1
    t = 0 if dx == dy == 0 else max(0, min(1, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
    return math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))


def distance(building, x, y):
    points = building["exterior"]
    return min(segment_distance(x, y, a, b) for a, b in zip(points, points[1:]))


# ---- building center ----

def geodesic_midpoint(polygon):
    """Midpoint of the geodesic diameter of the polygon: the longest of the shortest paths that stay inside
    it, between two of its vertices (a visibility graph of the vertices and Floyd-Warshall)."""
    points = list(polygon.exterior.coords)[:-1]
    for hole in polygon.interiors:
        points += list(hole.coords)[:-1]
    n = len(points)
    inside = prep(polygon.buffer(0.05))
    inf = float("inf")
    dist = [[inf] * n for _ in range(n)]
    nxt = [[None] * n for _ in range(n)]
    for i in range(n):
        dist[i][i], nxt[i][i] = 0.0, i
        for j in range(i + 1, n):
            if inside.covers(LineString([points[i], points[j]])):
                dist[i][j] = dist[j][i] = math.dist(points[i], points[j])
                nxt[i][j], nxt[j][i] = j, i
    for k in range(n):
        for i in range(n):
            if dist[i][k] == inf:
                continue
            for j in range(n):
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
                    nxt[i][j] = nxt[i][k]
    pairs = [(dist[i][j], i, j) for i in range(n) for j in range(i + 1, n) if dist[i][j] < inf]
    if not pairs:
        return None
    length, i, j = max(pairs)
    path = [i]
    while path[-1] != j:
        path.append(nxt[path[-1]][j])
    half = length / 2
    for a, b in zip(path, path[1:]):
        step = math.dist(points[a], points[b])
        if half <= step:
            t = half / step
            return (points[a][0] + t * (points[b][0] - points[a][0]),
                    points[a][1] + t * (points[b][1] - points[a][1]))
        half -= step
    return points[j]


def balanced_center(polygon):
    """-> (x, y) of the point inside the building that is balanced: the middle of the longest path one can walk within the footprint (its geodesic
    diameter), moved to CENTER_CLEARANCES_M inside the walls. In an L that is at the corner or just along the
    longer leg, in a U in the middle of the base that joins the arms."""
    middle = geodesic_midpoint(polygon.simplify(CENTER_SIMPLIFY_M, preserve_topology=True))
    if middle is not None:
        for clearance in CENTER_CLEARANCES_M:
            core = polygon.buffer(-clearance)
            if not core.is_empty:
                p = nearest_points(core, Point(middle))[0]
                return p.x, p.y
    p = polygon.representative_point()
    return p.x, p.y


def ring_centroid(points):
    """-> (area, cx, cy) of one closed ring (shoelace formula)."""
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        cross = x1 * y2 - x2 * y1
        a += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if a == 0:
        return 0.0, points[0][0], points[0][1]
    return abs(a) / 2, cx / (3 * a), cy / (3 * a)


def center(building):
    """-> (x, y, method): area centroid, or the balanced point when the centroid is outside the building."""
    area, cx, cy = ring_centroid(building["exterior"])
    area, mx, my = area, area * cx, area * cy
    for hole in building["holes"]:
        h_area, hx, hy = ring_centroid(hole)
        area, mx, my = area - h_area, mx - h_area * hx, my - h_area * hy
    cx, cy = mx / area, my / area
    if contains(building, cx, cy):
        return cx, cy, "centroid"
    x, y = balanced_center(Polygon(building["exterior"], building["holes"]))
    return x, y, "balanced"


def center_columns(building):
    x, y, method = center(building)
    lon, lat = TO_WGS84.transform(x, y)
    return [f"{x:.2f} {y:.2f}", f"{lat:.6f}", f"{lon:.6f}", method]


def match(buildings, x, y, max_distance):
    inside = [b for b in buildings if contains(b, x, y)]
    if inside:
        best = min(inside, key=lambda b: (b["function"] != RESIDENTIAL, b["area"]))
        return best, "inside", 0.0
    near = []
    for b in buildings:
        x0, y0, x1, y1 = b["bbox"]
        if x0 - max_distance <= x <= x1 + max_distance and y0 - max_distance <= y <= y1 + max_distance:
            near.append((distance(b, x, y), b))
    near = [n for n in near if n[0] <= max_distance]
    if near:
        d, best = min(near, key=lambda n: (n[0], n[1]["function"] != RESIDENTIAL))
        return best, "nearest", d
    return None, "none", None
# ---- 4. walls ----

def turn(a, b):
    """Angle between two direction vectors in degrees, 0 - 180."""
    return abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))


def split_walls(exterior):
    """Closed counter-clockwise ring -> list of walls, each a list of points."""
    pts = []
    for p in exterior[:-1]:
        if not pts or p != pts[-1]:
            pts.append(p)
    if pts[0] == pts[-1]:
        pts.pop()
    n = len(pts)

    def direction(i, j):
        return pts[j % n][0] - pts[i][0], pts[j % n][1] - pts[i][1]

    # start at the sharpest corner so that no wall is split by the start of the ring
    start = max(range(n), key=lambda i: turn(direction(i - 1, i), direction(i, i + 1)))
    pts = pts[start:] + pts[:start]
    pts.append(pts[0])

    walls = [pts[:2]]
    for p in pts[2:]:
        wall = walls[-1]
        along = (wall[-1][0] - wall[0][0], wall[-1][1] - wall[0][1])
        step = (p[0] - wall[-1][0], p[1] - wall[-1][1])
        if turn(along, step) < STRAIGHT_DEG:
            wall.append(p)
        else:
            walls.append([wall[-1], p])
    return walls


def describe_wall(points, neighbours):
    """-> wall dict, or None for a degenerate one. out = unit vector pointing outside (ring is counter-clockwise)."""
    line = LineString(points)
    dx, dy = points[-1][0] - points[0][0], points[-1][1] - points[0][1]
    chord = math.hypot(dx, dy)
    if chord < 0.01:
        return None
    free = line if neighbours is None else line.difference(neighbours)
    pieces = [g for g in shapely.get_parts(free) if g.length > 0]
    free_length = sum(g.length for g in pieces)
    wall = {"line": line, "length": line.length, "dir": (dx / chord, dy / chord),
            "out": (dy / chord, -dx / chord), "free_length": free_length,
            "shared": free_length < line.length / 2, "anchor": None}
    if pieces:
        wall["anchor"] = max(pieces, key=lambda g: g.length).interpolate(0.5, normalized=True)
    return wall


# ---- category ----

def rectangle_metrics(polygon):
    """-> (fit, aspect, long side): how well a rectangle describes the footprint."""
    box = polygon.minimum_rotated_rectangle
    corners = list(box.exterior.coords)
    sides = sorted([math.dist(corners[0], corners[1]), math.dist(corners[1], corners[2])])
    return polygon.area / box.area, sides[1] / max(sides[0], 0.01), sides[1]


def categorize(polygon, walls):
    fit, aspect, long_side = rectangle_metrics(polygon)
    is_rectangle = fit >= RECTANGLE_FIT and not polygon.interiors
    if polygon.area < SMALL_BUILDING_M2:
        return "small_outbuilding", aspect, is_rectangle
    if not is_rectangle:
        return "irregular_shape", aspect, is_rectangle
    shared = [w for w in walls if w["length"] >= MIN_SHARED_WALL_M and w["shared"]]
    if not shared:
        if aspect >= BLOCK_ASPECT and long_side >= BLOCK_LENGTH_M:
            return "block_of_flats", aspect, is_rectangle
        return ("detached_elongated" if aspect >= SQUARE_ASPECT else "detached_square"), aspect, is_rectangle
    if len(shared) == 1:
        return "end_of_row", aspect, is_rectangle
    if len(shared) == 2:
        a, b = shared
        opposite = a["dir"][0] * b["dir"][0] + a["dir"][1] * b["dir"][1] < -0.7
        return ("middle_of_row" if opposite else "corner_building"), aspect, is_rectangle
    return "enclosed", aspect, is_rectangle


# ---- facade wall ----

def choose_wall(free, prg_points, is_rectangle):
    """-> (wall, rule) out of the free walls (at least one)."""
    longest = max(w["free_length"] for w in free)

    def prg_distance(w):
        return min((w["anchor"].distance(Point(p)) for p in prg_points), default=0.0)

    def by_length(walls):
        return min(walls, key=lambda w: (-round(w["free_length"]), prg_distance(w)))

    if is_rectangle:
        votes = Counter()
        for p in prg_points:
            i, d = min(((i, w["line"].distance(Point(p))) for i, w in enumerate(free)), key=lambda t: t[1])
            if d <= ENTRANCE_DISTANCE_M:
                votes[i] += 1
        if votes:
            entrance = free[max(votes, key=lambda i: (votes[i], free[i]["free_length"]))]
            if entrance["free_length"] >= SIMILAR_LENGTH * longest:
                return entrance, "entrance_wall"
            return by_length([w for w in free if w["free_length"] >= SIMILAR_LENGTH * longest]), \
                "long_wall_over_entrance"
    return by_length(free), "longest_free_wall"


def depth_along(polygon, x, y, east, north):
    """Distance from the facade wall at (x, y) through the building, against the outward direction, to the
    farthest point of the footprint on that line (the far side; courtyards are crossed)."""
    start = (x + 0.1 * east, y + 0.1 * north)    # a little outside, so the wall itself is crossed
    end = (x - 500 * east, y - 500 * north)
    inside = polygon.intersection(LineString([start, end]))
    if inside.is_empty:
        return 0.0
    return max(math.hypot(px - x, py - y) for px, py in shapely.get_coordinates(inside))


def analyse(polygon, tree, polygons, prg_points):
    """-> the FACADE_COLUMNS values of one building."""
    near = [polygons[i] for i in tree.query(polygon.buffer(TOUCH_BUFFER_M), predicate="intersects")
            if polygons[i] is not polygon]
    neighbours = unary_union([n.buffer(SHARED_BUFFER_M) for n in near]) if near else None

    ring = list(orient(polygon, 1.0).exterior.coords)
    walls = [w for w in (describe_wall(p, neighbours) for p in split_walls(ring)) if w]
    category, aspect, is_rectangle = categorize(polygon, walls)

    free = [w for w in walls if w["free_length"] >= MIN_FREE_WALL_M]
    head = [category, f"{aspect:.2f}", len(free)]
    if not free:
        return head + ["no_free_wall"] + [""] * 9

    wall, rule = choose_wall(free, prg_points, is_rectangle)
    # round first, so that the written line passes exactly through the written center
    x, y = round(wall["anchor"].x, 2), round(wall["anchor"].y, 2)
    east, north = (round(v, 8) for v in wall["out"])
    a, b = north, -east
    lon, lat = TO_WGS84.transform(x, y)
    return head + [rule, f"{wall['free_length']:.1f}", f"{x:.2f} {y:.2f}", f"{lat:.6f}", f"{lon:.6f}",
                   f"{east:.8f} {north:.8f}", f"{a:.8f}", f"{b:.8f}", f"{-(a * x + b * y):.4f}",
                   f"{depth_along(polygon, x, y, east, north):.1f}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--gml", default=None, help="PRG GML; default: first data/raw/12_malopolskie_*.gml")
    ap.add_argument("--prg-extract", default=DEFAULT_PRG_EXTRACT)
    ap.add_argument("--reextract-prg", action="store_true")
    ap.add_argument("--default-city", default="Tarnów")
    ap.add_argument("--edge-cases", default=DEFAULT_EDGE_CASES)
    ap.add_argument("--buildings", nargs="+", default=DEFAULT_BUILDINGS)
    ap.add_argument("--max-distance", type=float, default=10.0)
    args = ap.parse_args()

    if args.reextract_prg or not Path(args.prg_extract).exists():
        write_prg_extract(args.gml or sorted(glob.glob(DEFAULT_GML))[0], args.prg_extract)
    index, loose = index_prg_points(args.prg_extract)
    prg_addresses = load_prg_addresses(args.prg_extract)
    print(f"Loaded {len(index)} PRG address keys")

    buildings = [b for path in args.buildings for b in load_buildings(path)]
    print(f"Loaded {len(buildings)} buildings")
    polygons = [Polygon(b["exterior"], b["holes"]) for b in buildings]
    by_id = {b["id"].upper(): polygons[i] for i, b in enumerate(buildings)}
    tree = STRtree(polygons)

    with open(args.input, encoding="utf-8-sig", newline="") as f:
        addresses = [row[0] for row in csv.reader(f)][1:]
    edge_cases = load_edge_cases(args.edge_cases, args.default_city) if Path(args.edge_cases).exists() else {}

    # one (mpec address, PRG coordinates) pair per output row
    pairs, missing = [], []
    for address in addresses:
        parsed = parse_mpec(address, args.default_city)
        coords = lookup(parsed, index, loose) if parsed else ""
        if not coords and address in edge_cases:
            for prg_address, city in edge_cases[address]:
                coords = lookup(parse_prg_address(prg_address, city), index, loose)
                if not coords:
                    missing.append(f"{address} -> {prg_address}")
                pairs.append((address, coords))
            continue
        if not coords:
            missing.append(address)
        pairs.append((address, coords))
    print(f"{len(pairs)} rows, {len(missing)} without a PRG point")
    for address in missing[:25]:
        print("  unmatched:", address)

    counts = {"inside": 0, "nearest": 0, "none": 0, "no coordinates": 0}
    rows, prg_points = [], defaultdict(set)
    for address, coords in pairs:
        city, prg_address = prg_addresses.get(coords, ("", ""))
        row = [address, city, prg_address, coords, *to_lat_lon(coords)]
        if not coords:
            counts["no coordinates"] += 1
            rows.append(row + ["", "", "no coordinates", "", "", "", "", "", ""])
            continue
        x, y = map(float, coords.split())
        building, kind, dist = match(buildings, x, y, args.max_distance)
        counts[kind] += 1
        if building:
            rows.append(row + [building["id"], building["egib"], kind, f"{dist:.1f}", building["function"],
                               *center_columns(building)])
            prg_points[building["id"].upper()].add((x, y))
        else:
            rows.append(row + ["", "", kind, "", "", "", "", "", ""])
    print(f"{len(pairs)} addresses: {counts}")

    facades = {key: analyse(by_id[key], tree, polygons, sorted(points)) for key, points in prg_points.items()}
    id_column = COLUMNS.index("BDOT_id")
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow(row + facades.get(row[id_column].upper(), [""] * len(FACADE_COLUMNS)))
    print(f"Wrote {len(rows)} rows ({len(facades)} buildings) to {args.output}")
    for title, index in (("category", 0), ("facade rule", 3)):
        print(f"By {title}:")
        for value, n in Counter(v[index] for v in facades.values()).most_common():
            print(f"  {value}: {n}")


if __name__ == "__main__":
    main()
