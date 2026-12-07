"""Black out everything except the target building in the Street View photos of a folder with a manifest.csv.

For every photo in <raw>/manifest.csv two masks are combined:
  1. SegFormer (a street-scene semantic segmentation model) labels every pixel; the "building" class
     is kept. Trees, cars, sky, road, fences and so on are therefore removed, but a row of attached
     buildings comes out as one blob.
  2. The target building is told apart from its neighbours with geometry: its BDOT footprint (and
     the LoD1 height from dataset.csv) is projected into the image with the same panorama position,
     heading, pitch and fov the camera was aimed with. Walls and roof of that box, grown by
     --margin-px, give the region where the building can be.
The photo is kept where both masks agree and black everywhere else.

Every step has its own folder under --root, and the file keeps the name of the photo (its stem) with the
folder's name added:
    raw/        {stem}.jpg             the photos as downloaded, with manifest.csv (not written here)
    projection/ {stem}_projection.png  mask 2: the projected footprint (white = the building can be here)
    semantic/   {stem}_semantic.png    mask 1: the SegFormer "building" class (white = building)
    masked/     {stem}_masked.jpg      the photo kept where both masks agree, black elsewhere
    debug/      {stem}_debug.jpg       with --debug: original | semantic | projection | masked side by side
The folder names are the STAGE_* constants below. --raw points at the photos when they are not in
<root>/raw. Photos that already have a masked file are skipped unless --overwrite is given. Photos whose
footprint is not found, or whose panorama position is unknown, are skipped, not masked with the building
class alone, since that would keep the neighbours. With --no-footprint there is no footprint mask, so
nothing is written to projection/.

With --crop-bbox the photo is cropped to the target building before segmentation:
  1. the projection is computed on the full photo,
  2. a square window is taken around the projection's bounding box, padded by --crop-pad on each side, with a
     side of at least --crop-min px and at most the photo's shorter side (the window is shifted back
     inside the photo rather than padded),
  3. the raw photo and the projection are cut to that window (no resizing, native pixels),
  4. SegFormer runs on the cropped photo, so it sees the building at a higher resolution,
  5. the cropped semantic and projection masks are combined as usual.
The cropped raw photo goes to cropped/ instead of being read from raw/:
    cropped/    {stem}_cropped.jpg     the raw photo cut to the window
    projection/, semantic/, masked/    as above, all the size of the window
    crops.csv                          one row per photo: the window in full-photo pixels and the projection bbox
Photos whose projection is empty (the building is not in view) are skipped. Run it on a separate --root, e.g.
    python scripts/mask_panos.py --crop-bbox --root data/gsv_b5_640_bbox --raw data/gsv/raw
        --model nvidia/segformer-b5-finetuned-cityscapes-1024-1024 --input-size 640

With --shared-walls the projection leaves out the walls that neighbouring buildings hide. The default projection
draws every wall of the footprint, also the ones shared with attached neighbours; those land on the neighbour's
facade, which SegFormer labels "building" too, so a part of the neighbour stays in the masked photo. Instead:
  1. a piece of the outline is shared when it lies within SHARED_BUFFER_M of another BDOT footprint; edges are
     split, so a wall that is only partly covered keeps its free part,
  2. a shared piece is hidden up to the neighbour's height: the LoD1 height from dataset.csv, else its BDOT floors
     times the median metres per floor of the buildings in dataset.csv. A neighbour less than
     HEIGHT_TOLERANCE_FLOORS floors lower, or of unknown height, hides it completely,
  3. free pieces are drawn from the ground to the roof, partly hidden ones from the neighbour's height to the roof
     minus the neighbour's own block as the camera sees it. Walls facing away from the camera and the roof are not
     drawn (the roof is never seen from above from 2.5 m, and it would fill the place of the shared walls again),
  4. the building is solid: in every pixel a wall is only drawn when no other wall of the same building is more than
     OWN_WALL_MARGIN_M in front of it. The shared walls count here too: they are not drawn, but they still block the
     view. Without this, a wall at the back (e.g. of an L-shaped building) would show up on the neighbour's facade.
Other buildings that stand in front of the target without touching it are not taken into account.
--margin-px is applied after that, and --crop-bbox crops around this smaller projection, so the window can differ
from the one without the switch. Photos already masked in --root are skipped whatever switches they were made with,
so use a separate --root, and the same switches for every run into it:
    python scripts/mask_panos.py --shared-walls --crop-bbox --root data/gsv_shared_walls --raw data/gsv/raw
        --model nvidia/segformer-b5-finetuned-cityscapes-1024-1024 --input-size 640

The panorama position (pano_lat, pano_lon) is taken from the manifest when it has the columns,
otherwise looked up by pano_id in the --coords files: a panorama is at the same
place whichever building it was fetched for.

The projection assumes a camera 2.5 m above the ground and the LoD1 height,
or 12 m when there is none, so a steep pitched roof can reach a little above the projected region;
raise --margin-px if roofs get cut off.

Requires torch, transformers, pillow >= 9.1, numpy, pyproj, shapely >= 2
(pip install torch transformers pillow numpy pyproj shapely).
The model weights (about 100 MB for b2) are downloaded from Hugging Face on the first run. The
default model is trained on Cityscapes, whose licence is non-commercial.

python scripts/mask_panos.py --root data/gsv_{num} --raw data/gsv/raw --limit 100 --input-size {num} --model nvidia/segformer-b{num}-finetuned-cityscapes-1024-1024
- good for testing different nn without cluttering


Usage:
    python scripts/mask_panos.py [--root data/gsv] [--raw DIR] [--coords FILE ...]
        [--limit N] [--debug] [--overwrite] [--margin-px 12]
        [--model nvidia/segformer-b2-finetuned-cityscapes-1024-1024] [--input-size 1024] [--no-footprint]
        [--crop-bbox [--crop-min 224] [--crop-pad 0.10]] [--shared-walls]
"""
import argparse
import csv
import math
import os
import statistics
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from build_addresses import DEFAULT_BUILDINGS, SHARED_BUFFER_M, TOUCH_BUFFER_M, load_buildings
from build_dataset import load_floors

R = 6371000                 # Earth radius, meters
CAMERA_HEIGHT_M = 2.5       # approximate Street View camera height above ground
DEFAULT_HEIGHT_M = 12       # used when dataset.csv has no measured height
NEAR_M = 0.2                # points closer than this to the camera plane are clipped away
DEFAULT_MODEL = "nvidia/segformer-b2-finetuned-cityscapes-1024-1024"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TO_WGS84 = Transformer.from_crs(2180, 4326, always_xy=True)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "data/gsv"
DEFAULT_DATASET = ROOT / "data/dataset.csv"
DEFAULT_COORDS = [ROOT / "data/gis/panos_2_history.csv", ROOT / "data/gis/panos_search_log.csv"]

# --shared-walls (with TOUCH_BUFFER_M and SHARED_BUFFER_M of build_addresses.py)
MIN_PART_M = 0.5                # outline pieces shorter than this are dropped (slivers at the corners)
HEIGHT_TOLERANCE_FLOORS = 2     # a neighbour less than this many floors lower hides the shared wall completely
OWN_WALL_MARGIN_M = 0.3         # a wall of the building this much in front of another one hides it

STAGE_RAW = "raw"               # folder names under --root; a file in a stage folder gets _<name> after its stem
STAGE_PROJECTION = "projection"
STAGE_SEMANTIC = "semantic"
STAGE_MASKED = "masked"
STAGE_DEBUG = "debug"
STAGE_CROPPED = "cropped"       # --crop-bbox: the raw photo cut to the window around the projection
CROPS_CSV = "crops.csv"         # --crop-bbox: the window of every photo, written to --root
CROPS_COLUMNS = ["file", "bdot_id", "photo_width", "photo_height", "left", "top", "right", "bottom", "side",
                 "proj_left", "proj_top", "proj_right", "proj_bottom"]


def stage_file(root, stage, stem, ext):
    """-> root/<stage>/<stem>_<stage><ext>, e.g. data/gsv/masked/ABC_xyz_masked.jpg"""
    return Path(root) / stage / f"{stem}_{stage}{ext}"


def mask_image(mask):
    return Image.fromarray(mask.astype(np.uint8) * 255)


def load_pano_coords(paths):
    """-> {pano_id: (lat, lon)} from the csv files that have pano_id, pano_lat and pano_lon."""
    coords = {}
    for path in paths:
        if not Path(path).exists():
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                try:
                    coords.setdefault(r["pano_id"], (float(r["pano_lat"]), float(r["pano_lon"])))
                except (KeyError, TypeError, ValueError):
                    continue
    return coords


# ---------- footprint projection ----------

def footprint_enu(ring, pano_lat, pano_lng):
    """Footprint corners (EPSG:2180) as (east, north) meters from the panorama, true-north aligned."""
    lon, lat = TO_WGS84.transform([x for x, _ in ring], [y for _, y in ring])
    k = math.pi / 180 * R
    east = (np.array(lon) - pano_lng) * math.cos(math.radians(pano_lat)) * k
    north = (np.array(lat) - pano_lat) * k
    return np.column_stack([east, north])


def camera_basis(heading, pitch):
    """Right, up and forward unit vectors (east, north, up) of a Street View camera."""
    h, p = math.radians(heading), math.radians(pitch)
    forward = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), math.sin(p)])
    right = np.array([math.cos(h), -math.sin(h), 0.0])
    up = np.array([-math.sin(h) * math.sin(p), -math.cos(h) * math.sin(p), math.cos(p)])
    return right, up, forward


def clip_near(polygon):
    """Sutherland-Hodgman clip of a camera-space polygon against the plane z = NEAR_M."""
    out = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        a_in, b_in = a[2] >= NEAR_M, b[2] >= NEAR_M
        if a_in:
            out.append(a)
        if a_in != b_in:
            out.append(a + (NEAR_M - a[2]) / (b[2] - a[2]) * (b - a))
    return out


def face_pixels(face, basis, f, size):
    """Pixel polygon of a 3D face (east, north, up from the camera), or None when it is behind the camera."""
    right, up, forward = basis
    camera = clip_near([np.array([np.dot(v, right), np.dot(v, up), np.dot(v, forward)]) for v in map(np.array, face)])
    if len(camera) < 3:
        return None
    pixels = [(size[0] / 2 + f * x / z, size[1] / 2 - f * y / z) for x, y, z in camera]
    return [(max(-1e5, min(1e5, px)), max(-1e5, min(1e5, py))) for px, py in pixels]


def polygon_mask(pixels, size):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(pixels, fill=255)
    return np.array(mask) > 0


def footprint_region(ring_enu, height, heading, pitch, fov, size, margin_px):
    """Boolean image mask of the building's walls and roof as seen by the camera, grown by margin_px."""
    basis = camera_basis(heading, pitch)
    f = (size[0] / 2) / math.tan(math.radians(fov) / 2)
    ground, roof = -CAMERA_HEIGHT_M, height - CAMERA_HEIGHT_M

    corners = [tuple(p) for p in ring_enu]
    if corners[0] == corners[-1]:
        corners = corners[:-1]
    faces = [[(e1, n1, ground), (e2, n2, ground), (e2, n2, roof), (e1, n1, roof)]
             for (e1, n1), (e2, n2) in zip(corners, corners[1:] + corners[:1])]
    faces.append([(e, n, roof) for e, n in corners])

    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for face in faces:
        pixels = face_pixels(face, basis, f, size)
        if pixels:
            draw.polygon(pixels, fill=255)
    if margin_px > 0:
        mask = mask.filter(ImageFilter.MaxFilter(2 * margin_px + 1))
    return np.array(mask) > 0


# ---------- projection without shared walls (--shared-walls) ----------

def metres_per_floor(path):
    """Median LoD1 height / number of floors of the buildings in dataset.csv (it has one row per month)."""
    ratios = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["bdot_id"] not in ratios:
                height, floors = float(r["measured_height"] or 0), float(r["number_of_floors"] or 0)
                ratios[r["bdot_id"]] = height / floors if height > 0 and floors > 0 else None
    ratios = [x for x in ratios.values() if x is not None]
    if not ratios:
        raise SystemExit(f"--shared-walls: no building in {path} has both measured_height and number_of_floors")
    return statistics.median(ratios)


def line_parts(geom, edge):
    """Straight pieces ((x1, y1), (x2, y2)) of geom of at least MIN_PART_M, each in the direction of edge."""
    parts = []
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type != "LineString" or g.length < MIN_PART_M:
            continue
        a, b = g.coords[0], g.coords[-1]
        parts.append((b, a) if edge.project(Point(a)) > edge.project(Point(b)) else (a, b))
    return parts


class SharedWalls:
    """The walls of a building that neither its neighbours nor the building itself hide, and their projection."""

    def __init__(self, buildings, floors, measured, floor_m):
        # buildings: all BDOT footprints; floors, measured: {upper case id: number of floors as text / LoD1 height};
        # floor_m: metres per floor
        self.buildings, self.floors, self.measured, self.floor_m = buildings, floors, measured, floor_m
        self.polygons = [Polygon(b["exterior"], b["holes"]) for b in buildings]
        self.tree = STRtree(self.polygons)
        self.index = {b["id"].upper(): i for i, b in enumerate(buildings)}
        self.walls = {}         # (building id, height) -> result of visible_walls, shared by all its photos

    def neighbour_height(self, j):
        """LoD1 height, else floors * metres per floor, else None."""
        building_id = self.buildings[j]["id"].upper()
        if building_id in self.measured:
            return self.measured[building_id]
        try:
            n = float(self.floors.get(building_id, ""))
        except ValueError:
            return None
        return n * self.floor_m if n > 0 else None

    def outline(self, bdot_id):
        """Corners of the footprint (EPSG:2180), closed and counter-clockwise: the outside is right of each edge."""
        return list(orient(Polygon(self.buildings[self.index[bdot_id.upper()]]["exterior"]), 1.0).exterior.coords)

    def visible_walls(self, bdot_id, height):
        """-> [(edge, start, end, hidden_m, neighbours)]: the pieces of the outline that the neighbours do not hide
        completely, with the number of their edge in the outline, the height up to which they are hidden (0 = free)
        and the indices of the buildings that hide them."""
        key = (bdot_id.upper(), height)
        if key in self.walls:
            return self.walls[key]
        i = self.index[key[0]]
        near = [j for j in self.tree.query(self.polygons[i].buffer(TOUCH_BUFFER_M), predicate="intersects") if j != i]
        zones = {j: self.polygons[j].buffer(SHARED_BUFFER_M) for j in near}
        covered = unary_union(list(zones.values()))         # empty without neighbours
        walls = []
        outline = self.outline(bdot_id)
        for k, edge in enumerate(LineString(ends) for ends in zip(outline, outline[1:])):
            walls += [(k, a, b, 0.0, []) for a, b in line_parts(edge.difference(covered), edge)]
            for a, b in line_parts(edge.intersection(covered), edge):
                piece = LineString([a, b])
                by = [j for j in near if piece.intersection(zones[j]).length > 0.5 * piece.length]
                heights = [self.neighbour_height(j) for j in by]
                if not heights or None in heights:
                    continue                                # unknown height: taken to hide the wall
                hidden = max(heights)
                if hidden <= height - HEIGHT_TOLERANCE_FLOORS * self.floor_m:
                    walls.append((k, a, b, hidden, by))
        self.walls[key] = walls
        return walls

    def own_depths(self, bdot_id, position, height, basis, f, size):
        """Every wall that faces the camera, shared or not, from the ground to the roof -> ({edge: depth of that wall
        in every pixel}, depth of the nearest wall in every pixel), or ({}, None) when there are fewer than two such
        walls in the photo, so none can hide another."""
        right, up, forward = basis
        ground, roof = -CAMERA_HEIGHT_M, height - CAMERA_HEIGHT_M
        corners = footprint_enu(self.outline(bdot_id), *position)
        faces = []              # (edge, mask, normal, offset of its plane, nearest and farthest depth)
        for k, ((e1, n1), (e2, n2)) in enumerate(zip(corners, corners[1:])):
            normal = np.array([n2 - n1, e1 - e2, 0.0])      # outward
            offset = normal[0] * e1 + normal[1] * n1
            if offset >= 0:                                 # faces away from the camera
                continue
            face = [(e1, n1, ground), (e2, n2, ground), (e2, n2, roof), (e1, n1, roof)]
            pixels = face_pixels(face, basis, f, size)
            if pixels is None:
                continue
            mask = polygon_mask(pixels, size)
            if mask.any():
                z = [np.dot(v, forward) for v in map(np.array, face)]
                faces.append((k, mask, normal, offset, max(min(z), NEAR_M), max(z)))
        if len(faces) < 2:
            return {}, None
        u = ((np.arange(size[0]) - size[0] / 2) / f)[None, :]
        v = ((size[1] / 2 - np.arange(size[1])) / f)[:, None]
        depth, nearest = {}, np.full(size[::-1], np.inf)
        for k, mask, normal, offset, z_min, z_max in faces:
            # the ray of pixel (u, v) is forward + u * right + v * up; this is its depth on the plane of the wall
            slope = normal @ forward + u * (normal @ right) + v * (normal @ up)
            z = np.full(slope.shape, z_max)
            np.divide(offset, slope, out=z, where=slope < -1e-9)
            depth[k] = np.clip(z, z_min, z_max)             # border pixels can be a little outside the wall
            nearest = np.where(mask, np.minimum(nearest, depth[k]), nearest)
        return depth, nearest

    def region(self, bdot_id, position, height, heading, pitch, fov, size, margin_px):
        """Like footprint_region, but only with the parts of the walls that neither the neighbours nor the building
        itself hide. position = (lat, lon)."""
        basis = camera_basis(heading, pitch)
        f = (size[0] / 2) / math.tan(math.radians(fov) / 2)
        roof = height - CAMERA_HEIGHT_M
        region = np.zeros(size[::-1], dtype=bool)
        blocks = {}             # neighbour -> its walls and roof as the camera sees them, without margin
        depth, nearest = self.own_depths(bdot_id, position, height, basis, f, size)
        for edge, start, end, hidden, neighbours in self.visible_walls(bdot_id, height):
            (e1, n1), (e2, n2) = footprint_enu([start, end], *position)
            # the outward normal is (n2 - n1, e1 - e2) and the camera is at the origin: skip walls facing away
            if (n2 - n1) * -e1 - (e2 - e1) * -n1 <= 0:
                continue
            bottom = hidden - CAMERA_HEIGHT_M
            pixels = face_pixels([(e1, n1, bottom), (e2, n2, bottom), (e2, n2, roof), (e1, n1, roof)], basis, f, size)
            if pixels is None:
                continue
            face = polygon_mask(pixels, size)
            if edge in depth:
                face &= depth[edge] <= nearest + OWN_WALL_MARGIN_M
            # a lower neighbour stands in front of the wall above it, so it hides what its block covers
            for j in neighbours:
                if j not in blocks:
                    ring_enu = footprint_enu(self.buildings[j]["exterior"], *position)
                    blocks[j] = footprint_region(ring_enu, self.neighbour_height(j), heading, pitch, fov, size, 0)
                face &= ~blocks[j]
            region |= face
        if margin_px > 0:
            region = np.array(mask_image(region).filter(ImageFilter.MaxFilter(2 * margin_px + 1))) > 0
        return region


# ---------- cropping (--crop-bbox) ----------

def projection_bbox(region):
    """(left, top, right, bottom) of the True pixels, right / bottom exclusive, or None when there are none."""
    rows, cols = np.flatnonzero(region.any(axis=1)), np.flatnonzero(region.any(axis=0))
    if not len(rows):
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def crop_window(bbox, image_size, min_side, pad):
    """Square (left, top, right, bottom) window centred on bbox, its longer side padded by the share pad on each
    side. The window side is at least min_side and at most the photo's shorter side (which wins when they
    conflict); a window that sticks out is shifted back inside the photo."""
    width, height = image_size
    left, top, right, bottom = bbox
    side = max(right - left, bottom - top) * (1 + 2 * pad)
    side = int(round(min(max(side, min_side), width, height)))
    x = int(round(min(max((left + right) / 2 - side / 2, 0), width - side)))
    y = int(round(min(max((top + bottom) / 2 - side / 2, 0), height - side)))
    return x, y, x + side, y + side


def read_crops(path):
    """-> {file: row} of an existing crops.csv, so a resumed run keeps the windows of photos done earlier."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def write_crops(path, crops):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CROPS_COLUMNS)
        writer.writeheader()
        writer.writerows(crops[k] for k in sorted(crops))
    os.replace(tmp, path)


# ---------- segmentation ----------

def load_model(name, device):
    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(name).to(device).eval()
    building_ids = [int(i) for i, label in model.config.id2label.items()
                    if label.split(",")[0].strip().lower() == "building"]
    if not building_ids:
        raise RuntimeError(f"model {name} has no 'building' class: {sorted(model.config.id2label.values())[:20]}")
    return model, building_ids


def building_class_mask(image, model, building_ids, device, input_size):
    """Pixels of the 'building' class; the image is resized to input_size x input_size and normalised
    like the SegFormer training data (ImageNet mean/std), the logits are scaled back to the image."""
    import torch
    pixels = np.asarray(image.resize((input_size, input_size), Image.BILINEAR), dtype=np.float32) / 255
    pixels = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    batch = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(pixel_values=batch).logits
    logits = torch.nn.functional.interpolate(logits, size=image.size[::-1], mode="bilinear", align_corners=False)
    labels = logits.argmax(dim=1)[0].cpu().numpy()
    return np.isin(labels, building_ids)


# ---------- main ----------

def debug_image(image, building, region, result):
    panels = [image,
              Image.fromarray((building * 255).astype(np.uint8)).convert("RGB"),
              Image.fromarray((region * 255).astype(np.uint8)).convert("RGB"),
              result]
    panels = [p.resize((320, 320)) for p in panels]
    sheet = Image.new("RGB", (320 * len(panels), 320))
    for i, p in enumerate(panels):
        sheet.paste(p, (320 * i, 0))
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="folder with raw/ and where projection/, semantic/, "
                    "masked/ (and debug/) are written")
    ap.add_argument("--raw", help="folder with the photos and manifest.csv; default: <root>/raw")
    ap.add_argument("--coords", nargs="*", default=[str(p) for p in DEFAULT_COORDS],
                    help="csv files with pano_id, pano_lat, pano_lon, for manifests that lack them")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--margin-px", type=int, default=12)
    ap.add_argument("--input-size", type=int, default=1024, help="side the photo is resized to for the model")
    ap.add_argument("--no-footprint", action="store_true", help="keep every building-class pixel (neighbours too)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="process at most this many photos")
    ap.add_argument("--device", default=None, help="cpu / cuda; default: cuda when available")
    ap.add_argument("--crop-bbox", action="store_true",
                    help="crop the photo to a square window around the projection before segmenting it")
    ap.add_argument("--crop-min", type=int, default=224, help="--crop-bbox: smallest window side in px")
    ap.add_argument("--crop-pad", type=float, default=0.10,
                    help="--crop-bbox: window side = projection bbox side * (1 + 2 * pad)")
    ap.add_argument("--shared-walls", action="store_true",
                    help="leave the walls hidden by neighbouring buildings or by the building itself out of "
                         "the projection; use a separate --root")
    args = ap.parse_args()
    if args.crop_bbox and args.no_footprint:
        ap.error("--crop-bbox needs the footprint projection, it cannot be used with --no-footprint")
    if args.shared_walls and args.no_footprint:
        ap.error("--shared-walls changes the footprint projection, it cannot be used with --no-footprint")
    if args.crop_min < 1:
        ap.error("--crop-min must be at least 1")

    root = Path(args.root)
    raw_dir = Path(args.raw) if args.raw else root / STAGE_RAW
    with open(raw_dir / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    todo = []
    for row in rows:
        source = raw_dir / row["file"]
        if source.exists() and (args.overwrite or not stage_file(root, STAGE_MASKED, source.stem, ".jpg").exists()):
            todo.append(row)
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(rows)} photos in the manifest, {len(todo)} to mask")
    if not todo:
        return
    stages = [STAGE_SEMANTIC, STAGE_MASKED] + ([] if args.no_footprint else [STAGE_PROJECTION]) \
        + ([STAGE_CROPPED] if args.crop_bbox else []) + ([STAGE_DEBUG] if args.debug else [])
    for stage in stages:
        (root / stage).mkdir(parents=True, exist_ok=True)
    coords = load_pano_coords(args.coords)

    heights = {}
    with open(args.dataset, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            heights.setdefault(r["bdot_id"], float(r["measured_height"]) if r["measured_height"] else None)
    footprints, shared_walls = {}, None
    if not args.no_footprint:
        wanted = {r["bdot_id"].upper() for r in todo}
        buildings = []          # every footprint, only kept for --shared-walls
        for path in DEFAULT_BUILDINGS:
            for b in load_buildings(path):
                if b["id"].upper() in wanted:
                    footprints[b["id"].upper()] = b["exterior"]
                if args.shared_walls:
                    buildings.append(b)
        if args.shared_walls:
            floors = {}
            for path in DEFAULT_BUILDINGS:
                floors.update(load_floors(path))
            floor_m = metres_per_floor(args.dataset)
            shared_walls = SharedWalls(buildings, floors, {k.upper(): h for k, h in heights.items() if h}, floor_m)
            print(f"Projection without shared walls: {len(buildings)} footprints, {floor_m:.2f} m per floor")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model} on {device} ...")
    model, building_ids = load_model(args.model, device)

    crops_path = root / CROPS_CSV
    crops = read_crops(crops_path) if args.crop_bbox else {}

    done = skipped = 0
    for row in todo:
        source = raw_dir / row["file"]
        stem = source.stem
        image = Image.open(source).convert("RGB")
        # the projection only needs the photo's size, so it is computed first: --crop-bbox crops around it
        # before the segmentation runs
        if args.no_footprint:
            region = np.ones(image.size[::-1], dtype=bool)
        else:
            ring = footprints.get(row["bdot_id"].upper())
            if ring is None:
                print(f"[skip] {source.name}: footprint not found")
                skipped += 1
                continue
            position = (float(row["pano_lat"]), float(row["pano_lon"])) if row.get("pano_lat") \
                else coords.get(row["pano_id"])
            if position is None:
                print(f"[skip] {source.name}: position of panorama {row['pano_id']} unknown")
                skipped += 1
                continue
            height = heights.get(row["bdot_id"]) or DEFAULT_HEIGHT_M
            view = (float(row["heading"]), float(row["pitch"]), float(row["fov"]), image.size, args.margin_px)
            if shared_walls:
                region = shared_walls.region(row["bdot_id"], position, height, *view)
            else:
                region = footprint_region(footprint_enu(ring, *position), height, *view)
        if args.crop_bbox:
            bbox = projection_bbox(region)
            if bbox is None:
                print(f"[skip] {source.name}: projection is empty, no wall of the building is in view")
                skipped += 1
                continue
            window = crop_window(bbox, image.size, args.crop_min, args.crop_pad)
            l, t, r, b = window
            crops[row["file"]] = dict(zip(CROPS_COLUMNS, [row["file"], row["bdot_id"], *image.size, *window, r - l,
                                                           *bbox]))
            image, region = image.crop(window), region[t:b, l:r]
            image.save(stage_file(root, STAGE_CROPPED, stem, ".jpg"), quality=95)
        building = building_class_mask(image, model, building_ids, device, args.input_size)
        keep = building & region
        result = Image.fromarray(np.array(image) * keep[..., None].astype(np.uint8))
        mask_image(building).save(stage_file(root, STAGE_SEMANTIC, stem, ".png"))
        if not args.no_footprint:
            mask_image(region).save(stage_file(root, STAGE_PROJECTION, stem, ".png"))
        result.save(stage_file(root, STAGE_MASKED, stem, ".jpg"), quality=95)
        if args.debug:
            debug_image(image, building, region, result).save(stage_file(root, STAGE_DEBUG, stem, ".jpg"), quality=90)
        share = keep.mean()
        note = "  [warn] almost nothing left" if share < 0.02 else ""
        size_note = f" (window {image.width}px)" if args.crop_bbox else ""
        print(f"[ok] {source.name}: {share:.0%} of the image kept{size_note}{note}")
        done += 1
        if args.crop_bbox and done % 500 == 0:      # so an interrupted run keeps the windows it already cut
            write_crops(crops_path, crops)
    if args.crop_bbox:
        write_crops(crops_path, crops)
        print(f"Windows of {len(crops)} photos in {crops_path}")
    print(f"Masked {done}, skipped {skipped}")


if __name__ == "__main__":
    main()
