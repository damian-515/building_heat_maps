"""Cut the target roof out of the aerial images of fetch_rooftops.py: everything but the roof becomes black.

Every image of <root>/manifest.csv goes through these steps. Each has its own folder under --root, and the file keeps the
stem of the raw image ({bdot_id}_{year}) with the folder's name added:
    raw/        {stem}.jpg             the image as fetched (not written here)
    roof/       {stem}_roof.png        roof score of LOFT (trained on roofs of leaning buildings), full image, grey, 0.25 m grid
    building/   {stem}_building.png    building probability of RF-DETR, full image, grey, 0.25 m grid; has the facades too
    cropped/    {stem}_cropped.jpg     the image cut to the smallest square around the roof, plus --crop-pad, native pixels
    projection/ {stem}_projection.png  the BDOT footprint moved to the roof and grown by GROW_M (white = the roof can be here)
    semantic/   {stem}_semantic.png    RF-DETR on the crop (white = building)
    masked/     {stem}_masked.jpg      the crop kept where both masks agree, black elsewhere
    masks.csv                          one row per image: the shift, the crop window, the scores and what to check
cropped/, projection/, semantic/ and masked/ have the size of the crop, roof/ and building/ cover the full image.

The shift. The images are not corrected for leaning buildings: a roof is moved away from its footprint, straight away from the
camera, by height * distance / (H - height), where distance is from the camera to the building on the ground and H is the
flying height (FLIGHT_HEIGHT). geoportal publishes where the photos were taken and, for 2018-2025, which photo each spot of the
orthophoto comes from (seamlines), so the shift is calculated and only corrected in the image by REFINE_M plus REFINE_SHARE of
it. Without a seamline (2012, 2014, 2015, 2016) the N_CAMERAS nearest photos are tried and the one that fits the image best is
taken, which is less reliable. The fit compares roof/ and building/ with the footprints of the building and its neighbours,
all moved in proportion to their heights. <root>/cameras.csv and seams.csv keep the camera data; they are downloaded when missing.

The mask. On a tight crop RF-DETR sometimes loses a roof it finds in the full image; when it marks CROP_LOSS less of the moved
polygon there, the full-image probability (building/) is cut to the crop instead (semantic_from in masks.csv). When it marks
less than MIN_SEEN of the polygon, masked/ is the projection alone. The column check says what to look at:
    no building     almost nothing of the polygon is marked: not built yet or demolished. No file in masked/
    polygon only    see above
    low fit         the roof map does not stand out inside the moved polygon
    cut by a seam   the building lies across two photos, which lean differently
    no camera       no photo of that year is known, the polygon was not moved

Images whose files all exist are skipped, so a stopped run is continued by starting it again; when a file is missing, that step
and all after it are made. --from STEP makes STEP (roof, building, shift, cropped, projection, semantic, masked) and all after
it again, for every selected image: roof/ and building/ are the slow ones, --from shift keeps them. A run with --from that is
stopped starts over. The settings are not remembered: after changing one, use --from with the first step it touches.

--test [N] is a trial: N random buildings (default 5), always made from scratch, written to <root>/mask_test.
--batch N takes the next N buildings that are not finished.

Progress is printed every 5 % of the images of the run, with the time it took so far. About 2 s per image on a CPU.

Requires torch, torchvision, transformers >= 5.9, scipy, shapely >= 2, numpy, pillow, pyproj, and pyshp and requests when the camera
data is downloaded. The weights (about 800 MB) are downloaded from Hugging Face on the first run.

Usage:
    python scripts/mask_rooftops.py --test                   # 5 buildings, to look at
    python scripts/mask_rooftops.py                          # everything that is missing
    python scripts/mask_rooftops.py [--root data/satellites] [--test [N]] [--batch N] [--address "1 Maja 2" ...]
                                    [--years 2012 2023 ...] [--from STEP] [--crop-pad 0.03] [--device cpu]
"""
import argparse
import csv
import io
import random
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.signal import fftconvolve
from shapely.geometry import Polygon, box

from build_addresses import DEFAULT_BUILDINGS, load_buildings
from build_dataset import load_floors

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "data/satellites"
DEFAULT_DATASET = ROOT / "data/dataset.csv"
TEST_FOLDER = "mask_test"
STEPS = ["roof", "building", "shift", "cropped", "projection", "semantic", "masked"]
SUFFIX = {"roof": "png", "building": "png", "cropped": "jpg", "projection": "png", "semantic": "png", "masked": "jpg"}
COLUMNS = ["bdot_id", "mpec_addresses", "year", "file", "pixel_m", "shift_east_m", "shift_south_m", "fit", "camera", "neighbours",
           "crop_left", "crop_top", "crop_px", "seen_share", "semantic_from", "roof_share", "check"]
MAX_FAILED_IN_A_ROW = 10
JPEG_QUALITY = 95
SEED = 42

LOFT_NAME, LOFT_FILE = "jwwangchn/BONAI", "BONAI-LOFT-ROA-F1Score-64.31.pth"
RF_NAME = "merve/rf-detr-seg-satellite-buildings"
LOFT_SCALES_M = (0.3, 0.15)     # LOFT runs on the image at these pixel sizes, the maps are averaged
MIN_SCORE = 0.3                 # of a detection, both models

GRID_M = 0.25                   # roof/ and building/ and the shift use this grid
DEFAULT_HEIGHT_M = 12           # no measured height, as in mask_panos.py
FLOOR_M = 3.1
NEIGHBOUR_WEIGHT = 1.0
N_CAMERAS = 8
REFINE_M, REFINE_SHARE = 1.0, 0.1
GROW_M = 0.4
CROP_LOSS = 0.05
SEEN_THRESHOLD = 0.4
MIN_SEEN, MIN_BUILDING, MIN_FIT = 0.6, 0.25, 0.1

# metres above the ground; found by fitting the calculated shifts to the roof maps of 25 buildings
FLIGHT_HEIGHT = {(2012, 0.1): 1658, (2015, 0.25): 3370, (2016, 0.05): 838, (2018, 0.05): 1071, (2018, 0.25): 4308,
                 (2019, 0.25): 5507, (2020, 0.1): 1849, (2021, 0.1): 2429, (2022, 0.25): 4550, (2023, 0.05): 1195,
                 (2024, 0.25): 4938, (2025, 0.05): 1570}
HEIGHT_PER_PIXEL = 18000        # flying height of any other flight = this * pixel size
PHOTO_INDEX = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/ZDJ/WFS/Skorowidze_Srodki_Rzutow_Zdjec"
SEAM_URL = "https://opendata.geoportal.gov.pl/DaneFotogrametryczne/LinieMozaikowania/"
SEAM_FILES = {                  # -> pixel size of the orthophoto made from it; the report number ends with the year
    "DFT.7201.004.2018/1012_BlokB-shpLM-PL2000s7.shz": 0.05, "DFT.7201.019.2018/1024_LM.shz": 0.25,
    "DFT.7201.003.2019/1109_4604-shpLM.shz": 0.25, "DFT.7201.013.2020/1144_1602-lm_1992.shz": 0.1,
    "GI-FOTO.6201.13.2021/2220_shpLM.shz": 0.1, "DFT.7201.003.2022/3496_LM.shz": 0.25,
    "GI-FOTO.6201.23.2023/3666_shpLM.shz": 0.05, "DFT.7201.014.2024/3924_BIS_ET1_LM.shz": 0.25,
    "DFT.7201.014.2024/3938_LM.shz": 0.25, "GK-FOTO.6201.5.2025/4062_1304_lm_1992.shz": 0.05}


# ---- files ----

def path_of(root, step, stem):
    return root / step / f"{stem}_{step}.{SUFFIX[step]}"


def save(img, path):
    """Through a temporary file, so that a stopped run leaves no half-written image."""
    part = path.with_suffix(".part")
    if path.suffix == ".jpg":
        img.save(part, "JPEG", quality=JPEG_QUALITY, subsampling=0)
    else:
        img.save(part, "PNG")
    part.replace(path)


def save_mask(mask, path):
    save(Image.fromarray(mask.astype(np.uint8) * 255), path)


def read_map(path):
    with Image.open(path) as img:
        return np.asarray(img, dtype=np.float32) / 255


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, columns, rows):
    part = path.with_suffix(".part")
    with open(part, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)
    part.replace(path)


def load_masks(path):
    """-> {stem: row}; the last row counts when an image was processed twice"""
    return {Path(r["file"]).stem: r for r in read_csv(path)} if path.exists() else {}


# ---- buildings ----

class Buildings:
    """All BDOT buildings, with the heights of dataset.csv and the floors of BDOT."""

    def __init__(self, dataset):
        missing = [str(p) for p in DEFAULT_BUILDINGS if not Path(p).exists()]
        if missing:
            sys.exit(f"BDOT files not found, unzip data/raw/BDOT10k.zip into data/raw/BDOT10k: {missing}")
        self.all = [b for path in DEFAULT_BUILDINGS for b in load_buildings(path)]
        self.by_id = {b["id"].upper(): b for b in self.all}
        self.boxes = np.array([b["bbox"] for b in self.all])
        self.floors = {}
        for path in DEFAULT_BUILDINGS:
            self.floors.update(load_floors(path))
        self.heights, self.ours = {}, set()
        for r in read_csv(dataset):
            if r["bdot_id"]:
                self.ours.add(r["bdot_id"])
                if r["measured_height"]:
                    self.heights[r["bdot_id"]] = float(r["measured_height"])

    def height(self, bdot_id):
        """LoD1 height, else from the BDOT floors, else None"""
        if bdot_id in self.heights:
            return self.heights[bdot_id]
        n = self.floors.get(bdot_id)
        return float(n) * FLOOR_M + 1 if n and float(n) > 0 else None

    def in_square(self, left, top, side):
        b = self.boxes
        k = np.where((b[:, 0] < left + side) & (b[:, 2] > left) & (b[:, 1] < top) & (b[:, 3] > top - side))[0]
        return [self.all[i] for i in k]

    def bounds(self, margin):
        b = np.array([self.by_id[i.upper()]["bbox"] for i in self.ours if i.upper() in self.by_id])
        return *(b[:, :2].min(0) - margin), *(b[:, 2:].max(0) + margin)


def rasterize(b, left, top, n, px):
    """-> n x n boolean array of the footprint, left and top are the PL-1992 coordinates of its corner"""
    img = Image.new("L", (n, n))
    draw = ImageDraw.Draw(img)
    to_px = lambda ring: [tuple(p) for p in (np.array(ring) - [left, top]) * [1, -1] / px]
    draw.polygon(to_px(b["exterior"]), fill=1)
    for hole in b["holes"]:
        draw.polygon(to_px(hole), fill=0)
    return np.asarray(img) > 0


# ---- cameras ----

def download(url, **kw):
    import requests
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=120, **kw)
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            if attempt == 3:
                sys.exit(f"geoportal does not answer, start again later: {e}")
            time.sleep(5 * 2 ** attempt)


def fetch_cameras(buildings):
    """-> the photo centres around our buildings"""
    x0, y0, x1, y1 = buildings.bounds(10000)
    crs, ns, gml = "urn:ogc:def:crs:EPSG::2180", "{http://mapserver.gis.umn.edu/mapserver}", "{http://www.opengis.net/gml/3.2}"
    rows = {}
    for span in ("2011-2015", "2016-2020", "2021-2025"):
        root = ET.fromstring(download(PHOTO_INDEX, params=dict(
            SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=f"gugik:SkorowidzZdjecLotniczych{span}",
            BBOX=f"{y0},{x0},{y1},{x1},{crs}", SRSNAME=crs, COUNT="50000")))
        for f in root.iter(f"{ns}SkorowidzZdjecLotniczych{span}"):
            if f.findtext(ns + "kolor") == "RGB":
                north, east = map(float, f.find(f".//{gml}pos").text.split())
                row = (int(f.findtext(ns + "rok_wykonania")), f.findtext(ns + "numer_zgloszenia"),
                       float(f.findtext(ns + "charakterystyka_przestrzenna")), east, north)
                rows[row] = dict(zip(("year", "report", "pixel_m", "east", "north"), row))
    return list(rows.values())


def fetch_seams(buildings, cameras):
    """-> the seamline areas around our buildings, each with the camera nearest to its centre (the photo numbers of the newer
    files do not match the photo index; where they do, this is the right photo for 98-100 % of the areas)"""
    import shapefile
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform
    area = box(*buildings.bounds(300))
    to_1992 = Transformer.from_crs(2178, 2180, always_xy=True).transform
    rows = []
    for name, px in SEAM_FILES.items():
        z = zipfile.ZipFile(io.BytesIO(download(SEAM_URL + name)))
        part = lambda ext: io.BytesIO(z.read(next(n for n in z.namelist() if n.lower().endswith(ext))))
        shp = shapefile.Reader(shp=part(".shp"), dbf=part(".dbf"), encoding="latin1")
        report = name.split("/")[0]
        points = np.array([(float(c["east"]), float(c["north"])) for c in cameras if c["report"] == report])
        for s in shp.iterShapes():
            g = shape(s.__geo_interface__)
            g = transform(to_1992, g) if shp.bbox[0] > 5e6 else g
            if g.intersects(area):
                camera = points[np.hypot(*(points - np.array(g.centroid.coords[0])).T).argmin()]
                rows.append({"year": int(report[-4:]), "pixel_m": px, "east": camera[0], "north": camera[1],
                             "wkt": shapely.make_valid(g).simplify(0.2).wkt})
    return rows


class Cameras:
    def __init__(self, root, buildings):
        csv.field_size_limit(10 ** 9)           # the outlines are long
        path = root / "cameras.csv"
        if not path.exists():
            print("Downloading the camera positions ...", flush=True)
            write_csv(path, ["year", "report", "pixel_m", "east", "north"], fetch_cameras(buildings))
        rows = read_csv(path)
        seam_path = root / "seams.csv"
        if not seam_path.exists():
            print("Downloading the seamlines ...", flush=True)
            write_csv(seam_path, ["year", "pixel_m", "east", "north", "wkt"], fetch_seams(buildings, rows))
        self.photos = defaultdict(lambda: defaultdict(set))
        for r in rows:
            self.photos[int(r["year"])][float(r["pixel_m"])].add((float(r["east"]), float(r["north"])))
        self.seams = defaultdict(list)
        for r in read_csv(seam_path):
            self.seams[int(r["year"]), float(r["pixel_m"])].append(
                (shapely.from_wkt(r["wkt"]), np.array([float(r["east"]), float(r["north"])])))
        self.trees = {k: shapely.STRtree([p for p, _ in v]) for k, v in self.seams.items()}

    def vectors(self, b, year, px):
        """-> (vectors from the possible cameras to the building, where they come from)"""
        polygon = Polygon(b["exterior"])
        centre = np.array(polygon.centroid.coords[0])
        if (year, px) in self.trees:
            near = [self.seams[year, px][k] for k in self.trees[year, px].query(polygon, predicate="intersects")]
            for outline, camera in near:
                if outline.contains(polygon.centroid):
                    return (centre - camera)[None], "cut by a seam" if len(near) > 1 else "seam"
        flights = self.photos.get(year)
        if not flights:
            return np.zeros((0, 2)), "no camera"
        v = centre - np.array(sorted(flights[min(flights, key=lambda p: abs(p - px))]))
        return v[np.argsort(np.hypot(*v.T))[:N_CAMERAS]], "nearest"


# ---- models ----

class Models:
    """LOFT and RF-DETR. LOFT is a Mask R-CNN with an extra head; its weights are copied into the one of torchvision."""

    def __init__(self, device):
        import torch
        import torchvision.ops.poolers as poolers
        from huggingface_hub import hf_hub_download
        from torchvision.models.detection import maskrcnn_resnet50_fpn
        from transformers import AutoImageProcessor, RfDetrForInstanceSegmentation
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # mmdetection aligns the boxes by half a pixel, torchvision does not by default
        roi_align = poolers.roi_align
        poolers.roi_align = lambda *a, **k: roi_align(*a, **{**k, "aligned": True, "sampling_ratio": -1})

        path = hf_hub_download(LOFT_NAME, LOFT_FILE)
        old = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        new = {"backbone.body." + k[len("backbone."):]: v for k, v in old.items() if k.startswith("backbone.")}
        for q in ("weight", "bias"):
            for i in range(4):
                new[f"backbone.fpn.inner_blocks.{i}.0.{q}"] = old[f"neck.lateral_convs.{i}.conv.{q}"]
                new[f"backbone.fpn.layer_blocks.{i}.0.{q}"] = old[f"neck.fpn_convs.{i}.conv.{q}"]
                new[f"roi_heads.mask_head.{i}.0.{q}"] = old[f"roi_head.mask_head.convs.{i}.conv.{q}"]
            for a, b in (("rpn.head.conv.0.0", "rpn_head.rpn_conv"), ("rpn.head.cls_logits", "rpn_head.rpn_cls"),
                         ("rpn.head.bbox_pred", "rpn_head.rpn_reg"), ("roi_heads.box_head.fc6", "roi_head.bbox_head.shared_fcs.0"),
                         ("roi_heads.box_head.fc7", "roi_head.bbox_head.shared_fcs.1"),
                         ("roi_heads.mask_predictor.conv5_mask", "roi_head.mask_head.upsample")):
                new[f"{a}.{q}"] = old[f"{b}.{q}"]
            # torchvision has the background as class 0, mmdetection as the last one or not at all
            new["roi_heads.box_predictor.cls_score." + q] = old["roi_head.bbox_head.fc_cls." + q].flip(0)
            for a, b in (("box_predictor.bbox_pred", "bbox_head.fc_reg"),
                         ("mask_predictor.mask_fcn_logits", "mask_head.conv_logits")):
                v = old[f"roi_head.{b}.{q}"]
                new[f"roi_heads.{a}.{q}"] = torch.cat([torch.zeros_like(v), v])
        self.loft = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2, box_score_thresh=MIN_SCORE,
                                          box_nms_thresh=0.5)
        result = self.loft.load_state_dict(new, strict=False)
        wrong = [k for k in result.missing_keys + result.unexpected_keys if "num_batches" not in k]
        if wrong:
            sys.exit(f"The LOFT weights do not fit: {wrong[:5]}")
        self.loft.eval().to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(RF_NAME)
        self.rf = RfDetrForInstanceSegmentation.from_pretrained(RF_NAME).eval().to(self.device)

    def to_grid(self, p, n):
        p = self.torch.as_tensor(p).float()[None, None]
        return self.torch.nn.functional.interpolate(p, (n, n), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

    def loft_map(self, img, side_m, px_m):
        torch = self.torch
        n = max(32, round(side_m / px_m))
        x = torch.from_numpy(np.array(img.resize((n, n), Image.LANCZOS))).permute(2, 0, 1).float() / 255
        size = int(np.ceil(n / 32) * 32)
        a = (size - n) // 2
        x = torch.nn.functional.pad(x[None], (a, size - n - a, a, size - n - a), mode="reflect")[0]
        self.loft.transform.min_size, self.loft.transform.max_size = (size,), size
        with torch.no_grad():
            out = self.loft([x.to(self.device)])[0]
        p = torch.zeros(size, size, device=self.device)
        for score, mask in zip(out["scores"], out["masks"]):
            p = torch.maximum(p, mask[0] * score.sqrt())
        return p[a:a + n, a:a + n]

    def roof(self, img, side_m, n):
        """-> roof score of the image on an n x n grid"""
        return np.mean([self.to_grid(self.loft_map(img, side_m, s), n) for s in LOFT_SCALES_M], axis=0)

    def building(self, img, n):
        """-> building probability of the image on an n x n grid"""
        with self.torch.no_grad():
            out = self.rf(**self.processor(images=img, return_tensors="pt").to(self.device))
        masks = out.pred_masks[0].sigmoid()[out.logits.sigmoid()[0].max(-1).values > MIN_SCORE]
        return self.to_grid(masks.max(0).values, n) if len(masks) else np.zeros((n, n), np.float32)


# ---- shift ----

def fit_map(p, valid, mask, others):
    """-> for every shift: mean of p under the mask minus 0.7 x its mean in a 1.5 m ring around it, only inside the image"""
    n, c = len(mask), len(mask) // 2
    ring = ndimage.binary_dilation(mask, iterations=round(1.5 / GRID_M)) & ~others

    def correlate(x, k):
        return fftconvolve(x, k[::-1, ::-1].astype(float), mode="full")[n - 1 - c:2 * n - 1 - c, n - 1 - c:2 * n - 1 - c]

    def mean(k):
        area = correlate(valid, k)
        return np.where(area > 0.3 * k.sum(), correlate(p, k) / np.maximum(area, 1), 0)

    return mean(mask) - (0.7 * mean(ring) if ring.sum() > 20 else 0)


def find_shift(p, buildings, cameras, r):
    """p: roof map on the GRID_M grid -> (shift east, shift south in metres, fit, where the camera comes from, neighbours used)"""
    target, left, top, px, year = r["target"], r["left"], r["top"], r["px"], r["year"]
    n, h = len(p), buildings.height(r["bdot_id"]) or DEFAULT_HEIGHT_M
    vectors, source = cameras.vectors(target, year, px)
    flight = FLIGHT_HEIGHT.get((year, px), HEIGHT_PER_PIXEL * px)
    calculated = [h * v / (flight - h) * [1, -1] for v in vectors] or [np.zeros(2)]      # east, south
    reach = int((max(np.hypot(*d) for d in calculated) * (1 + REFINE_SHARE) + REFINE_M) / GRID_M) + 2
    pad = int(reach * 1.5) + 8
    L, T, N, side = left - pad * GRID_M, top + pad * GRID_M, n + 2 * pad, n * GRID_M
    p, valid = np.pad(p, pad), np.pad(np.ones((n, n)), pad)
    t = rasterize(target, L, T, N, GRID_M)
    near = []
    for b in buildings.in_square(left, top, side):
        hb = buildings.height(b["id"])
        if b is target or hb is None or hb <= 4:
            continue
        m = rasterize(b, L, T, N, GRID_M)
        area = (m & (valid > 0)).sum() * GRID_M ** 2
        if area > 40 and area > 0.25 * b["area"]:
            near.append((m, hb, area))
    others = np.any([t, *[m for m, _, _ in near]], axis=0)

    c = N // 2
    dy, dx = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    at = lambda s, f: ndimage.map_coordinates(s, [c + dy * f, c + dx * f], order=1, mode="constant", cval=-1)
    own = at(fit_map(p, valid, t, others), 1)
    total = own.copy()
    all_area = max(sum(a for _, _, a in near), t.sum() * GRID_M ** 2)
    for m, hb, area in near:            # a building leans in proportion to its height
        total += NEIGHBOUR_WEIGHT * area / all_area * at(fit_map(p, valid, m, others), min(hb / h, 1.5))
    best = None
    for d, v in zip(calculated, vectors if len(vectors) else [np.zeros(2)]):
        distance = np.hypot(dx * GRID_M - d[0], dy * GRID_M - d[1])
        score = np.where(distance <= REFINE_M + REFINE_SHARE * np.hypot(*d), total - 0.02 * distance, -9)
        k = np.unravel_index(score.argmax(), score.shape)
        value = score[k] - (0.00003 * np.hypot(*v) if source == "nearest" else 0)       # a near photo is likelier
        if best is None or value > best[0]:
            best = value, dx[k] * GRID_M, dy[k] * GRID_M, own[k]
    return *best[1:], source, len(near)


def crop_window(mask, crop_pad):
    """-> (left, top, side) of the smallest square around the mask, padded, moved back inside the image if needed"""
    ys, xs = np.where(mask)
    longer = max(np.ptp(xs), np.ptp(ys)) + 1
    side = min(int(np.ceil(longer * (1 + 2 * crop_pad))), *mask.shape)
    left = int(np.clip(round((xs.min() + xs.max() + 1 - side) / 2), 0, mask.shape[1] - side))
    top = int(np.clip(round((ys.min() + ys.max() + 1 - side) / 2), 0, mask.shape[0] - side))
    return left, top, side


# ---- one image ----

def first_step(root, stem, old, forced):
    """-> index in STEPS of the first step to make, len(STEPS) when the image is finished"""
    missing = len(STEPS)
    for k, step in enumerate(STEPS):
        if step == "shift":
            done = old is not None
        elif step == "masked" and old is not None and "no building" in old["check"]:
            done = True                 # is left out on purpose
        else:
            done = path_of(root, step, stem).exists()
        if not done:
            missing = k
            break
    return min(missing, STEPS.index(forced)) if forced else missing


def process(r, start, old, root, raw, buildings, cameras, models, crop_pad):
    """Make the steps of one image from STEPS[start] on -> its row of masks.csv"""
    redo = lambda step: start <= STEPS.index(step)
    stem, px = r["stem"], r["px"]
    file = lambda step: path_of(root, step, stem)
    with Image.open(raw / r["file"]) as f:
        img = f.convert("RGB")
    size = img.width
    n = round(size * px / GRID_M)

    # both maps are read back from their files, so a later run gets exactly the same numbers
    for step, make in (("roof", lambda: models.roof(img, size * px, n)), ("building", lambda: models.building(img, n))):
        if redo(step):
            save(Image.fromarray(np.round(make() * 255).clip(0, 255).astype(np.uint8)), file(step))
    building = read_map(file("building"))

    if redo("shift"):
        p = read_map(file("roof")) * (0.3 + 0.7 * building)
        east, south, fit, source, near = find_shift(p.astype(float), buildings, cameras, r)
    else:
        east, south, fit = (float(old[k]) for k in ("shift_east_m", "shift_south_m", "fit"))
        source, near = old["camera"], old["neighbours"]
    moved = rasterize(r["target"], r["left"] - east, r["top"] + south, size, px)
    if not moved.any():
        raise ValueError("the moved polygon is outside the image")
    grown = ndimage.distance_transform_edt(~moved) * px <= GROW_M

    if redo("cropped"):
        left, top, side = crop_window(grown, crop_pad)
    else:
        left, top, side = (int(old[k]) for k in ("crop_left", "crop_top", "crop_px"))
    cut = lambda a: a[top:top + side, left:left + side]
    crop, moved, grown = img.crop((left, top, left + side, top + side)), cut(moved), cut(grown)
    if redo("cropped"):
        save(crop, file("cropped"))
    if redo("projection"):
        save_mask(grown, file("projection"))

    share_of = lambda seen: (seen & moved).sum() / moved.sum()
    if redo("semantic"):
        seen = models.building(crop, side) > SEEN_THRESHOLD
        on_full = cut(models.to_grid(building, size)) > SEEN_THRESHOLD
        use_full = share_of(on_full) - share_of(seen) > CROP_LOSS
        seen = on_full if use_full else seen
        semantic_from = "full image" if use_full else "crop"
        save_mask(seen, file("semantic"))
    else:
        with Image.open(file("semantic")) as f:
            seen = np.asarray(f) > 127
        semantic_from = old["semantic_from"]
    share = share_of(seen)

    no_building = share < MIN_BUILDING
    mask = ndimage.binary_fill_holes(grown & seen if share >= MIN_SEEN else grown)
    if no_building:
        file("masked").unlink(missing_ok=True)
    else:
        save(Image.fromarray((np.array(crop) * mask[..., None]).astype(np.uint8)), file("masked"))
    flags = [f for f, on in (("no building", no_building), ("low fit", not no_building and fit < MIN_FIT),
                             ("polygon only", MIN_BUILDING <= share < MIN_SEEN),
                             (source, source in ("cut by a seam", "no camera"))) if on]
    return {"bdot_id": r["bdot_id"], "mpec_addresses": r["mpec_addresses"], "year": r["year"], "file": r["file"], "pixel_m": px,
            "shift_east_m": east, "shift_south_m": south, "fit": round(float(fit), 3), "camera": source, "neighbours": near,
            "crop_left": left, "crop_top": top, "crop_px": side, "seen_share": round(float(share), 3),
            "semantic_from": semantic_from, "roof_share": 0 if no_building else round(float(mask.mean()), 3),
            "check": ", ".join(flags)}


# ---- command line ----

def clock(seconds):
    return f"{int(seconds // 3600)}:{int(seconds % 3600 // 60):02d}:{int(seconds % 60):02d}"


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="folder with raw/ and manifest.csv; the results go there too")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--test", type=positive_int, nargs="?", const=5, metavar="N",
                    help=f"trial with N random buildings (default 5), written to <root>/{TEST_FOLDER}")
    ap.add_argument("--batch", type=positive_int, metavar="N", help="only the next N buildings that are not finished")
    ap.add_argument("--address", nargs="+", help="only the buildings of these MPEC addresses")
    ap.add_argument("--years", nargs="+", type=int)
    ap.add_argument("--from", dest="from_step", choices=STEPS, metavar="STEP", help=f"redo from this step on: {', '.join(STEPS)}")
    ap.add_argument("--crop-pad", type=float, default=0.03, help="padding of the crop, as a share of the roof's longer side")
    ap.add_argument("--device", help="cpu or cuda (default: cuda when there is one)")
    args = ap.parse_args()
    if args.batch and (args.from_step or args.test):
        ap.error("--batch cannot be combined with --from or --test")

    root = Path(args.root)
    raw = root / "raw"
    if not (root / "manifest.csv").exists():
        sys.exit(f"{root / 'manifest.csv'} not found, run fetch_rooftops.py first")
    out = root / TEST_FOLDER if args.test else root
    if args.test and not args.from_step:
        args.from_step = STEPS[0]

    images = {}
    for r in read_csv(root / "manifest.csv"):
        images[r["bdot_id"], int(r["year"])] = r
    images = [r for k, r in sorted(images.items()) if (raw / r["file"]).exists()]
    if args.address:
        known = {a for r in images for a in r["mpec_addresses"].split("; ")}
        if set(args.address) - known:
            sys.exit(f"No image of: {', '.join(sorted(set(args.address) - known))}")
        images = [r for r in images if set(r["mpec_addresses"].split("; ")) & set(args.address)]
    if args.years:
        images = [r for r in images if int(r["year"]) in args.years]
    if args.test:
        ids = sorted({r["bdot_id"] for r in images})
        ids = set(random.Random(SEED).sample(ids, min(args.test, len(ids))))
        images = [r for r in images if r["bdot_id"] in ids]

    masks_path = out / "masks.csv"
    masks = load_masks(masks_path)
    todo = []
    for r in images:
        stem = Path(r["file"]).stem
        start = first_step(out, stem, masks.get(stem), args.from_step)
        if start < len(STEPS):
            todo.append((r, stem, start))
    finished = len(images) - len(todo)
    if args.batch:
        ids = set(list(dict.fromkeys(r["bdot_id"] for r, _, _ in todo))[:args.batch])
        todo = [t for t in todo if t[0]["bdot_id"] in ids]
    print(f"{len(images)} images, {finished} already finished, {len(todo)} in this run"
          f" ({len({t[0]['bdot_id'] for t in todo})} buildings) -> {out}", flush=True)
    if not todo:
        return
    for step in SUFFIX:
        (out / step).mkdir(parents=True, exist_ok=True)

    buildings = Buildings(args.dataset)
    cameras = Cameras(root, buildings)
    models = Models(args.device)
    print(f"Models loaded, running on {models.device}", flush=True)

    total, started, failed, in_a_row, stopped, next_percent = len(todo), time.time(), [], 0, None, 5
    new_file = not masks_path.exists()
    try:
        with open(masks_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            if new_file:
                w.writeheader()
            for k, (r, stem, start) in enumerate(todo, 1):
                try:
                    target = buildings.by_id.get(r["bdot_id"].upper())
                    if target is None:
                        raise ValueError("no BDOT footprint")
                    item = {"bdot_id": r["bdot_id"], "mpec_addresses": r["mpec_addresses"], "year": int(r["year"]),
                            "file": r["file"], "stem": stem, "px": float(r["pixel_m"]), "left": float(r["left"]),
                            "top": float(r["top"]), "target": target}
                    w.writerow(process(item, start, masks.get(stem), out, raw, buildings, cameras, models, args.crop_pad))
                    f.flush()
                    in_a_row = 0
                except Exception as e:
                    failed.append(r["file"])
                    in_a_row += 1
                    print(f"[failed] {r['file']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    if in_a_row >= MAX_FAILED_IN_A_ROW:
                        stopped = f"{in_a_row} failures in a row"
                        break
                if k * 100 >= next_percent * total:
                    percent = k * 100 // total // 5 * 5
                    spent = time.time() - started
                    print(f"{percent:3d}%  {k}/{total} images in {clock(spent)}, about {clock(spent / k * (total - k))} left",
                          flush=True)
                    next_percent = percent + 5
    except KeyboardInterrupt:
        stopped = "interrupted"
    finally:
        rows = load_masks(masks_path)
        write_csv(masks_path, COLUMNS, [rows[s] for s in sorted(rows)])

    if stopped:
        print(f"Stopped: {stopped}. Run the same command again to continue.")
    ours = [rows[s] for _, s, _ in todo if s in rows]
    marks = defaultdict(int)
    for r in ours:
        for flag in filter(None, r["check"].split(", ")):
            marks[flag] += 1
    print(f"{len(failed)} failed, {clock(time.time() - started)} in all. To check: "
          + (", ".join(f"{n} {flag}" for flag, n in sorted(marks.items(), key=lambda m: -m[1])) or "nothing"))
    if failed or stopped:
        sys.exit(1)


if __name__ == "__main__":
    main()
