#!/usr/bin/env python3
"""Add the older Street View panoramas of every facade panorama already found, with no image downloaded.

Input is panos_1_found.csv, whose panoramas came from the official Street View Static API
(metadata calls) and only ever show the newest capture of a spot. For every distinct pano_id of it the
coordinates of that panorama are sent to the unofficial Maps RPC that the Maps JS viewer uses
(SingleImageSearch). Its answer holds the panorama it snapped to and the "others" array: the other
captures of that place, each with a [year, month] date given as an explicit index into the array. Every
panorama in the answer is added to the buildings that use the looked-up panorama, so a building gets its
panoramas from earlier years next to the ones it already had.

Nothing is billed and no image is requested; there is no API key. The RPC is not documented, may change
without notice, and its use is probably outside Google's terms for the Maps APIs.

Panoramas of users (official = 0 in the input, see find_facade_panos.py) are skipped: they are not looked up
and not written. A building that is left with no row keeps one with an empty pano_id, like a building that
never had a panorama. Older captures of a spot come from the car's coverage, not from user photo spheres.

The output keeps every other input row as it was and adds four columns:
    source             api = a row of the input (official API), js = found by the RPC here
    parent_pano_id     for a js row, the input panorama whose coordinates were looked up; empty for api
    parent_distance_m  for a js row, how far this panorama is from that one
    history_checked    for an api row, yes once its panorama has been looked up (see below)
A js row has bdot_id, mpec_addresses, view, pano_id, pano_date, pano_lat and pano_lon; the aim columns
(rank, heading, pitch, fov, ...) are left empty. A panorama a building already had stays an api row.
The "others" array also lists ~45 neighbouring panoramas per lookup that carry no capture date (the
street around, not other years of the same spot). They are left out of the output unless
--include-undated is given (then they have an empty pano_date). Nothing but the output csv is kept, so
--include-undated only applies to the lookups made in that run (--refresh asks everything again).

Each lookup prints the coordinates, how many panoramas came back (dated / undated) and, per building
that uses the panorama, its address, what was saved (with the dates) and how many it already had.

The output csv is all there is to resume from: a panorama is looked up once, and a stopped run continues
where it was by reading the output again. A panorama counts as looked up when its api rows say
history_checked = yes (a lookup that found nothing new leaves no js row, which is why it is marked) or when
js rows name it as their parent. A building's rows stay together, the new ones after its original ones.

Usage:
    python scripts/find_historic_panos.py [--input data/gis/panos_1_found.csv]
                                          [--out data/gis/panos_2_history.csv]
                                          [--limit N] [--delay 1] [--refresh] [--include-undated]
"""
import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = str(ROOT / "data/gis/panos_1_found.csv")
DEFAULT_OUT = str(ROOT / "data/gis/panos_2_history.csv")
RPC = "https://maps.googleapis.com/$rpc/google.internal.maps.mapsjs.v1.MapsJsInternalService/SingleImageSearch"
NEW_COLUMNS = ["source", "parent_pano_id", "parent_distance_m", "history_checked"]
LOOKUP_RADIUS_M = 5         # the panorama is looked up at its own coordinates, so a small radius is enough
DELAY_S = 1.0               # minimum time between requests
SAVE_EVERY = 25             # lookups between writes of the output
MAX_CONSECUTIVE_FAILURES = 5    # the run stops then: the format probably changed or the endpoint is blocking


class FetchError(RuntimeError):
    pass


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def distance_m(lat1, lon1, lat2, lon2):
    x, y = math.radians(lat1), math.radians(lat2)
    h = math.sin((y - x) / 2) ** 2 + math.cos(x) * math.cos(y) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 6371000 * 2 * math.asin(math.sqrt(min(1, max(0, h))))


def at(value, *indices):
    try:
        for i in indices:
            value = value[i]
        return value
    except (IndexError, KeyError, TypeError):
        return None


def make_pano(pano_id, lat, lon, date):
    lat, lon = number(lat), number(lon)
    if not isinstance(pano_id, str) or lat is None or lon is None:
        raise FetchError("Invalid panorama identity/coordinates; metadata format may have changed.")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise FetchError("Invalid panorama coordinates.")
    year, month = at(date, 0), at(date, 1)
    valid_date = (isinstance(year, int) and isinstance(month, int)
                  and 1900 <= year <= 2200 and 1 <= month <= 12)
    return dict(pano_id=pano_id, lat=lat, lon=lon, date=f"{year:04d}-{month:02d}" if valid_date else None)


def parse_lookup(data):
    """Every panorama in an answer: the one it snapped to and the ones in "others", with their dates."""
    status = at(data, 0, 0)
    if status == 5:     # nothing near the point
        if "decommissioned" in json.dumps(data).lower():
            raise FetchError("The metadata endpoint has been retired.")
        return []
    if status != 0:
        raise FetchError(f"Unexpected metadata response status: {status!r}")
    msg = at(data, 1)
    main = make_pano(at(msg, 1, 1), at(msg, 5, 0, 1, 0, 2), at(msg, 5, 0, 1, 0, 3), at(msg, 6, 7))
    found = {main["pano_id"]: main}
    others = at(msg, 5, 0, 3, 0) or []
    # The dates of "others" are [index, date] pairs. Never zip them to the positions.
    dated = {}
    for ref in at(msg, 5, 0, 8) or []:
        index = at(ref, 0)
        if not isinstance(index, int) or not 0 <= index < len(others):
            raise FetchError("Invalid historical panorama index; metadata format may have changed.")
        dated[index] = at(ref, 1)
    for index, raw in enumerate(others):
        p = make_pano(at(raw, 0, 1), at(raw, 2, 0, 2), at(raw, 2, 0, 3), dated.get(index))
        old = found.get(p["pano_id"])
        if old is None or (old["date"] is None and p["date"] is not None):
            found[p["pano_id"]] = p
    return sorted(found.values(), key=lambda p: (p["date"] or "", p["pano_id"]))


class Client:
    def __init__(self, delay):
        self.session = requests.Session()
        self.delay = delay
        self.last_request = 0.0

    def lookup(self, lat, lon):
        body = [
            ["apiv3", None, None, None, "US"],
            [[None, None, lat, lon], float(LOOKUP_RADIUS_M)],
            [None, ["en", "PL"], None, None, None, None, None, None, [2], None, [[[2, True, 2]]]],
            [[1, 2, 3, 4, 6, 8, 12], None, None, None, [], []],
        ]
        for attempt in range(3):
            time.sleep(max(0, self.last_request + self.delay - time.monotonic()))
            self.last_request = time.monotonic()
            try:
                res = self.session.post(RPC, data=json.dumps(body), timeout=(10, 40),
                                        headers={"Content-Type": "application/json+protobuf"})
            except requests.RequestException:
                if attempt == 2:
                    raise FetchError("Network request failed after 3 attempts.") from None
                time.sleep(2 ** attempt)
                continue
            if res.status_code == 429 or res.status_code >= 500:
                retry_after = number(res.headers.get("Retry-After")) or 0
                if attempt == 2 or retry_after > 60:
                    raise FetchError(f"HTTP {res.status_code}: retries exhausted or long backoff requested.")
                time.sleep(max(2 ** (attempt + 1), retry_after))
                continue
            if not res.ok:
                raise FetchError(f"HTTP {res.status_code}: request failed.")
            try:
                return parse_lookup(res.json())
            except ValueError:
                raise FetchError("Metadata response was not valid JSON.") from None
        raise FetchError("Request failed.")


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
            kept.append(dict.fromkeys(r, "") | {"bdot_id": r["bdot_id"], "mpec_addresses": r["mpec_addresses"],
                                                "source": "api"})
    return kept, left_out


def build_rows(fieldnames, rows, lookups, include_undated):
    """The input rows plus, after each building's own, one js row per panorama the lookups add to it."""
    buildings = defaultdict(list)
    for r in rows:
        buildings[r["bdot_id"]].append(r)
    out = []
    added = 0
    for bdot_id, own in buildings.items():
        have = {r["pano_id"] for r in own if r["pano_id"]}
        new = []
        for r in own:
            parent = r["pano_id"]
            for p in lookups.get(parent) or []:
                if p["pano_id"] in have or not (p["date"] or include_undated):
                    continue
                have.add(p["pano_id"])
                new.append(dict(
                    {c: "" for c in fieldnames}, bdot_id=bdot_id, mpec_addresses=r["mpec_addresses"], view=r["view"],
                    pano_id=p["pano_id"], pano_date=p["date"] or "", pano_lat=p["lat"], pano_lon=p["lon"],
                    source="js", parent_pano_id=parent,
                    parent_distance_m=round(distance_m(p["lat"], p["lon"], float(r["pano_lat"]),
                                                       float(r["pano_lon"])), 1)))
        new.sort(key=lambda r: (r["view"], r["pano_date"], r["pano_id"]))
        out.extend(own + new)
        added += len(new)
    return out, added


def take(seen, users, answer, include_undated):
    """What an answer adds to each building that uses the looked-up panorama, given what the buildings have
    so far (`seen`: bdot_id -> pano_ids, updated). Returns bdot_id -> (saved panoramas, already had, undated left out)."""
    result = {}
    for bdot_id in users:
        have = seen[bdot_id]
        saved = [p for p in answer if p["pano_id"] not in have and (p["date"] or include_undated)]
        left_out = sum(1 for p in answer if p["pano_id"] not in have and not p["date"] and not include_undated)
        result[bdot_id] = (saved, sum(p["pano_id"] in have for p in answer), left_out)
        have.update(p["pano_id"] for p in saved)
    return result


def report(i, total, pano_id, coords, answer, users, taken):
    dated = sum(1 for p in answer if p["date"])
    print(f"[{i}/{total}] {coords[0]:.6f}, {coords[1]:.6f} ({pano_id}): {len(answer)} found, "
          f"{dated} dated, {len(answer) - dated} undated", flush=True)
    for bdot_id, address in users.items():
        saved, had, left_out = taken[bdot_id]
        dates = sorted(p["date"] for p in saved if p["date"])
        undated = len(saved) - len(dates)
        print(f"    {address}: saved {len(saved)} ({', '.join(dates) or 'no dated'}"
              f"{f' + {undated} undated' if undated else ''}); already had {had}"
              f"{f'; {left_out} undated not saved' if left_out else ''}", flush=True)


def load_previous(path):
    """-> {pano_id: [panoramas]}: the lookups an earlier run left in the output `path`. The js rows name the
    panorama they were found from; the api rows marked history_checked cover the lookups that found nothing
    new. What the answer held beyond that (the looked-up panorama itself, undated neighbours) is not kept."""
    answers = {}
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("source") == "js" and r.get("parent_pano_id"):
                lat, lon = number(r["pano_lat"]), number(r["pano_lon"])
                if lat is not None and lon is not None:
                    answers.setdefault(r["parent_pano_id"], {})[r["pano_id"]] = dict(
                        pano_id=r["pano_id"], lat=lat, lon=lon, date=r["pano_date"] or None)
            elif r.get("history_checked") == "yes" and r.get("pano_id"):
                answers.setdefault(r["pano_id"], {})
    return {parent: list(found.values()) for parent, found in answers.items()}


def write_output(path, fieldnames, rows, lookups, include_undated):
    for r in rows:
        r["history_checked"] = "yes" if r["pano_id"] in lookups else ""
    out, added = build_rows(fieldnames, rows, lookups, include_undated)
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out)
    tmp.replace(path)
    return added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT, help="panos_1_found.csv")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, help="look up at most this many panoramas in this run")
    ap.add_argument("--delay", type=float, default=DELAY_S, help="minimum seconds between requests")
    ap.add_argument("--refresh", action="store_true", help="ignore what the output already holds and ask again")
    ap.add_argument("--include-undated", action="store_true",
                    help="also write the neighbouring panoramas that come without a capture date")
    args = ap.parse_args()
    if args.delay < 0 or (args.limit is not None and args.limit < 0):
        ap.error("--delay and --limit must not be negative")

    out_path = Path(args.out)
    with open(args.input, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = [c for c in reader.fieldnames if c not in NEW_COLUMNS] + NEW_COLUMNS
    for r in rows:      # an input that is itself an output of this script: start from its api rows
        r["source"] = r.get("source") or "api"
    rows = [r for r in rows if r["source"] == "api"]
    rows, left_out = drop_user_panos(rows)
    if left_out:
        print(f"{left_out} rows of panoramas made by users (official = 0) are skipped.")
    for r in rows:
        r["parent_pano_id"] = r["parent_distance_m"] = r["history_checked"] = ""

    parents = {}    # pano_id -> (lat, lon), in the order of the file
    for r in rows:
        if r["pano_id"] and r["pano_id"] not in parents:
            lat, lon = number(r["pano_lat"]), number(r["pano_lon"])
            if lat is not None and lon is not None:
                parents[r["pano_id"]] = (lat, lon)
    users = defaultdict(dict)   # pano_id -> {bdot_id: address} of the buildings that have it
    seen = defaultdict(set)     # bdot_id -> pano_ids it has so far: its own and the ones added
    for r in rows:
        if r["pano_id"]:
            users[r["pano_id"]][r["bdot_id"]] = r["mpec_addresses"]
            seen[r["bdot_id"]].add(r["pano_id"])
    lookups = {} if args.refresh else {p: a for p, a in load_previous(out_path).items() if p in parents}
    for pano_id in parents:     # the earlier runs' answers count as already saved
        if pano_id in lookups:
            take(seen, users[pano_id], lookups[pano_id], args.include_undated)
    todo = [p for p in parents if p not in lookups]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"{len(rows)} rows, {len(parents)} distinct panoramas, {len(lookups)} already looked up; "
          f"looking up {len(todo)} now (~{len(todo) * max(args.delay, 0.3) / 60:.0f} min).", flush=True)

    client = Client(args.delay)
    failures = streak = 0

    def save():
        return write_output(out_path, fieldnames, rows, lookups, args.include_undated)

    try:
        for i, pano_id in enumerate(todo, 1):
            try:
                lookups[pano_id] = client.lookup(*parents[pano_id])
                streak = 0
            except FetchError as exc:
                failures += 1
                streak += 1
                print(f"[{i}/{len(todo)}] {parents[pano_id][0]:.6f}, {parents[pano_id][1]:.6f} ({pano_id}), "
                      f"{'; '.join(users[pano_id].values())}: FAILED, {exc}", file=sys.stderr, flush=True)
                if streak >= MAX_CONSECUTIVE_FAILURES:
                    print(f"Stopping: {streak} failed lookups in a row.", file=sys.stderr)
                    break
                continue
            report(i, len(todo), pano_id, parents[pano_id], lookups[pano_id], users[pano_id],
                   take(seen, users[pano_id], lookups[pano_id], args.include_undated))
            if pano_id not in {p["pano_id"] for p in lookups[pano_id]}:
                print("    note: the panorama is not in its own answer", flush=True)
            if i % SAVE_EVERY == 0:
                added = save()
                print(f"[{i}/{len(todo)}] {added} panoramas added so far", flush=True)
    except KeyboardInterrupt:
        print("Interrupted; saving.", file=sys.stderr)
    added = save()
    print(f"{len(lookups)} panoramas looked up, {failures} failed this run; {added} js rows added. "
          f"Output: {out_path}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
