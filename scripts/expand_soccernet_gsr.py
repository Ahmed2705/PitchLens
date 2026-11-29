"""Expand the pinned v1 export with unused official training images only."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import hashlib
import json
from pathlib import Path
import shutil
from zlib import crc32

import cv2
import numpy as np
import requests

from pitchlens.gsr_archive import (
    ARCHIVE_SIZES, HISTORICAL_USAGE, REVISION, V1_LEDGER_SHA256, BudgetExhausted, RemoteZip, project_budget,
)
from pitchlens.gsr_detection import SOURCE_ROLES, convert_frame
from scripts.prepare_soccernet_gsr import (
    acquire_frame, deduplicate, previews, reference_images, validate_label_file, write_json,
)

TARGET = 11_000
MIN_GAP = 3
BYTES_LIMIT = 5_000_000_000


def read_json(path):
    return json.loads(path.read_bytes())


def frame_key(row):
    return row["sequence"], row["frame"]


def difficulty(labels, height, old_distance):
    counts = Counter(label[0] for label in labels)
    small = sum(cls == 0 and h * height <= 60 for cls, _, _, _, h in labels)
    overlaps = 0
    for i, (_, x, y, w, h) in enumerate(labels):
        for _, xx, yy, ww, hh in labels[i + 1:]:
            a, b = (w + ww) / 2 - abs(x - xx), (h + hh) / 2 - abs(y - yy)
            if a > 0 and b > 0:
                area = min(a, w, ww) * min(b, h, hh)
                overlaps += area >= .2 * (w * h + ww * hh - area)
    return min(5, small) * 2 + min(3, overlaps) * 3 + 5 * bool(counts[1]) + 3 * bool(counts[2]) + min(6, old_distance)


def candidate_pool(base, inventory, official, old, attempted, archive):
    """Derive the audit priorities from existing annotations and ZIP metadata."""
    catalog = {row["name"]: row["n_frames"] for row in official["train"]}
    training = {row["sequence"]: row for row in inventory if row["partition"] == "train"}
    if catalog.keys() != training.keys() or catalog.keys() != old.keys():
        raise ValueError("Official training sequence lists differ")
    if archive is not None:
        all_jpegs = {item.filename for item in archive.zip.infolist()
                     if "/img1/" in item.filename and item.filename.endswith(".jpg")}
        expected = {f"{seq}/img1/{frame:06d}.jpg" for seq, count in catalog.items() for frame in range(1, count + 1)}
        if expected != all_jpegs:
            raise ValueError("Pinned ZIP member listing differs from the official train inventory")
    if {row["game_id"] for row in training.values()} != {"4", "6", "9"}:
        raise ValueError("Unexpected training match assignments")
    pools = {}
    for seq, row in training.items():
        raw = (base / row["annotation"]).read_bytes()
        if (hashlib.sha256(raw).hexdigest() != row["annotation_sha256"]
                or (archive is not None and crc32(raw) != archive.zip.getinfo(row["member"]).CRC)):
            raise ValueError(f"Source annotations have changed for {seq}")
        document = json.loads(raw)
        info = document["info"]
        roles = {c["id"]: c["name"] for c in document["categories"] if c["supercategory"] == "object"}
        if (info["name"] != seq or str(info["game_id"]) != row["game_id"] or roles != SOURCE_ROLES
                or len(document["images"]) != catalog[seq]):
            raise ValueError(f"Unexpected training annotation metadata for {seq}")
        objects = defaultdict(list)
        for annotation in document["annotations"]:
            if annotation["supercategory"] == "object":
                objects[annotation["image_id"]].append(annotation)
        candidates = []
        for image in document["images"]:
            frame = int(Path(image["file_name"]).stem)
            if (seq, frame) in attempted:
                continue
            distance = min(abs(frame - f) for f in old[seq])
            if distance < MIN_GAP:
                continue
            labels, issues = convert_frame(image, objects[image["image_id"]])
            if not labels:
                continue
            member = f"{seq}/{info['im_dir']}/{image['file_name']}"
            record = {**row, "frame": frame, "image_id": image["image_id"],
                      "width": image["width"], "height": image["height"], "issues": dict(issues),
                      "image_member": member}
            if archive is not None:
                record["estimated_bytes"] = archive.member_size(archive.zip.getinfo(member))
            candidates.append((record, labels, difficulty(labels, image["height"], distance)))
        pools[seq] = sorted(candidates, key=lambda x: x[0]["frame"])
    return pools


def choose_spaced(candidates, count):
    """Choose the highest-priority subset of the requested size and spacing."""
    frames = [row["frame"] for row, _, _ in candidates]
    following = [bisect_left(frames, f + MIN_GAP) for f in frames]
    best = np.full((len(frames) + 1, count + 1), -1_000_000, dtype=np.int32)
    best[:, 0] = 0
    chosen = np.zeros((len(frames), count + 1), dtype=bool)
    for i in range(len(frames) - 1, -1, -1):
        take = best[following[i], :-1] + candidates[i][2]
        skip = best[i + 1, 1:]
        chosen[i, 1:] = (best[following[i], :-1] >= 0) & (take >= skip)
        best[i, 1:] = np.where(chosen[i, 1:], take, skip)
    count = min(count, int(np.flatnonzero(best[0] >= 0)[-1]))
    result = []
    i = 0
    while count:
        if chosen[i, count]:
            result.append(candidates[i][:2])
            i = following[i]
            count -= 1
        else:
            i += 1
    return result


def select_batch(pools, retained, attempted, needed):
    order = sorted(pools, key=lambda seq: (len(retained[seq]), seq))
    target, extra = divmod(sum(map(len, retained.values())) + needed, len(order))
    available = {s: [c for c in pools[s] if frame_key(c[0]) not in attempted
                     and all(abs(c[0]["frame"] - i) >= MIN_GAP for i in retained[s])] for s in order}
    batch = []
    for index, seq in enumerate(order):
        count = max(0, target + int(index < extra) - len(retained[seq]))
        if count:
            batch.extend(choose_spaced(available[seq], min(count, needed - len(batch))))
        if len(batch) == needed:
            break
    if len(batch) < needed:
        selected = {frame_key(row) for row, _ in batch}
        for seq in order:
            chosen = [f for s, f in selected if s == seq]
            options = [entry for entry in available[seq]
                       if all(abs(entry[0]["frame"] - i) >= MIN_GAP for i in chosen)]
            batch.extend(choose_spaced(options, needed - len(batch)))
            if len(batch) == needed:
                break
    return batch


def screen_similarity(base, work):
    @lru_cache(maxsize=640)
    def thumbnail(relative):
        path = work / relative
        image = cv2.imread(str(path if path.is_file() else base / relative))
        if image is None:
            raise ValueError(f"Could not decode {relative}")
        return cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)

    def similar(left, right):
        delta = cv2.absdiff(thumbnail(left), thumbnail(right)).max(axis=2)
        return bool(delta.mean() <= 8 and (delta >= 20).mean() <= .08)

    return similar


def verify_export(stage, base, old, added, official, inventory):
    partitions = {"train": "train", "valid": "val", "test": "test"}
    assigned = {item["name"]: part for part in partitions
                for item in official["validation" if part == "valid" else part]}
    origins = {row["sequence"]: row for row in inventory}
    old_paths = {row["image"] for row in old}
    class_counts = defaultdict(Counter)
    games = defaultdict(Counter)
    sequences = defaultdict(Counter)
    seen_encoded, seen_pixels, checksums = set(), set(), []
    for row in old + added:
        part = row["partition"]
        seq = row["sequence"]
        if (assigned[seq] != part or partitions[part] != row["split"]
                or origins[seq]["game_id"] != row["game_id"]
                or origins[seq]["annotation_sha256"] != row["annotation_sha256"]
                or (row["image"] not in old_paths and part != "train")):
            raise ValueError("Official partition or source provenance mismatch")
        raw = (stage / row["image"]).read_bytes()
        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if decoded is None or decoded.shape[:2] != (row["height"], row["width"]):
            raise ValueError(f"Invalid exported image {row['image']}")
        pixel = hashlib.sha256(decoded.tobytes()).hexdigest()
        if (pixel != row["pixel_sha256"] or pixel in seen_pixels or row["image_sha256"] in seen_encoded):
            raise ValueError(f"Decoded image changed or duplicates another image: {row['image']}")
        seen_pixels.add(pixel)
        seen_encoded.add(row["image_sha256"])
        for field in ("image", "label"):
            relative = row[field]
            payload = raw if field == "image" else (stage / relative).read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != row[f"{field}_sha256"]:
                raise ValueError(f"Export checksum mismatch: {relative}")
            checksums.append(f"{digest}  {relative}\n")
        validate_label_file(stage / row["label"], row["annotations"])
        class_counts[row["split"]].update(row["annotations"])
        games[row["split"]][row["game_id"]] += 1
        sequences[row["split"]][seq] += 1
    if sum(map(len, games.values())) != len({game for counts in games.values() for game in counts}):
        raise ValueError("An official match crosses export splits")
    (stage / "checksums.sha256").write_text("".join(checksums), encoding="ascii")
    if (stage / "yolo/data.yaml").read_bytes() != (base / "yolo/data.yaml").read_bytes():
        raise ValueError("Export configuration differs from v1")
    return {name: {"images": sum(games[name].values()), "annotations": dict(class_counts[name]),
                   "matches": dict(games[name]), "sequences": dict(sequences[name])} for name in partitions.values()}


def cached_pair(work, entry):
    row = entry[0]
    stem = f"{row['sequence']}_{row['frame']:06d}"
    return ((work / "yolo/images/train" / f"{stem}.jpg").is_file()
            and (work / "yolo/labels/train" / f"{stem}.txt").is_file())


def run(storage, output, workers, *, verify_cached=False):
    base = storage / "datasets" / "soccernet-gsr-2025-v1"
    if output.parent != base.parent or output.exists() or output == base:
        raise ValueError("Select a new output beside v1 in the project datasets directory")
    work = output.with_name(output.name + "-work")
    stage = work / "export"
    old_manifest = read_json(base / "manifest.json")
    old = old_manifest["images"]
    if old_manifest["source_revision"] != REVISION or Counter(row["split"] for row in old) != {
            "train": 3107, "val": 417, "test": 418}:
        raise ValueError("Unexpected v1 manifest")
    inventory = read_json(base / "source_inventory.json")
    official = read_json(base / "original_annotations/sequences_info.json")
    attempted = {frame_key(row) for row in read_json(base / "downloaded_images.json") if row["partition"] == "train"}
    retained = defaultdict(list)
    for row in old:
        if row["partition"] == "train":
            seq, frame = frame_key(row)
            retained[seq].append(frame)
    refs, coverage, missing = reference_images(storage, Path(__file__).resolve().parents[1])
    if missing:
        raise ValueError(f"Missing protected reference fingerprints: {missing}")
    for kind in ("images", "labels"):
        (work / "yolo" / kind / "train").mkdir(parents=True, exist_ok=True)
    similar = screen_similarity(base, work)
    all_attempts, added, internal, external, rejected = [], [], [], [], {}
    with project_budget(storage, margin=30_000_000, scope=output.name) as budget:
        archive = None if verify_cached else RemoteZip("train", budget)
        pools = candidate_pool(base, inventory, official, retained, attempted, archive)
        fetch = partial(acquire_frame, work, {"train": archive})
        while len(old) + len(added) < TARGET:
            batch = select_batch(pools, retained, attempted, TARGET - len(old) - len(added))
            if not batch:
                break
            if verify_cached:
                batch = [entry for entry in batch if cached_pair(work, entry)]
                if not batch:
                    break
            action = "Validating cached" if verify_cached else "Acquiring"
            print(f"{action} {len(batch):,} shortlisted train frames.", flush=True)
            new = [fetch(batch[0])]
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for start in range(1, len(batch), 128):
                    new.extend(executor.map(fetch, batch[start:start + 128]))
                    if start % 512 == 1 or len(new) == len(batch):
                        print(f"Decoded {len(new):,}/{len(batch):,} frames, project bytes {budget.total:,}.", flush=True)
            protected = old + added
            kept, removed, outer, inner = deduplicate(protected + new, refs, similar,
                                                       protected={row["image"] for row in protected})
            for row in kept[len(protected):]:
                seq, frame = frame_key(row)
                retained[seq].append(frame)
                added.append(row)
            attempted.update(map(frame_key, new))
            all_attempts.extend(new)
            rejected.update(removed)
            external.extend(outer)
            internal.extend(inner)
            write_json(work / "progress.json", {"attempted": len(all_attempts), "accepted": len(added),
                                                "rejected": len(rejected), "project_bytes": budget.total})
            print(f"Accepted {len(added):,} additions after screening, rejected {len(rejected):,}.", flush=True)

        if not added or (len(old) + len(added) != TARGET and not verify_cached):
            raise ValueError(f"Only {len(old) + len(added):,} images satisfy the split, spacing and duplicate rules")
        new_paths = {row["image"] for row in added}
        for row in old + added:
            source = work if row["image"] in new_paths else base
            for field in ("image", "label"):
                relative = row[field]
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / relative, target)
        shutil.copyfile(base / "yolo/data.yaml", stage / "yolo/data.yaml")
        shutil.copyfile(base / "source_inventory.json", stage / "source_inventory.json")
        shutil.copyfile(base / "original_annotations/sequences_info.json", stage / "sequences_info.json")
        splits = verify_export(stage, base, old, added, official, inventory)
        if {split: row["images"] for split, row in splits.items()} != {
                "train": 3107 + len(added), "val": 417, "test": 418}:
            raise ValueError("The final counts differ from the screened split assignments")
        previews(stage, old + added)
        write_json(stage / "manifest.json", {"source_revision": REVISION, "source_annotations": f"../{base.name}",
                                             "images": old + added})
        write_json(stage / "quality-report.json", {"splits": splits, "inherited_images": len(old),
                   "new_images": len(added), "downloaded_candidate_images": len(all_attempts),
                   "target_images": TARGET, "target_met": len(old) + len(added) == TARGET,
                   "verified_from_acquisition_cache": verify_cached,
                   "rejected_images": rejected, "external_candidates": external, "internal_candidates": internal,
                   "reference_manifests": coverage, "minimum_new_spacing_frames": MIN_GAP})
        transferred = Counter()
        with budget.ledger.open(encoding="utf-8") as stream:
            for line in stream:
                entry = json.loads(line)
                if entry["scope"] == output.name and "bytes" in entry:
                    if entry["archive_size"] != ARCHIVE_SIZES["train"]:
                        raise ValueError("Expansion touched a non-training archive")
                    transferred[entry["purpose"]] += entry["bytes"]
        report = {"project_limit_bytes": budget.limit, "historical_usage": HISTORICAL_USAGE,
                  "historical_v1_ledger_sha256": V1_LEDGER_SHA256, "expansion_payload_bytes": dict(transferred),
                  "cumulative_bytes_consumed": budget.total, "unsettled_reservations_bytes": budget.unsettled,
                  "remaining_download_allowance_bytes": budget.limit - budget.total - budget.unsettled,
                  "shared_ledger": str(budget.ledger), "acquisition_margin_bytes": budget.margin,
                  "target_images": TARGET, "target_met": len(old) + len(added) == TARGET}
        bytes_before = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
        write_json(stage / "download-report.json", {**report, "verified_export_bytes": 0})
        report["verified_export_bytes"] = bytes_before + (stage / "download-report.json").stat().st_size
        while True:
            write_json(stage / "download-report.json", report)
            size = bytes_before + (stage / "download-report.json").stat().st_size
            if size == report["verified_export_bytes"]:
                break
            report["verified_export_bytes"] = size
        if size >= BYTES_LIMIT:
            raise ValueError(f"Verified export is {size:,} bytes and exceeds the storage ceiling")
        stage.rename(output)
        print(json.dumps({"output": str(output), **report, "splits": {k: v["images"] for k, v in splits.items()}}),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify-cached", action="store_true", help="Verify the saved acquisition without network reads")
    parser.add_argument("--workers", type=int, default=16, choices=range(1, 33), metavar="1–32")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        run(args.storage.resolve(), args.output.resolve(), args.workers, verify_cached=args.verify_cached)
    except BudgetExhausted:
        raise SystemExit("Acquisition reached the budget margin. The shared ledger and verified downloads were retained.") from None
    except requests.RequestException as exc:
        raise SystemExit(f"Training archive request failed: {type(exc).__name__}. The shared ledger was retained.") from None


if __name__ == "__main__":
    main()
