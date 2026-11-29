"""Acquire and verify a match-disjoint SoccerNet GSR 2025 detection subset."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice, zip_longest
from pathlib import Path
from zlib import crc32

import cv2
import numpy as np

from pitchlens.detection_data import image_phash
from pitchlens.gsr_archive import ARCHIVE_SIZES, REVISION, DownloadBudget, RemoteZip, project_budget
from pitchlens.gsr_detection import CLASSES, SOURCE_ROLES, convert_frame

OUTPUT_SPLITS = {"train": "train", "valid": "val", "test": "test"}


def write_json(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def inventory(root, archives, workers):
    """Verify the official partition lists and retain the unmodified annotations."""
    annotation_dir = root / "original_annotations"
    annotation_dir.mkdir(exist_ok=True)
    challenge = archives["challenge"]
    info = challenge.zip.getinfo("sequences_info.json")
    partition_file = annotation_dir / "sequences_info.json"
    if not partition_file.exists():
        partition_file.write_bytes(challenge.read_member(info))
    official = json.loads(partition_file.read_bytes())
    tasks = []
    for split in ("train", "valid", "test"):
        archive = archives[split]
        names = {f"{item['name']}/Labels-GameState.json"
                 for item in official["validation" if split == "valid" else split]}
        listed = {item.filename for item in archive.zip.infolist()
                  if item.filename.endswith("/Labels-GameState.json")}
        if names != listed:
            raise ValueError(f"Unexpected sequence listing in {split}")
        (annotation_dir / split).mkdir(exist_ok=True)
        for name in sorted(names):
            tasks.append((split, archive.zip.getinfo(name)))
    if any(i.filename.endswith("/Labels-GameState.json") for i in challenge.zip.infolist()):
        raise ValueError("Unexpected challenge annotations")

    def get_annotation(task):
        split, item = task
        sequence = item.filename.split("/")[0]
        path = annotation_dir / split / f"{sequence}.json"
        probe = root / f"{split}-annotation-probe.json"
        if not path.exists():
            raw = probe.read_bytes() if probe.exists() else b""
            if not raw or json.loads(raw)["info"]["name"] != sequence:
                raw = archives[split].read_member(item)
            path.write_bytes(raw)
        raw = path.read_bytes()
        if crc32(raw) != item.CRC:
            raise ValueError(f"Original annotation ZIP CRC mismatch for {path}")
        data = json.loads(raw)
        info = data["info"]
        if info["name"] != sequence or not info.get("game_id"):
            raise ValueError(f"Missing sequence or match identity in {path}")
        return {"partition": split, "sequence": sequence, "game_id": str(info["game_id"]),
                "annotation": path.relative_to(root).as_posix(), "member": item.filename,
                "version": info["version"], "annotation_sha256": hashlib.sha256(raw).hexdigest()}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(get_annotation, tasks))
    write_json(root / "source_inventory.json", result)
    return result


def candidates(root, records, archives):
    match_partition = {}
    for split in ("test", "valid", "train"):
        for record in records:
            if record["partition"] == split:
                match_partition.setdefault(record["game_id"], split)
    pools = defaultdict(lambda: defaultdict(list))
    excluded = []
    issues = defaultdict(Counter)
    for record in records:
        source_split, game = record["partition"], record["game_id"]
        if match_partition[game] != source_split:
            excluded.append(record)
            continue
        archive = archives[source_split]
        data = json.loads((root / record["annotation"]).read_bytes())
        roles = {c["id"]: c["name"] for c in data["categories"] if c["supercategory"] == "object"}
        if roles != SOURCE_ROLES:
            raise ValueError(f"Unexpected role definitions in {record['sequence']}")
        annotations = defaultdict(list)
        for annotation in data["annotations"]:
            annotations[annotation["image_id"]].append(annotation)
        frames = []
        for image in sorted(data["images"], key=lambda item: item["file_name"]):
            labels, findings = convert_frame(image, annotations[image["image_id"]])
            issues[source_split].update(findings)
            if labels:
                member = f"{record['sequence']}/{data['info']['im_dir']}/{image['file_name']}"
                item = archive.zip.getinfo(member)
                row = {**record, "image_member": member, "image_id": image["image_id"],
                       "width": image["width"], "height": image["height"],
                       "estimated_bytes": archive.member_size(item), "issues": dict(findings),
                       "frame": int(Path(image["file_name"]).stem)}
                frames.append((row, labels))
        pools[source_split][game].append(frames)
    return pools, excluded, issues


def round_robin(groups):
    for batch in zip_longest(*groups):
        yield from (item for item in batch if item is not None)


def make_plan(pools, count, remaining):
    # Spread the sample over the length of each clip with a hard minimum
    # separation. Balance games, then sequences, within each official split.
    for target in range(count, 0, -100):
        plan = []
        for split, fraction in (("train", .8), ("valid", .1), ("test", .1)):
            groups = list(pools[split].values())
            sequence_count = sum(len(sequences) for sequences in groups)
            if not sequence_count:
                raise ValueError(f"No match-independent candidates for {split}")
            needed = round(target * fraction)
            stride = max(5, min(80, round(650 * sequence_count / max(needed, 1))))
            game_groups = []
            for sequences in groups:
                chosen = []
                for frames in sequences:
                    by_window = defaultdict(list)
                    for row, labels in frames:
                        by_window[(row["frame"] - 1) // stride].append((row, labels))
                    sample = []
                    for window, options in by_window.items():
                        middle = (window + .5) * stride + 1
                        candidate = min(options, key=lambda entry: (
                            abs(entry[0]["frame"] - middle),
                            -len({label[0] for label in entry[1]}),
                        ))
                        if not sample or candidate[0]["frame"] - sample[-1][0]["frame"] >= stride // 2:
                            sample.append(candidate)
                    # Traverse temporal windows in a deterministic, evenly spaced order.
                    chosen.append(spread(sample))
                game_groups.append(round_robin(chosen))
            plan.extend(islice(round_robin(game_groups), needed))
        estimated = sum(row["estimated_bytes"] for row, _ in plan)
        if estimated <= remaining:
            return plan, estimated
    raise ValueError("Insufficient budget for a representative subset")


def spread(items):
    """Visit the midpoint, then the midpoints of successively smaller intervals."""
    intervals = [(0, len(items))]
    while intervals:
        level = intervals
        intervals = []
        for start, stop in level:
            if start < stop:
                middle = (start + stop) // 2
                yield items[middle]
                intervals.extend(((start, middle), (middle + 1, stop)))


def encode_labels(labels):
    return "".join(f"{cls} " + " ".join(f"{n:.9f}" for n in box) + "\n"
                   for cls, *box in labels).encode("ascii")


def audit_fingerprint(image):
    compact = cv2.cvtColor(cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    # Convert the shared DCT hash to the Foundation audit's bit order.
    return int(f"{image_phash(compact) >> 1:064b}"[::-1], 2)


def acquire_frame(root, archives, entry):
    row, labels = entry
    archive = archives[row["partition"]]
    split = OUTPUT_SPLITS[row["partition"]]
    stem = f"{row['sequence']}_{row['frame']:06d}"
    image_path = root / "yolo" / "images" / split / f"{stem}.jpg"
    label_path = root / "yolo" / "labels" / split / f"{stem}.txt"
    item = archive.zip.getinfo(row["image_member"]) if archive is not None else None
    existing = image_path.is_file()
    if not existing and archive is None:
        raise FileNotFoundError(image_path)
    data = image_path.read_bytes() if existing else archive.read_member(item, purpose="image")
    if item is not None and crc32(data) != item.CRC:
        raise ValueError(f"Image ZIP CRC mismatch for {image_path}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape[:2] != (row["height"], row["width"]):
        raise ValueError(f"Image decode or dimensions failed for {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if not existing:
        temporary = image_path.with_suffix(".partial")
        temporary.write_bytes(data)
        temporary.replace(image_path)
    label_bytes = encode_labels(labels)
    if archive is None:
        if label_path.read_bytes() != label_bytes:
            raise ValueError(f"Cached label does not match its original annotation: {label_path}")
    else:
        label_path.write_bytes(label_bytes)
    return {**row, "split": split, "image": image_path.relative_to(root).as_posix(),
            "label": label_path.relative_to(root).as_posix(),
            "image_sha256": hashlib.sha256(data).hexdigest(),
            "label_sha256": hashlib.sha256(label_bytes).hexdigest(),
            "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "phash": image_phash(gray), "audit_phash": audit_fingerprint(image),
            "annotations": dict(Counter(CLASSES[label[0]] for label in labels))}


def acquire(root, archives, plan, workers):
    for split in OUTPUT_SPLITS.values():
        for directory in ("images", "labels"):
            (root / "yolo" / directory / split).mkdir(parents=True, exist_ok=True)

    def get_frame(entry):
        return acquire_frame(root, archives, entry)

    # Verify one image in each partition before scheduling the bulk transfer.
    for partition in OUTPUT_SPLITS:
        entry = next(entry for entry in plan if entry[0]["partition"] == partition)
        get_frame(entry)
    print("Controlled extraction passed for train, validation and test.", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = []
        for row in pool.map(get_frame, plan):
            result.append(row)
            if len(result) % 500 == 0:
                print(f"Decoded {len(result):,}/{len(plan):,} original images.", flush=True)
    write_json(root / "downloaded_images.json", result)
    return result


def reference_images(storage, repo):
    """Use existing audit and evaluation fingerprints without opening protected media."""
    audit = storage / "outputs" / "dataset-audit-v1"
    sources = []
    for name in ("football-object-detection-v1", "football-player-referee-goalkeeper",
                 "football-players-detection-v10", "ifap-football-objects", "wrkplace-football-detection",
                 "roboflow-field-detection-v18", "soccernet-calibration-2023-valid"):
        sources.append((audit / f"{name}.json", "audit_phash"))
    for name in ("crystal-palace-arsenal", "ifap"):
        sources.append((storage / "outputs" / "detection-final-evaluation-v1" / name
                        / "evaluator-manifest.json", "phash"))
    for name in ("detection-v4", "detection-candidate-v1", "detection-candidate-v2"):
        sources.append((repo / "data" / "processed" / name / "manifest.json", "phash"))
    references = defaultdict(list)
    inventory = {}
    missing = []
    for path, mode in sources:
        if not path.is_file():
            missing.append(str(path))
            continue
        raw = path.read_bytes()
        data = json.loads(raw)
        rows = data if isinstance(data, list) else data["rows"]
        inventory[str(path)] = {"images": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}
        for row in rows:
            value = row.get("phash")
            if value is not None:
                fingerprint = int(value, 16) if isinstance(value, str) else value
                item = {"source": str(path), "frame": row.get("path", row.get("source")),
                        "sha256": row.get("sha256"), "pixel_sha256": row.get("pixel_sha256")}
                references[mode].append((fingerprint, item))
    prep = storage / "outputs" / "foundation-eval-prep-v1"
    if (prep / "manifest.json").is_file():
        reserved = json.loads((prep / "manifest.json").read_bytes())["reserved"]
        safe_frames = []
        for path in sorted((prep / "frames").glob("*/*.jpg")):
            if (path.parent.name == reserved["clip"] and
                    reserved["start"] <= int(path.stem) < reserved["end_exclusive"]):
                continue
            raw = path.read_bytes()
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not read development fingerprint source {path}")
            safe_frames.append((audit_fingerprint(image), {
                "source": str(prep / "frames"), "frame": path.relative_to(prep).as_posix(),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            }))
        references["audit_phash"].extend(safe_frames)
        inventory[str(prep / "frames")] = {"images": len(safe_frames)}
    else:
        missing.append(str(prep / "manifest.json"))
    return references, inventory, missing


def deduplicate(rows, references, similar, *, protected=()):
    """Screen perceptual matches and confirm within-split pairs in image space."""
    excluded = {}
    external_matches = []
    for mode, entries in references.items():
        hashes = np.array([value for value, _ in entries], dtype=np.uint64)
        encoded = {item["sha256"]: index for index, (_, item) in enumerate(entries) if item["sha256"]}
        pixels = {item["pixel_sha256"]: index for index, (_, item) in enumerate(entries)
                  if item["pixel_sha256"]}
        for row in rows:
            if row["image"] in protected:
                continue
            distances = np.bitwise_count(hashes ^ np.uint64(row[mode]))
            index = encoded.get(row["image_sha256"], pixels.get(row["pixel_sha256"]))
            indices = np.flatnonzero(distances <= 4).tolist()
            if index is not None and index not in indices:
                indices.append(index)
            for candidate in indices:
                reason = "external_exact" if candidate == index else "external_phash"
                external_matches.append({"image": row["image"], "reason": reason,
                                         "distance": int(distances[candidate]), **entries[candidate][1]})
                excluded.setdefault(row["image"], reason)
    ordered = sorted(rows, key=lambda row: (row["image"] not in protected, {"test": 0, "val": 1, "train": 2}[row["split"]]))
    hashes = np.array([row["audit_phash"] for row in ordered], dtype=np.uint64)
    seen_files, seen_pixels = set(), set()
    kept = []
    internal_matches = []
    for index, row in enumerate(ordered):
        if row["image"] in excluded:
            continue
        if row["image"] in protected:
            kept.append(row)
            seen_files.add(row["image_sha256"])
            seen_pixels.add(row["pixel_sha256"])
            continue
        if row["image_sha256"] in seen_files or row["pixel_sha256"] in seen_pixels:
            excluded[row["image"]] = "internal_exact"
            continue
        matches = np.flatnonzero(np.bitwise_count(hashes[:index] ^ hashes[index]) <= 6)
        conflict = None
        for previous in matches:
            other = ordered[previous]
            if other["image"] in excluded:
                continue
            gap = abs(row["frame"] - other["frame"])
            distance = (row["audit_phash"] ^ other["audit_phash"]).bit_count()
            if (row["sequence"] == other["sequence"] and gap <= 100) or distance <= 4:
                cross_split = row["split"] != other["split"]
                confirmed = cross_split or similar(row["image"], other["image"])
                internal_matches.append({"image": row["image"], "other": other["image"],
                                         "distance": distance, "cross_split": cross_split,
                                         "excluded": confirmed})
                if confirmed:
                    conflict = other
                    break
        if conflict:
            excluded[row["image"]] = "internal_phash"
            continue
        kept.append(row)
        seen_files.add(row["image_sha256"])
        seen_pixels.add(row["pixel_sha256"])
    return kept, excluded, external_matches, internal_matches


def excluded_path(root, relative_path):
    return root / "excluded" / relative_path.removeprefix("yolo/")


def similarity_check(root):
    @lru_cache(maxsize=256)
    def thumbnail(relative_path):
        path = root / relative_path
        if not path.exists():
            path = excluded_path(root, relative_path)
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not decode fingerprint candidate {path}")
        return cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)

    def similar(left, right):
        difference = cv2.absdiff(thumbnail(left), thumbnail(right)).max(axis=2)
        return bool(difference.mean() <= 8 and (difference >= 20).mean() <= .08)

    return similar


def previews(root, rows):
    """Render development examples with actual exported labels. Keep test sealed."""
    directory = root / "previews"
    directory.mkdir(exist_ok=True)
    colors = ((70, 240, 70), (25, 200, 255), (255, 170, 45))
    manifest = []
    for split in ("train", "val"):
        picked, seen = [], set()
        options = sorted((row for row in rows if row["split"] == split),
                         key=lambda row: (-len(row["annotations"]), -sum(row["annotations"].values())))
        for row in options:
            if row["game_id"] not in seen:
                picked.append(row)
                seen.add(row["game_id"])
        by_density = sorted(options, key=lambda row: sum(row["annotations"].values()))
        bands = [by_density[len(by_density) * i // 5:len(by_density) * (i + 1) // 5]
                 for i in range(5)]
        for band in bands:
            sequences = {sample["sequence"] for sample in picked}
            varied = sorted(band, key=lambda row: (-len(row["annotations"]), row["image"]))
            example = next((row for row in varied if row["sequence"] not in sequences), None)
            if example is not None and len(picked) < 8:
                picked.append(example)
        panels = []
        for row in picked[:8]:
            image = cv2.imread(str(root / row["image"]))
            panel = cv2.resize(image, (768, 432))
            for line in (root / row["label"]).read_text().splitlines():
                class_id, *box = line.split()
                x, y, w, h = map(float, box)
                p1 = (round((x - w / 2) * 768), round((y - h / 2) * 432))
                p2 = (round((x + w / 2) * 768), round((y + h / 2) * 432))
                cv2.rectangle(panel, p1, p2, colors[int(class_id)], 1)
            caption = f"{row['sequence']} / game {row['game_id']} / frame {row['frame']}"
            cv2.rectangle(panel, (0, 0), (768, 24), (20, 20, 20), -1)
            cv2.putText(panel, caption, (10, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            for name, color, x in zip(CLASSES, colors, (492, 558, 664)):
                cv2.putText(panel, name, (x, 17), cv2.FONT_HERSHEY_SIMPLEX, .49, color, 1)
            panels.append(panel)
            manifest.append({"split": split, "panel": len(panels), "image": row["image"],
                             "annotations": row["annotations"]})
        for number, start in enumerate(range(0, len(panels), 4), 1):
            canvas = np.zeros((864, 1536, 3), dtype=np.uint8)
            for position, panel in enumerate(panels[start:start + 4]):
                y, x = divmod(position, 2)
                canvas[y*432:(y+1)*432, x*768:(x+1)*768] = panel
            if not cv2.imwrite(str(directory / f"{split}-{number}.jpg"), canvas):
                raise OSError("Could not save annotated preview")
    write_json(directory / "manifest.json", manifest)


def verify(root, rows, storage, repo, budget):
    refs, coverage, missing = reference_images(storage, repo)
    kept, rejected, external, internal = deduplicate(rows, refs, similarity_check(root))
    for row in rows:
        for path in (row["image"], row["label"]):
            selected, excluded = root / path, excluded_path(root, path)
            source, target = (selected, excluded) if row["image"] in rejected else (excluded, selected)
            if source.exists():
                if target.exists():
                    raise FileExistsError(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
    split_stats = {}
    checksums = []
    yolo = root / "yolo"
    for split in OUTPUT_SPLITS.values():
        selected = [row for row in kept if row["split"] == split]
        matches = sorted({row["game_id"] for row in selected})
        count, issues = Counter(), Counter()
        for row in selected:
            count.update(row["annotations"])
            issues.update(row["issues"])
            for path_key, hash_key in (("image", "image_sha256"), ("label", "label_sha256")):
                if hashlib.sha256((root / row[path_key]).read_bytes()).hexdigest() != row[hash_key]:
                    raise ValueError(f"Checksum mismatch: {row[path_key]}")
                checksums.append(f"{row[hash_key]}  {row[path_key]}\n")
            validate_label_file(root / row["label"], row["annotations"])
        if set(count) != set(CLASSES):
            raise ValueError(f"Missing class coverage in {split}")
        split_stats[split] = {"images": len(selected), "game_ids": matches,
                              "sequences": len({row["sequence"] for row in selected}),
                              "annotations": dict(count), "findings": dict(issues)}
    for split in split_stats:
        for other in split_stats:
            if split != other and set(split_stats[split]["game_ids"]) & set(split_stats[other]["game_ids"]):
                raise ValueError("A game leaked across output splits")
    for category, key in (("images", "image"), ("labels", "label")):
        actual = {path.relative_to(root).as_posix() for path in (yolo / category).glob("*/*")}
        if actual != {row[key] for row in kept}:
            raise ValueError(f"Unexpected or missing {category} on disk")
    (yolo / "data.yaml").write_text(
        "train: images/train\nval: images/val\n"
        "test: images/test\nnames:\n  0: player\n  1: goalkeeper\n  2: referee\n", encoding="utf-8")
    write_json(root / "manifest.json", {"source_revision": REVISION, "images": kept})
    (root / "checksums.sha256").write_text("".join(checksums), encoding="ascii")
    write_json(root / "quality-report.json", {
        "splits": split_stats, "rejected_images": rejected, "external_candidates": external,
        "internal_candidates": internal, "reference_manifests": coverage,
        "missing_reference_manifests": missing, "retained_unique_images": len(kept),
        "limitations": ["Visual review is sampled. Geometry checks cannot prove labeling completeness.",
                        "Numeric GSR game IDs lack a crosswalk to other datasets' source match names.",
                        "The reserved LIV interval was kept sealed. Already reviewed samples are included.",
                        "Perceptual hashes can miss resized, cropped or visually dissimilar frames from the same match."],
    })
    previews(root, kept)
    totals = Counter()
    attempts = Counter()
    for line in budget.ledger.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if "bytes" not in entry:
            continue
        totals[entry.get("archive_size", "initial_probes")] += entry["bytes"]
        attempts[str(entry.get("status", "initial_probes"))] += 1
    write_json(root / "download-report.json", {
        "payload_bytes": budget.total, "applicable_limit_bytes": budget.limit,
        "task_limit_bytes": 5_000_000_000,
        "payload_bytes_by_archive": {split: totals[size] for split, size in ARCHIVE_SIZES.items()},
        "initial_probe_bytes": totals["initial_probes"], "attempts_by_http_status": attempts,
        "retained_yolo_bytes": sum(path.stat().st_size for path in yolo.rglob("*") if path.is_file()),
        "original_annotation_bytes": sum(path.stat().st_size for path in
                                         (root / "original_annotations").rglob("*.json")),
        "excluded_image_label_bytes": sum(path.stat().st_size for path in
                                          (root / "excluded").rglob("*") if path.is_file()),
        "ledger": budget.ledger.name,
    })
    print(json.dumps(split_stats, indent=2), flush=True)


def validate_label_file(path, annotations):
    labels = set()
    counts = Counter()
    for line in path.read_text().splitlines():
        cls, *box = line.split()
        x, y, w, h = map(float, box)
        cls = int(cls)
        row = (cls, x, y, w, h)
        if (not 0 <= cls < len(CLASSES) or row in labels
                or not 0 < w <= 1 or not 0 < h <= 1
                or not -1e-8 <= x - w/2 < x + w/2 <= 1 + 1e-8
                or not -1e-8 <= y - h/2 < y + h/2 <= 1 + 1e-8):
            raise ValueError(f"Invalid encoded YOLO box in {path}")
        labels.add(row)
        counts[CLASSES[cls]] += 1
    if counts != Counter(annotations):
        raise ValueError(f"YOLO annotation counts differ in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--storage", type=Path, help="Workspace containing archived reference fingerprints")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or not 100 <= args.count <= 6000:
        parser.error("workers must be 1–32 and count must be 100–6000")
    args.root = args.root.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    storage = args.storage or args.root.parent.parent
    repo = Path(__file__).resolve().parents[1]
    acquired = args.root / "downloaded_images.json"
    if acquired.exists() and not args.inventory_only:
        local = args.root / "download-ledger.jsonl"
        if local.exists():
            verify(args.root, json.loads(acquired.read_bytes()), storage, repo, DownloadBudget(local, limit=1_573_137_776))
        else:
            with project_budget(storage) as budget:
                verify(args.root, json.loads(acquired.read_bytes()), storage, repo, budget)
        return
    with project_budget(storage, margin=30_000_000, scope=args.root.name) as budget:
        archives = {split: RemoteZip(split, budget) for split in ARCHIVE_SIZES}
        records = inventory(args.root, archives, args.workers)
        print(f"Verified {len(records)} sequence annotations. Downloaded {budget.total:,} bytes.")
        if not args.inventory_only:
            pools, excluded, issues = candidates(args.root, records, archives)
            plan_path = args.root / "selection_plan.json"
            if plan_path.exists():
                stored = json.loads(plan_path.read_bytes())
                plan, estimated = stored["frames"], stored["estimated_image_bytes"]
            else:
                plan, estimated = make_plan(pools, args.count, budget.limit - budget.total - budget.margin)
                write_json(plan_path, {"revision": REVISION, "estimated_image_bytes": estimated,
                                       "excluded_cross_partition_sequences": excluded,
                                       "source_conversion_findings": issues, "frames": plan})
            print(f"Selected {len(plan):,} images requiring {estimated:,} range bytes.", flush=True)
            rows = acquire(args.root, archives, plan, args.workers)
            verify(args.root, rows, storage, repo, budget)


if __name__ == "__main__":
    main()
